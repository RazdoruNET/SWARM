"""Air-defence (PVO) scenario: an AA/SAM complex intercepts enemy kamikaze drones.

Enemy kamikaze drones (red) spawn at the far perimeter of the procedural scene
and fly BFS routes toward the defended asset (the blue launch-room core),
diving into it at the end.  A stationary PVO turret next to the asset tracks
them with radar + line of sight, lays the gun and launches guided interceptors
(pure pursuit, proximity fuse).  Intercepted drones are destroyed in the air,
drones that reach the asset count as impacts, and a new wave spawns after the
current one is cleared.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

import pybullet as p

PVO_RADAR_RANGE_M = 26.0
PVO_ENGAGE_RANGE_M = 20.0
PVO_MIN_RANGE_M = 1.5
PVO_TURRET_TRACK_DPS = 220.0
PVO_TURRET_PIVOT_Z = 0.82
PVO_BARREL_LEN = 0.55
PVO_ALIGN_CONE_DEG = 9.0
PVO_RELOAD_S = 1.0
PVO_MISSILE_SPEED = 22.0
PVO_MISSILE_TURN_DPS = 260.0
PVO_MISSILE_LIFE_S = 4.0
PVO_FUSE_RADIUS_M = 0.75
PVO_IMPACT_RADIUS_M = 0.55
PVO_WAVE_DELAY_S = 3.0

ENEMY_CRUISE_Z = 1.25
ENEMY_DIVE_SPEED_MPS = 5.2
PVO_ASSET_Z = 0.35

# Trainable PVO interceptor parameters (optimised by CEM in train_all_cycle).
PVO_TUNING_NAMES = (
    "lead_gain", "pitch_lead_gain", "align_cone_deg", "reload_s",
    "missile_speed", "missile_turn_dps", "fuse_radius_m",
    "turret_priority_weight",
)
PVO_TUNING_DEFAULT = (0.8, 0.6, 9.0, 1.0, 22.0, 260.0, 0.75, 0.15)
PVO_TUNING_LOW = (0.20, 0.10, 3.0, 0.40, 14.0, 120.0, 0.35, 0.0)
PVO_TUNING_HIGH = (1.50, 1.20, 15.0, 2.00, 28.0, 420.0, 1.10, 1.0)


@dataclass
class EnemyKamikaze:
    enemy_id: int
    body_id: int
    x: float
    y: float
    z: float
    speed: float
    path: Deque[Tuple[int, int]] = field(default_factory=deque)
    alive: bool = True
    state: str = "CRUISE"
    prev_x: float = 0.0
    prev_y: float = 0.0
    prev_z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    spawned_at: float = 0.0


@dataclass
class Missile:
    missile_id: int
    body_id: int
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    target_id: int
    born: float
    alive: bool = True


class PvoScenario:
    """PVO complex + waves of enemy kamikaze drones."""

    def __init__(self, client: int, maze, rng: Optional[random.Random] = None,
                 enemies: int = 4, radar_range: float = PVO_RADAR_RANGE_M,
                 tuning: Optional[Sequence[float]] = None) -> None:
        self.client = client
        self.maze = maze
        self.rng = rng or random.Random(2024)
        vals = list(PVO_TUNING_DEFAULT)
        if tuning is not None:
            try:
                raw = list(tuning.tolist() if hasattr(tuning, "tolist")
                           else tuning)
                for i in range(min(len(vals), len(raw))):
                    vals[i] = float(raw[i])
            except Exception:
                pass
        self.tuning = [min(PVO_TUNING_HIGH[i], max(PVO_TUNING_LOW[i], vals[i]))
                       for i in range(len(vals))]
        (self.lead_gain, self.pitch_lead_gain, self.align_cone_deg,
         self.reload_s, self.missile_speed, self.missile_turn_dps,
         self.fuse_radius_m, self.turret_priority_weight) = self.tuning
        self.enemy_count = max(1, min(10, int(enemies)))
        self.radar_range = float(radar_range)
        self.asset_xy: Tuple[float, float] = maze.start_center
        self.asset_cell: Tuple[int, int] = maze.point_to_cell(*self.asset_xy)
        self.reachable_cells = self._reachable_from(self.asset_cell)
        self._next_id = 1
        self._next_missile_id = 1
        self.wave = 0
        self.next_wave_at = -1e9
        self.intercepts = 0
        self.impacts = 0
        self.missiles_fired = 0
        self.enemies: List[EnemyKamikaze] = []
        self.missiles: List[Missile] = []
        self._blasts: List[Tuple[int, float]] = []
        self._entry_cells = self._pick_entry_cells()
        # Turret placement: beside the asset inside the launch room.
        tx = self.asset_xy[0] + 0.95
        ty = self.asset_xy[1] + 0.95
        self.turret_xy = (tx, ty)
        self.turret_yaw = 0.0
        self.turret_pitch = 0.0
        self.next_fire_at = 0.0
        self._build_turret()
        self._build_asset_marker()
        self.spawn_wave(0.0)

    # ---------------------------------------------------------------- geometry
    def _cell_open(self, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        ar, ac = a
        br, bc = b
        if bc == ac + 1 and ar == br:
            return self.maze.open_east[ar][ac]
        if bc == ac - 1 and ar == br:
            return self.maze.open_east[ar][bc]
        if br == ar + 1 and ac == bc:
            return self.maze.open_north[ar][ac]
        if br == ar - 1 and ac == bc:
            return self.maze.open_north[br][ac]
        return False

    def _neighbors(self, cell: Tuple[int, int]) -> List[Tuple[int, int]]:
        r, c = cell
        out = []
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.maze.rows and 0 <= nc < self.maze.cols:
                if self._cell_open(cell, (nr, nc)):
                    out.append((nr, nc))
        return out

    def _reachable_from(self, start: Tuple[int, int]) -> Set[Tuple[int, int]]:
        seen = {start}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            for nb in self._neighbors(cell):
                if nb not in seen:
                    seen.add(nb)
                    queue.append(nb)
        return seen

    def _bfs(self, start: Tuple[int, int],
             goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        if start == goal:
            return [start]
        prev: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
        queue: Deque[Tuple[int, int]] = deque([start])
        while queue:
            cell = queue.popleft()
            for nb in self._neighbors(cell):
                if nb in prev:
                    continue
                prev[nb] = cell
                if nb == goal:
                    path = [nb]
                    cur = cell
                    while cur is not None:
                        path.append(cur)
                        cur = prev[cur]
                    path.reverse()
                    return path
                queue.append(nb)
        return []

    def _pick_entry_cells(self) -> List[Tuple[int, int]]:
        cells = [c for c in self.reachable_cells if c != self.asset_cell]
        cells.sort(key=lambda rc: math.hypot(
            self.maze.cell_center(*rc)[0] - self.asset_xy[0],
            self.maze.cell_center(*rc)[1] - self.asset_xy[1]), reverse=True)
        return cells[:max(self.enemy_count + 2, 6)]

    # ------------------------------------------------------------------ bodies
    def _build_turret(self) -> None:
        tx, ty = self.turret_xy
        try:
            base_vis = p.createVisualShape(
                p.GEOM_CYLINDER, radius=0.24, length=0.45,
                rgbaColor=(0.30, 0.33, 0.28, 1.0), physicsClientId=self.client)
            self.base_id = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=base_vis,
                basePosition=[tx, ty, 0.225], physicsClientId=self.client)
            rot_y = p.getQuaternionFromEuler([0.0, math.pi / 2.0, 0.0])
            head_vis = p.createVisualShapeArray(
                shapeTypes=[p.GEOM_BOX, p.GEOM_CYLINDER, p.GEOM_BOX],
                halfExtents=[(0.15, 0.13, 0.10), (0, 0, 0), (0.11, 0.015, 0.075)],
                radii=[0.0, 0.045, 0.0],
                lengths=[0.0, PVO_BARREL_LEN, 0.0],
                visualFramePositions=[
                    (0.0, 0.0, 0.0),
                    (0.30, 0.0, 0.02),
                    (-0.10, 0.0, 0.20),
                ],
                visualFrameOrientations=[
                    (0.0, 0.0, 0.0, 1.0), rot_y, (0.0, 0.0, 0.0, 1.0)],
                rgbaColors=[
                    (0.36, 0.40, 0.32, 1.0), (0.18, 0.20, 0.16, 1.0),
                    (0.55, 0.62, 0.55, 0.9)],
                physicsClientId=self.client)
            self.head_id = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=head_vis,
                basePosition=[tx, ty, PVO_TURRET_PIVOT_Z],
                physicsClientId=self.client)
        except Exception:
            self.base_id = -1
            self.head_id = -1

    def _build_asset_marker(self) -> None:
        ax, ay = self.asset_xy
        try:
            vis = p.createVisualShape(
                p.GEOM_CYLINDER, radius=0.34, length=0.06,
                rgbaColor=[0.10, 0.45, 0.95, 1.0], physicsClientId=self.client)
            self.asset_id = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis, basePosition=[ax, ay, 0.04],
                physicsClientId=self.client)
            vis2 = p.createVisualShape(
                p.GEOM_BOX, halfExtents=(0.16, 0.16, 0.20),
                rgbaColor=(0.12, 0.35, 0.75, 1.0), physicsClientId=self.client)
            self.asset_box_id = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis2, basePosition=[ax, ay, 0.24],
                physicsClientId=self.client)
        except Exception:
            self.asset_id = -1
            self.asset_box_id = -1

    def _spawn_enemy_body(self, x: float, y: float, z: float) -> int:
        try:
            vis = p.createVisualShapeArray(
                shapeTypes=[p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX, p.GEOM_SPHERE],
                halfExtents=[(0.09, 0.09, 0.03), (0.21, 0.028, 0.015),
                             (0.028, 0.21, 0.015), (0, 0, 0)],
                radii=[0.0, 0.0, 0.0, 0.055],
                visualFramePositions=[
                    (0.0, 0.0, 0.0), (0.0, 0.0, 0.025), (0.0, 0.0, 0.025),
                    (0.0, 0.0, -0.06)],
                rgbaColors=[
                    (0.78, 0.08, 0.06, 1.0), (0.24, 0.05, 0.05, 1.0),
                    (0.24, 0.05, 0.05, 1.0), (1.0, 0.36, 0.05, 1.0)],
                physicsClientId=self.client)
            return p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis, basePosition=[x, y, z],
                physicsClientId=self.client)
        except Exception:
            return -1

    def _spawn_missile_body(self, x: float, y: float, z: float) -> int:
        try:
            vis = p.createVisualShape(
                p.GEOM_SPHERE, radius=0.065,
                rgbaColor=(1.0, 0.75, 0.15, 1.0), physicsClientId=self.client)
            return p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis, basePosition=[x, y, z],
                physicsClientId=self.client)
        except Exception:
            return -1

    def _spawn_blast(self, x: float, y: float, z: float, sim_now: float,
                     radius: float = 0.55) -> None:
        try:
            vis = p.createVisualShape(
                p.GEOM_SPHERE, radius=radius,
                rgbaColor=(1.0, 0.55, 0.08, 0.45), physicsClientId=self.client)
            body = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis, basePosition=[x, y, z],
                physicsClientId=self.client)
            self._blasts.append((body, sim_now + 0.30))
        except Exception:
            pass

    # ------------------------------------------------------------------- waves
    def spawn_wave(self, sim_now: float, count: Optional[int] = None) -> None:
        self.wave += 1
        n = self.enemy_count if count is None else int(count)
        used: Set[Tuple[int, int]] = set()
        for i in range(n):
            cell = None
            for cand in self._entry_cells:
                if cand not in used:
                    cell = cand
                    break
            if cell is None:
                cell = self.rng.choice(self._entry_cells or [self.asset_cell])
            used.add(cell)
            cx, cy = self.maze.cell_center(*cell)
            z = ENEMY_CRUISE_Z + self.rng.uniform(-0.15, 0.25)
            body = self._spawn_enemy_body(cx, cy, z)
            path = self._bfs(cell, self.asset_cell)[1:]
            enemy = EnemyKamikaze(
                enemy_id=self._next_id, body_id=body,
                x=cx, y=cy, z=z,
                speed=2.6 + self.rng.uniform(0.0, 0.7),
                path=deque(path), prev_x=cx, prev_y=cy, prev_z=z,
                spawned_at=sim_now)
            self._next_id += 1
            self.enemies.append(enemy)
        print(f"[PVO] wave {self.wave}: {n} enemy kamikaze drone(s) inbound",
              flush=True)

    # ------------------------------------------------------------------ update
    def update_motion(self, sim_now: float, dt: float) -> None:
        self._update_blasts(sim_now)
        self._update_enemies(sim_now, dt)
        self._update_turret(sim_now, dt)
        self._update_missiles(sim_now, dt)
        alive = [e for e in self.enemies if e.alive]
        if not alive and sim_now >= self.next_wave_at:
            if self.next_wave_at < 0:
                self.next_wave_at = sim_now + PVO_WAVE_DELAY_S
            else:
                self.next_wave_at = -1e9
                self.spawn_wave(sim_now)

    def _update_blasts(self, sim_now: float) -> None:
        if not self._blasts:
            return
        for body_id, expire in list(self._blasts):
            if sim_now >= expire:
                try:
                    p.removeBody(body_id, physicsClientId=self.client)
                except Exception:
                    pass
                self._blasts.remove((body_id, expire))

    def _update_enemies(self, sim_now: float, dt: float) -> None:
        ax, ay = self.asset_xy
        for e in self.enemies:
            if not e.alive:
                continue
            e.prev_x, e.prev_y, e.prev_z = e.x, e.y, e.z
            if e.state == "CRUISE":
                if e.path:
                    nr, nc = e.path[0]
                    tx, ty = self.maze.cell_center(nr, nc)
                    dx, dy = tx - e.x, ty - e.y
                    dist = math.hypot(dx, dy)
                    step = min(e.speed * dt, dist)
                    if dist > 1e-6:
                        e.x += dx / dist * step
                        e.y += dy / dist * step
                    if step >= dist - 1e-6:
                        e.path.popleft()
                    e.z = ENEMY_CRUISE_Z + 0.10 * math.sin(sim_now * 3.0 + e.enemy_id)
                else:
                    e.state = "DIVE"
            else:
                # Final dive onto the defended asset.
                dx, dy, dz = ax - e.x, ay - e.y, PVO_ASSET_Z - e.z
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                step = min(ENEMY_DIVE_SPEED_MPS * dt, dist)
                if dist > 1e-6:
                    e.x += dx / dist * step
                    e.y += dy / dist * step
                    e.z += dz / dist * step
                if dist <= PVO_IMPACT_RADIUS_M:
                    self._enemy_impact(e, sim_now)
                    continue
                # Drone may reach the asset cell mid-dive: steer straight in.
            if dt > 0:
                e.vx = (e.x - e.prev_x) / dt
                e.vy = (e.y - e.prev_y) / dt
                e.vz = (e.z - e.prev_z) / dt
            yaw = math.atan2(e.vy, e.vx) if (abs(e.vx) + abs(e.vy)) > 0.05 else 0.0
            try:
                p.resetBasePositionAndOrientation(
                    e.body_id, (e.x, e.y, e.z),
                    p.getQuaternionFromEuler((0.0, 0.0, yaw)),
                    physicsClientId=self.client)
            except Exception:
                pass

    def _enemy_impact(self, e: EnemyKamikaze, sim_now: float) -> None:
        e.alive = False
        self.impacts += 1
        self._spawn_blast(e.x, e.y, e.z, sim_now, radius=0.7)
        try:
            p.removeBody(e.body_id, physicsClientId=self.client)
        except Exception:
            pass
        print(f"[PVO] IMPACT enemy #{e.enemy_id} hit the defended asset! "
              f"impacts={self.impacts}", flush=True)

    def _kill_enemy(self, e: EnemyKamikaze, sim_now: float) -> None:
        if not e.alive:
            return
        e.alive = False
        try:
            p.removeBody(e.body_id, physicsClientId=self.client)
        except Exception:
            pass

    # ------------------------------------------------------------------ turret
    def _has_los(self, fx: float, fy: float, fz: float,
                 e: EnemyKamikaze) -> bool:
        try:
            res = p.rayTest([fx, fy, fz], [e.x, e.y, e.z],
                            physicsClientId=self.client)
        except Exception:
            return True
        if not res:
            return True
        return res[0][0] in (-1, e.body_id)

    def _select_target(self, sim_now: float) -> Optional[EnemyKamikaze]:
        tx, ty = self.turret_xy
        best = None
        best_score = 1e18
        for e in self.enemies:
            if not e.alive:
                continue
            d = math.hypot(e.x - tx, e.y - ty)
            if d > self.radar_range or d < PVO_MIN_RANGE_M:
                continue
            if not self._has_los(tx, ty, PVO_TURRET_PIVOT_Z, e):
                continue
            # Prioritise drones closest to the asset, then nearest to turret.
            score = math.hypot(e.x - self.asset_xy[0], e.y - self.asset_xy[1])
            score += self.turret_priority_weight * d
            if score < best_score:
                best_score = score
                best = e
        return best

    def _update_turret(self, sim_now: float, dt: float) -> None:
        tx, ty = self.turret_xy
        target = self._select_target(sim_now)
        if target is not None:
            lead = (math.hypot(target.x - tx, target.y - ty) /
                    self.missile_speed)
            px = target.x + target.vx * lead * self.lead_gain
            py = target.y + target.vy * lead * self.lead_gain
            pz = target.z + target.vz * lead * self.pitch_lead_gain
            dx, dy, dz = px - tx, py - ty, pz - PVO_TURRET_PIVOT_Z
            desired_yaw = math.atan2(dy, dx)
            desired_pitch = math.atan2(dz, max(0.05, math.hypot(dx, dy)))
            max_step = math.radians(PVO_TURRET_TRACK_DPS) * dt
            dyaw = (desired_yaw - self.turret_yaw + math.pi) % (2 * math.pi) - math.pi
            self.turret_yaw += max(-max_step, min(max_step, dyaw))
            dpitch = desired_pitch - self.turret_pitch
            self.turret_pitch += max(-max_step, min(max_step, dpitch))
            aligned = (abs(dyaw) <= math.radians(self.align_cone_deg) and
                       abs(dpitch) <= math.radians(self.align_cone_deg))
            dist = math.hypot(target.x - tx, target.y - ty)
            if (aligned and sim_now >= self.next_fire_at and
                    dist <= PVO_ENGAGE_RANGE_M):
                self._fire_missile(sim_now, target)
        if self.head_id >= 0:
            try:
                p.resetBasePositionAndOrientation(
                    self.head_id, (tx, ty, PVO_TURRET_PIVOT_Z),
                    p.getQuaternionFromEuler(
                        (0.0, -self.turret_pitch, self.turret_yaw)),
                    physicsClientId=self.client)
            except Exception:
                pass

    def _fire_missile(self, sim_now: float, target: EnemyKamikaze) -> None:
        tx, ty = self.turret_xy
        cp, sp = math.cos(self.turret_pitch), math.sin(self.turret_pitch)
        cy, sy = math.cos(self.turret_yaw), math.sin(self.turret_yaw)
        mx = tx + cy * cp * PVO_BARREL_LEN
        my = ty + sy * cp * PVO_BARREL_LEN
        mz = PVO_TURRET_PIVOT_Z + sp * PVO_BARREL_LEN
        # Aim straight at the (slightly led) target point.
        lead = (math.hypot(target.x - mx, target.y - my, target.z - mz) /
                self.missile_speed)
        ax = target.x + target.vx * lead * self.lead_gain
        ay = target.y + target.vy * lead * self.lead_gain
        az = target.z + target.vz * lead * self.pitch_lead_gain
        dx, dy, dz = ax - mx, ay - my, az - mz
        norm = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        vx = dx / norm * self.missile_speed
        vy = dy / norm * self.missile_speed
        vz = dz / norm * self.missile_speed
        body = self._spawn_missile_body(mx, my, mz)
        self.missiles.append(Missile(
            missile_id=self._next_missile_id, body_id=body,
            x=mx, y=my, z=mz, vx=vx, vy=vy, vz=vz,
            target_id=target.enemy_id, born=sim_now))
        self._next_missile_id += 1
        self.missiles_fired += 1
        self.next_fire_at = sim_now + self.reload_s
        print(f"[PVO] SAM launch #{self.missiles_fired} -> enemy "
              f"#{target.enemy_id}", flush=True)

    def _update_missiles(self, sim_now: float, dt: float) -> None:
        for m in self.missiles:
            if not m.alive:
                continue
            age = sim_now - m.born
            target = next((e for e in self.enemies
                           if e.enemy_id == m.target_id and e.alive), None)
            speed = math.sqrt(m.vx * m.vx + m.vy * m.vy + m.vz * m.vz) or 1.0
            if target is not None:
                dx, dy, dz = target.x - m.x, target.y - m.y, target.z - m.z
                norm = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
                des = (dx / norm * speed, dy / norm * speed, dz / norm * speed)
                # Limit the turn rate (pure pursuit).
                max_turn = math.radians(self.missile_turn_dps) * dt
                cur_yaw = math.atan2(m.vy, m.vx)
                cur_pitch = math.atan2(m.vz, math.hypot(m.vx, m.vy))
                des_yaw = math.atan2(des[1], des[0])
                des_pitch = math.atan2(des[2], math.hypot(des[0], des[1]))
                dyaw = (des_yaw - cur_yaw + math.pi) % (2 * math.pi) - math.pi
                dpitch = des_pitch - cur_pitch
                cur_yaw += max(-max_turn, min(max_turn, dyaw))
                cur_pitch += max(-max_turn, min(max_turn, dpitch))
                m.vx = math.cos(cur_pitch) * math.cos(cur_yaw) * speed
                m.vy = math.cos(cur_pitch) * math.sin(cur_yaw) * speed
                m.vz = math.sin(cur_pitch) * speed
            nx = m.x + m.vx * dt
            ny = m.y + m.vy * dt
            nz = m.z + m.vz * dt
            # Wall / floor collision or timeout: the missile is lost.
            hit_wall = nz <= 0.05
            if not hit_wall:
                try:
                    res = p.rayTest([m.x, m.y, m.z], [nx, ny, nz],
                                    physicsClientId=self.client)
                    if res and res[0][0] >= 0:
                        hit_wall = True
                except Exception:
                    pass
            m.x, m.y, m.z = nx, ny, nz
            if hit_wall or age >= PVO_MISSILE_LIFE_S:
                m.alive = False
                self._spawn_blast(m.x, m.y, max(0.1, m.z), sim_now, radius=0.4)
                try:
                    p.removeBody(m.body_id, physicsClientId=self.client)
                except Exception:
                    pass
                continue
            # Proximity fuse against any alive enemy drone.
            for e in self.enemies:
                if not e.alive:
                    continue
                if math.hypot(e.x - m.x, e.y - m.y, e.z - m.z) <= self.fuse_radius_m:
                    m.alive = False
                    try:
                        p.removeBody(m.body_id, physicsClientId=self.client)
                    except Exception:
                        pass
                    self._spawn_blast(e.x, e.y, e.z, sim_now, radius=0.55)
                    self.intercepts += 1
                    self._kill_enemy(e, sim_now)
                    print(f"[PVO] INTERCEPT enemy #{e.enemy_id} destroyed "
                          f"(total={self.intercepts})", flush=True)
                    break
            if not m.alive:
                continue
            try:
                p.resetBasePositionAndOrientation(
                    m.body_id, (m.x, m.y, m.z), (0.0, 0.0, 0.0, 1.0),
                    physicsClientId=self.client)
            except Exception:
                pass
        self.missiles = [m for m in self.missiles if m.alive]

    # ------------------------------------------------------------------ output
    def status_text(self) -> str:
        alive = sum(1 for e in self.enemies if e.alive)
        return (f"PVO mode=ACTIVE wave={self.wave} enemies={alive} "
                f"missiles={len(self.missiles)} fired={self.missiles_fired} "
                f"intercepted={self.intercepts} impacts={self.impacts}")

    def debug_lines(self, sim_now: float) -> List[Tuple[Tuple[float, float, float],
                                                        Tuple[float, float, float],
                                                        Tuple[float, float, float]]]:
        out = []
        for m in self.missiles:
            if m.alive:
                out.append(((m.x, m.y, m.z),
                            (m.x - m.vx * 0.05, m.y - m.vy * 0.05,
                             m.z - m.vz * 0.05),
                            (1.0, 0.55, 0.1)))
        return out

    def reset(self, sim_now: float) -> None:
        """Remove all entities and start a fresh attack wave."""
        for e in self.enemies:
            if e.alive:
                try:
                    p.removeBody(e.body_id, physicsClientId=self.client)
                except Exception:
                    pass
        self.enemies.clear()
        for m in self.missiles:
            try:
                p.removeBody(m.body_id, physicsClientId=self.client)
            except Exception:
                pass
        self.missiles.clear()
        for body_id, _ in self._blasts:
            try:
                p.removeBody(body_id, physicsClientId=self.client)
            except Exception:
                pass
        self._blasts.clear()
        self.wave = 0
        self.intercepts = 0
        self.impacts = 0
        self.missiles_fired = 0
        self.next_wave_at = -1e9
        self.spawn_wave(sim_now)
