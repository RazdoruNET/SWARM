"""Swarm PVO mode: the drone swarm switches to kamikaze interception.

Unlike the legacy turret/SAM ``PvoScenario`` in :mod:`air_defense`, this
scenario has no gun and no missiles.  The defended asset is protected by the
swarm itself: interceptor drones launch from the launch room, take a BFS
blocking route toward the inbound enemy kamikaze drones and ram them in
kamikaze mode.  A spent interceptor is replaced from the launch slot after a
short reload delay, so the swarm keeps a continuous defensive screen.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import pybullet as p

from air_defense import (
    ENEMY_CRUISE_Z,
    ENEMY_DIVE_SPEED_MPS,
    PVO_ASSET_Z,
    PVO_IMPACT_RADIUS_M,
    PVO_WAVE_DELAY_S,
    EnemyKamikaze,
)

SWARM_PVO_INTERCEPT_RADIUS_M = 0.60
SWARM_PVO_INTERCEPTOR_SPEED = 4.0
SWARM_PVO_RESPAWN_S = 2.4
SWARM_PVO_CRUISE_Z = ENEMY_CRUISE_Z
SWARM_PVO_MAX_ATTACKERS_PER_TARGET = 2

PVO_SWARM_TUNING_NAMES = (
    "lead_gain", "pitch_lead_gain", "align_cone_deg", "respawn_s",
    "interceptor_speed", "turn_rate_dps", "intercept_radius_m",
    "priority_weight",
)
PVO_SWARM_TUNING_DEFAULT = (0.8, 0.6, 18.0, SWARM_PVO_RESPAWN_S,
                            SWARM_PVO_INTERCEPTOR_SPEED, 360.0,
                            SWARM_PVO_INTERCEPT_RADIUS_M, 0.15)
PVO_SWARM_TUNING_LOW = (0.20, 0.10, 6.0, 0.8, 2.6, 140.0, 0.40, 0.0)
PVO_SWARM_TUNING_HIGH = (1.50, 1.20, 45.0, 6.0, 5.6, 720.0, 0.95, 1.0)


@dataclass
class PvoInterceptor:
    interceptor_id: int
    body_id: int
    x: float
    y: float
    z: float
    launch_x: float
    launch_y: float
    launch_z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    prev_x: float = 0.0
    prev_y: float = 0.0
    prev_z: float = 0.0
    alive: bool = True
    spent: bool = False
    respawn_at: float = -1.0
    target_id: int = 0
    route_goal: Optional[Tuple[int, int]] = None
    replan_at: float = -1.0
    path: Deque[Tuple[int, int]] = field(default_factory=deque)


class PvoSwarmScenario:
    """Swarm kamikaze PVO against waves of enemy attack drones."""

    def __init__(self, client: int, maze, rng: Optional[random.Random] = None,
                 enemies: int = 4, drones: int = 4,
                 tuning: Optional[Sequence[float]] = None) -> None:
        self.client = client
        self.maze = maze
        self.rng = rng or random.Random(2024)
        vals = list(PVO_SWARM_TUNING_DEFAULT)
        if tuning is not None:
            try:
                raw = list(tuning.tolist() if hasattr(tuning, "tolist")
                           else tuning)
                for i in range(min(len(vals), len(raw))):
                    vals[i] = float(raw[i])
            except Exception:
                pass
        self.tuning = [min(PVO_SWARM_TUNING_HIGH[i],
                           max(PVO_SWARM_TUNING_LOW[i], vals[i]))
                       for i in range(len(vals))]
        (self.lead_gain, self.pitch_lead_gain, self.align_cone_deg,
         self.respawn_s, self.interceptor_speed, self.turn_rate_dps,
         self.intercept_radius_m, self.priority_weight) = self.tuning
        self.enemy_count = max(1, min(10, int(enemies)))
        self.interceptor_count = max(1, min(40, int(drones)))
        self.asset_xy: Tuple[float, float] = maze.start_center
        self.asset_cell: Tuple[int, int] = maze.point_to_cell(*self.asset_xy)
        self.reachable_cells = self._reachable_from(self.asset_cell)
        self._next_enemy_id = 1
        self.wave = 0
        self.next_wave_at = -1e9
        self.intercepts = 0
        self.impacts = 0
        self.spent_total = 0
        self.relaunches = 0
        # Legacy field names kept for HUD/metrics compatibility.
        self.missiles: List[object] = []
        self.missiles_fired = 0
        self.enemies: List[EnemyKamikaze] = []
        self.interceptors: List[PvoInterceptor] = []
        self._blasts: List[Tuple[int, float]] = []
        self._entry_cells = self._pick_entry_cells()
        self._build_asset_marker()
        self._build_interceptors()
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
        return cells[:max(self.enemy_count + 4, 8)]

    @staticmethod
    def _clamp_cell(maze, cell: Tuple[int, int]) -> Tuple[int, int]:
        return (max(0, min(maze.rows - 1, int(cell[0]))),
                max(0, min(maze.cols - 1, int(cell[1]))))

    # ------------------------------------------------------------------ bodies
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

    def _spawn_drone_body(self, x: float, y: float, z: float,
                          primary: Tuple[float, float, float, float],
                          secondary: Tuple[float, float, float, float]
                          ) -> int:
        try:
            vis = p.createVisualShapeArray(
                shapeTypes=[p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX, p.GEOM_SPHERE],
                halfExtents=[(0.09, 0.09, 0.03), (0.21, 0.028, 0.015),
                             (0.028, 0.21, 0.015), (0, 0, 0)],
                radii=[0.0, 0.0, 0.0, 0.055],
                visualFramePositions=[
                    (0.0, 0.0, 0.0), (0.0, 0.0, 0.025), (0.0, 0.0, 0.025),
                    (0.0, 0.0, -0.06)],
                rgbaColors=[primary, secondary, secondary, secondary],
                physicsClientId=self.client)
            return p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis, basePosition=[x, y, z],
                physicsClientId=self.client)
        except Exception:
            return -1

    def _spawn_enemy_body(self, x: float, y: float, z: float) -> int:
        return self._spawn_drone_body(
            x, y, z, (0.78, 0.08, 0.06, 1.0), (0.24, 0.05, 0.05, 1.0))

    def _spawn_interceptor_body(self, x: float, y: float, z: float) -> int:
        return self._spawn_drone_body(
            x, y, z, (0.08, 0.72, 0.36, 1.0), (0.05, 0.28, 0.14, 1.0))

    def _spawn_blast(self, x: float, y: float, z: float, sim_now: float,
                     radius: float = 0.5) -> None:
        try:
            vis = p.createVisualShape(
                p.GEOM_SPHERE, radius=radius,
                rgbaColor=(1.0, 0.55, 0.08, 0.45),
                physicsClientId=self.client)
            body = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis, basePosition=[x, y, z],
                physicsClientId=self.client)
            self._blasts.append((body, sim_now + 0.30))
        except Exception:
            pass

    def _build_interceptors(self) -> None:
        n = self.interceptor_count
        try:
            spawn = list(self.maze.spawn_positions(n))
        except Exception:
            spawn = []
        ax, ay = self.asset_xy
        if len(spawn) < n:
            spawn = []
            for i in range(n):
                ang = 2.0 * math.pi * i / max(1, n)
                rad = 0.35 + 0.18 * (i % 3)
                spawn.append((ax + rad * math.cos(ang),
                              ay + rad * math.sin(ang), 0.55))
        for i in range(n):
            sx, sy = float(spawn[i][0]), float(spawn[i][1])
            sz = max(0.55, min(1.25, float(spawn[i][2])))
            body = self._spawn_interceptor_body(sx, sy, sz)
            it = PvoInterceptor(
                interceptor_id=i + 1, body_id=body,
                x=sx, y=sy, z=sz, launch_x=sx, launch_y=sy, launch_z=sz,
                prev_x=sx, prev_y=sy, prev_z=sz)
            self.interceptors.append(it)

    # ------------------------------------------------------------------- waves
    def spawn_wave(self, sim_now: float, count: Optional[int] = None) -> None:
        self.wave += 1
        n = self.enemy_count if count is None else int(count)
        used: Set[Tuple[int, int]] = set()
        for _ in range(n):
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
                enemy_id=self._next_enemy_id, body_id=body,
                x=cx, y=cy, z=z,
                speed=2.6 + self.rng.uniform(0.0, 0.7),
                path=deque(path), prev_x=cx, prev_y=cy, prev_z=z,
                spawned_at=sim_now)
            self._next_enemy_id += 1
            self.enemies.append(enemy)
        print(f"[PVO-SWARM] wave {self.wave}: {n} enemy attack drone(s) inbound; "
              f"swarm={self.interceptor_count} kamikaze interceptors",
              flush=True)

    # ------------------------------------------------------------------ update
    def update_motion(self, sim_now: float, dt: float) -> None:
        self._update_blasts(sim_now)
        self._update_enemies(sim_now, dt)
        self._assign_targets(sim_now)
        self._update_interceptors(sim_now, dt)
        alive = [e for e in self.enemies if e.alive]
        if not alive:
            if self.next_wave_at < 0.0:
                self.next_wave_at = sim_now + PVO_WAVE_DELAY_S
            elif sim_now >= self.next_wave_at:
                self.next_wave_at = -1e9
                self.spawn_wave(sim_now)
        else:
            self.next_wave_at = -1e9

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
                    e.z = ENEMY_CRUISE_Z + 0.10 * math.sin(
                        sim_now * 3.0 + e.enemy_id)
                else:
                    e.state = "DIVE"
            else:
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
        if not e.alive:
            return
        e.alive = False
        self.impacts += 1
        self._spawn_blast(e.x, e.y, e.z, sim_now, radius=0.7)
        try:
            p.removeBody(e.body_id, physicsClientId=self.client)
        except Exception:
            pass
        print(f"[PVO-SWARM] IMPACT enemy #{e.enemy_id} hit the defended "
              f"asset! impacts={self.impacts}", flush=True)

    def _kill_enemy(self, e: EnemyKamikaze, sim_now: float) -> None:
        if not e.alive:
            return
        e.alive = False
        try:
            p.removeBody(e.body_id, physicsClientId=self.client)
        except Exception:
            pass

    # ------------------------------------------------------------- interceptors
    def _assign_targets(self, sim_now: float) -> None:
        live_enemies = [e for e in self.enemies if e.alive]
        live_ids = {e.enemy_id for e in live_enemies}
        available = [it for it in self.interceptors
                     if it.alive and not it.spent]
        for it in available:
            if it.target_id not in live_ids:
                it.target_id = 0
                it.route_goal = None
                it.replan_at = -1.0
                it.path.clear()
        claims: Dict[int, int] = {e.enemy_id: 0 for e in live_enemies}
        for it in available:
            if it.target_id in claims:
                claims[it.target_id] += 1
        live_enemies.sort(key=lambda e: math.hypot(
            e.x - self.asset_xy[0], e.y - self.asset_xy[1]))
        # First pass: one interceptor per enemy so every inbound drone is
        # covered.  Second pass: add backups only with the remaining free
        # airframes (never starve another target).
        for e in live_enemies:
            if claims[e.enemy_id] >= 1:
                continue
            free = [it for it in available if it.target_id == 0]
            if not free:
                break
            it = min(free, key=lambda c: math.hypot(c.x - e.x, c.y - e.y))
            it.target_id = e.enemy_id
            claims[e.enemy_id] += 1
        for e in live_enemies:
            while claims[e.enemy_id] < SWARM_PVO_MAX_ATTACKERS_PER_TARGET:
                free = [it for it in available if it.target_id == 0]
                if not free:
                    break
                it = min(free, key=lambda c: math.hypot(
                    c.x - e.x, c.y - e.y))
                it.target_id = e.enemy_id
                claims[e.enemy_id] += 1

    def _relaunch_interceptor(self, it: PvoInterceptor, sim_now: float) -> None:
        it.alive = True
        it.spent = False
        it.respawn_at = -1.0
        it.x, it.y, it.z = it.launch_x, it.launch_y, it.launch_z
        it.prev_x, it.prev_y, it.prev_z = it.x, it.y, it.z
        it.vx = it.vy = it.vz = 0.0
        it.target_id = 0
        it.route_goal = None
        it.replan_at = -1.0
        it.path.clear()
        try:
            p.resetBasePositionAndOrientation(
                it.body_id, (it.x, it.y, it.z),
                (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
        except Exception:
            pass
        self.relaunches += 1

    def _update_interceptors(self, sim_now: float, dt: float) -> None:
        for it in self.interceptors:
            if not it.alive:
                if it.spent and it.respawn_at >= 0.0 and \
                        sim_now >= it.respawn_at:
                    self._relaunch_interceptor(it, sim_now)
                continue
            target = next((e for e in self.enemies
                           if e.enemy_id == it.target_id and e.alive), None)
            if target is not None:
                lead = 0.12 * self.lead_gain
                px = target.x + target.vx * lead
                py = target.y + target.vy * lead
                tc = self.maze.point_to_cell(px, py)
                tc = self._clamp_cell(self.maze, tc)
                fc = self.maze.point_to_cell(it.x, it.y)
                fc = self._clamp_cell(self.maze, fc)
                if (tc != it.route_goal or sim_now >= it.replan_at or
                        not it.path):
                    path = self._bfs(fc, tc)
                    if len(path) > 1:
                        it.path = deque(path[1:])
                    else:
                        it.path.clear()
                    it.route_goal = tc
                    it.replan_at = sim_now + 0.12
                while it.path and math.hypot(
                        self.maze.cell_center(*it.path[0])[0] - it.x,
                        self.maze.cell_center(*it.path[0])[1] - it.y) < 0.42:
                    it.path.popleft()
                if it.path:
                    wx, wy = self.maze.cell_center(*it.path[0])
                else:
                    wx, wy = px, py
                speed = float(self.interceptor_speed)
            else:
                wx, wy = it.launch_x, it.launch_y
                speed = min(2.0, float(self.interceptor_speed))
            dx, dy = wx - it.x, wy - it.y
            dist = math.hypot(dx, dy)
            it.prev_x, it.prev_y, it.prev_z = it.x, it.y, it.z
            if dist > 1e-5:
                step = min(dist, speed * dt)
                it.x += dx / dist * step
                it.y += dy / dist * step
            z_target = SWARM_PVO_CRUISE_Z if target is not None else it.launch_z
            it.z += (z_target - it.z) * min(1.0, 5.0 * dt)
            if dt > 0:
                it.vx = (it.x - it.prev_x) / dt
                it.vy = (it.y - it.prev_y) / dt
                it.vz = (it.z - it.prev_z) / dt
            # Kamikaze contact fuse against any inbound enemy drone.
            hit_enemy = None
            for e in self.enemies:
                if not e.alive:
                    continue
                if math.hypot(e.x - it.x, e.y - it.y, e.z - it.z) <= \
                        float(self.intercept_radius_m):
                    hit_enemy = e
                    break
            if hit_enemy is not None:
                self._kamikaze_intercept(it, hit_enemy, sim_now)
                continue
            yaw = (math.atan2(it.vy, it.vx)
                   if (abs(it.vx) + abs(it.vy)) > 0.05 else 0.0)
            try:
                p.resetBasePositionAndOrientation(
                    it.body_id, (it.x, it.y, it.z),
                    p.getQuaternionFromEuler((0.0, 0.0, yaw)),
                    physicsClientId=self.client)
            except Exception:
                pass

    def _kamikaze_intercept(self, it: PvoInterceptor, e: EnemyKamikaze,
                            sim_now: float) -> None:
        self._spawn_blast(e.x, e.y, e.z, sim_now, radius=0.6)
        self._kill_enemy(e, sim_now)
        self.intercepts += 1
        self.spent_total += 1
        it.alive = False
        it.spent = True
        it.respawn_at = sim_now + float(self.respawn_s)
        it.target_id = 0
        it.route_goal = None
        it.path.clear()
        try:
            p.resetBasePositionAndOrientation(
                it.body_id, (it.x, it.y, -10.0),
                (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
        except Exception:
            pass
        print(f"[PVO-SWARM] KAMIKAZE d{it.interceptor_id} intercepted enemy "
              f"#{e.enemy_id} (total={self.intercepts})", flush=True)

    # ------------------------------------------------------------------ output
    def status_text(self) -> str:
        alive = sum(1 for e in self.enemies if e.alive)
        ready = sum(1 for it in self.interceptors if it.alive)
        return (f"PVO mode=SWARM-KAMIKAZE wave={self.wave} enemies={alive} "
                f"interceptors={ready}/{self.interceptor_count} "
                f"spent={self.spent_total} intercepted={self.intercepts} "
                f"impacts={self.impacts}")

    def debug_lines(self, sim_now: float):
        return []

    def reset(self, sim_now: float) -> None:
        for e in self.enemies:
            if e.alive:
                try:
                    p.removeBody(e.body_id, physicsClientId=self.client)
                except Exception:
                    pass
        self.enemies.clear()
        for body_id, _ in self._blasts:
            try:
                p.removeBody(body_id, physicsClientId=self.client)
            except Exception:
                pass
        self._blasts.clear()
        for it in self.interceptors:
            self._relaunch_interceptor(it, sim_now)
        self.wave = 0
        self.intercepts = 0
        self.impacts = 0
        self.spent_total = 0
        self.relaunches = 0
        self.next_wave_at = -1e9
        self.spawn_wave(sim_now)
