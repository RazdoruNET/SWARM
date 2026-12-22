"""Swarm PVO mode: the same swarm airframes switch to kamikaze interception.

PVO is a function/mode of the swarm, not a separate drone type: every member
is the standard :class:`VirtualDrone` airframe from the combat swarm, driven
by :meth:`SwarmMind.update_pvo` while the swarm is assigned to air defence.
The defended asset is protected by the swarm itself: ordinary swarm drones
launch from their usual slots, take a BFS blocking route toward inbound enemy
attack drones and ram them in kamikaze mode.  A spent airframe is relaunched
from its launch slot after a short reload delay, so the same swarm keeps a
continuous defensive screen.
"""

from __future__ import annotations

import math
import random
from collections import deque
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
from swarm_intellect import SwarmConfig, SwarmMind
from virtual_drone import VirtualDrone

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


def _pvo_ram_guidance(drone, dt: float,
                      target: Tuple[float, float, float]
                      ) -> Tuple[float, float, float, float]:
    """PVO-mode ram guidance for a standard swarm airframe."""
    speed = float(getattr(drone, "_pvo_speed", SWARM_PVO_INTERCEPTOR_SPEED))
    roll, pitch, yaw = drone._steer_upright_xy(
        float(target[0]), float(target[1]), speed)
    z = float(drone.position[2]) if drone.position else 0.0
    if z < 0.35:
        # Vertical take-off first: avoid tipping onto the floor from the
        # low launch slots shared with the normal combat swarm.
        roll *= 0.2
        pitch *= 0.2
        throttle = max(drone._autonomous_altitude_throttle(dt, 1000.0), 620.0)
        return roll, pitch, yaw, throttle
    # Keep the airframe inside the 1.3 m down-rangefinder window; the 0.60 m
    # kamikaze contact radius still reaches the 1.25 m enemy cruise altitude.
    roll = max(-32.0, min(32.0, roll))
    pitch = max(-32.0, min(32.0, pitch))
    throttle = drone._autonomous_altitude_throttle(dt, 1000.0)
    return roll, pitch, yaw, throttle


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
        self.max_attackers_per_target = SWARM_PVO_MAX_ATTACKERS_PER_TARGET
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
        self.drones: List[VirtualDrone] = []
        self.pvo_launch_positions: Dict[int, Tuple[float, float, float]] = {}
        self._respawn_at: Dict[int, float] = {}
        self._blasts: List[Tuple[int, float]] = []
        self._entry_cells = self._pick_entry_cells()
        # Standard swarm airframes use the same 5x ToF rays as in combat;
        # make sure the scene geometry is visible to those rays regardless of
        # whether the caller used the racing/combat scene helper or a bare
        # MazeBuilder instance.
        for bid in (maze.wall_ids | maze.obstacle_ids | maze.floor_ids):
            try:
                p.setCollisionFilterGroupMask(
                    bid, -1, 1, 5, physicsClientId=client)
            except Exception:
                pass
        # Interface expected by SwarmMind's PVO-mode coordinator.
        self.mannequins: List[object] = []
        self.objective_xy = self.asset_xy
        self.task_type = "pvo"
        self.pvo_mode = True
        self._build_asset_marker()
        self._build_swarm()
        self.mind = SwarmMind(
            self.maze, self, [d.drone_id for d in self.drones],
            launch_xy=self.asset_xy, config=SwarmConfig())
        self.spawn_wave(0.0)

    @property
    def interceptors(self) -> List[VirtualDrone]:
        """Legacy alias: PVO interceptors are the same swarm drones."""
        return self.drones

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

    def _build_swarm(self) -> None:
        """Spawn the ordinary swarm airframes; PVO is just their current job."""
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
        seed = int(getattr(self.maze, "seed", 0) or 0)
        for i in range(n):
            launch = (float(spawn[i][0]), float(spawn[i][1]),
                      float(spawn[i][2]))
            d = VirtualDrone(
                i + 1, self.client, launch,
                random_seed=(i + 1) * 7919 + seed)
            d.mission.flags = 0
            d.policy_weights = None
            d.policy_guidance_fn = _pvo_ram_guidance
            d.force_autonomous(0.0)
            d.swarm_role = "ram"
            d.clear_payload()
            d.pvo_mode = True
            d.kamikaze_mode = False
            d._pvo_speed = float(self.interceptor_speed)
            self.pvo_launch_positions[int(d.drone_id)] = launch
            self.drones.append(d)

    def _relaunch_drone(self, drone: VirtualDrone, sim_now: float) -> None:
        launch = self.pvo_launch_positions[int(drone.drone_id)]
        drone.reset(launch, sim_now)
        drone.policy_weights = None
        drone.policy_guidance_fn = _pvo_ram_guidance
        drone.swarm_role = "ram"
        drone.clear_payload()
        drone.pvo_mode = True
        drone.kamikaze_mode = False
        drone._pvo_speed = float(self.interceptor_speed)
        drone.force_autonomous(sim_now)
        self._respawn_at.pop(int(drone.drone_id), None)
        self.relaunches += 1

    def _relaunch_spent(self, sim_now: float) -> None:
        for drone in self.drones:
            did = int(drone.drone_id)
            if not drone.shot_down:
                continue
            respawn_at = self._respawn_at.get(did, -1.0)
            if respawn_at >= 0.0 and sim_now >= respawn_at:
                self._relaunch_drone(drone, sim_now)

    def bfs_path(self, a: Tuple[int, int], b: Tuple[int, int]
                 ) -> List[Tuple[int, int]]:
        """BFS route used by the SwarmMind PVO coordinator."""
        return self._bfs(a, b)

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
        self._relaunch_spent(sim_now)
        for drone in self.drones:
            if not drone.shot_down:
                drone._read_pose()
        # PVO is a swarm function: SwarmMind assigns targets and BFS blocking
        # routes for the very same airframes used in combat.
        self.mind.update_pvo(sim_now, dt, self.drones, self)
        for drone in self.drones:
            if drone.shot_down:
                continue
            drone._pvo_speed = float(self.interceptor_speed)
            drone.step_control(sim_now, dt, None, drone.training_target)
        for drone in self.drones:
            if drone.shot_down:
                continue
            hit_enemy = None
            for e in self.enemies:
                if not e.alive:
                    continue
                dist = math.sqrt(
                    (e.x - drone.position[0]) ** 2 +
                    (e.y - drone.position[1]) ** 2 +
                    (e.z - drone.position[2]) ** 2)
                if dist <= float(self.intercept_radius_m):
                    hit_enemy = e
                    break
            if hit_enemy is not None:
                self._kamikaze_intercept(drone, hit_enemy, sim_now)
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
    def _kamikaze_intercept(self, drone: VirtualDrone, e: EnemyKamikaze,
                            sim_now: float) -> None:
        self._spawn_blast(e.x, e.y, e.z, sim_now, radius=0.6)
        self._kill_enemy(e, sim_now)
        self.intercepts += 1
        self.spent_total += 1
        self._respawn_at[int(drone.drone_id)] = (
            sim_now + float(self.respawn_s))
        # A one-way kamikaze ram consumes the ordinary swarm airframe; it is
        # relaunched from the same slot after the reload delay.
        drone.apply_damage(1e6, sim_now)
        drone.training_target = None
        try:
            p.resetBasePositionAndOrientation(
                drone.body_id,
                (float(drone.position[0]), float(drone.position[1]), -10.0),
                (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
            p.resetBaseVelocity(
                drone.body_id, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                physicsClientId=self.client)
        except Exception:
            pass
        print(f"[PVO-SWARM] KAMIKAZE d{drone.drone_id} intercepted enemy "
              f"#{e.enemy_id} (total={self.intercepts})", flush=True)

    # ------------------------------------------------------------------ output
    def status_text(self) -> str:
        alive = sum(1 for e in self.enemies if e.alive)
        ready = sum(1 for d in self.drones if not d.shot_down)
        return (f"PVO mode=SWARM-KAMIKAZE wave={self.wave} enemies={alive} "
                f"drones={ready}/{self.interceptor_count} "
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
        self._respawn_at.clear()
        for drone in self.drones:
            launch = self.pvo_launch_positions[int(drone.drone_id)]
            drone.reset(launch, sim_now)
            drone.policy_weights = None
            drone.policy_guidance_fn = _pvo_ram_guidance
            drone.swarm_role = "ram"
            drone.clear_payload()
            drone.pvo_mode = True
            drone.kamikaze_mode = False
            drone._pvo_speed = float(self.interceptor_speed)
            drone.force_autonomous(sim_now)
        self.mind.reset()
        self.wave = 0
        self.intercepts = 0
        self.impacts = 0
        self.spent_total = 0
        self.relaunches = 0
        self.next_wave_at = -1e9
        self.spawn_wave(sim_now)
