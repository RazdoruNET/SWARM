"""High-speed maze racing training scenario.

A single drone flies a BFS racing line through the procedural maze gates at
sport-quad speeds, with varying all-up weight (420-700 g) and outdoor weather
(wind/gusts/rain) applied whenever the location is outdoor.  The racing policy
is a dedicated 3x12 linear map (see racing_policy.py).
"""

from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import pybullet as p

from frame_model import BASE_MASS_KG
from maze_builder import MazeBuilder
from racing_policy import (
    RACING_SHAPE,
    default_racing_weights,
    racing_apply,
    racing_features,
)
from virtual_drone import VirtualDrone
from weather import CALM, weather_for_scene

PHYSICS_DT = 0.01
RACE_MASSES = (0.42, 0.47, 0.52, 0.58, 0.64, 0.70)
RACE_GATE_RADIUS_M = 0.80
RACE_CRUISE_ALT_MM = 560.0
RACE_START_Z = 0.42
RACE_CRASH_Z = 0.13


def _cell_neighbors(maze, cell: Tuple[int, int]) -> List[Tuple[int, int]]:
    r, c = cell
    nbrs: List[Tuple[int, int]] = []
    if c + 1 < maze.cols and maze.open_east[r][c]:
        nbrs.append((r, c + 1))
    if c - 1 >= 0 and maze.open_east[r][c - 1]:
        nbrs.append((r, c - 1))
    if r + 1 < maze.rows and maze.open_north[r][c]:
        nbrs.append((r + 1, c))
    if r - 1 >= 0 and maze.open_north[r - 1][c]:
        nbrs.append((r - 1, c))
    return nbrs


def _bfs(maze, start: Tuple[int, int],
         goal: Optional[Tuple[int, int]] = None) -> List[Tuple[int, int]]:
    prev: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    q: Deque[Tuple[int, int]] = deque([start])
    far = start
    far_d = 0
    dist: Dict[Tuple[int, int], int] = {start: 0}
    while q:
        cell = q.popleft()
        if dist[cell] > far_d:
            far_d = dist[cell]
            far = cell
        if goal is not None and cell == goal:
            break
        for nb in _cell_neighbors(maze, cell):
            if nb not in prev:
                prev[nb] = cell
                dist[nb] = dist[cell] + 1
                q.append(nb)
    target = goal if goal is not None and goal in prev else far
    if target == start:
        return [start]
    path: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = target
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path


@dataclass
class RaceCourse:
    maze: object
    cells: List[Tuple[int, int]]
    gate_index: int = 1
    gates_passed: int = 0
    laps: int = 0
    progress_m: float = 0.0
    top_speed: float = 0.0
    crashes: int = 0
    wall_touches: int = 0
    _prev_dist: Optional[float] = None
    _lap_start: float = 0.0
    best_lap_s: float = 0.0
    last_lap_s: float = 0.0

    @classmethod
    def build(cls, maze, start_xy: Optional[Tuple[float, float]] = None
              ) -> "RaceCourse":
        start = maze.point_to_cell(*(start_xy or maze.start_center))
        out = _bfs(maze, start, None)
        far = out[-1]
        back = _bfs(maze, far, start)
        route = list(out)
        if len(back) > 1:
            route.extend(back[1:])
        if len(route) < 4:
            # Small room: add a short out-and-back loop so there is a line.
            neigh = _cell_neighbors(maze, start)
            if neigh:
                n = neigh[0]
                route = [start, n, start]
        route = list(dict.fromkeys(route)) if False else route
        return cls(maze=maze, cells=route)

    @property
    def current_cell(self) -> Tuple[int, int]:
        return self.cells[self.gate_index % len(self.cells)]

    @property
    def current_gate(self) -> Tuple[float, float, float]:
        cx, cy = self.maze.cell_center(*self.current_cell)
        return (cx, cy, RACE_START_Z + 0.10)

    @property
    def next_cell(self) -> Tuple[int, int]:
        return self.cells[(self.gate_index + 1) % len(self.cells)]

    def turn_ahead(self, pos: Sequence[float]) -> float:
        gx, gy = self.current_gate[:2]
        nx, ny = self.maze.cell_center(*self.next_cell)
        ax, ay = gx - pos[0], gy - pos[1]
        bx, by = nx - gx, ny - gy
        na = math.hypot(ax, ay)
        nb = math.hypot(bx, by)
        if na < 1e-6 or nb < 1e-6:
            return 1.0
        return max(-1.0, min(1.0, (ax * bx + ay * by) / (na * nb)))

    def update(self, drone: VirtualDrone, now: float) -> None:
        self.wall_touches = max(self.wall_touches, drone.wall_touches)
        speed = math.hypot(drone.velocity[0], drone.velocity[1])
        self.top_speed = max(self.top_speed, speed)
        gx, gy, _gz = self.current_gate
        dist = math.hypot(gx - drone.position[0], gy - drone.position[1])
        if self._prev_dist is not None and dist < self._prev_dist:
            self.progress_m += self._prev_dist - dist
        self._prev_dist = dist
        if dist <= RACE_GATE_RADIUS_M:
            self.gate_index = (self.gate_index + 1) % len(self.cells)
            self.gates_passed += 1
            self._prev_dist = None
            if self.gate_index == 0 or self.gate_index == 1:
                if self.gate_index == 0:
                    pass
            # Reaching the final start cell closes a lap (route ends at start).
            if self.gate_index == 0:
                self.laps += 1
                self.last_lap_s = max(0.0, now - self._lap_start)
                if self.best_lap_s <= 0.0 or self.last_lap_s < self.best_lap_s:
                    self.best_lap_s = self.last_lap_s
                self._lap_start = now


def _ensure_scene(client: int, scene: str, seed: int, scale: float = 1.0):
    p.resetSimulation(physicsClientId=client)
    p.setGravity(0.0, 0.0, -9.81, physicsClientId=client)
    p.setTimeStep(PHYSICS_DT, physicsClientId=client)
    p.setPhysicsEngineParameter(
        fixedTimeStep=PHYSICS_DT, numSolverIterations=50, numSubSteps=1,
        physicsClientId=client)
    maze = MazeBuilder(client).build(scene, seed=seed, scale=float(scale))
    for bid in (maze.wall_ids | maze.obstacle_ids):
        try:
            p.changeDynamics(bid, -1, restitution=0.45,
                             lateralFriction=0.55, physicsClientId=client)
        except Exception:
            pass
    for bid in maze.floor_ids:
        try:
            p.changeDynamics(bid, -1, restitution=0.15,
                             lateralFriction=0.7, physicsClientId=client)
        except Exception:
            pass
    for bid in (maze.wall_ids | maze.obstacle_ids | maze.floor_ids):
        try:
            p.setCollisionFilterGroupMask(bid, -1, 1, 5, physicsClientId=client)
        except Exception:
            pass
    if maze.target_id is not None:
        try:
            p.setCollisionFilterGroupMask(maze.target_id, -1, 1, 5,
                                          physicsClientId=client)
        except Exception:
            pass
    maze.set_target_position((0.0, 0.0, -10.0))
    return maze


def run_race_episode(weights, cond: dict, *, duration: float = 12.0,
                     seed_offset: int = 0,
                     render_fpv: bool = False,
                     stop_check=None,
                     client: Optional[int] = None,
                     hud=None,
                     hud_ctx: Optional[Dict[str, str]] = None,
                     frame_cb=None
                     ) -> Optional[Dict[str, float]]:
    scene = cond["scene"]
    seed = int(cond["seed"]) + int(seed_offset)
    own_client = client is None
    if own_client:
        client = p.connect(p.DIRECT)
    try:
        maze = _ensure_scene(client, scene, seed,
                             scale=float(cond.get("scale", 1.0)))
        weather = weather_for_scene(scene, seed)
        rng = random.Random(seed * 19 + 7)
        mass = RACE_MASSES[rng.randrange(len(RACE_MASSES))]
        course = RaceCourse.build(maze)
        start_x, start_y = course.maze.cell_center(*course.cells[0])
        start_pos = (start_x, start_y, RACE_START_Z)
        if weights is None:
            weights = default_racing_weights()
        import numpy as np
        W = np.asarray(weights, dtype=float).reshape(RACING_SHAPE)
        drone = VirtualDrone(1, client, start_pos, mass=mass, weather=weather,
                             random_seed=seed * 7 + 1)
        drone.mission.flags = 0
        drone.angle_limit_deg = 50.0
        # Face the first gate at launch.
        g0 = course.current_gate
        yaw_des = math.atan2(-(g0[1] - start_y), g0[0] - start_x)
        try:
            p.resetBasePositionAndOrientation(
                drone.body_id, list(start_pos), p.getQuaternionFromEuler([0.0, 0.0, yaw_des]),
                physicsClientId=client)
            drone._read_pose()
        except Exception:
            pass
        drone.force_autonomous(0.0)
        if hud is not None:
            try:
                hud.begin(maze)
            except Exception:
                pass
        course._lap_start = 0.0

        def guidance(d: VirtualDrone, dt: float, target):
            tx, ty, _tz = target
            dx = tx - d.position[0]
            dy = ty - d.position[1]
            yaw_des = math.degrees(math.atan2(-dy, dx))
            yaw_err = (yaw_des - d.yaw_cw_deg + 180.0) % 360.0 - 180.0
            tof = d.tof_mm
            from protocol import SWARM_TOF_NONE, SWARM_TOF_DOWN, SWARM_TOF_FRONT, \
                SWARM_TOF_LEFT, SWARM_TOF_RIGHT
            def mm(v):
                return None if v == SWARM_TOF_NONE else int(v)
            fwd, left = d.forward, d.left
            vx, vy = d.velocity[0], d.velocity[1]
            feats = racing_features(
                t_fwd_m=dx * fwd[0] + dy * fwd[1],
                t_right_m=-(dx * left[0] + dy * left[1]),
                v_fwd_mps=vx * fwd[0] + vy * fwd[1],
                v_right_mps=-(vx * left[0] + vy * left[1]),
                front_mm=mm(tof[SWARM_TOF_FRONT]),
                left_mm=mm(tof[SWARM_TOF_LEFT]),
                right_mm=mm(tof[SWARM_TOF_RIGHT]),
                down_mm=mm(tof[SWARM_TOF_DOWN]),
                yaw_err_deg=yaw_err,
                mass_kg=d.effective_mass(),
                turn_ahead=course.turn_ahead(d.position),
            )
            _vf, _vr, yaw_sp, pitch_sp, roll_sp = racing_apply(W, feats)
            alt_mm = RACE_CRUISE_ALT_MM
            throttle_cmd = d._autonomous_altitude_throttle(dt, alt_mm)
            return roll_sp, pitch_sp, yaw_sp, throttle_cmd

        drone.policy_guidance_fn = guidance
        t = 0.0
        crashes = 0
        crash_hold = 0.0
        last_progress = 0.0
        while t < duration:
            if stop_check is not None and stop_check():
                return None
            t += PHYSICS_DT
            course.update(drone, t)
            gx, gy, _gz = course.current_gate
            drone.training_target = (gx, gy, RACE_START_Z + 0.1)
            drone.step_control(t, PHYSICS_DT, None, drone.training_target)
            try:
                p.stepSimulation(physicsClientId=client)
            except p.error:
                if not own_client and not p.isConnected(physicsClientId=client):
                    return None
                raise
            drone._read_pose()
            drone.update_contacts(maze, t)
            if frame_cb is not None:
                frame_cb(t, client, {
                    "kind": "race", "maze": maze, "drones": [drone],
                    "gate": course.current_gate, "mass": mass,
                    "weather": weather.name, "gates": course.gates_passed,
                    "laps": course.laps, "progress": course.progress_m,
                    "topspeed": course.top_speed, "crashes": crashes,
                    "walls": drone.wall_touches,
                })
            crashed = (drone.position[2] < RACE_CRASH_Z or
                       drone.up[2] < 0.15)
            if crashed:
                crash_hold += PHYSICS_DT
                if crash_hold >= 0.25:
                    crashes += 1
                    gx, gy, _gz = course.current_gate
                    drone.reset((gx, gy, RACE_START_Z), t)
                    drone.force_autonomous(t)
                    drone.angle_limit_deg = 50.0
                    drone.policy_guidance_fn = guidance
                    course._prev_dist = None
                    crash_hold = 0.0
            else:
                crash_hold = 0.0
            if hud is not None and time.time() - getattr(hud, "last_update", 0.0) >= 0.05:
                hud.last_update = time.time()
                live_score = (
                    8.0 * course.gates_passed + 1.2 * course.progress_m
                    + 60.0 * course.laps + 1.0 * course.top_speed
                    - 2.0 * float(drone.wall_touches) - 8.0 * crashes)
                hud.update([drone], [
                    (hud_ctx or {}).get("title", "TRAIN CYCLE | race"),
                    (f"SCORE {live_score:+6.1f} | "
                     f"t={t:4.1f}/{duration:.1f}s | gates {course.gates_passed} "
                     f"laps {course.laps} prog {course.progress_m:.1f}m "
                     f"v={math.hypot(drone.velocity[0], drone.velocity[1]):.1f} "
                     f"max={course.top_speed:.1f}m/s mass={mass:.2f}kg "
                     f"crash={crashes} wall={drone.wall_touches} "
                     f"weather={weather.name}"),
                    (hud_ctx or {}).get("line3", ""),
                    (hud_ctx or {}).get("line4", ""),
                ], score=live_score)
        walls = float(drone.wall_touches)
        reward = (8.0 * course.gates_passed + 1.2 * course.progress_m
                  + 60.0 * course.laps + 1.0 * course.top_speed
                  - 2.0 * walls - 8.0 * crashes)
        return {
            "reward": float(reward),
            "intercepted": 0.0,
            "breaches": 0.0,
            "walls": walls,
            "flags": 0.0,
            "gun_shots": 0.0,
            "gun_hits": 0.0,
            "evasions": 0.0,
            "pyro_launches": 0.0,
            "pyro_detonations": 0.0,
            "pyro_hits": 0.0,
            "race_gates": float(course.gates_passed),
            "race_laps": float(course.laps),
            "race_progress_m": float(course.progress_m),
            "race_top_speed": float(course.top_speed),
            "race_mass_kg": float(mass),
            "race_crashes": float(crashes),
            "weather": weather.name,
            "time": float(t),
        }
    finally:
        if own_client:
            try:
                p.disconnect(physicsClientId=client)
            except Exception:
                pass
