#!/usr/bin/env python3
"""Continuous all-scenario training cycle with rotating locations.

Runs forever (until the process is closed / Ctrl+C) and cycles through every
combat training scenario one after another:

1. ``assault_guided``      - building-defence assault, central mothership guidance;
2. ``assault_autonomous``  - same assault in dead-hand mode (SwarmMind, no mothership);
3. ``assault_fire``        - assault under enemy gunfire (--shooters 2, evasion active);
4. ``assault_payload``     - assault with the pyrotechnic toss payload;
5. ``hunt_guided``         - patrol/hunt vs armed mannequins (guided);
6. ``hunt_autonomous``     - patrol/hunt in dead-hand mode;
7. ``pvo``                 - swarm PVO: kamikaze interception of attack drones.

The location (procedural scene) rotates every ``--location-seconds`` (default
1800 s = 30 minutes) through apartment / stairwell / entrance / outdoor /
parking / labyrinth_1 / labyrinth_2.

Every scenario is optimised with the Cross-Entropy Method on the onboard
linear defence policy (10 features -> 3 commands).  Results are written
incrementally and crash-safely: after every single generation the CEM
checkpoint, policy weights, state JSON and history CSV are flushed + fsync'd
and replaced atomically, so even a hard kill (power loss / SIGKILL) keeps all
completed generations and the next launch resumes exactly where it stopped.

Usage:
    python train_all_cycle.py                       # forever, 30 min per location
    python train_all_cycle.py --location-seconds 1800 --population 6
    python train_all_cycle.py --fresh               # reset the cycle state
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import multiprocessing as mp
import os
import random
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# One BLAS/OpenMP thread per rollout worker: the parallel speed-up comes from
# running whole PyBullet episodes in separate processes, not from nested
# threading inside each episode (set before numpy/pybullet are imported).
for _env_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_name, "1")

import numpy as np
import pybullet as p

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_SHARED = _HERE.parent / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from pvo_swarm import (
    PVO_SWARM_TUNING_DEFAULT as PVO_TUNING_DEFAULT,
    PVO_SWARM_TUNING_HIGH as PVO_TUNING_HIGH,
    PVO_SWARM_TUNING_LOW as PVO_TUNING_LOW,
    PvoSwarmScenario,
)
from viewer_wall import FpvWall
from maze_builder import MazeBuilder
from swarm_intellect import SwarmConfig, SwarmMind
from swarm_radio import SwarmRadio
from swarm_vision import (
    DEFAULT_HALF_FOV_DEG,
    DEFAULT_RANGE_M,
    SharedVisibility,
    grid_line_of_sight,
    in_camera_cone,
)
from train_policy import default_policy_weights
from training_scenario import TrainingScenario
from virtual_drone import (VirtualDrone, assign_mixed_roles,
                           assign_unloaded_swarm,
                           load_white_flag_classifier)
from evasion_policy import (
    EVASION_SHAPE,
    clip_evasion_weights,
    default_evasion_weights,
    evasion_weights_in_trust_region,
)
from evasion_scenarios import (
    run_evasion_drone_episode,
    run_evasion_melee_episode,
)
from mag_training import train_mag_generation
from policy_runtime import combat_weights_in_trust_region
from racing import run_race_episode
from racing_policy import (
    RACING_SHAPE,
    clip_racing_weights,
    default_racing_weights,
)
from solo_pvo import run_solo_pvo_episode
from weather import weather_for_scene

PHYSICS_DT = 0.01
POLICY_SHAPE = (3, 10)
ROW_BOUNDS = [(-12.0, 12.0), (-12.0, 12.0), (-120.0, 120.0)]
PROFILE_SHAPES = {
    "combat": POLICY_SHAPE,
    "racing": RACING_SHAPE,
    "evasion": EVASION_SHAPE,
}
PROFILE_DEFAULTS = {
    "combat": default_policy_weights,
    "racing": default_racing_weights,
    "evasion": default_evasion_weights,
}


@dataclass
class ScenarioSpec:
    key: str
    regime: str                    # guided / autonomous / pvo
    assault: bool = True
    shooters: int = 0
    payload_drones: int = 0
    mannequins: Optional[int] = None
    armed_ratio: float = 1.0
    surrender_distance: float = 2.0
    canonical: Optional[str] = None   # canonical policy file updated on improvement
    description: str = ""
    kind: str = "combat"              # combat/pvo_turret/solo_pvo/mag_train/evade_*/race
    policy_profile: str = "combat"    # combat/racing/evasion/none
    attackers: int = 0
    detection_mode: str = "onboard"
    robot_dogs: Optional[int] = None


SCENARIOS: List[ScenarioSpec] = [
    ScenarioSpec("assault_guided", "guided", canonical="policy_guided.npz",
                 shooters=2, description="guided building-defence assault"),
    ScenarioSpec("assault_autonomous", "autonomous", canonical="policy_autonomous.npz",
                 shooters=2, description="dead-hand autonomous assault"),
    ScenarioSpec("assault_fire", "guided", shooters=3,
                 description="assault under gunfire (evasion active)"),
    ScenarioSpec("assault_payload", "guided", shooters=2, payload_drones=1,
                 description="assault with pyrotechnic toss payload"),
    ScenarioSpec("hunt_guided", "guided", assault=False, mannequins=4,
                 armed_ratio=0.75, shooters=1,
                 description="hunt armed mannequins (guided)"),
    ScenarioSpec("hunt_autonomous", "autonomous", assault=False, mannequins=4,
                 armed_ratio=0.75, shooters=1,
                 description="hunt armed mannequins (dead-hand)"),
    ScenarioSpec("pvo", "pvo", description="PVO swarm kamikaze interception CEM training",
                 kind="pvo_swarm", policy_profile="none"),
    ScenarioSpec("solo_pvo_onboard", "autonomous", kind="solo_pvo",
                 policy_profile="combat", attackers=2,
                 detection_mode="onboard",
                 description="single-drone PVO: onboard magnetic detector + own senses"),
    ScenarioSpec("solo_pvo_perimeter", "autonomous", kind="solo_pvo",
                 policy_profile="combat", attackers=2,
                 detection_mode="perimeter",
                 description="single-drone PVO: joint work with Perimeter posts"),
    ScenarioSpec("mag_detector", "mag", kind="mag_train",
                 policy_profile="none",
                 description="magnetic detector threshold training (onboard+perimeter)"),
    ScenarioSpec("evade_drone", "evade", kind="evade_drone",
                 policy_profile="evasion", attackers=2,
                 description="evasion from fibre-optic/short-range attack drones "
                             "(mag+vision+acoustic fusion)"),
    ScenarioSpec("evade_melee", "evade", kind="evade_melee",
                 policy_profile="evasion", attackers=3,
                 description="evasion from sticks/clubs/stones/fists/legs"),
    ScenarioSpec("race_maze", "race", kind="race",
                 policy_profile="racing",
                 description="high-speed weighted maze racing with outdoor weather"),
    ScenarioSpec("dog_assault", "guided", shooters=2, mannequins=3,
                 robot_dogs=4,
                 description="assault vs robot-dog squad with automatic back rifles"),
]

LOCATIONS: List[dict] = [
    {"name": "apartment", "scene": "apartment", "seed": 11, "scale": 1.5,
     "mannequins": 8, "robot_dogs": 2, "speed": 1.05, "headstart": 0.35},
    {"name": "stairwell", "scene": "stairwell", "seed": 22, "scale": 1.5,
     "mannequins": 7, "robot_dogs": 1, "speed": 1.15, "headstart": 0.30},
    {"name": "entrance", "scene": "entrance", "seed": 33, "scale": 1.5,
     "mannequins": 8, "robot_dogs": 2, "speed": 1.20, "headstart": 0.35},
    {"name": "outdoor", "scene": "outdoor", "seed": 44, "scale": 1.5,
     "mannequins": 9, "robot_dogs": 2, "speed": 1.05, "headstart": 0.35},
    {"name": "parking", "scene": "parking", "seed": 55, "scale": 1.5,
     "mannequins": 8, "robot_dogs": 2, "speed": 1.25, "headstart": 0.30},
    {"name": "labyrinth_1", "scene": "labyrinth_1", "seed": 7, "scale": 1.6,
     "mannequins": 8, "robot_dogs": 1, "speed": 1.05, "headstart": 0.35},
    {"name": "labyrinth_2", "scene": "labyrinth_2", "seed": 23, "scale": 1.6,
     "mannequins": 8, "robot_dogs": 1, "speed": 1.05, "headstart": 0.35},
    {"name": "underground_parking", "scene": "underground_parking", "seed": 7,
     "scale": 1.1, "mannequins": 12, "robot_dogs": 3, "speed": 1.8,
     "headstart": 0.82, "pvo_seconds": 70.0, "hunt_spawn_m": 8.0,
     "hunt_speed": 0.85},
]
HISTORY_FIELDS = [
    "timestamp", "elapsed_s", "step", "scenario", "regime", "location",
    "generation", "train_best", "train_mean", "val_candidate", "val_current",
    "accepted", "intercepted", "breaches", "walls", "flags",
    "gun_shots", "gun_hits", "evasions",
    "pyro_launches", "pyro_detonations", "pyro_hits",
    "pvo_intercepts", "pvo_impacts", "episode_seconds", "wall_s",
    "evade_hits", "evade_dodges", "evade_strikes", "evade_attacks", "evade_runs",
    "solo_intercepts", "solo_breaches",
    "mag_alerts", "mag_windows", "sensor_mag_obs", "sensor_vis_obs",
    "sensor_audio_obs", "sensor_perimeter_obs", "sensor_tracks",
    "sensor_detect_latency",
    "perimeter_fixes", "perimeter_error_m",
    "race_gates", "race_laps", "race_progress_m", "race_top_speed",
    "race_mass_kg", "race_crashes",
    "mag_score", "mag_threshold_onboard", "mag_conf_onboard",
    "mag_threshold_perimeter", "mag_conf_perimeter",
    "drone_losses", "flashbangs", "smokes", "staggered", "shock_zaps",
    "weather",
    "victory", "threats_left", "emag_shots", "emag_hits",
    "enemies_dead", "enemies_fled", "pvo_spent", "pvo_relaunches",
    "taser_zaps", "taser_hits", "payload_pickups", "payload_lost",
    "kamikaze_rams",
]

_STOP = False
_STOP_AT: Optional[float] = None
_VIEW_CLIENT: Optional[int] = None
_VIEW_HUD: Optional["ShowHud"] = None


def _on_signal(signum, _frame) -> None:
    global _STOP
    _STOP = True
    print(f"[cycle] signal {signum} received: finishing current step and "
          f"saving state ...", flush=True)


def stop_requested() -> bool:
    global _STOP
    if not _STOP and _STOP_AT is not None and time.time() >= _STOP_AT:
        _STOP = True
        print("[cycle] deadline reached: stopping cleanly", flush=True)
    if not _STOP and _VIEW_CLIENT is not None:
        try:
            if not p.isConnected(physicsClientId=_VIEW_CLIENT):
                _STOP = True
                print("[cycle] PyBullet viewer window closed: saving state "
                      "and exiting", flush=True)
        except Exception:
            _STOP = True
    if not _STOP and _VIEW_HUD is not None and _VIEW_HUD.closed:
        _STOP = True
        print("[cycle] FPV wall window closed: saving state and exiting",
              flush=True)
    return _STOP


# ------------------------------------------------------ parallel rollouts
_POOL = None
_POOL_WORKERS = 0


def _worker_init() -> None:
    """Process-pool initialiser: headless DIRECT mode and vision weights."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    model = os.environ.get("SWARM_VISION_MODEL")
    if model:
        try:
            if Path(model).exists():
                load_white_flag_classifier(model)
        except Exception:
            pass


def _combat_worker(task: dict) -> Optional[dict]:
    """Evaluate one combat/solo-PVO/evasion candidate in a worker process."""
    kwargs = dict(task.get("kwargs") or {})
    kwargs.pop("stop_check", None)
    return run_scenario_episode(
        task["spec"], task["weights"], task["cond"], task["swarm_cfg"],
        seed_offset=int(task.get("seed_offset", 0)), client=None, hud=None,
        hud_ctx=None, **kwargs)


def _pvo_worker(task: dict) -> Optional[dict]:
    """Evaluate one PVO tuning candidate in a worker process."""
    return run_pvo_episode(
        task["cond"], int(task["enemies"]), duration=float(task["duration"]),
        seed_offset=0, tuning=task["tuning"], stop_check=None, client=None,
        hud=None, hud_ctx=None, drones=int(task.get("drones", 4)))


def _shutdown_pool(terminate: bool = False) -> None:
    global _POOL, _POOL_WORKERS
    pool = _POOL
    _POOL = None
    _POOL_WORKERS = 0
    if pool is None:
        return
    try:
        if terminate:
            pool.terminate()
        else:
            pool.close()
        pool.join()
    except Exception:
        try:
            pool.terminate()
            pool.join()
        except Exception:
            pass


def _ensure_pool(workers: int):
    global _POOL, _POOL_WORKERS
    if workers <= 1:
        return None
    if _POOL is None or _POOL_WORKERS != workers:
        _shutdown_pool()
        ctx = mp.get_context()
        _POOL = ctx.Pool(processes=int(workers), initializer=_worker_init)
        _POOL_WORKERS = int(workers)
        print(f"[cycle] parallel rollout pool: {_POOL_WORKERS} worker "
              f"processes", flush=True)
    return _POOL


def _run_parallel(worker_fn, tasks: List[dict],
                  workers: int) -> Optional[List[Optional[dict]]]:
    """Run episode tasks in a process pool; returns results in task order.

    ``None`` means the cycle was stopped before all tasks finished.
    """
    if not tasks:
        return []
    if workers <= 1:
        out: List[Optional[dict]] = []
        for task in tasks:
            if stop_requested():
                return None
            stats = worker_fn(task)
            if stats is None:
                return None
            out.append(stats)
        return out
    pool = _ensure_pool(workers)
    if pool is None:
        return None
    async_results = [pool.apply_async(worker_fn, (task,)) for task in tasks]
    out = []
    try:
        for ar in async_results:
            while True:
                try:
                    stats = ar.get(timeout=0.25)
                    break
                except mp.TimeoutError:
                    if stop_requested():
                        _shutdown_pool(terminate=True)
                        return None
            if stats is None:
                return None
            out.append(stats)
    except BaseException:
        _shutdown_pool(terminate=True)
        raise
    return out


def _vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vcross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _vnorm(a):
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) or 1.0
    return (a[0] / n, a[1] / n, a[2] / n)


def combat_episode_reward(sc, walls: float, flags: float, hits: float,
                          breaches: float) -> float:
    return (12.0 * hits - 50.0 * breaches - 30.0 * float(sc.drone_losses)
            - 0.3 * walls + 15.0 * flags
            - 1.0 * float(sc.gun_hits) + 5.0 * float(sc.pyro_hits)
            + 2.0 * float(sc.shock_zaps)
            + 4.0 * float(sc.emag_hits)
            + 15.0 * float(sc.enemies_dead)
            + 8.0 * float(sc.enemies_fled))


CAMERA_HINTS = ("CAM: LMB drag rotate | RMB drag pan | wheel zoom")


class ShowHud:
    """Training viewer: 3D scene in PyBullet + FPV wall/HUD in OpenCV."""

    def __init__(self, client: int, fpv_wall: bool = True) -> None:
        self.client = client
        self.wall = FpvWall(title="SWARM TRAIN VIEWER", enabled=fpv_wall)
        self.last_update = 0.0
        self.lines: List[str] = ["", "", "", ""]
        self.maze = None
        self.visibility = SharedVisibility(ttl_s=1.0)
        self._vision_line = ""
        self._vision_observed: Dict[int, int] = {}
        self._vision_total = 0
        self._vision_covered = 0
        self._vision_wall_t = 0.0
        self._vision_text_t = 0.0
        self._last_score: Optional[float] = None
        self._cam_scene: Optional[Tuple[str, float, float]] = None

    @property
    def closed(self) -> bool:
        return bool(self.wall.closed)

    def _apply_default_camera(self, maze) -> None:
        dist = max(maze.width, maze.height) * 0.82 + 2.0
        p.resetDebugVisualizerCamera(dist, 0.0, -89.0, (0.0, 0.0, 0.4),
                                     physicsClientId=self.client)

    def begin(self, maze) -> None:
        # Keep the standard PyBullet panels/tabs visible; only the ceiling is
        # hidden for the top-down observer camera.  The camera is reset only
        # when the scene changes so the operator's free camera survives every
        # training episode in the same location.
        self.maze = maze
        self.visibility.reset()
        self._vision_line = ""
        self._vision_observed = {}
        self._vision_wall_t = 0.0
        self._vision_text_t = 0.0
        try:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0,
                                       physicsClientId=self.client)
            p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 1,
                                       physicsClientId=self.client)
            try:
                p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 0,
                                           physicsClientId=self.client)
            except Exception:
                pass
            maze.set_ceiling_visible(False)
            try:
                p.removeAllUserDebugItems(physicsClientId=self.client)
            except Exception:
                pass
            sig = (str(getattr(maze, "name", "")),
                   round(float(maze.width), 2),
                   round(float(maze.height), 2))
            if sig != self._cam_scene:
                self._cam_scene = sig
                self._apply_default_camera(maze)
        except Exception:
            pass

    # ------------------------------------------------------ shared vision
    def _update_vision(self, drones, now: float) -> None:
        maze = self.maze
        if maze is None:
            return
        cells = list(getattr(maze, "room_cells", ()) or ())
        if not cells:
            cells = [(r, c) for r in range(maze.rows)
                     for c in range(maze.cols)]
        observed_by: Dict[int, int] = {}
        for d in drones:
            did = int(getattr(d, "drone_id", 0) or 0)
            if getattr(d, "shot_down", False):
                self.visibility.update(did, [], now)
                observed_by[did] = 0
                continue
            optics = getattr(d, "optics_available", None)
            if callable(optics):
                try:
                    if not optics(float(getattr(d, "_now", now))):
                        self.visibility.update(did, [], now)
                        observed_by[did] = 0
                        continue
                except Exception:
                    pass
            pos = getattr(d, "position", (0.0, 0.0, 0.0))
            px, py = float(pos[0]), float(pos[1])
            yaw = float(getattr(d, "yaw_cw_deg", 0.0))
            observed = []
            for cell in cells:
                cx, cy = maze.cell_center(*cell)
                if not in_camera_cone(yaw, (px, py), (cx, cy),
                                      DEFAULT_HALF_FOV_DEG, DEFAULT_RANGE_M):
                    continue
                if grid_line_of_sight(maze, (px, py), (cx, cy)):
                    observed.append(cell)
            self.visibility.update(did, observed, now)
            observed_by[did] = len(observed)
        self.visibility.prune(now)
        covered = self.visibility.covered_cells(now)
        self._vision_observed = observed_by
        total = max(1, len(cells))
        self._vision_total = total
        self._vision_covered = len(covered)
        pct = 100.0 * len(covered) / total
        per_drone = " ".join(
            f"D{did}:{n}" for did, n in sorted(observed_by.items()))
        self._vision_line = (
            f"SHARED VISION | cov {len(covered)}/{len(cells)} "
            f"({pct:.0f}%) | {per_drone} | union of FOV+LOS")
        self._draw_vision(drones, covered, now)

    def _draw_vision(self, drones, covered, now: float) -> None:
        # PyBullet user-debug add/remove calls cost ~25-80 ms each on macOS
        # (each flushes the GUI renderer), so the whole overlay is one batched
        # point cloud with a lifetime instead of many lines/labels.
        pts: List[List[float]] = []
        cols: List[List[float]] = []
        try:
            for cell in sorted(covered)[:800]:
                cx, cy = self.maze.cell_center(*cell)
                pts.append([cx, cy, 0.06])
                n = len(self.visibility.observers(cell, now))
                cols.append([0.15, 0.55, 1.0] if n <= 1
                            else [0.2, 1.0, 0.35])
        except Exception:
            pass
        palette = ((0.2, 0.9, 1.0), (1.0, 0.85, 0.2),
                   (1.0, 0.45, 0.7), (0.6, 1.0, 0.4),
                   (0.9, 0.6, 1.0))
        for d in drones:
            try:
                if getattr(d, "shot_down", False):
                    continue
                pos = d.position
                px, py = float(pos[0]), float(pos[1])
                yaw = float(getattr(d, "yaw_cw_deg", 0.0))
                color = palette[(int(d.drone_id) - 1) % len(palette)]
                theta = math.radians(-yaw)
                for sign in (-1.0, 1.0):
                    ang = theta + math.radians(DEFAULT_HALF_FOV_DEG * sign)
                    ca, sa = math.cos(ang), math.sin(ang)
                    for dist in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.6):
                        pts.append([px + ca * dist, py + sa * dist, 0.07])
                        cols.append(color)
                hx, hy = math.cos(theta), math.sin(theta)
                for dist in (0.35, 0.7, 1.05):
                    pts.append([px + hx * dist, py + hy * dist, 0.09])
                    cols.append(color)
                pts.append([px, py, 0.45])
                cols.append(color)
            except Exception:
                pass
        try:
            if pts:
                p.addUserDebugPoints(
                    pts, cols, pointSize=4.0, lifeTime=1.1,
                    physicsClientId=self.client)
        except Exception:
            pass
        # One concise map caption per second: SCORE + shared-vision coverage.
        wall_t = time.time()
        if self.maze is not None and wall_t - self._vision_text_t >= 1.0:
            self._vision_text_t = wall_t
            try:
                size = max(0.6, min(2.2, float(self.maze.width) / 35.0))
                ax = float(self.maze.x0) + 0.8
                ay = float(self.maze.y1) - 0.8
                score = (f"SCORE {self._last_score:+6.1f} | "
                         if self._last_score is not None else "")
                total = max(1, int(self._vision_total or len(covered) or 1))
                pct = 100.0 * len(covered) / total
                p.addUserDebugText(
                    f"{score}SHARED VISION {len(covered)}/{total} "
                    f"({pct:.0f}%)",
                    [ax, ay, 3.0], textColorRGB=[1.0, 0.95, 0.3],
                    textSize=size, lifeTime=1.6,
                    physicsClientId=self.client)
            except Exception:
                pass

    # --------------------------------------------------------------- update
    def update(self, drones, lines: List[str], force: bool = False,
               score: Optional[float] = None) -> None:
        if score is not None:
            self._last_score = float(score)
        drones = list(drones or [])
        now = 0.0
        for d in drones:
            try:
                now = max(now, float(getattr(d, "_now", 0.0) or 0.0))
            except Exception:
                pass
        wall_t = time.time()
        if (self.maze is not None and drones and
                wall_t - self._vision_wall_t >= 0.50):
            self._vision_wall_t = wall_t
            self._update_vision(drones, now)
        display = list(lines)
        if self._vision_line and drones and len(display) >= 2:
            display.insert(2, self._vision_line)
        elif self._vision_line and drones:
            display.append(self._vision_line)
        if drones:
            display.append(CAMERA_HINTS)
        self.lines = display
        self.wall.update(drones, display, force_tile=force)


def _prepare_client(client: int) -> None:
    p.resetSimulation(physicsClientId=client)
    p.setGravity(0.0, 0.0, -9.81, physicsClientId=client)
    p.setTimeStep(PHYSICS_DT, physicsClientId=client)
    p.setPhysicsEngineParameter(
        fixedTimeStep=PHYSICS_DT, numSolverIterations=50, numSubSteps=1,
        physicsClientId=client)


def _viewer_rendering(client: int, hud: Optional[ShowHud],
                      enabled: bool) -> None:
    """Scene construction on the GUI client is ~5x faster with rendering off."""
    if hud is None:
        return
    try:
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING,
                                   1 if enabled else 0,
                                   physicsClientId=client)
    except Exception:
        pass


def clip_weights(W: np.ndarray) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64).reshape(POLICY_SHAPE).copy()
    for row, (lo, hi) in enumerate(ROW_BOUNDS):
        W[row] = np.clip(W[row], lo, hi)
    return W


def profile_shape(profile: str) -> Tuple[int, int]:
    return PROFILE_SHAPES.get(profile or "combat", POLICY_SHAPE)


def clip_profile_weights(W, profile: str = "combat") -> np.ndarray:
    profile = profile or "combat"
    if profile == "combat":
        return clip_weights(W)
    if profile == "racing":
        return np.asarray(clip_racing_weights(W), dtype=np.float64)
    if profile == "evasion":
        return np.asarray(clip_evasion_weights(W), dtype=np.float64)
    return clip_weights(W)


def default_profile_weights(profile: str = "combat") -> np.ndarray:
    fn = PROFILE_DEFAULTS.get(profile or "combat", default_policy_weights)
    return clip_profile_weights(fn(), profile)


def default_profile_sigma(profile: str = "combat") -> np.ndarray:
    shape = profile_shape(profile)
    sigma = np.zeros(shape, dtype=np.float64)
    profile = profile or "combat"
    if profile == "racing":
        sigma[0:2, :] = 3.0
        sigma[2, :] = 35.0
    elif profile == "evasion":
        sigma[0:2, :] = 2.0
        sigma[2, :] = 1.5
        sigma[3, :] = 40.0
    else:
        sigma[0:2, :] = 1.0
        sigma[2, :] = 10.0
    return sigma


# --------------------------------------------------------------- crash-safety
def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    try:
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        pass


def save_npz_atomic(path: Path, **arrays) -> None:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    atomic_write_bytes(path, buf.getvalue())


def save_json_atomic(path: Path, obj: dict) -> None:
    data = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
    atomic_write_bytes(path, data)


def _repair_history(path: Path) -> None:
    """Drop a possibly truncated last line left by an abrupt kill."""
    if not path.exists():
        return
    try:
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            idx = data.rfind(b"\n")
            path.write_bytes(data[:idx + 1] if idx >= 0 else b"")
    except Exception:
        pass


def _migrate_history(path: Path) -> None:
    """Upgrade an existing cycle_history.csv to the current column set."""
    if not path.exists() or path.stat().st_size == 0:
        return
    try:
        with open(path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            old_fields = list(reader.fieldnames or [])
            if old_fields == HISTORY_FIELDS:
                return
            rows = list(reader)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=HISTORY_FIELDS,
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in HISTORY_FIELDS})
        atomic_write_bytes(path, buf.getvalue().encode("utf-8"))
        print(f"[cycle] history migrated: {len(rows)} rows, "
              f"+{len(HISTORY_FIELDS) - len(old_fields)} columns", flush=True)
    except Exception as exc:
        print(f"[cycle] history migration skipped: {exc}", flush=True)


def append_history(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HISTORY_FIELDS,
                                extrasaction="ignore")
        if new_file:
            writer.writeheader()
            fh.flush()
            os.fsync(fh.fileno())
        writer.writerow(row)
        fh.flush()
        os.fsync(fh.fileno())


# ------------------------------------------------------------------- episodes
def run_episode(spec: ScenarioSpec, weights: Optional[np.ndarray], cond: dict,
                swarm_cfg: SwarmConfig, *, duration: float = 8.0,
                drones: int = 4, seed_offset: int = 0,
                render_fpv: bool = True,
                stop_check: Optional[Callable[[], bool]] = None,
                client: Optional[int] = None,
                hud: Optional[ShowHud] = None,
                hud_ctx: Optional[Dict[str, str]] = None
                ) -> Optional[Dict[str, float]]:
    scene = cond["scene"]
    seed = int(cond["seed"]) + int(seed_offset)
    own_client = client is None
    if own_client:
        client = p.connect(p.DIRECT)
    try:
        _prepare_client(client)
        _viewer_rendering(client, hud, False)
        maze = MazeBuilder(client).build(
            scene, seed=seed, scale=float(cond.get("scale", 1.0)))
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
        if hud is not None:
            hud.begin(maze)
        count = int(spec.mannequins or cond["mannequins"])
        mannequin_speed = (float(cond["speed"]) if spec.assault
                           else float(cond.get("hunt_speed", cond["speed"])))
        n_dogs = int(spec.robot_dogs if spec.robot_dogs is not None
                     else cond.get("robot_dogs", 0))
        sc = TrainingScenario(
            client, maze, rng=random.Random(seed * 13 + 5),
            count=count, armed_ratio=spec.armed_ratio,
            mannequin_speed=mannequin_speed,
            surrender_distance=spec.surrender_distance,
            assault=spec.assault,
            assault_headstart=float(cond["headstart"]),
            ram_sprint=True, shooters=spec.shooters, evade=True,
            spawn_radius_m=(0.0 if spec.assault
                            else float(cond.get("hunt_spawn_m", 0.0))),
            robot_dogs=n_dogs)
        maze.set_target_position((0.0, 0.0, -10.0))
        weather = weather_for_scene(scene, seed)
        spawn = maze.spawn_positions(drones)
        drone_list: List[VirtualDrone] = []
        for i in range(drones):
            d = VirtualDrone(i + 1, client, spawn[i], weather=weather,
                             random_seed=(i + 1) * 7919 + maze.seed)
            d.mission.flags = 0
            if weights is not None:
                d.policy_weights = np.asarray(weights, dtype=np.float64).copy()
            d.force_autonomous(0.0)
            drone_list.append(d)
        assign_unloaded_swarm(drone_list)
        drones_map = {d.drone_id: d for d in drone_list}

        mind: Optional[SwarmMind] = None
        radio = SwarmRadio(range_m=8.0)
        if spec.regime == "autonomous":
            sc.mothership_online = False
            mind = SwarmMind(maze, sc, list(drones_map.keys()),
                             launch_xy=maze.start_center, config=swarm_cfg)
            for d in drone_list:
                d.force_dead_hand(0.0)

        _viewer_rendering(client, hud, True)
        renderer = p.ER_TINY_RENDERER
        t = 0.0
        next_fpv = 0.0
        frame_i = 0
        fallback_engaged = (spec.regime != "guided")
        while t < duration:
            if stop_check is not None and stop_check():
                return None
            t += PHYSICS_DT
            sc.update_motion(t, PHYSICS_DT)
            sc.update_fire(t, drone_list)
            sc.update_role_actions(t, drone_list)
            if not fallback_engaged and not sc.mothership_destroyed:
                for d in drone_list:
                    if not getattr(d, "shot_down", False):
                        sc.guide_drone(d, t)
            else:
                if not fallback_engaged:
                    # Mothership destroyed: the whole swarm switches to
                    # dead-hand autonomy immediately.
                    fallback_engaged = True
                    sc.mothership_online = False
                    for d in drone_list:
                        if not getattr(d, "shot_down", False):
                            d.force_dead_hand(t)
                    if mind is None:
                        mind = SwarmMind(
                            maze, sc, list(drones_map.keys()),
                            launch_xy=maze.start_center, config=swarm_cfg)
                sc.update_surrender(t, drone_list)
                if mind is not None:
                    mind.update(t, PHYSICS_DT, drones_map, radio)
            for d in drone_list:
                d.step_control(t, PHYSICS_DT, None, (0.0, 0.0, -10.0))
            frame_i += 1
            try:
                p.stepSimulation(physicsClientId=client)
            except p.error:
                if not own_client and not p.isConnected(physicsClientId=client):
                    return None
                raise
            if not own_client and not p.isConnected(physicsClientId=client):
                return None
            for d in drone_list:
                if not getattr(d, "shot_down", False):
                    sc.check_hits(d, t)
                    d.update_contacts(maze, t)
            sc.update_pyro(t, drone_list)
            if not sc.has_adversaries():
                break
            if render_fpv and t >= next_fpv:
                for d in drone_list:
                    if (getattr(d, "shot_down", False) or
                            not d.optics_available(t)):
                        continue
                    if d.training_assess and not d.white_flag.found:
                        frame = d.render_fpv(320, 240, renderer=renderer)
                        if frame is not None:
                            d.process_camera_frame(frame, t)
                            sc.observe_white_flag(d, t)
                            next_fpv = t + 0.2
            if hud is not None and time.time() - hud.last_update >= 0.05:
                hud.last_update = time.time()
                live_walls = float(sum(d.wall_touches for d in drone_list))
                live_hits = float(sc.intercepted if spec.assault
                                  else sc.armed_hits)
                live_breaches = float(sc.breaches if spec.assault else 0.0)
                live_score = combat_episode_reward(
                    sc, live_walls, float(sc.white_flag_recognitions),
                    live_hits, live_breaches)
                hud.update(drone_list, [
                    (hud_ctx or {}).get("title", f"TRAIN CYCLE | {spec.key}"),
                    (f"SCORE {live_score:+6.1f} | "
                     f"t={t:4.1f}/{duration:.1f}s | hits {live_hits:.0f} "
                     f"staggered {sc.stagger_events} mothership "
                     f"{'OFFLINE' if sc.mothership_destroyed else 'ON'} "
                     f"losses {sc.drone_losses} walls {live_walls:.0f} | "
                     f"fire {sc.gun_hits} flash {sc.flashbangs} "
                     f"smoke {sc.smokes} shock {sc.shock_zaps}"),
                    (hud_ctx or {}).get("line3", ""),
                    (hud_ctx or {}).get("line4", ""),
                ], score=live_score)
            if all(getattr(d, "shot_down", False) for d in drone_list):
                break

        walls = float(sum(d.wall_touches for d in drone_list))
        flags = float(sc.white_flag_recognitions)
        hits = float(sc.intercepted if spec.assault else sc.armed_hits)
        breaches = float(sc.breaches if spec.assault else 0.0)
        threats_left = sc.adversaries_left()
        swarm_alive = sum(1 for d in drone_list
                          if not getattr(d, "shot_down", False))
        victory = 1.0 if (threats_left == 0 and swarm_alive > 0) else 0.0
        reward = combat_episode_reward(sc, walls, flags, hits, breaches)
        return {
            "reward": float(reward),
            "victory": victory,
            "threats_left": float(threats_left),
            "swarm_alive": float(swarm_alive),
            "intercepted": hits,
            "breaches": breaches,
            "walls": walls,
            "flags": flags,
            "gun_shots": float(sc.gun_shots),
            "gun_hits": float(sc.gun_hits),
            "evasions": float(sc.evasions),
            "pyro_launches": float(sc.pyro_launches),
            "pyro_detonations": float(sc.pyro_detonations),
            "pyro_hits": float(sc.pyro_hits),
            "emag_shots": float(sc.emag_shots),
            "emag_hits": float(sc.emag_hits),
            "emag_recharges": float(sc.emag_recharges),
            "taser_zaps": float(sc.taser_zaps),
            "taser_hits": float(sc.taser_hits),
            "payload_pickups": float(sc.payload_pickups),
            "payload_lost": float(sc.payload_lost),
            "kamikaze_rams": float(sc.kamikaze_rams),
            "enemies_dead": float(sc.enemies_dead),
            "enemies_fled": float(sc.enemies_fled),
            "drone_losses": float(sc.drone_losses),
            "flashbangs": float(sc.flashbangs),
            "smokes": float(sc.smokes),
            "staggered": float(sc.stagger_events),
            "shock_zaps": float(sc.shock_zaps),
            "cqb": dict(sc.cqb.stats),
            "weather": weather.name,
            "time": float(t),
        }
    finally:
        if own_client:
            try:
                p.disconnect(physicsClientId=client)
            except Exception:
                pass


def run_pvo_episode(cond: dict, enemies: int, duration: float = 25.0,
                    seed_offset: int = 0,
                    stop_check: Optional[Callable[[], bool]] = None,
                    client: Optional[int] = None,
                    hud: Optional[ShowHud] = None,
                    hud_ctx: Optional[Dict[str, str]] = None,
                    frame_cb=None,
                    tuning=None,
                    drones: int = 4,
                    stop_on_outcome: bool = False
                    ) -> Optional[Dict[str, float]]:
    """Swarm PVO: the drone swarm turns on kamikaze intercept mode."""
    seed = int(cond["seed"]) + int(seed_offset)
    own_client = client is None
    if own_client:
        client = p.connect(p.DIRECT)
    try:
        _prepare_client(client)
        _viewer_rendering(client, hud, False)
        maze = MazeBuilder(client).build(
            cond["scene"], seed=seed, scale=float(cond.get("scale", 1.0)))
        if hud is not None:
            hud.begin(maze)
        pvo = PvoSwarmScenario(client, maze, rng=random.Random(seed * 3 + 1),
                               enemies=enemies, drones=drones, tuning=tuning)
        _viewer_rendering(client, hud, True)
        t = 0.0
        while t < duration:
            if stop_check is not None and stop_check():
                return None
            t += PHYSICS_DT
            pvo.update_motion(t, PHYSICS_DT)
            p.stepSimulation(physicsClientId=client)
            if frame_cb is not None:
                frame_cb(t, client, {
                    "kind": "pvo_swarm", "maze": maze, "pvo": pvo,
                    "drones": pvo.drones,
                })
            if hud is not None and time.time() - hud.last_update >= 0.05:
                hud.last_update = time.time()
                alive = sum(1 for e in pvo.enemies if e.alive)
                ready = sum(1 for d in pvo.drones if not d.shot_down)
                live_score = 15.0 * pvo.intercepts - 80.0 * pvo.impacts
                hud.update(pvo.drones, [
                    (hud_ctx or {}).get("title", "TRAIN CYCLE | pvo"),
                    (f"SCORE {live_score:+6.1f} | "
                     f"t={t:4.1f}/{duration:.1f}s | PVO kamikaze intercepts "
                     f"{pvo.intercepts} impacts {pvo.impacts} | wave {pvo.wave} "
                     f"enemies {alive} drones {ready}/"
                     f"{pvo.interceptor_count} spent {pvo.spent_total}"),
                    (hud_ctx or {}).get("line3", ""),
                    (hud_ctx or {}).get("line4", ""),
                ], score=live_score)
            if stop_on_outcome:
                wave_goal = max(1, int(enemies))
                if pvo.impacts > 0:
                    break
                if (pvo.intercepts >= wave_goal and
                        not any(e.alive for e in pvo.enemies)):
                    break
        reward = 15.0 * pvo.intercepts - 80.0 * pvo.impacts
        return {
            "reward": float(reward),
            "victory": 1.0 if (
                pvo.impacts == 0 and pvo.intercepts >= max(1, int(enemies))
            ) else 0.0,
            "pvo_intercepts": float(pvo.intercepts),
            "pvo_impacts": float(pvo.impacts),
            "pvo_fired": 0.0,
            "pvo_spent": float(pvo.spent_total),
            "pvo_relaunches": float(pvo.relaunches),
            "pvo_wave": float(pvo.wave),
            "pvo_interceptors_ready": float(sum(
                1 for d in pvo.drones if not d.shot_down)),
            "time": float(t),
        }
    finally:
        if own_client:
            try:
                p.disconnect(physicsClientId=client)
            except Exception:
                pass


# --------------------------------------------------------------- persistence
def load_state(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def load_scenario_checkpoint(path: Path,
                             profile: str = "combat") -> Optional[dict]:
    if not path.exists():
        return None
    try:
        shape = profile_shape(profile)
        data = np.load(str(path))
        mean = np.asarray(data["mean"], dtype=np.float64)
        if mean.size != shape[0] * shape[1]:
            return None
        trust_fn = None
        if profile == "combat":
            trust_fn = combat_weights_in_trust_region
        elif profile == "evasion":
            trust_fn = evasion_weights_in_trust_region
        if trust_fn is not None:
            raw_policy = (np.asarray(data["policy_weights"], dtype=np.float64)
                          if "policy_weights" in data.files else mean)
            if not trust_fn(mean) or not trust_fn(raw_policy):
                # A diverged CEM run can pin the weights to the clipping
                # bounds; restart from the hand-tuned prior instead of
                # resuming a saturated bang-bang controller.
                prior = default_profile_weights(profile)
                print(f"[cycle] checkpoint {path.name}: policy outside trust "
                      f"region -> reset to heuristic prior (generation kept)",
                      flush=True)
                return {
                    "mean": prior.copy(),
                    "sigma": default_profile_sigma(profile).copy(),
                    "generation": int(data["generation"]),
                    "best_reward": -1e18,
                    "best_weights": prior.copy(),
                    "policy_weights": prior.copy(),
                    "policy_val_reward": -1e18,
                }
        out = {
            "mean": clip_profile_weights(mean, profile),
            "sigma": np.asarray(data["sigma"], dtype=np.float64).reshape(shape),
            "generation": int(data["generation"]),
            "best_reward": float(data["best_reward"]),
            "best_weights": clip_profile_weights(data["best_weights"], profile),
        }
        if "policy_weights" in data.files:
            out["policy_weights"] = clip_profile_weights(
                data["policy_weights"], profile)
        else:
            out["policy_weights"] = out["mean"].copy()
        if "policy_val_reward" in data.files:
            out["policy_val_reward"] = float(data["policy_val_reward"])
        return out
    except Exception as exc:
        print(f"[cycle] cannot read checkpoint {path.name}: {exc}; "
              f"will start this scenario from the base policy", flush=True)
        return None


def load_base_policy(models_dir: Path, regime: str,
                     profile: str = "combat") -> np.ndarray:
    if profile and profile != "combat":
        print(f"[cycle] base policy for {regime}/{profile}: built-in heuristic",
              flush=True)
        return default_profile_weights(profile)
    names = (["policy_guided.npz", "defense_policy.npz"] if regime == "guided"
             else ["policy_autonomous.npz", "policy_guided.npz", "defense_policy.npz"])
    for name in names:
        path = models_dir / name
        if path.exists():
            try:
                w = np.load(str(path))["weights"]
                if w.shape == POLICY_SHAPE and combat_weights_in_trust_region(w):
                    print(f"[cycle] base policy for {regime}: {path.name}", flush=True)
                    return clip_weights(w)
            except Exception:
                pass
    print(f"[cycle] base policy for {regime}: built-in heuristic", flush=True)
    return clip_weights(default_policy_weights())


def save_policy_file(path: Path, weights: np.ndarray, spec: ScenarioSpec,
                     cond: dict, generation: int, val_reward: float) -> None:
    save_npz_atomic(
        path, weights=np.asarray(weights, dtype=np.float64),
        mode=spec.regime, selected=np.array("cycle"),
        val_reward=np.array(val_reward),
        generation=np.array(generation),
        location=np.array(cond["name"]),
        scenario=np.array(spec.key))


# --------------------------------------------------------------- dispatcher
def scenario_victory(spec: ScenarioSpec, st: dict) -> int:
    """Unconditional-win flag for the scenario objective."""
    kind = spec.kind or "combat"
    if "victory" in st:
        return int(bool(st.get("victory", 0)))
    if kind == "evade_drone":
        return int(float(st.get("evade_hits", 1)) == 0.0 and
                   float(st.get("evade_strikes", 0)) >= max(
                       1, int(getattr(spec, "attackers", 1))))
    if kind == "evade_melee":
        return int(float(st.get("evade_hits", 1)) == 0.0 and
                   float(st.get("evade_strikes", 0)) >= max(
                       1, int(getattr(spec, "attackers", 1))))
    if kind == "race":
        return int(float(st.get("race_progress_m", 0)) >= 15.0 and
                   float(st.get("race_crashes", 99)) <= 2.0)
    if kind == "mag_train":
        return int(float(st.get("mag_score", 0)) >= 5.0)
    return 0


def run_scenario_episode(spec: ScenarioSpec, weights, cond: dict,
                         swarm_cfg: SwarmConfig, **kwargs):
    kind = spec.kind or "combat"
    if kind == "solo_pvo":
        return run_solo_pvo_episode(spec, weights, cond, swarm_cfg, **kwargs)
    if kind == "evade_drone":
        return run_evasion_drone_episode(spec, weights, cond, swarm_cfg, **kwargs)
    if kind == "evade_melee":
        return run_evasion_melee_episode(spec, weights, cond, swarm_cfg, **kwargs)
    if kind == "race":
        kw = dict(kwargs)
        kw.pop("drones", None)
        return run_race_episode(weights, cond, **kw)
    return run_episode(spec, weights, cond, swarm_cfg, **kwargs)


def _extra_stats_text(spec: ScenarioSpec, st: dict) -> str:
    kind = spec.kind or "combat"
    if kind == "solo_pvo":
        return (f" solo[int={st.get('solo_intercepts', 0):.0f} "
                f"breach={st.get('solo_breaches', 0):.0f} "
                f"mag={st.get('mag_alerts', 0):.0f} "
                f"perim={st.get('perimeter_fixes', 0):.0f}"
                f"/{st.get('perimeter_error_m', 0):.2f}m]")
    if kind == "evade_drone":
        return (f" evade[dodge={st.get('evade_dodges', 0):.0f} "
                f"strike={st.get('evade_strikes', 0):.0f} "
                f"hit={st.get('evade_hits', 0):.0f} "
                f"runs={st.get('evade_runs', 0):.0f} "
                f"senses[{st.get('sensor_mag_obs', 0):.0f}/"
                f"{st.get('sensor_vis_obs', 0):.0f}/"
                f"{st.get('sensor_audio_obs', 0):.0f}]]")
    if kind == "evade_melee":
        return (f" evade[dodge={st.get('evade_dodges', 0):.0f} "
                f"strike={st.get('evade_strikes', 0):.0f} "
                f"hit={st.get('evade_hits', 0):.0f} "
                f"attacks={st.get('evade_attacks', 0):.0f} "
                f"senses[{st.get('sensor_vis_obs', 0):.0f}/"
                f"{st.get('sensor_audio_obs', 0):.0f}]]")
    if kind == "pvo_swarm":
        return (f" pvo[int={st.get('pvo_intercepts', 0):.0f} "
                f"impact={st.get('pvo_impacts', 0):.0f} "
                f"spent={st.get('pvo_spent', 0):.0f} "
                f"relaunch={st.get('pvo_relaunches', 0):.0f}]")
    if kind == "race":
        return (f" race[gates={st.get('race_gates', 0):.0f} "
                f"laps={st.get('race_laps', 0):.0f} "
                f"mass={st.get('race_mass_kg', 0):.2f}kg "
                f"vmax={st.get('race_top_speed', 0):.1f}m/s "
                f"crash={st.get('race_crashes', 0):.0f} "
                f"weather={st.get('weather', '')}]")
    return ""


# --------------------------------------------------------------- CEM step
def train_generation(spec: ScenarioSpec, cond: dict, ckpt: dict, args,
                     swarm_cfg: SwarmConfig, scenario_index: int,
                     models_dir: Path, elapsed_fn: Callable[[], float],
                     client: Optional[int] = None,
                     hud: Optional[ShowHud] = None,
                     hud_footer: str = ""
                     ) -> Optional[dict]:
    gen = int(ckpt["generation"]) + 1
    profile = (spec.policy_profile if spec.policy_profile != "none"
               else "combat")
    shape = profile_shape(profile)
    def _clip(W):
        return clip_profile_weights(W, profile)
    prior = _clip(default_profile_weights(profile))
    sigma_floor = 0.15
    if profile in ("combat", "evasion"):
        sigma_cap = np.maximum(sigma_floor, default_profile_sigma(profile))
    else:
        sigma_cap = None
    mean = _clip(ckpt["mean"])
    sigma = np.asarray(ckpt["sigma"], dtype=np.float64).reshape(shape)
    sigma = np.maximum(sigma_floor, sigma)
    if sigma_cap is not None:
        sigma = np.minimum(sigma, sigma_cap)
    best_reward = float(ckpt["best_reward"])
    best_weights = _clip(ckpt["best_weights"])
    policy_weights = _clip(ckpt["policy_weights"])
    policy_val_reward = float(ckpt.get("policy_val_reward", -1e18))

    rng = np.random.RandomState(
        (args.seed * 131 + scenario_index * 1009 + gen * 37) % (2 ** 31 - 1))
    train_cond = dict(cond)
    train_cond["seed"] = int(cond["seed"]) + 1000 * (gen % 4) + 17
    val_cond = dict(cond)
    val_cond["seed"] = int(cond["seed"]) + 555

    ep_kwargs = dict(duration=args.episode_seconds, drones=args.drones,
                     stop_check=stop_requested)
    candidates: List[np.ndarray] = [_clip(mean)]
    if np.max(np.abs(policy_weights - mean)) > 1e-9:
        candidates.append(policy_weights.copy())
    # The hand-tuned prior stays in the population: the search can improve on
    # it but cannot drift away from a working controller unchecked.
    if len(candidates) < max(2, args.population) and not any(
            np.allclose(prior, cand) for cand in candidates):
        candidates.append(prior.copy())
    while len(candidates) < args.population:
        noise = sigma * rng.randn(*shape)
        candidates.append(_clip(mean + noise))

    t0 = time.time()
    workers = int(getattr(args, "workers", 1) or 1)
    # Candidate/validation rollouts always run in headless worker processes
    # when --workers > 1; the GUI viewer is kept for the final generation
    # replay so watching the map does not throttle training.
    parallel = workers > 1
    results: List[Dict[str, float]] = []
    if parallel:
        tasks = [{
            "spec": spec, "weights": np.asarray(cand, dtype=np.float64).copy(),
            "cond": train_cond, "swarm_cfg": swarm_cfg,
            "kwargs": dict(ep_kwargs),
        } for cand in candidates]
        parallel_stats = _run_parallel(_combat_worker, tasks, workers)
        if parallel_stats is None or any(st is None for st in parallel_stats):
            return None
        results = [st for st in parallel_stats if st is not None]
        for cand, stats in zip(candidates, results):
            if stats["reward"] > best_reward:
                best_reward = stats["reward"]
                best_weights = cand.copy()
    else:
        for ci, cand in enumerate(candidates):
            ctx = {
                "title": (f"TRAIN CYCLE | {spec.key} | {cond['name']} | "
                          f"gen {gen} | CANDIDATE {ci + 1}/{len(candidates)}"),
                "line3": (f"train best so far {best_reward:+6.1f} | "
                          f"population {len(candidates)} | elites {args.elites}"),
                "line4": hud_footer,
            }
            stats = run_scenario_episode(spec, cand, train_cond, swarm_cfg,
                                         seed_offset=0, client=client, hud=hud,
                                         hud_ctx=ctx, **ep_kwargs)
            if stats is None:
                return None
            results.append(stats)
            if stats["reward"] > best_reward:
                best_reward = stats["reward"]
                best_weights = cand.copy()

    order = sorted(range(len(candidates)),
                   key=lambda i: results[i]["reward"], reverse=True)
    elites_count = max(1, min(args.elites, len(candidates)))
    elite_weights = np.stack([candidates[i] for i in order[:elites_count]], axis=0)
    mean = _clip(elite_weights.mean(axis=0))
    # Smoothing CEM update: the old `std + 0.6*sigma` grew by ~1.6x per
    # generation and pushed every weight to the clipping bounds.
    sigma = np.maximum(
        sigma_floor, 0.7 * elite_weights.std(axis=0) + 0.3 * sigma)
    if sigma_cap is not None:
        sigma = np.minimum(sigma, sigma_cap)
    best_stats = results[order[0]]
    mean_reward = sum(r["reward"] for r in results) / max(1, len(results))

    # Validation: the new mean is accepted only if it is not worse than the
    # previously selected policy on the same held-out episode.
    candidate_weights = _clip(mean)
    val_ctx = {
        "title": (f"TRAIN CYCLE | {spec.key} | {cond['name']} | gen {gen} | "
                  f"VALIDATE NEW policy (elite mean)"),
        "line3": (f"train best {best_stats['reward']:+6.1f} | "
                  f"mean {mean_reward:+6.1f}"),
        "line4": hud_footer,
    }
    if parallel:
        val_tasks = [{
            "spec": spec,
            "weights": np.asarray(w, dtype=np.float64).copy(),
            "cond": val_cond, "swarm_cfg": swarm_cfg,
            "kwargs": dict(ep_kwargs),
        } for w in (candidate_weights, policy_weights, prior)]
        val_stats = _run_parallel(_combat_worker, val_tasks, workers)
        if val_stats is None or any(st is None for st in val_stats):
            return None
        val_candidate, val_current, val_prior = val_stats
    else:
        val_candidate = run_scenario_episode(
            spec, candidate_weights, val_cond, swarm_cfg,
            seed_offset=0, client=client, hud=hud,
            hud_ctx=val_ctx, **ep_kwargs)
        if val_candidate is None:
            return None
        val_ctx_cur = dict(val_ctx)
        val_ctx_cur["title"] = (f"TRAIN CYCLE | {spec.key} | {cond['name']} | "
                                f"gen {gen} | VALIDATE CURRENT policy")
        val_ctx_cur["line3"] = (f"new policy val {val_candidate['reward']:+6.1f} | "
                                f"current policy replay")
        val_current = run_scenario_episode(
            spec, policy_weights, val_cond, swarm_cfg,
            seed_offset=0, client=client, hud=hud,
            hud_ctx=val_ctx_cur, **ep_kwargs)
        if val_current is None:
            return None
        val_prior = run_scenario_episode(
            spec, prior, val_cond, swarm_cfg,
            seed_offset=0, client=client, hud=hud,
            hud_ctx=dict(val_ctx_cur,
                         title=(f"TRAIN CYCLE | {spec.key} | {cond['name']} | "
                                f"gen {gen} | VALIDATE PRIOR policy")),
            **ep_kwargs)
        if val_prior is None:
            return None
    accepted = (val_candidate["reward"] >= val_current["reward"] and
                val_candidate["reward"] >= val_prior["reward"])
    if accepted:
        policy_weights = candidate_weights.copy()
        policy_val_reward = float(val_candidate["reward"])

    # Crash-safe persistence: checkpoint, policy, canonical model (if any).
    cycle_dir = models_dir / "cycle"
    save_npz_atomic(
        cycle_dir / f"checkpoint_{spec.key}.npz",
        mean=mean, sigma=sigma, generation=np.array(gen),
        best_weights=best_weights, best_reward=np.array(best_reward),
        policy_weights=policy_weights,
        policy_val_reward=np.array(policy_val_reward),
        location=np.array(cond["name"]))
    save_policy_file(cycle_dir / f"policy_{spec.key}.npz", policy_weights,
                     spec, cond, gen, policy_val_reward)
    if spec.canonical:
        save_policy_file(models_dir / spec.canonical, policy_weights,
                         spec, cond, gen, policy_val_reward)

    wall_s = time.time() - t0
    cqb_s = best_stats.get("cqb", {})
    cqb_txt = (f" cqb[rooms={cqb_s.get('rooms_cleared', 0)} "
               f"slice={cqb_s.get('slices', 0)} "
               f"breach={cqb_s.get('breaches', 0)} "
               f"carousel={cqb_s.get('carousel', 0)} "
               f"bound={cqb_s.get('bounded', 0)} "
               f"bypass={cqb_s.get('bypasses', 0)}]"
               if cqb_s else "")
    print(f"[cycle] {spec.key:17s} loc={cond['name']:11s} gen={gen:4d} "
          f"train best={best_stats['reward']:+6.1f} mean={mean_reward:+6.1f} "
          f"val new={val_candidate['reward']:+6.1f} cur={val_current['reward']:+6.1f} "
          f"{'ACCEPT' if accepted else 'keep'} "
          f"(int={best_stats['intercepted']:.0f} breach={best_stats['breaches']:.0f} "
          f"flags={best_stats['flags']:.0f} walls={best_stats['walls']:.0f} "
          f"fire={best_stats['gun_hits']:.0f} pyro={best_stats['pyro_hits']:.0f}"
          f"{_extra_stats_text(spec, best_stats)})"
          f"{cqb_txt} "
          f"[{wall_s:.0f}s, elapsed {elapsed_fn():.0f}s]", flush=True)
    return {
        "generation": gen, "mean": mean, "sigma": sigma,
        "best_reward": best_reward, "best_weights": best_weights,
        "policy_weights": policy_weights,
        "policy_val_reward": policy_val_reward,
        "row": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(elapsed_fn(), 1),
            "scenario": spec.key, "regime": spec.regime,
            "location": cond["name"], "generation": gen,
            "train_best": round(best_stats["reward"], 2),
            "train_mean": round(mean_reward, 2),
            "val_candidate": round(val_candidate["reward"], 2),
            "val_current": round(val_current["reward"], 2),
            "accepted": int(accepted),
            "intercepted": int(best_stats["intercepted"]),
            "breaches": int(best_stats["breaches"]),
            "walls": int(best_stats["walls"]),
            "flags": int(best_stats["flags"]),
            "gun_shots": int(best_stats["gun_shots"]),
            "gun_hits": int(best_stats["gun_hits"]),
            "evasions": int(best_stats["evasions"]),
            "pyro_launches": int(best_stats["pyro_launches"]),
            "pyro_detonations": int(best_stats["pyro_detonations"]),
            "pyro_hits": int(best_stats["pyro_hits"]),
            "pvo_intercepts": "", "pvo_impacts": "",
            "evade_hits": best_stats.get("evade_hits", ""),
            "evade_dodges": best_stats.get("evade_dodges", ""),
            "evade_strikes": best_stats.get("evade_strikes", ""),
            "evade_attacks": best_stats.get("evade_attacks", ""),
            "evade_runs": best_stats.get("evade_runs", ""),
            "solo_intercepts": best_stats.get("solo_intercepts", ""),
            "solo_breaches": best_stats.get("solo_breaches", ""),
            "mag_alerts": best_stats.get("mag_alerts", ""),
            "mag_windows": best_stats.get("mag_windows", ""),
            "sensor_mag_obs": best_stats.get("sensor_mag_obs", ""),
            "sensor_vis_obs": best_stats.get("sensor_vis_obs", ""),
            "sensor_audio_obs": best_stats.get("sensor_audio_obs", ""),
            "sensor_perimeter_obs": best_stats.get("sensor_perimeter_obs", ""),
            "sensor_tracks": best_stats.get("sensor_tracks", ""),
            "sensor_detect_latency": (
                round(best_stats["sensor_detect_latency"], 2)
                if "sensor_detect_latency" in best_stats else ""),
            "perimeter_fixes": best_stats.get("perimeter_fixes", ""),
            "perimeter_error_m": (
                round(best_stats["perimeter_error_m"], 2)
                if "perimeter_error_m" in best_stats else ""),
            "race_gates": best_stats.get("race_gates", ""),
            "race_laps": best_stats.get("race_laps", ""),
            "race_progress_m": (
                round(best_stats["race_progress_m"], 2)
                if "race_progress_m" in best_stats else ""),
            "race_top_speed": (
                round(best_stats["race_top_speed"], 2)
                if "race_top_speed" in best_stats else ""),
            "race_mass_kg": best_stats.get("race_mass_kg", ""),
            "race_crashes": best_stats.get("race_crashes", ""),
            "drone_losses": best_stats.get("drone_losses", ""),
            "flashbangs": best_stats.get("flashbangs", ""),
            "smokes": best_stats.get("smokes", ""),
            "staggered": best_stats.get("staggered", ""),
            "shock_zaps": best_stats.get("shock_zaps", ""),
            "weather": best_stats.get("weather", ""),
            "victory": scenario_victory(
                spec, val_candidate if accepted else val_current),
            "threats_left": best_stats.get("threats_left", ""),
            "emag_shots": best_stats.get("emag_shots", ""),
            "emag_hits": best_stats.get("emag_hits", ""),
            "enemies_dead": best_stats.get("enemies_dead", ""),
            "enemies_fled": best_stats.get("enemies_fled", ""),
            "taser_zaps": best_stats.get("taser_zaps", ""),
            "taser_hits": best_stats.get("taser_hits", ""),
            "payload_pickups": best_stats.get("payload_pickups", ""),
            "payload_lost": best_stats.get("payload_lost", ""),
            "kamikaze_rams": best_stats.get("kamikaze_rams", ""),
            "episode_seconds": round(args.episode_seconds, 1),
            "wall_s": round(wall_s, 1),
        },
    }


PVO_INIT_SIGMA = np.array([0.35, 0.30, 7.0, 0.70, 0.60, 80.0, 0.15, 0.30],
                           dtype=np.float64)


def _pvo_clip(vec) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    low = np.asarray(PVO_TUNING_LOW, dtype=np.float64)
    high = np.asarray(PVO_TUNING_HIGH, dtype=np.float64)
    if arr.size < low.size:
        pad = np.asarray(PVO_TUNING_DEFAULT, dtype=np.float64)[arr.size:]
        arr = np.concatenate([arr, pad])
    return np.clip(arr[:low.size], low, high)


def run_pvo_stage(spec: ScenarioSpec, cond: dict, args,
                  elapsed_fn: Callable[[], float], models_dir: Path,
                  client: Optional[int] = None,
                  hud: Optional[ShowHud] = None,
                  hud_footer: str = ""
                  ) -> Optional[dict]:
    """CEM training of the swarm kamikaze PVO parameters."""
    t0 = time.time()
    cycle_dir = models_dir / "cycle"
    cycle_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cycle_dir / f"checkpoint_{spec.key}.npz"
    ckpt = None
    if ckpt_path.exists():
        try:
            data = np.load(str(ckpt_path))
            ckpt = {
                "mean": _pvo_clip(data["mean"]),
                "sigma": np.asarray(data["sigma"], dtype=np.float64).reshape(-1),
                "generation": int(data["generation"]),
                "best_reward": float(data["best_reward"]),
                "best_weights": _pvo_clip(data["best_weights"]),
                "policy_weights": _pvo_clip(data["policy_weights"])
                if "policy_weights" in data.files else None,
                "policy_val_reward": float(data["policy_val_reward"])
                if "policy_val_reward" in data.files else -1e18,
            }
            if ckpt["policy_weights"] is None:
                ckpt["policy_weights"] = ckpt["mean"].copy()
        except Exception:
            ckpt = None
    if ckpt is None:
        base = _pvo_clip(PVO_TUNING_DEFAULT)
        ckpt = {
            "mean": base.copy(), "sigma": PVO_INIT_SIGMA.copy(),
            "generation": 0, "best_reward": -1e18,
            "best_weights": base.copy(), "policy_weights": base.copy(),
            "policy_val_reward": -1e18,
        }
    gen = int(ckpt["generation"]) + 1
    mean = _pvo_clip(ckpt["mean"])
    sigma = np.asarray(ckpt["sigma"], dtype=np.float64).reshape(-1)
    if sigma.size != mean.size:
        sigma = PVO_INIT_SIGMA.copy()
    sigma = np.maximum(sigma, 1e-3)
    best_reward = float(ckpt["best_reward"])
    best_weights = _pvo_clip(ckpt["best_weights"])
    policy_weights = _pvo_clip(ckpt["policy_weights"])
    cur_val = float(ckpt.get("policy_val_reward", -1e18))

    rng = np.random.RandomState(
        (args.seed * 131 + 6 * 1009 + gen * 37) % (2 ** 31 - 1))
    train_cond = dict(cond)
    train_cond["seed"] = int(cond["seed"]) + 1000 * (gen % 4) + 17
    val_cond = dict(cond)
    val_cond["seed"] = int(cond["seed"]) + 555
    duration = max(8.0, min(float(cond.get("pvo_seconds", 25.0)),
                            max(8.0, float(args.episode_seconds) * 1.5)))

    candidates = [mean.copy()]
    if np.max(np.abs(policy_weights - mean)) > 1e-9:
        candidates.append(policy_weights.copy())
    while len(candidates) < int(args.population):
        candidates.append(_pvo_clip(mean + sigma * rng.randn(mean.size)))

    workers = int(getattr(args, "workers", 1) or 1)
    parallel = workers > 1
    results = []
    if parallel:
        pvo_tasks = [{
            "cond": train_cond, "enemies": args.pvo_enemies,
            "duration": duration, "tuning": np.asarray(cand, dtype=np.float64),
            "drones": getattr(args, "drones", 4),
        } for cand in candidates]
        pvo_stats = _run_parallel(_pvo_worker, pvo_tasks, workers)
        if pvo_stats is None or any(st is None for st in pvo_stats):
            return None
        for cand, stats in zip(candidates, pvo_stats):
            results.append((float(stats["reward"]), stats, cand))
    else:
        for ci, cand in enumerate(candidates):
            ctx = {
                "title": (f"TRAIN CYCLE | pvo | {cond['name']} | gen {gen} | "
                          f"CANDIDATE {ci + 1}/{len(candidates)}"),
                "line3": (f"CEM PVO parameters | population {len(candidates)} | "
                          f"enemies {args.pvo_enemies}"),
                "line4": hud_footer,
            }
            stats = run_pvo_episode(
                train_cond, args.pvo_enemies, duration=duration, seed_offset=0,
                tuning=cand, stop_check=stop_requested, client=client, hud=hud,
                hud_ctx=ctx, drones=getattr(args, "drones", 4))
            if stats is None:
                return None
            reward = float(stats["reward"])
            results.append((reward, stats, cand))

    results.sort(key=lambda item: item[0], reverse=True)
    elites_n = max(1, min(int(args.elites), len(results)))
    elite_weights = np.stack([r[2] for r in results[:elites_n]], axis=0)
    new_mean = _pvo_clip(elite_weights.mean(axis=0))
    new_sigma = np.maximum(elite_weights.std(axis=0),
                           0.02 * (np.asarray(PVO_TUNING_HIGH) -
                                   np.asarray(PVO_TUNING_LOW)))
    train_best = float(results[0][0])
    train_mean = float(np.mean([r[0] for r in results]))
    if train_best > best_reward:
        best_reward = train_best
        best_weights = _pvo_clip(results[0][2])

    def _val(tuning) -> Optional[float]:
        st = run_pvo_episode(
            val_cond, args.pvo_enemies, duration=duration, seed_offset=0,
            tuning=tuning, stop_check=stop_requested, client=client, hud=hud,
            hud_ctx={"title": f"TRAIN CYCLE | pvo | {cond['name']} | VALIDATE",
                     "line3": f"gen {gen} validation", "line4": hud_footer},
            drones=getattr(args, "drones", 4))
        if st is None:
            return None
        return float(st["reward"])

    if parallel:
        need_current = cur_val <= -1e17
        val_tasks = [{
            "cond": val_cond, "enemies": args.pvo_enemies,
            "duration": duration, "tuning": new_mean,
            "drones": getattr(args, "drones", 4),
        }]
        if need_current:
            val_tasks.append({
                "cond": val_cond, "enemies": args.pvo_enemies,
                "duration": duration, "tuning": policy_weights,
                "drones": getattr(args, "drones", 4),
            })
        val_stats = _run_parallel(_pvo_worker, val_tasks, workers)
        if val_stats is None or any(st is None for st in val_stats):
            return None
        cand_val = float(val_stats[0]["reward"])
        if need_current:
            cur_val = float(val_stats[1]["reward"])
    else:
        cand_val = _val(new_mean)
        if cand_val is None:
            return None
        if cur_val <= -1e17:
            cur_val_eval = _val(policy_weights)
            if cur_val_eval is None:
                return None
            cur_val = cur_val_eval
    accepted = bool(cand_val > cur_val + 1e-6)
    if accepted:
        policy_weights = new_mean.copy()
        cur_val = cand_val
    wall_s = time.time() - t0
    avg_int = float(np.mean([r[1]["pvo_intercepts"]
                             for r in results[:elites_n]]))
    avg_imp = float(np.mean([r[1]["pvo_impacts"]
                             for r in results[:elites_n]]))

    save_npz_atomic(
        ckpt_path, mean=new_mean, sigma=new_sigma,
        generation=np.array(gen), best_weights=best_weights,
        best_reward=np.array(best_reward), policy_weights=policy_weights,
        policy_val_reward=np.array(cur_val))
    save_policy_file(cycle_dir / f"policy_{spec.key}.npz", policy_weights,
                     spec, cond, gen, cur_val)
    print(f"[cycle] {spec.key:17s} loc={cond['name']:11s} gen={gen:4d} "
          f"train best={train_best:+6.1f} mean={train_mean:+6.1f} "
          f"val new={cand_val:+6.1f} cur={cur_val:+6.1f} "
          f"{'ACCEPT' if accepted else 'keep'} "
          f"(int={avg_int:.1f} impact={avg_imp:.1f}) "
          f"[{wall_s:.0f}s, elapsed {elapsed_fn():.0f}s]", flush=True)
    return {
        "row": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(elapsed_fn(), 1),
            "scenario": spec.key, "regime": "pvo",
            "location": cond["name"], "generation": gen,
            "train_best": round(train_best, 2),
            "train_mean": round(train_mean, 2),
            "val_candidate": round(cand_val, 2),
            "val_current": round(cur_val, 2),
            "accepted": 1 if accepted else 0,
            "intercepted": "", "breaches": "", "walls": "", "flags": "",
            "gun_shots": "", "gun_hits": "", "evasions": "",
            "pyro_launches": "", "pyro_detonations": "", "pyro_hits": "",
            "pvo_intercepts": round(avg_int, 1),
            "pvo_impacts": round(avg_imp, 1),
            "victory": int(avg_imp <= 0.0 and avg_int >= max(
                1, int(args.pvo_enemies))),
            "pvo_spent": round(float(np.mean([r[1].get("pvo_spent", 0)
                                              for r in results[:elites_n]])), 1),
            "pvo_relaunches": round(float(np.mean([
                r[1].get("pvo_relaunches", 0)
                for r in results[:elites_n]])), 1),
            "episode_seconds": duration,
            "wall_s": round(wall_s, 1),
        },
        "policy_weights": policy_weights,
    }


def run_mag_stage(spec: ScenarioSpec, cond: dict, args, elapsed_fn: Callable[[], float],
                  models_dir: Path, client: Optional[int] = None,
                  hud: Optional[ShowHud] = None,
                  hud_footer: str = "") -> Optional[dict]:
    cycle_dir = models_dir / "cycle"
    ckpt_path = cycle_dir / f"checkpoint_{spec.key}.npz"
    ckpt = None
    if ckpt_path.exists():
        try:
            data = np.load(str(ckpt_path))
            ckpt = {
                "mean": np.asarray(data["mean"], dtype=float),
                "sigma": np.asarray(data["sigma"], dtype=float),
                "generation": int(data["generation"]),
                "best_reward": float(data["best_reward"]),
                "best_weights": np.asarray(data["best_weights"], dtype=float),
                "policy_weights": np.asarray(
                    data["policy_weights"], dtype=float)
                    if "policy_weights" in data.files else None,
                "policy_val_reward": float(
                    data["policy_val_reward"]) if "policy_val_reward" in data.files else -1e18,
            }
            if ckpt["policy_weights"] is None:
                ckpt["policy_weights"] = ckpt["mean"].copy()
        except Exception:
            ckpt = None
    gen = (int(ckpt["generation"]) + 1) if ckpt else 1
    ctx = {
        "title": (f"TRAIN CYCLE | mag_detector | {cond['name']} | gen {gen}"),
        "line3": ("CEM on onboard/perimeter magnetic detector thresholds "
                  "(RPM-masked DSP + multi-post trilateration)"),
        "line4": hud_footer,
    }
    if hud is not None:
        hud.update([], [ctx["title"], ctx["line3"], "", hud_footer])
    res = train_mag_generation(ckpt, gen=gen, population=args.population,
                               elites=args.elites, seed=args.seed)
    save_npz_atomic(
        ckpt_path,
        mean=np.asarray(res["mean"], dtype=float),
        sigma=np.asarray(res["sigma"], dtype=float),
        generation=np.array(gen),
        best_weights=np.asarray(res["best_weights"], dtype=float),
        best_reward=np.array(res["best_reward"]),
        policy_weights=np.asarray(res["policy_weights"], dtype=float),
        policy_val_reward=np.array(res["policy_val_reward"]),
        location=np.array(cond["name"]))
    m = res["metrics"]
    tun = res["tuning"]
    print(f"[cycle] {'mag_detector':17s} loc={cond['name']:11s} gen={gen:4d} "
          f"train best={m['train_best']:+6.1f} mean={m['train_mean']:+6.1f} "
          f"val new={m['val_candidate']:+6.1f} cur={m['val_current']:+6.1f} "
          f"{'ACCEPT' if m['accepted'] else 'keep'} "
          f"on[thr={tun['onboard']['threshold_db']:.1f} "
          f"conf={tun['onboard']['alert_min_conf']:.0f}] "
          f"per[thr={tun['perimeter']['threshold_db']:.1f} "
          f"conf={tun['perimeter']['alert_min_conf']:.0f}] "
          f"[{res['wall_s']:.0f}s, elapsed {elapsed_fn():.0f}s]", flush=True)
    return {
        "row": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(elapsed_fn(), 1),
            "scenario": spec.key, "regime": spec.regime,
            "location": cond["name"], "generation": gen,
            "train_best": round(m["train_best"], 2),
            "train_mean": round(m["train_mean"], 2),
            "val_candidate": round(m["val_candidate"], 2),
            "val_current": round(m["val_current"], 2),
            "accepted": int(m["accepted"]),
            "intercepted": "", "breaches": "", "walls": "", "flags": "",
            "gun_shots": "", "gun_hits": "", "evasions": "",
            "pyro_launches": "", "pyro_detonations": "", "pyro_hits": "",
            "pvo_intercepts": "", "pvo_impacts": "",
            "mag_score": round(m["train_best"], 2),
            "mag_threshold_onboard": round(
                tun["onboard"]["threshold_db"], 2),
            "mag_conf_onboard": round(
                tun["onboard"]["alert_min_conf"], 1),
            "mag_threshold_perimeter": round(
                tun["perimeter"]["threshold_db"], 2),
            "mag_conf_perimeter": round(
                tun["perimeter"]["alert_min_conf"], 1),
            "episode_seconds": 0.0,
            "wall_s": round(res["wall_s"], 1),
        }
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Continuous all-scenario training cycle with rotating locations")
    ap.add_argument("--models-dir", default=str(_HERE / "models"))
    ap.add_argument("--location-seconds", type=float, default=1800.0,
                    help="seconds per location before switching scene (default 1800 = 30 min)")
    ap.add_argument("--population", type=int, default=6)
    ap.add_argument("--elites", type=int, default=2)
    ap.add_argument("--episode-seconds", type=float, default=8.0)
    ap.add_argument("--drones", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel rollout worker processes for CEM "
                         "candidate/validation episodes (0 = all CPU cores); "
                         "combines with --show: rollouts stay headless and the "
                         "3D viewer replays the generation result")
    ap.add_argument("--scenarios", default="all",
                    help="comma list of scenario keys or 'all'")
    ap.add_argument("--stop-on-victory", action="store_true",
                    help="stop once every selected combat/PVO scenario has "
                         "recorded an unconditional victory")
    ap.add_argument("--pvo-enemies", type=int, default=4)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after N cycle steps (0 = never, run until closed)")
    ap.add_argument("--location", default=None,
                    help="restrict the cycle to one named location/scene "
                         "(e.g. underground_parking) instead of rotating")
    ap.add_argument("--until", default=None,
                    help="stop gracefully at local wall-clock time HH:MM "
                         "(e.g. 10:00); state is saved")
    ap.add_argument("--fresh", action="store_true",
                    help="reset the cycle state, history and checkpoints")
    ap.add_argument("--show", action="store_true",
                    help="open a PyBullet viewer window with a top-down HUD that "
                         "visualises every training episode and the final result "
                         "of each generation (closing the window stops safely)")
    ap.add_argument("--no-fpv-wall", action="store_true",
                    help="disable the OpenCV FPV tile wall (highest viewer FPS: "
                         "3D map + score/shared-vision overlay only)")
    ap.add_argument("--vision-model",
                    default=str(_HERE / "models" / "white_flag_mlp.npz"))
    ap.add_argument("--swarm-model",
                    default=str(_HERE / "models" / "swarm_mind.npz"))
    return ap.parse_args(argv)


def main(argv=None) -> int:
    global _VIEW_CLIENT, _VIEW_HUD, _STOP_AT
    args = parse_args(argv)
    if int(getattr(args, "workers", 1) or 0) <= 0:
        args.workers = max(1, os.cpu_count() or 1)
    if args.vision_model:
        os.environ["SWARM_VISION_MODEL"] = str(args.vision_model)
    models_dir = Path(args.models_dir)
    cycle_dir = models_dir / "cycle"
    cycle_dir.mkdir(parents=True, exist_ok=True)
    state_path = cycle_dir / "cycle_state.json"
    history_path = cycle_dir / "cycle_history.csv"
    scenarios = list(SCENARIOS)
    if str(args.scenarios or "all").strip().lower() != "all":
        wanted = [x.strip() for x in str(args.scenarios).split(",")
                  if x.strip()]
        known = {s.key for s in scenarios}
        bad = [x for x in wanted if x not in known]
        if bad:
            raise SystemExit(f"unknown scenarios: {bad}; known: {sorted(known)}")
        scenarios = [s for s in scenarios if s.key in set(wanted)]
        print(f"[cycle] scenario filter: {[s.key for s in scenarios]}",
              flush=True)
    ckpt_paths = {s.key: cycle_dir / f"checkpoint_{s.key}.npz"
                  for s in scenarios}

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    show_client: Optional[int] = None
    hud: Optional[ShowHud] = None
    if args.show:
        try:
            show_client = p.connect(
                p.GUI,
                options="--width=960 --height=540 "
                        "--disable-default-mouse-picking")
        except Exception:
            try:
                show_client = p.connect(p.GUI)
            except Exception:
                show_client = -1
        if show_client is None or show_client < 0:
            print("[cycle] PyBullet GUI unavailable; running headless",
                  flush=True)
            show_client = None
        else:
            _VIEW_CLIENT = show_client
            hud = ShowHud(show_client, fpv_wall=not args.no_fpv_wall)
            _VIEW_HUD = hud
            if args.no_fpv_wall:
                print(f"[cycle] training viewer window opened (pid "
                      f"{os.getpid()}): 3D scene (FPV wall disabled); close "
                      f"the window to stop safely", flush=True)
            else:
                print(f"[cycle] training viewer windows opened (pid "
                      f"{os.getpid()}): 3D scene + SWARM TRAIN VIEWER FPV "
                      f"wall; close either window to stop safely", flush=True)

    if args.fresh:
        for pth in [state_path, history_path, *ckpt_paths.values()]:
            try:
                if pth.exists():
                    pth.unlink()
            except Exception:
                pass
        for pth in cycle_dir.glob("policy_*.npz"):
            try:
                pth.unlink()
            except Exception:
                pass
        print("[cycle] --fresh: previous cycle state, history and "
              "checkpoints removed", flush=True)

    _repair_history(history_path)
    _migrate_history(history_path)

    if args.vision_model and Path(args.vision_model).exists():
        if load_white_flag_classifier(args.vision_model):
            print(f"[cycle] white-flag MLP loaded: {args.vision_model}", flush=True)
    swarm_cfg = (SwarmConfig.load(args.swarm_model)
                 if args.swarm_model and Path(args.swarm_model).exists()
                 else SwarmConfig())
    base_policies = {
        "guided": load_base_policy(models_dir, "guided"),
        "autonomous": load_base_policy(models_dir, "autonomous"),
    }

    locations = list(LOCATIONS)
    if args.location:
        wanted = str(args.location).split(":", 1)[0]
        locations = [c for c in LOCATIONS
                     if c["name"] == args.location or c["scene"] == wanted]
        if not locations:
            print(f"[cycle] unknown location '{args.location}'; known: "
                  f"{[c['name'] for c in LOCATIONS]}", flush=True)
            return 2
    stop_at_epoch: Optional[float] = None
    if args.until:
        try:
            hh, mm = (int(v) for v in str(args.until).split(":", 1))
            now_dt = time.time()
            lt = time.localtime(now_dt)
            target_epoch = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday,
                                        hh, mm, 0, lt.tm_wday, lt.tm_yday, -1))
            if target_epoch <= now_dt:
                target_epoch += 86400.0
            stop_at_epoch = float(target_epoch)
            _STOP_AT = stop_at_epoch
            print(f"[cycle] deadline: stop at {args.until} "
                  f"({time.strftime('%Y-%m-%d %H:%M', time.localtime(stop_at_epoch))})",
                  flush=True)
        except Exception:
            print(f"[cycle] invalid --until '{args.until}' (expected HH:MM)",
                  flush=True)
            return 2

    state = load_state(state_path)
    scenario_idx = int(state.get("scenario_idx", 0)) % len(scenarios)
    if args.location:
        location_idx = 0
        location_start_epoch = time.time()
    else:
        location_idx = int(state.get("location_idx", 0)) % len(locations)
        location_start_epoch = float(state.get("location_start_epoch", time.time()))
    total_steps = int(state.get("total_steps", 0))
    session_started = float(state.get("session_started_epoch", time.time()))
    victory_kinds = {"combat", "pvo_swarm", "solo_pvo"}
    victory_targets = {s.key for s in scenarios
                       if (s.kind or "combat") in victory_kinds}
    victorious: set = set()
    if args.stop_on_victory and victory_targets:
        print(f"[cycle] victory targets (must win in THIS run): "
              f"{sorted(victory_targets)}", flush=True)
    now = time.time()
    if (not args.location and args.location_seconds > 0 and
            now - location_start_epoch >= args.location_seconds):
        blocks = int((now - location_start_epoch) // args.location_seconds)
        location_idx = (location_idx + blocks) % len(locations)
        location_start_epoch += blocks * args.location_seconds
    if state:
        print(f"[cycle] RESUMING: step={total_steps} "
              f"scenario={scenarios[scenario_idx].key} "
              f"location={locations[location_idx]['name']} "
              f"(next location change in "
              f"{max(0.0, location_start_epoch + args.location_seconds - now):.0f}s)",
              flush=True)
    else:
        print(f"[cycle] starting new all-scenario training cycle: "
              f"scenarios={[s.key for s in scenarios]} "
              f"locations={[c['name'] for c in locations]} "
              f"location_seconds={args.location_seconds:.0f}", flush=True)

    def save_state(status: str = "running") -> None:
        save_json_atomic(state_path, {
            "scenario_idx": scenario_idx,
            "location_idx": location_idx,
            "location_start_epoch": location_start_epoch,
            "total_steps": total_steps,
            "session_started_epoch": session_started,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": status,
            "pid": os.getpid(),
            "scenario": scenarios[scenario_idx].key,
            "location": locations[location_idx]["name"],
            "single_location": bool(args.location),
            "stop_at_epoch": stop_at_epoch,
        })

    def elapsed() -> float:
        return time.time() - session_started

    def hud_footer() -> str:
        if args.location_seconds > 0:
            left = max(0.0, location_start_epoch + args.location_seconds
                       - time.time())
            timer = f"next location in {int(left) // 60:02d}:{int(left) % 60:02d}"
        else:
            timer = "location rotation off"
        return (f"step {total_steps + 1} | scenario {scenario_idx + 1}/"
                f"{len(scenarios)} | location {location_idx + 1}/"
                f"{len(locations)} | {timer} | elapsed {elapsed():.0f}s")

    save_state("started")
    exited_cleanly = False
    try:
        while not stop_requested():
            now = time.time()
            if stop_at_epoch is not None and now >= stop_at_epoch:
                print(f"[cycle] --until {args.until} reached: stopping cleanly",
                      flush=True)
                break
            if (not args.location and args.location_seconds > 0 and
                    now - location_start_epoch >= args.location_seconds):
                blocks = int((now - location_start_epoch) // args.location_seconds)
                location_idx = (location_idx + blocks) % len(locations)
                location_start_epoch += blocks * args.location_seconds
                print(f"[cycle] LOCATION ROTATED ({args.location_seconds:.0f}s "
                      f"block) -> {locations[location_idx]['name']} "
                      f"(scene={locations[location_idx]['scene']})", flush=True)
                save_state()
            spec = scenarios[scenario_idx]
            cond = locations[location_idx]
            print(f"[cycle] step={total_steps + 1} scenario={spec.key} "
                  f"regime={spec.regime} location={cond['name']} "
                  f"...", flush=True)
            footer = hud_footer()
            if spec.regime == "pvo":
                result = run_pvo_stage(spec, cond, args, elapsed, models_dir,
                                       client=show_client, hud=hud,
                                       hud_footer=footer)
            elif spec.kind == "mag_train":
                result = run_mag_stage(spec, cond, args, elapsed, models_dir,
                                       client=show_client, hud=hud,
                                       hud_footer=footer)
            else:
                profile = spec.policy_profile or "combat"
                ckpt = load_scenario_checkpoint(
                    ckpt_paths[spec.key], profile)
                if ckpt is None:
                    if profile == "combat":
                        base = base_policies.get(
                            spec.regime, base_policies["guided"])
                    else:
                        base = load_base_policy(
                            models_dir, spec.regime, profile)
                    sigma = default_profile_sigma(profile)
                    ckpt = {
                        "mean": base.copy(), "sigma": sigma, "generation": 0,
                        "best_reward": -1e18, "best_weights": base.copy(),
                        "policy_weights": base.copy(),
                        "policy_val_reward": -1e18,
                    }
                    print(f"[cycle] {spec.key}: new training state "
                          f"(profile={profile}, starting from base policy)",
                          flush=True)
                else:
                    print(f"[cycle] {spec.key}: resuming generation "
                          f"{ckpt['generation']} from checkpoint "
                          f"(profile={profile})", flush=True)
                result = train_generation(spec, cond, ckpt, args, swarm_cfg,
                                          scenario_idx, models_dir, elapsed,
                                          client=show_client, hud=hud,
                                          hud_footer=footer)
            if result is None:
                print("[cycle] interrupted mid-step; completed previous "
                      "generations are already saved", flush=True)
                break
            result["row"]["step"] = total_steps + 1
            append_history(history_path, result["row"])
            if int(result["row"].get("victory", 0) or 0) == 1:
                victorious.add(spec.key)
                print(f"[cycle] VICTORY recorded for {spec.key} "
                      f"({len(victorious & victory_targets)}/"
                      f"{len(victory_targets)})", flush=True)
            if (args.stop_on_victory and victory_targets and
                    victory_targets <= victorious):
                print("[cycle] ALL VICTORY TARGETS ACHIEVED — stopping cleanly",
                      flush=True)
                break
            # Viewer: replay the final result of this generation (selected
            # policy) so the accepted/kept outcome is visible on screen.
            if (show_client is not None and
                    spec.regime not in ("pvo", "mag")):
                accepted = bool(result["row"]["accepted"])
                gen = int(result["row"]["generation"])
                val_cond = dict(cond)
                val_cond["seed"] = int(cond["seed"]) + 777
                ctx = {
                    "title": (f"FINAL RESULT | {spec.key} | {cond['name']} | "
                              f"gen {gen} | "
                              f"{'ACCEPTED (new policy)' if accepted else 'KEPT previous policy'}"),
                    "line3": (f"train best {result['row']['train_best']:+.1f} | "
                              f"mean {result['row']['train_mean']:+.1f} | "
                              f"val new {result['row']['val_candidate']:+.1f} "
                              f"vs cur {result['row']['val_current']:+.1f} | "
                              f"hits {result['row']['intercepted']} "
                              f"breach {result['row']['breaches']} "
                              f"flags {result['row']['flags']}"),
                    "line4": hud_footer(),
                }
                run_scenario_episode(
                    spec, result["policy_weights"], val_cond, swarm_cfg,
                    duration=args.episode_seconds, drones=args.drones,
                    seed_offset=0, client=show_client, hud=hud, hud_ctx=ctx,
                    stop_check=stop_requested)
                time.sleep(0.8)
            elif (show_client is not None and spec.regime == "pvo" and
                  result.get("policy_weights") is not None):
                accepted = bool(result["row"]["accepted"])
                gen = int(result["row"]["generation"])
                dur = float(result["row"].get("episode_seconds") or 12.0)
                ctx = {
                    "title": (f"FINAL RESULT | pvo | {cond['name']} | "
                              f"gen {gen} | "
                              f"{'ACCEPTED (new tuning)' if accepted else 'KEPT previous tuning'}"),
                    "line3": (f"train best {result['row']['train_best']:+.1f} | "
                              f"mean {result['row']['train_mean']:+.1f} | "
                              f"val new {result['row']['val_candidate']:+.1f} "
                              f"vs cur {result['row']['val_current']:+.1f} | "
                              f"int {result['row']['pvo_intercepts']} "
                              f"impact {result['row']['pvo_impacts']}"),
                    "line4": hud_footer(),
                }
                run_pvo_episode(
                    cond, args.pvo_enemies, duration=dur, seed_offset=0,
                    tuning=result["policy_weights"], stop_check=stop_requested,
                    client=show_client, hud=hud, hud_ctx=ctx,
                    drones=args.drones)
                time.sleep(0.8)
            total_steps += 1
            scenario_idx = (scenario_idx + 1) % len(scenarios)
            save_state()
            if args.max_steps and total_steps >= args.max_steps:
                print(f"[cycle] --max-steps {args.max_steps} reached", flush=True)
                break
            if stop_at_epoch is not None and time.time() >= stop_at_epoch:
                print(f"[cycle] --until {args.until} reached: stopping cleanly",
                      flush=True)
                break
        exited_cleanly = True
    except KeyboardInterrupt:
        exited_cleanly = True
        print("[cycle] KeyboardInterrupt: state saved, exiting", flush=True)
    finally:
        _shutdown_pool()
        save_state("stopped" if not exited_cleanly or stop_requested() else "finished")
        print(f"[cycle] stopped at step {total_steps}; artifacts: "
              f"{cycle_dir} (history={history_path.name})", flush=True)
        if hud is not None:
            try:
                hud.wall.close()
            except Exception:
                pass
            _VIEW_HUD = None
        if show_client is not None:
            try:
                p.disconnect(physicsClientId=show_client)
            except Exception:
                pass
            _VIEW_CLIENT = None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
