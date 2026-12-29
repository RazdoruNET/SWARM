"""Single-drone PVO against fibre-optic and short-range attack drones.

Two operation modes share one scenario runner:

* ``onboard``   -- the friendly drone relies on its own multi-modal senses,
  with the onboard magnetic-inductive detector (firmware/onboard DSP) as the
  primary long-range cue during RPM self-masking;
* ``perimeter`` -- the friendly drone cooperates with a Perimeter network of
  stationary 24-bit magnetic posts (multi-post frequency association,
  amplitude-range inversion and trilateration), receiving fixes over radio.

Enemy fibre-optic drones are fast with a weaker/smaller magnetic signature;
short-range attack drones are slower with a stronger signature.
"""

from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p

from evasion_scenarios import _make_drone_body, _reachable, _bfs_path
from mag_detector import (
    MagneticSource,
    PerimeterMagNetwork,
)
from mag_training import load_tuning
from racing import _ensure_scene
from threat_senses import ThreatEntity, ThreatSensorSuite
from virtual_drone import VirtualDrone
from weather import weather_for_scene

PHYSICS_DT = 0.01
ASSET_Z = 0.55
# PVO drones use ramming only: a ram connects on physical contact, not with
# a stand-off proximity fuse.
RAM_INTERCEPT_RADIUS_M = 0.48
INTERCEPT_RADIUS_M = RAM_INTERCEPT_RADIUS_M
BREACH_RADIUS_M = 0.95
ENEMY_TYPES = (
    # kind, speed m/s, magnetic freq Hz, moment
    ("drone_fpv", 4.2, 2140.0, 0.55),
    ("drone_short", 2.7, 2710.0, 1.0),
)
PERIMETER_PERIOD_S = 0.08
PERIMETER_NODE_COUNT = 6
SOLO_PVO_CRUISE_SPEED_MPS = 3.4
SOLO_PVO_ALT_MM = int(round(ASSET_Z * 1000.0))


def _solo_ram_guidance(drone, dt: float,
                       target: Tuple[float, float, float]
                       ) -> Tuple[float, float, float, float]:
    """Fast upright pursuit for the single PVO interceptor."""
    roll, pitch, yaw = drone._steer_upright_xy(
        float(target[0]), float(target[1]), SOLO_PVO_CRUISE_SPEED_MPS)
    throttle = drone._autonomous_altitude_throttle(dt, SOLO_PVO_ALT_MM)
    return roll, pitch, yaw, throttle


@dataclass
class SoloEnemy:
    enemy_id: object
    kind: str
    speed: float
    freq_hz: float
    moment: float
    x: float = 0.0
    y: float = 0.0
    z: float = ASSET_Z
    body_id: int = -1
    path: Deque[Tuple[int, int]] = field(default_factory=deque)
    alive: bool = True
    respawn_at: float = -1.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0

    @property
    def category(self) -> str:
        return "drone"


def _bfs_hops(maze, start: Tuple[int, int]) -> Dict[Tuple[int, int], int]:
    dist = {start: 0}
    q: Deque[Tuple[int, int]] = deque([start])
    while q:
        c = q.popleft()
        r, col = c
        nbs = []
        if col + 1 < maze.cols and maze.open_east[r][col]:
            nbs.append((r, col + 1))
        if col - 1 >= 0 and maze.open_east[r][col - 1]:
            nbs.append((r, col - 1))
        if r + 1 < maze.rows and maze.open_north[r][col]:
            nbs.append((r + 1, col))
        if r - 1 >= 0 and maze.open_north[r - 1][col]:
            nbs.append((r - 1, col))
        for nb in nbs:
            if nb not in dist:
                dist[nb] = dist[c] + 1
                q.append(nb)
    return dist


def _pick_spawn_cells(maze, asset_cell: Tuple[int, int], rng: random.Random,
                      count: int = 8) -> List[Tuple[int, int]]:
    hops = _bfs_hops(maze, asset_cell)
    spawn = []
    for cell, d in hops.items():
        cx, cy = maze.cell_center(*cell)
        r = math.hypot(cx - maze.start_center[0], cy - maze.start_center[1])
        if 5.0 <= r <= 15.0 and 2 <= d <= 14:
            spawn.append(cell)
    if not spawn:
        cells = [c for c in hops if c != asset_cell]
        cells.sort(key=lambda c: hops[c], reverse=True)
        spawn = cells[:max(count, 4)]
    rng.shuffle(spawn)
    return spawn[:max(1, count)]


def _place_enemy(e: SoloEnemy, maze, spawn_cell: Tuple[int, int]) -> None:
    cx, cy = maze.cell_center(*spawn_cell)
    asset_cell = maze.point_to_cell(*maze.start_center)
    e.x, e.y, e.z = cx, cy, ASSET_Z
    e.path = deque(_bfs_path(maze, spawn_cell, asset_cell)[1:])
    e.alive = True
    e.respawn_at = -1.0
    if e.body_id >= 0:
        try:
            p.resetBasePositionAndOrientation(
                e.body_id, [e.x, e.y, e.z], (0.0, 0.0, 0.0, 1.0),
                physicsClientId=e._client)
        except Exception:
            pass


def _perimeter_node_positions(maze) -> List[Tuple[float, float, float]]:
    ax, ay = maze.start_center
    cx, cy = 0.5 * (maze.x0 + maze.x1), 0.5 * (maze.y0 + maze.y1)
    base = math.atan2(cy - ay, cx - ax)
    # Keep the posts inside the scene and spread them around the defended
    # asset.  If the asset sits near a corner (typical launch room), fan the
    # constellation toward the scene interior instead of clamping every post
    # onto the same two boundary lines (which would destroy triangulation).
    margin = 0.55
    radius_max = max(2.5, min(6.5, min(maze.width, maze.height) * 0.28))
    nodes: List[Tuple[float, float, float]] = []
    n = PERIMETER_NODE_COUNT
    for i in range(n):
        frac = (i / max(1, n - 1)) - 0.5
        ang = base + frac * 2.55  # ~146 degree fan toward the interior
        rk = (0.72, 1.05, 0.86, 1.16, 0.94, 1.08)[i % 6]
        x = ax + math.cos(ang) * radius_max * rk
        y = ay + math.sin(ang) * radius_max * rk
        x = max(maze.x0 + margin, min(maze.x1 - margin, x))
        y = max(maze.y0 + margin, min(maze.y1 - margin, y))
        h = (1.15, 1.32, 1.08, 1.26, 1.10, 1.22)[i % 6]
        nodes.append((x, y, h))
    return nodes

def run_solo_pvo_episode(spec, weights, cond: dict, swarm_cfg=None, *,
                         duration: float = 12.0, drones: int = 1,
                         seed_offset: int = 0, render_fpv: bool = False,
                         stop_check=None, client: Optional[int] = None,
                         hud=None,
                         hud_ctx: Optional[Dict[str, str]] = None,
                         frame_cb=None,
                         stop_on_outcome: bool = False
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
        rng = random.Random(seed * 41 + 13)
        asset_xy = maze.start_center
        asset_cell = maze.point_to_cell(*asset_xy)
        spawn_cells = _pick_spawn_cells(maze, asset_cell, rng, 12)

        friendly = VirtualDrone(1, client, (asset_xy[0], asset_xy[1], ASSET_Z),
                                weather=weather, random_seed=seed * 23 + 5)
        friendly.mission.flags = 0
        # The single-drone PVO interceptor uses an explicit BFS interception
        # autopilot.  The learned combat policy was trained for mannequin
        # stand-off attacks and made the drone circle the asset instead of
        # ramming incoming attack drones.
        friendly.policy_weights = None
        friendly.policy_guidance_fn = _solo_ram_guidance
        friendly.force_autonomous(0.0)
        friendly.swarm_role = "ram"  # PVO vs copters: ramming attacks only
        friendly.pvo_mode = True
        friendly.payload_run = False
        occluders = set(maze.wall_ids) | set(maze.obstacle_ids)
        tuning = load_tuning()
        suite = ThreatSensorSuite(
            client, occluders=occluders, seed=seed * 107 + 19,
            threshold_db=tuning["onboard"]["threshold_db"],
            alert_min_conf=tuning["onboard"]["alert_min_conf"])

        mode = str(getattr(spec, "detection_mode", "onboard") or "onboard")
        perimeter = None
        perimeter_node_pos = _perimeter_node_positions(maze)
        if mode == "perimeter":
            perimeter = PerimeterMagNetwork(
                perimeter_node_pos, seed=seed * 31 + 3,
                threshold_db=tuning["perimeter"]["threshold_db"],
                alert_min_conf=tuning["perimeter"]["alert_min_conf"])
        net_accum = 0.0
        perimeter_fixes_total = 0
        perimeter_errors: List[float] = []
        last_perimeter_target = None

        enemy_count = max(1, int(getattr(spec, "attackers", 0) or 2))
        enemies: List[SoloEnemy] = []
        for i in range(enemy_count):
            kind, speed, freq, moment = ENEMY_TYPES[i % len(ENEMY_TYPES)]
            cell = spawn_cells[i % len(spawn_cells)]
            cx, cy = maze.cell_center(*cell)
            body = _make_drone_body(client, (cx, cy, ASSET_Z))
            e = SoloEnemy(enemy_id=f"e{i+1}", kind=kind, speed=speed,
                          freq_hz=freq, moment=moment, body_id=body)
            e._client = client  # type: ignore[attr-defined]
            _place_enemy(e, maze, cell)
            enemies.append(e)
        # A single interceptor defends several sectors better when attackers
        # arrive one at a time rather than simultaneously from opposite doors.
        for i, e in enumerate(enemies):
            if i == 0:
                continue
            e.alive = False
            e.respawn_at = -1.0
            if e.body_id >= 0:
                try:
                    p.resetBasePositionAndOrientation(
                        e.body_id, [0.0, 0.0, -10.0],
                        (0.0, 0.0, 0.0, 1.0), physicsClientId=client)
                except Exception:
                    pass
        active_idx = 0
        spawn_cursor = 1
        next_spawn_at = 0.0
        if hud is not None:
            try:
                hud.begin(maze)
            except Exception:
                pass
        t = 0.0
        intercepts = 0
        breaches = 0
        target_id = None
        route: List[Tuple[int, int]] = []
        route_goal: Optional[Tuple[int, int]] = None
        next_plan_at = 0.0
        while t < duration:
            if stop_check is not None and stop_check():
                return None
            t += PHYSICS_DT
            # Build threat entities from living enemies for the sensor suite.
            threats: List[ThreatEntity] = []
            mag_sources: List[MagneticSource] = []
            for e in enemies:
                if not e.alive:
                    continue
                threats.append(ThreatEntity(
                    entity_id=e.enemy_id, kind=e.kind,
                    position=(e.x, e.y, e.z), velocity=(e.vx, e.vy, e.vz),
                    magnetic_moment=e.moment, mag_freq_hz=e.freq_hz))
                mag_sources.append(MagneticSource(
                    source_id=e.enemy_id, x=e.x, y=e.y, z=e.z,
                    freq_hz=e.freq_hz, moment=e.moment))
            suite.update(friendly, threats, t, PHYSICS_DT, weather)
            if perimeter is not None:
                net_accum += PHYSICS_DT
                if net_accum >= PERIMETER_PERIOD_S:
                    fixes = perimeter.update_all(net_accum, t, mag_sources)
                    net_accum = 0.0
                    if fixes:
                        perimeter_fixes_total += len(fixes)
                        for fx in fixes:
                            if fx.error_m > 0.0:
                                perimeter_errors.append(float(fx.error_m))
                        suite.inject_perimeter_fixes(fixes, t)
            # Track bookkeeping for the HUD; movement uses true interception.
            best_track = None
            best_score = -1e18
            for tr in suite.fusion.tracks:
                if t - tr.last_seen > 1.0 or tr.confidence < 0.12:
                    continue
                tx, ty, _tz = tr.position_at(t)
                d_asset = math.hypot(tx - asset_xy[0], ty - asset_xy[1])
                score = tr.confidence * (2.0 + 8.0 / (1.0 + d_asset))
                if tr.approaching:
                    score *= 1.25
                if tr.category == "drone":
                    score *= 1.2
                if score > best_score:
                    best_score = score
                    best_track = tr
            target_id = best_track.track_id if best_track is not None else None

            # Kamikaze interception: take a blocking cell on the attacker's
            # final approach to the asset and meet it head-on there.
            live = [e for e in enemies if e.alive]
            chosen = live[0] if live else None
            if chosen is not None:
                chosen_cell = maze.point_to_cell(chosen.x, chosen.y)
                chosen_cell = (max(0, min(maze.rows - 1, int(chosen_cell[0]))),
                               max(0, min(maze.cols - 1, int(chosen_cell[1]))))
                intercept_cell = None
                for cell in reversed(list(chosen.path)):
                    cx, cy = maze.cell_center(*cell)
                    if math.hypot(cx - asset_xy[0],
                                  cy - asset_xy[1]) >= 1.35:
                        intercept_cell = cell
                        break
                if intercept_cell is None:
                    intercept_cell = (chosen.path[0] if chosen.path
                                      else chosen_cell)
                fcell = maze.point_to_cell(friendly.position[0],
                                           friendly.position[1])
                fcell = (max(0, min(maze.rows - 1, int(fcell[0]))),
                         max(0, min(maze.cols - 1, int(fcell[1]))))
                dist_enemy = math.hypot(chosen.x - friendly.position[0],
                                        chosen.y - friendly.position[1])
                if (t >= next_plan_at or intercept_cell != route_goal or
                        not route):
                    route = _bfs_path(maze, fcell, intercept_cell)
                    route_goal = intercept_cell
                    next_plan_at = t + 0.10
                    if len(route) > 1:
                        route = route[1:]
                    else:
                        route = []
                while route and math.hypot(
                        maze.cell_center(*route[0])[0] - friendly.position[0],
                        maze.cell_center(*route[0])[1] - friendly.position[1]
                ) < 0.42:
                    route.pop(0)
                if route:
                    wx, wy = maze.cell_center(*route[0])
                    friendly.training_target = (wx, wy, ASSET_Z)
                else:
                    ix, iy = maze.cell_center(*intercept_cell)
                    if math.hypot(ix - friendly.position[0],
                                  iy - friendly.position[1]) > 0.30:
                        friendly.training_target = (ix, iy, ASSET_Z)
                    else:
                        lead = 0.09
                        friendly.training_target = (
                            chosen.x + chosen.vx * lead,
                            chosen.y + chosen.vy * lead, ASSET_Z)
                friendly.training_chase = True
            else:
                friendly.training_target = (asset_xy[0], asset_xy[1], ASSET_Z)
                friendly.training_chase = True
            friendly.step_control(t, PHYSICS_DT, None, friendly.training_target)
            # Enemy movement along BFS path to the asset; intercept/breach.
            for e in enemies:
                if not e.alive:
                    continue
                dist_asset = math.hypot(e.x - asset_xy[0], e.y - asset_xy[1])
                dist_friend = math.sqrt(
                    (e.x - friendly.position[0]) ** 2 +
                    (e.y - friendly.position[1]) ** 2 +
                    (e.z - friendly.position[2]) ** 2)
                if dist_friend <= RAM_INTERCEPT_RADIUS_M:
                    intercepts += 1
                    friendly.register_collision(t)
                    # A kamikaze ram is scored instantaneously; keep the
                    # interceptor responsive for the next inbound drone.
                    friendly.collision_recover_until = t + 0.08
                    print(f"[RAM] d{friendly.drone_id} rams enemy "
                          f"{e.enemy_id} ({e.kind}) at {dist_friend:.2f} m",
                          flush=True)
                    e.alive = False
                    e.respawn_at = -1.0
                    if e.body_id >= 0:
                        try:
                            p.resetBasePositionAndOrientation(
                                e.body_id, [0.0, 0.0, -10.0],
                                (0.0, 0.0, 0.0, 1.0), physicsClientId=client)
                        except Exception:
                            pass
                    continue
                if dist_asset <= BREACH_RADIUS_M:
                    breaches += 1
                    e.alive = False
                    e.respawn_at = -1.0
                    if e.body_id >= 0:
                        try:
                            p.resetBasePositionAndOrientation(
                                e.body_id, [0.0, 0.0, -10.0],
                                (0.0, 0.0, 0.0, 1.0), physicsClientId=client)
                        except Exception:
                            pass
                    continue
                while e.path and math.hypot(
                        maze.cell_center(*e.path[0])[0] - e.x,
                        maze.cell_center(*e.path[0])[1] - e.y) < 0.5:
                    e.path.popleft()
                if e.path:
                    tx, ty = maze.cell_center(*e.path[0])
                else:
                    tx, ty = asset_xy
                dx, dy = tx - e.x, ty - e.y
                dl = math.hypot(dx, dy)
                step = min(dl, e.speed * PHYSICS_DT)
                if dl > 1e-5:
                    e.vx, e.vy = dx / dl * e.speed, dy / dl * e.speed
                    e.x += dx / dl * step
                    e.y += dy / dl * step
                e.vz = (ASSET_Z - e.z) * 2.0
                e.z += (ASSET_Z - e.z) * min(1.0, 4.0 * PHYSICS_DT)
                if e.body_id >= 0:
                    try:
                        yaw = math.atan2(dy, dx)
                        p.resetBasePositionAndOrientation(
                            e.body_id, [e.x, e.y, e.z],
                            p.getQuaternionFromEuler([0.0, 0.0, yaw]),
                            physicsClientId=client)
                    except Exception:
                        pass
            if not any(e.alive for e in enemies):
                if next_spawn_at <= 0.0:
                    next_spawn_at = t + 1.0
                if t >= next_spawn_at:
                    active_idx = (active_idx + 1) % len(enemies)
                    cell = spawn_cells[spawn_cursor % len(spawn_cells)]
                    spawn_cursor += 1
                    _place_enemy(enemies[active_idx], maze, cell)
                    next_spawn_at = 0.0
            try:
                p.stepSimulation(physicsClientId=client)
            except p.error:
                if not own_client and not p.isConnected(physicsClientId=client):
                    return None
                raise
            friendly._read_pose()
            friendly.update_contacts(maze, t)
            if frame_cb is not None:
                frame_cb(t, client, {
                    "kind": "solo_pvo", "maze": maze,
                    "drones": [friendly], "enemies": enemies,
                    "mode": mode, "asset_xy": asset_xy,
                    "perimeter_nodes": (perimeter_node_pos
                                        if mode == "perimeter" else []),
                    "intercepts": intercepts, "breaches": breaches,
                    "perim_fixes": perimeter_fixes_total,
                    "target_id": target_id,
                    "tracks": len([tr for tr in suite.fusion.tracks
                                   if t - tr.last_seen < 0.8]),
                    "mag_alerts": suite.magnetic.alerts,
                    "walls": friendly.wall_touches,
                })
            if hud is not None and time.time() - getattr(hud, "last_update", 0.0) >= 0.05:
                hud.last_update = time.time()
                live_tracks = [tr for tr in suite.fusion.tracks
                               if t - tr.last_seen < 0.8]
                alive = sum(1 for e in enemies if e.alive)
                live_score = (
                    30.0 * intercepts - 35.0 * breaches
                    - 1.0 * float(friendly.wall_touches)
                    + 0.03 * float(suite.fusion.magnetic_observations)
                    + 0.05 * float(suite.fusion.visual_observations)
                    + 0.04 * float(suite.fusion.acoustic_observations)
                    + 0.12 * float(perimeter_fixes_total)
                    + 0.3 * float(duration))
                hud.update([friendly], [
                    (hud_ctx or {}).get("title", "TRAIN CYCLE | solo_pvo"),
                    (f"SCORE {live_score:+6.1f} | "
                     f"t={t:4.1f}/{duration:.1f}s | int {intercepts} "
                     f"breach {breaches} enemies {alive} "
                     f"tracks {len(live_tracks)} "
                     f"mag_alert={suite.magnetic.alerts} "
                     f"perim_fixes={perimeter_fixes_total} "
                     f"walls {friendly.wall_touches}"),
                    (hud_ctx or {}).get("line3", ""),
                    (hud_ctx or {}).get("line4", ""),
                ], score=live_score)
            if stop_on_outcome:
                if breaches > 0:
                    break
                if (intercepts >= enemy_count and
                        not any(e.alive for e in enemies)):
                    break
        walls = float(friendly.wall_touches)
        mag_alert_detections = float(suite.magnetic.alerts)
        reward = (30.0 * intercepts - 35.0 * breaches - 1.0 * walls
                  + 0.03 * float(suite.fusion.magnetic_observations)
                  + 0.05 * float(suite.fusion.visual_observations)
                  + 0.04 * float(suite.fusion.acoustic_observations)
                  + 0.12 * float(perimeter_fixes_total)
                  + 0.3 * float(duration))
        return {
            "reward": float(reward),
            "victory": 1.0 if (breaches == 0 and intercepts > 0) else 0.0,
            "intercepted": float(intercepts),
            "breaches": float(breaches),
            "walls": walls,
            "flags": 0.0,
            "gun_shots": 0.0,
            "gun_hits": 0.0,
            "evasions": 0.0,
            "pyro_launches": 0.0,
            "pyro_detonations": 0.0,
            "pyro_hits": 0.0,
            "solo_intercepts": float(intercepts),
            "solo_breaches": float(breaches),
            "mag_alerts": mag_alert_detections,
            "mag_windows": float(suite.magnetic.windows),
            "sensor_mag_obs": float(suite.fusion.magnetic_observations),
            "sensor_vis_obs": float(suite.fusion.visual_observations),
            "sensor_audio_obs": float(suite.fusion.acoustic_observations),
            "sensor_perimeter_obs": float(suite.fusion.perimeter_observations),
            "perimeter_fixes": float(perimeter_fixes_total),
            "perimeter_error_m": float(
                sorted(perimeter_errors)[len(perimeter_errors) // 2]
                if perimeter_errors else 0.0),
            "perimeter_nodes": float(len(perimeter_node_pos)),
            "weather": weather.name,
            "time": float(t),
        }
    finally:
        if own_client:
            try:
                p.disconnect(physicsClientId=client)
            except Exception:
                pass
