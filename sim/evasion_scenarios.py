"""Evasion training scenarios using every available sense of the unit.

1. ``run_evasion_drone_episode`` -- enemy fibre-optic (fast, weaker magnetic
   signature) and short-range attack drones chase one friendly drone.  The
   friendly unit fuses onboard magnetic-inductive detector, FPV vision and
   acoustic hearing, then the CEM-trained evasion policy dodges.
2. ``run_evasion_melee_episode`` -- human attackers attack with sticks,
   clubs, pipes, stones/bricks, fists and legs.  The unit sees/hears the
   attacker and learns to dodge melee swings, kicks, punches and thrown
   projectiles (visual + acoustic + proximity/ToF).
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

from evasion_policy import (
    EVASION_SHAPE,
    default_evasion_weights,
    evasion_apply,
    evasion_features,
)
from protocol import SWARM_TOF_DOWN, SWARM_TOF_NONE
from mag_training import load_tuning
from racing import _ensure_scene
from threat_senses import (
    ThreatEntity,
    ThreatSensorSuite,
)
from virtual_drone import VirtualDrone
from weather import CALM, weather_for_scene

PHYSICS_DT = 0.01
FRIENDLY_START_Z = 0.55
ALT_CAP_INDOOR_MM = 1750.0
ALT_CAP_OUTDOOR_MM = 2400.0
ATTACK_DRONE_HIT_R = 0.44
ATTACK_DRONE_RUN_S = 4.8
ATTACK_DRONE_STRIKE_SPEED_MPS = 0.35
MELEE_STRIKE_RADIUS_M = 0.55
MELEE_STRIKE_SPEED_MPS = 0.40
MELEE_STRIKE_COOLDOWN_S = 1.2
MELEE_STRIKE_PUSH_M = 0.45
MELEE_TYPES = ("stick", "club", "pipe", "fist", "leg")
PROJECTILE_TYPES = ("stone", "brick")
ALL_ATTACK_TYPES = MELEE_TYPES + PROJECTILE_TYPES
MELEE_REACH = {
    "stick": 1.95, "club": 1.65, "pipe": 1.75,
    "fist": 0.88, "leg": 0.98,
}
MELEE_ZONE = {
    "stick": (0.25, 2.10), "club": (0.25, 1.95), "pipe": (0.25, 2.00),
    "fist": (0.65, 1.65), "leg": (0.12, 1.15),
}
MELEE_WINDUP = {
    "stick": 0.42, "club": 0.46, "pipe": 0.44,
    "fist": 0.28, "leg": 0.34,
}


def _clamp_cell(maze, cell: Tuple[int, int]) -> Tuple[int, int]:
    r, c = cell
    return (max(0, min(maze.rows - 1, int(r))),
            max(0, min(maze.cols - 1, int(c))))


def _cell_neighbors(maze, cell: Tuple[int, int]) -> List[Tuple[int, int]]:
    r, c = _clamp_cell(maze, cell)
    out: List[Tuple[int, int]] = []
    if c + 1 < maze.cols and maze.open_east[r][c]:
        out.append((r, c + 1))
    if c - 1 >= 0 and maze.open_east[r][c - 1]:
        out.append((r, c - 1))
    if r + 1 < maze.rows and maze.open_north[r][c]:
        out.append((r + 1, c))
    if r - 1 >= 0 and maze.open_north[r - 1][c]:
        out.append((r - 1, c))
    return out


def _reachable(maze, start: Tuple[int, int]) -> List[Tuple[int, int]]:
    seen = {start}
    q: Deque[Tuple[int, int]] = deque([start])
    while q:
        c = q.popleft()
        for nb in _cell_neighbors(maze, c):
            if nb not in seen:
                seen.add(nb)
                q.append(nb)
    return list(seen)


def _bfs_path(maze, start: Tuple[int, int], goal: Tuple[int, int]
              ) -> List[Tuple[int, int]]:
    start = _clamp_cell(maze, start)
    goal = _clamp_cell(maze, goal)
    if start == goal:
        return [start]
    prev = {start: None}
    q: Deque[Tuple[int, int]] = deque([start])
    while q:
        c = q.popleft()
        if c == goal:
            break
        for nb in _cell_neighbors(maze, c):
            if nb not in prev:
                prev[nb] = c
                q.append(nb)
    if goal not in prev:
        return []
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path


def _make_drone_body(client: int, pos: Sequence[float], color=(0.8, 0.08, 0.06, 1.0)) -> int:
    try:
        vis = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX, p.GEOM_BOX],
            halfExtents=[(0.075, 0.075, 0.022), (0.018, 0.018, 0.018)],
            rgbaColors=[color, (0.12, 0.12, 0.12, 1.0)],
            visualFramePositions=[(0.0, 0.0, 0.0),
                                  (0.0, 0.0, 0.045)],
            physicsClientId=client)
        return p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis, basePosition=list(pos),
            physicsClientId=client)
    except Exception:
        return -1


def _make_human_body(client: int, pos: Sequence[float]) -> int:
    try:
        vis = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX, p.GEOM_SPHERE, p.GEOM_BOX, p.GEOM_BOX],
            halfExtents=[(0.17, 0.12, 0.34), (0.0, 0.0, 0.0),
                         (0.08, 0.08, 0.36), (0.08, 0.08, 0.36)],
            radii=[0.0, 0.115, 0.0, 0.0],
            rgbaColors=[(0.24, 0.32, 0.52, 1.0), (0.72, 0.56, 0.42, 1.0),
                        (0.18, 0.20, 0.24, 1.0), (0.18, 0.20, 0.24, 1.0)],
            visualFramePositions=[(0.0, 0.0, 1.05), (0.0, 0.0, 1.52),
                                  (0.0, 0.0, 0.38), (0.0, 0.0, 0.38)],
            visualFrameOrientations=[(0.0, 0.0, 0.0, 1.0)] * 4,
            physicsClientId=client)
        # Visual legs are offset sideways via two shape frames? Keep simple
        # compound torso/head; attackers are visually distinct enough.
        return p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis, basePosition=list(pos),
            physicsClientId=client)
    except Exception:
        return -1


def _make_weapon_body(client: int, kind: str) -> int:
    length = 0.95 if kind in ("stick", "club", "pipe") else 0.35
    color = (0.45, 0.28, 0.12, 1.0) if kind != "pipe" else (0.55, 0.56, 0.58, 1.0)
    try:
        vis = p.createVisualShape(p.GEOM_BOX,
                                  halfExtents=[length * 0.5, 0.025, 0.025],
                                  rgbaColor=color, physicsClientId=client)
        return p.createMultiBody(baseMass=0.0, baseCollisionShapeIndex=-1,
                                 baseVisualShapeIndex=vis,
                                 basePosition=[0.0, 0.0, -10.0],
                                 physicsClientId=client)
    except Exception:
        return -1


def _make_stone_body(client: int, kind: str) -> int:
    radius = 0.11 if kind == "brick" else 0.075
    color = (0.52, 0.46, 0.38, 1.0) if kind == "brick" else (0.42, 0.42, 0.44, 1.0)
    try:
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=radius,
                                  rgbaColor=color, physicsClientId=client)
        return p.createMultiBody(baseMass=0.0, baseCollisionShapeIndex=-1,
                                 baseVisualShapeIndex=vis,
                                 basePosition=[0.0, 0.0, -10.0],
                                 physicsClientId=client)
    except Exception:
        return -1


def _alt_target_from_vup(drone: VirtualDrone, v_up: float,
                         alt_cap_mm: float) -> float:
    down = drone.tof_mm[SWARM_TOF_DOWN]
    current = 600.0 if down == SWARM_TOF_NONE else float(down)
    return max(180.0, min(alt_cap_mm, current + v_up * 320.0))


def _evasion_guidance_factory(weights, suite: ThreatSensorSuite,
                              jink_seed: float, alt_cap_mm: float,
                              *, maze=None, client: Optional[int] = None,
                              occluders: Optional[set] = None):
    W = np.asarray(weights, dtype=float).reshape(EVASION_SHAPE)
    nav = {"t": -1e9, "cell": None, "tcell": None, "path": []}

    def guidance(drone: VirtualDrone, dt: float, _target):
        now = drone._now
        track = suite.fusion.most_urgent(drone.position, now)
        jink = math.sin(2.0 * math.pi * 1.35 * now + jink_seed)
        feats = evasion_features(drone, track, now, jink)
        _vf, _vr, v_up, yaw, pitch, roll = evasion_apply(W, feats)
        alt = _alt_target_from_vup(drone, v_up, alt_cap_mm)
        thr = drone._autonomous_altitude_throttle(dt, alt)
        # Counter-attack navigation: when a wall blocks the line to the
        # attacker, route around it along the maze graph instead of pushing
        # into the corner; the learned policy keeps the altitude/jink/attack
        # control once the line is clear.
        if (maze is not None and client is not None and track is not None and
                getattr(track, "category", "") != "projectile"):
            tp = track.position_at(now)
            if not _los_clear(client, occluders or set(),
                              drone.position, tp):
                cell = _clamp_cell(
                    maze, maze.point_to_cell(drone.position[0],
                                             drone.position[1]))
                tcell = _clamp_cell(maze, maze.point_to_cell(tp[0], tp[1]))
                if (now - nav["t"] > 0.20 or nav["cell"] != cell or
                        nav["tcell"] != tcell):
                    nav["path"] = _bfs_path(maze, cell, tcell)
                    nav["t"] = now
                    nav["cell"] = cell
                    nav["tcell"] = tcell
                wp = None
                for c in nav["path"][1:]:
                    cx, cy = maze.cell_center(*c)
                    if math.hypot(cx - drone.position[0],
                                  cy - drone.position[1]) > 0.35:
                        wp = (cx, cy)
                        break
                if wp is not None:
                    r2, p2, y2 = drone._steer_upright_xy(
                        wp[0], wp[1], 2.6, weave_angle=0.5 * jink)
                    return r2, p2, y2, thr
        return roll, pitch, yaw, thr

    return guidance


@dataclass
class AttackDrone:
    entity_id: object
    kind: str
    x: float
    y: float
    z: float
    speed: float
    freq_hz: float
    moment: float
    body_id: int
    run_start: float
    path: Deque[Tuple[int, int]] = field(default_factory=deque)
    repath_at: float = 0.0
    min_dist: float = 1e9
    resolved: bool = False

    @property
    def category(self) -> str:
        return "drone"


def _pick_cell_at_range(maze, cells, pos, rng, min_m=4.0, max_m=14.0):
    cand = []
    for cell in cells:
        cx, cy = maze.cell_center(*cell)
        d = math.hypot(cx - pos[0], cy - pos[1])
        if min_m <= d <= max_m:
            cand.append((cell, cx, cy, d))
    if not cand:
        cand = [(c, *maze.cell_center(*c),
                 math.hypot(maze.cell_center(*c)[1] - pos[1],
                            maze.cell_center(*c)[0] - pos[0]))
                for c in cells]
    return rng.choice(cand)


def _los_clear(client: int, occluders: set, a, b) -> bool:
    try:
        res = p.rayTest(list(a), list(b), physicsClientId=client)
        if res and res[0][0] in occluders and res[0][2] < 0.97:
            return False
    except Exception:
        return False
    return True


def run_evasion_drone_episode(spec, weights, cond: dict, swarm_cfg=None, *,
                              duration: float = 8.0, drones: int = 1,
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
        rng = random.Random(seed * 29 + 3)
        start_xy = maze.start_center
        start_pos = (start_xy[0], start_xy[1], FRIENDLY_START_Z)
        if weights is None:
            weights = default_evasion_weights()
        W = np.asarray(weights, dtype=float).reshape(EVASION_SHAPE)
        friendly = VirtualDrone(1, client, start_pos, weather=weather,
                                random_seed=seed * 13 + 5)
        friendly.mission.flags = 0
        friendly.angle_limit_deg = 38.0
        friendly.force_autonomous(0.0)
        occluders = set(maze.wall_ids) | set(maze.obstacle_ids)
        tuning = load_tuning()
        suite = ThreatSensorSuite(
            client, occluders=occluders, seed=seed * 101 + 7,
            threshold_db=tuning["onboard"]["threshold_db"],
            alert_min_conf=tuning["onboard"]["alert_min_conf"])
        alt_cap = (ALT_CAP_INDOOR_MM if
                   (getattr(maze, "ceiling_collision_id", None) is not None or
                    scene in ("apartment", "stairwell", "entrance",
                              "underground_parking") or
                    str(scene).startswith("labyrinth"))
                   else ALT_CAP_OUTDOOR_MM)
        guidance = _evasion_guidance_factory(weights, suite,
                                             jink_seed=0.7 + seed * 0.13,
                                             alt_cap_mm=alt_cap,
                                             maze=maze, client=client,
                                             occluders=occluders)
        friendly.policy_guidance_fn = guidance
        friendly.training_target = (start_xy[0], start_xy[1], FRIENDLY_START_Z)

        start_cell = maze.point_to_cell(*start_xy)
        cells = _reachable(maze, start_cell)
        attacker_count = max(1, int(getattr(spec, "attackers", 0) or 2))
        types = [("drone_fpv", 3.9, 2140.0, 0.58),
                 ("drone_short", 2.6, 2710.0, 1.0)]
        attackers: List[AttackDrone] = []
        for i in range(attacker_count):
            kind, spd, freq, moment = types[i % len(types)]
            cell, cx, cy, _d = _pick_cell_at_range(
                maze, cells, start_xy, rng, 4.0, 13.0)
            body = _make_drone_body(client, (cx, cy, 0.8))
            attackers.append(AttackDrone(
                entity_id=f"atk{i+1}", kind=kind, x=cx, y=cy, z=0.85,
                speed=spd, freq_hz=freq, moment=moment, body_id=body,
                run_start=0.0))
        if hud is not None:
            try:
                hud.begin(maze)
            except Exception:
                pass
        t = 0.0
        hits = 0
        dodges = 0
        strikes = 0
        runs = 0
        runs_resolved = 0
        dist_sum = 0.0
        dist_steps = 0
        min_separation = 1e9
        detect_latency_sum = 0.0
        detect_count = 0
        first_seen: Dict[object, float] = {}
        while t < duration:
            if stop_check is not None and stop_check():
                return None
            t += PHYSICS_DT
            # Build threat entities from attacker kinematics.
            threats: List[ThreatEntity] = []
            for a in attackers:
                threats.append(ThreatEntity(
                    entity_id=a.entity_id, kind=a.kind,
                    position=(a.x, a.y, a.z),
                    velocity=(0.0, 0.0, 0.0),
                    magnetic_moment=a.moment, mag_freq_hz=a.freq_hz))
            suite.update(friendly, threats, t, PHYSICS_DT, weather)
            for tr in suite.fusion.tracks:
                if tr.track_id not in first_seen:
                    first_seen[tr.track_id] = t
                    detect_latency_sum += t
                    detect_count += 1
            friendly.training_target = (start_xy[0], start_xy[1], FRIENDLY_START_Z)
            friendly.step_control(t, PHYSICS_DT, None, friendly.training_target)
            nearest = 1e9
            for a in attackers:
                if a.resolved:
                    continue
                nearest = min(nearest, math.dist((a.x, a.y, a.z),
                                                 friendly.position))
            if nearest < 1e8:
                dist_sum += nearest
                dist_steps += 1
            # Move attackers along BFS corridors / direct chase.
            for a in attackers:
                if a.resolved:
                    continue
                dx = friendly.position[0] - a.x
                dy = friendly.position[1] - a.y
                dz = friendly.position[2] - a.z
                dist3 = math.sqrt(dx * dx + dy * dy + dz * dz)
                min_separation = min(min_separation, dist3)
                v_toward = -(friendly.velocity[0] * dx +
                             friendly.velocity[1] * dy +
                             friendly.velocity[2] * dz) / max(0.05, dist3)
                if (dist3 <= ATTACK_DRONE_HIT_R and
                        v_toward >= ATTACK_DRONE_STRIKE_SPEED_MPS):
                    # Counter-ram: the drone charges the attacker head-on.
                    strikes += 1
                    runs_resolved += 1
                    a.resolved = True
                    a.respawn_at = t + 0.35
                    a.min_dist = 1e9
                    continue
                if dist3 <= ATTACK_DRONE_HIT_R:
                    hits += 1
                    runs_resolved += 1
                    a.resolved = True
                    a.respawn_at = t + 0.35
                    a.min_dist = 1e9
                    continue
                if t - a.run_start > ATTACK_DRONE_RUN_S:
                    dodges += 1
                    runs_resolved += 1
                    a.resolved = True
                    a.respawn_at = t + 0.35
                    a.min_dist = 1e9
                    continue
                cell = _clamp_cell(maze, maze.point_to_cell(a.x, a.y))
                target_cell = _clamp_cell(
                    maze, maze.point_to_cell(friendly.position[0],
                                             friendly.position[1]))
                los = _los_clear(client, occluders,
                                 (a.x, a.y, a.z), friendly.position)
                if t >= a.repath_at:
                    a.path = deque(_bfs_path(maze, cell, target_cell))
                    a.repath_at = t + 0.45
                tx, ty = friendly.position[0], friendly.position[1]
                if not los:
                    while a.path and math.hypot(
                            maze.cell_center(*a.path[0])[0] - a.x,
                            maze.cell_center(*a.path[0])[1] - a.y) < 0.55:
                        a.path.popleft()
                    if a.path:
                        tx, ty = maze.cell_center(*a.path[0])
                txz = friendly.position[2]
                ddx, ddy, ddz = tx - a.x, ty - a.y, txz - a.z
                dl = math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
                if dl > 1e-4:
                    step = min(dl, a.speed * PHYSICS_DT)
                    a.x += ddx / dl * step
                    a.y += ddy / dl * step
                    a.z += ddz / dl * step * 0.8
                a.x = min(max(a.x, maze.x0 + 0.05), maze.x1 - 0.05)
                a.y = min(max(a.y, maze.y0 + 0.05), maze.y1 - 0.05)
                a.z = max(0.25, a.z)
                if a.body_id >= 0:
                    try:
                        yaw = math.atan2(ddy, ddx)
                        p.resetBasePositionAndOrientation(
                            a.body_id, [a.x, a.y, a.z],
                            p.getQuaternionFromEuler([0.0, 0.0, yaw]),
                            physicsClientId=client)
                    except Exception:
                        pass
            # Respawn resolved attackers at a fresh far cell.
            for a in attackers:
                if a.resolved and getattr(a, "respawn_at", 0.0) <= t:
                    a.resolved = False
                    cell, cx, cy, _d = _pick_cell_at_range(
                        maze, cells, friendly.position, rng, 4.0, 13.0)
                    a.x, a.y, a.z = cx, cy, friendly.position[2] + 0.15
                    a.run_start = t
                    a.path.clear()
                    a.repath_at = 0.0
                    if a.body_id >= 0:
                        p.resetBasePositionAndOrientation(
                            a.body_id, [a.x, a.y, a.z],
                            (0.0, 0.0, 0.0, 1.0),
                            physicsClientId=client)
            runs = sum(1 for a in attackers if not a.resolved)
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
                    "kind": "evade_drone", "maze": maze,
                    "drones": [friendly], "attackers": attackers,
                    "hits": hits, "dodges": dodges, "strikes": strikes,
                    "runs": runs_resolved, "suite": suite,
                    "walls": friendly.wall_touches,
                    "weather": weather.name,
                })
            if hud is not None and time.time() - getattr(hud, "last_update", 0.0) >= 0.05:
                hud.last_update = time.time()
                live_tracks = [tr for tr in suite.fusion.tracks
                               if t - tr.last_seen < 0.8]
                src = set()
                for tr in live_tracks:
                    src |= tr.sources
                live_avg = dist_sum / max(1, dist_steps)
                live_score = (
                    4.0 * dodges - 15.0 * hits
                    - 1.5 * float(friendly.wall_touches)
                    + 30.0 * strikes
                    + 0.7 * max(0.0, 8.0 - live_avg)
                    + 0.4 * float(duration)
                    + 0.06 * float(suite.fusion.total_observations))
                hud.update([friendly], [
                    (hud_ctx or {}).get("title", "TRAIN CYCLE | evade_drone"),
                    (f"SCORE {live_score:+6.1f} | "
                     f"t={t:4.1f}/{duration:.1f}s | strikes {strikes} "
                     f"dodges {dodges} hits {hits} "
                     f"runs {runs_resolved} tracks {len(live_tracks)} "
                     f"senses {','.join(sorted(src)) or '-'} "
                     f"mag_alert={suite.magnetic.alerts} "
                     f"walls {friendly.wall_touches}"),
                    (hud_ctx or {}).get("line3", ""),
                    (hud_ctx or {}).get("line4", ""),
                ], score=live_score)
            if stop_on_outcome and (hits + strikes) >= attacker_count:
                break
        walls = float(friendly.wall_touches)
        avg_dist = dist_sum / max(1, dist_steps)
        closing_bonus = 0.7 * max(0.0, 8.0 - avg_dist)
        reward = (4.0 * dodges - 15.0 * hits - 1.5 * walls
                  + 30.0 * strikes + closing_bonus
                  + 0.4 * float(duration)
                  + 0.06 * float(suite.fusion.total_observations))
        return {
            "reward": float(reward),
            "intercepted": 0.0,
            "breaches": 0.0,
            "walls": walls,
            "flags": 0.0,
            "gun_shots": 0.0,
            "gun_hits": 0.0,
            "evasions": float(dodges),
            "pyro_launches": 0.0,
            "pyro_detonations": 0.0,
            "pyro_hits": 0.0,
            "evade_hits": float(hits),
            "evade_dodges": float(dodges),
            "evade_strikes": float(strikes),
            "evade_runs": float(runs_resolved),
            "mag_alerts": float(suite.magnetic.alerts),
            "mag_windows": float(suite.magnetic.windows),
            "sensor_mag_obs": float(suite.fusion.magnetic_observations),
            "sensor_vis_obs": float(suite.fusion.visual_observations),
            "sensor_audio_obs": float(suite.fusion.acoustic_observations),
            "sensor_tracks": float(len(suite.fusion.tracks)),
            "sensor_detect_latency": float(
                detect_latency_sum / max(1, detect_count)),
            "weather": weather.name,
            "time": float(t),
        }
    finally:
        if own_client:
            try:
                p.disconnect(physicsClientId=client)
            except Exception:
                pass


# --------------------------------------------------------------- melee/thrown
@dataclass
class HumanAttacker:
    entity_id: object
    x: float
    y: float
    body_id: int
    weapon_body: int
    kind: str = "stick"
    state: str = "approach"
    state_until: float = 0.0
    cooldown_until: float = 0.0
    attack_seq: int = 0
    yaw: float = 0.0
    active_kind: str = "human"
    strike_cooldown_until: float = 0.0


@dataclass
class StoneProjectile:
    entity_id: object
    kind: str
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    body_id: int
    born: float
    resolved: bool = False


def run_evasion_melee_episode(spec, weights, cond: dict, swarm_cfg=None, *,
                              duration: float = 10.0, drones: int = 1,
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
        rng = random.Random(seed * 37 + 9)
        cx, cy = maze.start_center
        start_pos = (cx, cy, 0.95)
        if weights is None:
            weights = default_evasion_weights()
        W = np.asarray(weights, dtype=float).reshape(EVASION_SHAPE)
        friendly = VirtualDrone(1, client, start_pos, weather=weather,
                                random_seed=seed * 17 + 11)
        friendly.mission.flags = 0
        friendly.angle_limit_deg = 38.0
        friendly.force_autonomous(0.0)
        occluders = set(maze.wall_ids) | set(maze.obstacle_ids)
        tuning = load_tuning()
        suite = ThreatSensorSuite(
            client, occluders=occluders, seed=seed * 103 + 13,
            threshold_db=tuning["onboard"]["threshold_db"],
            alert_min_conf=tuning["onboard"]["alert_min_conf"])
        alt_cap = (ALT_CAP_INDOOR_MM if
                   (getattr(maze, "ceiling_collision_id", None) is not None or
                    scene in ("apartment", "stairwell", "entrance",
                              "underground_parking") or
                    str(scene).startswith("labyrinth"))
                   else ALT_CAP_OUTDOOR_MM)
        guidance = _evasion_guidance_factory(weights, suite,
                                             jink_seed=1.1 + seed * 0.21,
                                             alt_cap_mm=alt_cap,
                                             maze=maze, client=client,
                                             occluders=occluders)
        friendly.policy_guidance_fn = guidance
        friendly.training_target = (cx, cy, 0.95)

        attacker_count = max(1, int(getattr(spec, "attackers", 0) or 3))
        attackers: List[HumanAttacker] = []
        # Deterministic shuffled sequence guarantees all attack types appear.
        seq = list(ALL_ATTACK_TYPES)
        rng.shuffle(seq)
        for i in range(attacker_count):
            ang = 2.0 * math.pi * (i / max(1, attacker_count)) + rng.uniform(-0.4, 0.4)
            r = rng.uniform(1.3, 2.1)
            ax = cx + math.cos(ang) * r
            ay = cy + math.sin(ang) * r
            body = _make_human_body(client, (ax, ay, 0.0))
            weapon = _make_weapon_body(client, "stick")
            attackers.append(HumanAttacker(
                entity_id=f"human{i+1}", x=ax, y=ay, body_id=body,
                weapon_body=weapon, kind=seq[i % len(seq)],
                attack_seq=i, cooldown_until=0.0))
        stones: List[StoneProjectile] = []
        if hud is not None:
            try:
                hud.begin(maze)
            except Exception:
                pass
        t = 0.0
        hits = 0
        dodges = 0
        strikes = 0
        attacks = 0
        dist_sum = 0.0
        dist_steps = 0
        hits_by_kind: Dict[str, int] = {}
        dodges_by_kind: Dict[str, int] = {}
        kinds_seen: set = set()
        while t < duration:
            if stop_check is not None and stop_check():
                return None
            t += PHYSICS_DT
            # Build visible/audible threat entities for fusion.
            threats: List[ThreatEntity] = []
            for a in attackers:
                threats.append(ThreatEntity(
                    entity_id=a.entity_id, kind=a.active_kind,
                    position=(a.x, a.y, 1.15),
                    velocity=(0.0, 0.0, 0.0)))
            for s in stones:
                if not s.resolved:
                    threats.append(ThreatEntity(
                        entity_id=s.entity_id, kind=s.kind,
                        position=(s.x, s.y, s.z),
                        velocity=(s.vx, s.vy, s.vz)))
            suite.update(friendly, threats, t, PHYSICS_DT, weather)
            friendly.training_target = (cx, cy, 0.95)
            friendly.step_control(t, PHYSICS_DT, None, friendly.training_target)
            nearest = None
            for a in attackers:
                d_h = math.hypot(a.x - friendly.position[0],
                                 a.y - friendly.position[1])
                nearest = d_h if nearest is None else min(nearest, d_h)
            if nearest is not None:
                dist_sum += nearest
                dist_steps += 1
            # Update humans and attacks.
            for a in attackers:
                dx = friendly.position[0] - a.x
                dy = friendly.position[1] - a.y
                dist_h = math.hypot(dx, dy)
                a.yaw = math.atan2(dy, dx)
                # Counter-ram: a charging drone staggers the attacker.
                if (t >= a.strike_cooldown_until and
                        dist_h <= MELEE_STRIKE_RADIUS_M and
                        0.15 <= friendly.position[2] <= 1.9):
                    closing = (friendly.velocity[0] *
                               (a.x - friendly.position[0]) +
                               friendly.velocity[1] *
                               (a.y - friendly.position[1])) / max(1e-5, dist_h)
                    if closing >= MELEE_STRIKE_SPEED_MPS:
                        strikes += 1
                        a.strike_cooldown_until = t + MELEE_STRIKE_COOLDOWN_S
                        a.state = "recover"
                        a.state_until = t + MELEE_STRIKE_COOLDOWN_S
                        a.cooldown_until = a.state_until
                        a.active_kind = "human"
                        push = MELEE_STRIKE_PUSH_M
                        a.x -= dx / max(1e-5, dist_h) * push
                        a.y -= dy / max(1e-5, dist_h) * push
                if a.state == "approach" and t >= a.cooldown_until:
                    if a.kind in PROJECTILE_TYPES:
                        if dist_h <= 5.5:
                            a.state = "windup"
                            a.state_until = t + 0.55
                            a.active_kind = a.kind
                            kinds_seen.add(a.kind)
                    else:
                        reach = MELEE_REACH.get(a.kind, 1.4)
                        if dist_h <= reach * 0.92:
                            a.state = "windup"
                            a.state_until = t + MELEE_WINDUP.get(a.kind, 0.4)
                            a.active_kind = a.kind
                            kinds_seen.add(a.kind)
                if a.state == "approach":
                    speed = 1.15
                    if dist_h > 0.75:
                        step = min(dist_h - 0.7, speed * PHYSICS_DT)
                        a.x += dx / max(1e-5, dist_h) * step
                        a.y += dy / max(1e-5, dist_h) * step
                elif a.state == "windup" and t >= a.state_until:
                    if a.kind in PROJECTILE_TYPES:
                        # Throw ballistically at predicted drone position.
                        sx, sy, sz = a.x, a.y, 1.45
                        tx = friendly.position[0] + friendly.velocity[0] * 0.30
                        ty = friendly.position[1] + friendly.velocity[1] * 0.30
                        tz = friendly.position[2] + friendly.velocity[2] * 0.20
                        tx += rng.gauss(0.0, 0.35)
                        ty += rng.gauss(0.0, 0.35)
                        tz += rng.gauss(0.0, 0.22)
                        dist = math.sqrt((tx - sx) ** 2 + (ty - sy) ** 2 +
                                         (tz - sz) ** 2)
                        T = max(0.22, dist / (12.5 if a.kind == "stone" else 11.0))
                        vx = (tx - sx) / T
                        vy = (ty - sy) / T
                        vz = (tz - sz) / T + 0.5 * 9.81 * T
                        body = _make_stone_body(client, a.kind)
                        stones.append(StoneProjectile(
                            entity_id=f"{a.kind}_{a.attack_seq}",
                            kind=a.kind, x=sx, y=sy, z=sz,
                            vx=vx, vy=vy, vz=vz, body_id=body, born=t))
                        attacks += 1
                        kinds_seen.add(a.kind)
                        a.state = "recover"
                        a.state_until = t + 1.0
                        a.active_kind = "human"
                    else:
                        reach = MELEE_REACH.get(a.kind, 1.4)
                        zlo, zhi = MELEE_ZONE.get(a.kind, (0.2, 2.0))
                        dz = friendly.position[2]
                        # Attack cone: drone must be within reach and roughly
                        # in front of the attacker (the swing/kick arc).
                        to_drone_x = (friendly.position[0] - a.x)
                        to_drone_y = (friendly.position[1] - a.y)
                        ang_err = abs((math.atan2(to_drone_y, to_drone_x) -
                                       a.yaw + math.pi) % (2 * math.pi) - math.pi)
                        in_arc = ang_err <= math.radians(75.0)
                        hit = (dist_h <= reach and zlo <= dz <= zhi and
                               in_arc)
                        attacks += 1
                        kinds_seen.add(a.kind)
                        if hit:
                            hits += 1
                            hits_by_kind[a.kind] = hits_by_kind.get(a.kind, 0) + 1
                        else:
                            dodges += 1
                            dodges_by_kind[a.kind] = dodges_by_kind.get(a.kind, 0) + 1
                        a.state = "recover"
                        a.state_until = t + 0.75
                        a.active_kind = "human"
                elif a.state == "recover" and t >= a.state_until:
                    a.state = "approach"
                    a.attack_seq += 1
                    a.kind = seq[a.attack_seq % len(seq)]
                    a.cooldown_until = t
                # Weapon visual follows the hand.
                if a.weapon_body >= 0:
                    try:
                        if a.kind in MELEE_TYPES and a.state in ("windup", "recover"):
                            wlen = 0.55 if a.kind in ("fist", "leg") else 0.85
                            wx = a.x + math.cos(a.yaw) * wlen * 0.5
                            wy = a.y + math.sin(a.yaw) * wlen * 0.5
                            wz = 1.15 if a.kind in ("fist", "leg") else 1.05
                            p.resetBasePositionAndOrientation(
                                a.weapon_body, [wx, wy, wz],
                                p.getQuaternionFromEuler([0.0, 0.0, a.yaw]),
                                physicsClientId=client)
                        else:
                            p.resetBasePositionAndOrientation(
                                a.weapon_body, [a.x, a.y, -10.0],
                                (0.0, 0.0, 0.0, 1.0),
                                physicsClientId=client)
                    except Exception:
                        pass
                if a.body_id >= 0:
                    try:
                        p.resetBasePositionAndOrientation(
                            a.body_id, [a.x, a.y, 0.0],
                            p.getQuaternionFromEuler([0.0, 0.0, a.yaw]),
                            physicsClientId=client)
                    except Exception:
                        pass
            # Update thrown stones.
            wind = weather.wind_at(t) if weather is not None else (0.0, 0.0, 0.0)
            for s in list(stones):
                if s.resolved:
                    continue
                s.vz -= 9.81 * PHYSICS_DT
                # Light aerodynamic coupling to wind.
                s.vx += (wind[0] - s.vx) * 0.03 * PHYSICS_DT
                s.vy += (wind[1] - s.vy) * 0.03 * PHYSICS_DT
                s.x += s.vx * PHYSICS_DT
                s.y += s.vy * PHYSICS_DT
                s.z += s.vz * PHYSICS_DT
                if s.body_id >= 0:
                    try:
                        p.resetBasePositionAndOrientation(
                            s.body_id, [s.x, s.y, s.z],
                            (0.0, 0.0, 0.0, 1.0),
                            physicsClientId=client)
                    except Exception:
                        pass
                d = math.dist((s.x, s.y, s.z), friendly.position)
                if d <= 0.30:
                    hits += 1
                    hits_by_kind[s.kind] = hits_by_kind.get(s.kind, 0) + 1
                    s.resolved = True
                elif s.z <= 0.06 or t - s.born > 3.0:
                    dodges += 1
                    dodges_by_kind[s.kind] = dodges_by_kind.get(s.kind, 0) + 1
                    s.resolved = True
                if s.resolved and s.body_id >= 0:
                    try:
                        p.resetBasePositionAndOrientation(
                            s.body_id, [0.0, 0.0, -10.0],
                            (0.0, 0.0, 0.0, 1.0), physicsClientId=client)
                    except Exception:
                        pass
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
                    "kind": "evade_melee", "maze": maze,
                    "drones": [friendly], "attackers": attackers,
                    "stones": stones, "hits": hits, "dodges": dodges,
                    "strikes": strikes, "attacks": attacks, "suite": suite,
                    "walls": friendly.wall_touches,
                    "weather": weather.name,
                })
            if hud is not None and time.time() - getattr(hud, "last_update", 0.0) >= 0.05:
                hud.last_update = time.time()
                live_tracks = [tr for tr in suite.fusion.tracks
                               if t - tr.last_seen < 0.8]
                src = set()
                for tr in live_tracks:
                    src |= tr.sources
                live_avg = dist_sum / max(1, dist_steps)
                live_score = (
                    4.0 * dodges - 16.0 * hits
                    - 1.4 * float(friendly.wall_touches)
                    + 28.0 * strikes
                    + 0.8 * max(0.0, 3.0 - live_avg)
                    + 0.25 * float(duration)
                    + 0.05 * float(suite.fusion.total_observations))
                hud.update([friendly], [
                    (hud_ctx or {}).get("title", "TRAIN CYCLE | evade_melee"),
                    (f"SCORE {live_score:+6.1f} | "
                     f"t={t:4.1f}/{duration:.1f}s | strikes {strikes} "
                     f"dodges {dodges} hits {hits} "
                     f"attacks {attacks} stones {sum(1 for s in stones if not s.resolved)} "
                     f"senses {','.join(sorted(src)) or '-'} "
                     f"walls {friendly.wall_touches}"),
                    (hud_ctx or {}).get("line3", ""),
                    (hud_ctx or {}).get("line4", ""),
                ], score=live_score)
            if stop_on_outcome and (hits + strikes) >= attacker_count:
                break
        walls = float(friendly.wall_touches)
        avg_dist = dist_sum / max(1, dist_steps)
        closing_bonus = 0.8 * max(0.0, 3.0 - avg_dist)
        reward = (4.0 * dodges - 16.0 * hits - 1.4 * walls
                  + 28.0 * strikes + closing_bonus
                  + 0.25 * float(duration)
                  + 0.05 * float(suite.fusion.total_observations))
        return {
            "reward": float(reward),
            "intercepted": 0.0,
            "breaches": 0.0,
            "walls": walls,
            "flags": 0.0,
            "gun_shots": 0.0,
            "gun_hits": 0.0,
            "evasions": float(dodges),
            "pyro_launches": 0.0,
            "pyro_detonations": 0.0,
            "pyro_hits": 0.0,
            "evade_hits": float(hits),
            "evade_dodges": float(dodges),
            "evade_strikes": float(strikes),
            "evade_attacks": float(attacks),
            "evade_types": float(len(kinds_seen)),
            "sensor_mag_obs": float(suite.fusion.magnetic_observations),
            "sensor_vis_obs": float(suite.fusion.visual_observations),
            "sensor_audio_obs": float(suite.fusion.acoustic_observations),
            "sensor_tracks": float(len(suite.fusion.tracks)),
            "weather": weather.name,
            "time": float(t),
        }
    finally:
        if own_client:
            try:
                p.disconnect(physicsClientId=client)
            except Exception:
                pass
