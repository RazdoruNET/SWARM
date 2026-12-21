"""SWARM 3D PyBullet SITL runner.

Usage:
    python sim_runner.py

Default startup: the opponents scene - 3 drones stand on the building core
and armed mannequins are ALREADY advancing on it (building-assault scenario,
standalone, random procedural scene, trained models auto-loaded).

Server-paired SITL (with ``server/main.py`` running):
    python sim_runner.py --server --drones 3 --maze labyrinth_1

Without ``--server``/``--no-opponents`` the swarm runs against the
mannequin opponents; in server mode virtual drones register themselves over
UDP 5600/5601 and receive commands on 5602.

Scenes (``--maze``): labyrinth_1/2/3, testing_arena, apartment, stairwell,
entrance, outdoor, parking, underground_parking (200x200 m), seed:N or
``random`` (default: random scene type and random seed every run).

Hotkeys (PyBullet window):
    B - toggle simulated server link loss (ControlPacket blackhole)
    J - toggle 2.4 GHz RF band jamming (ESP-NOW suppression -> IR fallback)
    H - DEAD HAND: toggle mothership offline/online (autonomous swarm combat
        via ESP-NOW consensus; also emulates full link loss in --server mode)
    T - move the target (normal mode) / scatter mannequins (training mode)
    R - respawn the swarm at the launch room (also restarts assault waves)
    C - cycle the observed drone (unit) in any camera mode
    V - cycle camera: TOP (ceiling transparent) -> THIRD -> FPV -> TOP
    M - training mode: move next mannequin to a random cell
    P - training mode: pause/resume mannequin patrol
    W - training mode: nearest armed mannequin drops weapon / raises white flag
    Q / ESC - quit

Recording:
    python sim_runner.py --assault --record recordings/demo.mp4 --duration 60
    records the observer camera view (with HUD) to an MP4 file.

Training scenarios (3 drones, standalone, no server):
    # default: building assault with attackers already on the move
    python sim_runner.py
    # armed mannequins patrol the maze, swarm hunts them
    python sim_runner.py --training --mannequins 4 --armed-ratio 0.75
    # building assault: mannequins advance on the building core, swarm defends
    python sim_runner.py --assault --mannequins 5
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

import pybullet as p

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_SHARED = _HERE.parent / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from maze_builder import Maze, MazeBuilder
from map_store import default_map_path, load_map, save_map
from sim_net_bridge import SwarmNetBridge
from training_scenario import TrainingScenario
from air_defense import PvoScenario
from viewer_wall import FpvWall
from swarm_intellect import SwarmConfig, SwarmMind
from swarm_radio import SwarmRadio
from virtual_drone import (
    TargetDetection,
    VirtualDrone,
    _clamp,
    assign_mixed_roles,
    load_white_flag_classifier,
    white_flag_model_loaded,
)

from protocol import (
    SWARM_STATE_ARMED,
    SWARM_STATE_AUTONOMOUS_SWARM,
    SWARM_STATE_CHARGING,
    SWARM_STATE_DISARMED,
    SWARM_STATE_EMERGENCY_LAND,
    SWARM_STATE_ERROR,
    SWARM_STATE_FS_DESCEND,
    SWARM_STATE_FS_DISARM,
    SWARM_STATE_RETURN_TO_CHARGE,
    SWARM_TOF_COUNT,
    SWARM_TOF_DOWN,
    SWARM_TOF_FRONT,
    SWARM_TOF_LEFT,
    SWARM_TOF_NONE,
    SWARM_TOF_REAR,
    SWARM_TOF_RIGHT,
    SWARM_UDP_PORT_CTRL,
    SWARM_UDP_PORT_TELEM,
    SWARM_UDP_PORT_VIDEO,
    pack_sim_opponents,
    VIDEO_FLAG_KEYFRAME,
)

PHYSICS_DT = 1.0 / 100.0

STATE_NAMES = {
    SWARM_STATE_DISARMED: "DISARMED",
    SWARM_STATE_ARMED: "SERVER_GUIDED",
    SWARM_STATE_FS_DESCEND: "FS_DESCEND",
    SWARM_STATE_FS_DISARM: "FS_DISARM",
    SWARM_STATE_ERROR: "ERROR",
    SWARM_STATE_AUTONOMOUS_SWARM: "AUTONOMOUS",
    SWARM_STATE_EMERGENCY_LAND: "EMERG_LAND",
    SWARM_STATE_RETURN_TO_CHARGE: "RETURN_CHARGE",
    SWARM_STATE_CHARGING: "CHARGING",
}


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SWARM 3D PyBullet SITL simulator")
    ap.add_argument("--drones", type=int, default=None,
                    help="number of drones (1..5); default 1, or 3 for training")
    ap.add_argument("--maze", default="random",
                    help="scene: labyrinth_1/2/3, testing_arena, apartment, "
                         "stairwell, entrance, outdoor, parking, "
                         "underground_parking, seed:N or random "
                         "(default; new layout each run)")
    ap.add_argument("--camera-mode", default="top",
                    choices=("top", "third", "fpv"),
                    help="observer camera: top (ceiling transparent), "
                         "third (chase) or fpv (hotkey V cycles)")
    ap.add_argument("--maze-seed", type=int, default=None)
    ap.add_argument("--maze-scale", type=float, default=1.0,
                    help="scale maze grid dimensions (e.g. 2.24 = ~5x area)")
    ap.add_argument("--cam-fps", type=float, default=None,
                    help="override simulated camera FPS for all drones")
    ap.add_argument("--server-ip", default="127.0.0.1")
    ap.add_argument("--video-port", type=int, default=SWARM_UDP_PORT_VIDEO)
    ap.add_argument("--telemetry-port", type=int, default=SWARM_UDP_PORT_TELEM)
    ap.add_argument("--control-port", type=int, default=SWARM_UDP_PORT_CTRL)
    ap.add_argument("--local-base-port", type=int, default=5610)
    ap.add_argument("--headless", action="store_true",
                    help="PyBullet DIRECT mode without a window (no hotkeys)")
    ap.add_argument("--no-video", action="store_true",
                    help="disable FPV rendering/JPEG streaming (debug only)")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="stop after N seconds (0 = run until closed)")
    ap.add_argument("--standalone", action="store_true",
                    help="no server: immediately enter AUTONOMOUS_SWARM mode")
    ap.add_argument("--strict-failsafe", action="store_true",
                    help="enable firmware 2 s full-link-loss emergency landing")
    ap.add_argument("--espnow-range", type=float, default=8.0,
                    help="simulated ESP-NOW range in metres")
    ap.add_argument("--ir-range", type=float, default=5.0,
                    help="simulated IR fallback transceiver range in metres")
    ap.add_argument("--no-ir-fallback", action="store_true",
                    help="disable automatic IR transceiver fallback")
    ap.add_argument("--rf-jam-at", type=float, default=None,
                    help="start RF band jamming at this sim time (s)")
    ap.add_argument("--rf-jam-duration", type=float, default=0.0,
                    help="RF jamming duration (s); 0 = until end")
    ap.add_argument("--camera-distance", type=float, default=3.2)
    ap.add_argument("--target-pos", default=None,
                    help="optional initial target position 'x,y,z' (debug/test)")
    ap.add_argument("--csv-log", default=None,
                    help="write 1 Hz per-drone telemetry/metrics rows to CSV")
    ap.add_argument("--server", action="store_true",
                    help="paired SITL mode: connect to server "
                         "instead of the default opponents scene")
    ap.add_argument("--no-opponents", action="store_true",
                    help="disable the default opponents scene (plain scene "
                         "without mannequins)")
    ap.add_argument("--training", action="store_true",
                    help="training scenario: drone swarm hunts armed mannequins")
    ap.add_argument("--assault", action="store_true",
                    help="building-assault scenario (implies --training): "
                         "mannequins advance on the building core and the "
                         "swarm must stop the invasion (default at startup)")
    ap.add_argument("--endless-enemies", action="store_true",
                    help="assault: endless respawns from every entry direction "
                         "(disables automatic white-flag surrender)")
    ap.add_argument("--assault-headstart", type=float, default=0.35,
                    help="fraction of the route attackers already advanced at "
                         "start / after R (0 = start from the perimeter)")
    ap.add_argument("--no-ram-sprint", action="store_true",
                    help="disable the one-way ram sprint (60 deg tilt, 100%% "
                         "throttle on the final aimed leg, ~6.8 m/s impact)")
    ap.add_argument("--payload", choices=("none", "pyro"), default="none",
                    help="special payload installed on the drones: 'pyro' = "
                         "pyrotechnic charge / firecracker delivered by a toss "
                         "loop (enables the PYRO-RUN attack)")
    ap.add_argument("--payload-drones", type=int, default=None,
                    help="how many drones carry the pyro payload (default all)")
    ap.add_argument("--ram-drones", type=int, default=None,
                    help="number of ram-attack drones in the mixed-role swarm")
    ap.add_argument("--pyro-drones", type=int, default=None,
                    help="number of pyro/firecracker drones in the mixed-role swarm")
    ap.add_argument("--scout-drones", type=int, default=None,
                    help="number of scout drones in the mixed-role swarm")
    ap.add_argument("--robot-dogs", type=int, default=0,
                    help="quadruped robots with back-mounted automatic rifles")
    ap.add_argument("--shooters", type=int, default=2,
                    help="number of armed special-forces mannequins that open "
                         "gunfire bursts on the drones (0 = no enemy fire)")
    ap.add_argument("--no-evade", action="store_true",
                    help="disable evasive manoeuvres under fire (comparison)")
    ap.add_argument("--pvo", action="store_true",
                    help="air-defence scenario: the PVO complex intercepts "
                         "waves of enemy kamikaze drones attacking the core")
    ap.add_argument("--pvo-enemies", type=int, default=4,
                    help="enemy kamikaze drones per wave in --pvo mode (default 4)")
    ap.add_argument("--pvo-range", type=float, default=26.0,
                    help="PVO radar / engagement range in metres (default 26)")
    ap.add_argument("--fpv-wall", action="store_true",
                    help="open an OpenCV window with the live FPV feed of every "
                         "drone (toggle with hotkey N)")
    ap.add_argument("--dead-hand", action="store_true",
                    help="start with the mothership offline: the swarm fights "
                         "autonomously on ESP-NOW consensus (dead-hand mode)")
    ap.add_argument("--dead-hand-at", type=float, default=None,
                    help="trigger the mothership-offline dead-hand mode after N "
                         "seconds of combat")
    ap.add_argument("--swarm-model", default=None,
                    help="swarm-intellect config (.npz, trained by "
                         "train_combat.py); default: models/swarm_mind.npz if "
                         "present, 'off' disables")
    ap.add_argument("--swarm-sensor-range", type=float, default=None,
                    help="override onboard threat-detection range (m)")
    ap.add_argument("--map-setup", action="store_true",
                    help="optional one-time pre-deployment setup: sweep the "
                         "scene, save the floor map and exit (separate from combat)")
    ap.add_argument("--map-file", default=None,
                    help="prebuilt map JSON path (default: "
                         "sim/models/maps/<maze>_<seed>.json)")
    ap.add_argument("--no-map", action="store_true",
                    help="ignore a saved prebuilt map during normal sorties")
    ap.add_argument("--map-timeout", type=float, default=None,
                    help="max duration of the map-setup sortie in seconds")
    ap.add_argument("--map-coverage", type=float, default=None,
                    help="fraction of reachable cells to map before stopping setup")
    ap.add_argument("--recon-timeout", type=float, default=None,
                    help="max duration of a recon task after a drone is lost")
    ap.add_argument("--mannequins", type=int, default=None,
                    help="number of mannequins (default 3, or 5 for --assault)")
    ap.add_argument("--armed-ratio", type=float, default=None,
                    help="fraction of armed mannequins (default 0.67, 1.0 assault)")
    ap.add_argument("--mannequin-speed", type=float, default=None,
                    help="mannequin movement speed in m/s (default 0.55, 0.7 assault)")
    ap.add_argument("--surrender-distance", type=float, default=2.0,
                    help="white-flag mannequin drops its weapon when the "
                         "drone is this close, 0 disables auto-surrender")
    ap.add_argument("--vision-model", default=None,
                    help="white-flag MLP model (.npz, trained by train_vision.py); "
                         "default: models/white_flag_mlp.npz if present, "
                         "'off' disables")
    ap.add_argument("--policy", default=None,
                    help="fallback defense policy weights (.npz); default: "
                         "models/defense_policy.npz if present, 'off' disables")
    ap.add_argument("--policy-guided", default=None,
                    help="policy weights for the mothership-guided regime; "
                         "default: models/policy_guided.npz if present")
    ap.add_argument("--policy-autonomous", default=None,
                    help="policy weights for the dead-hand (mothership offline) "
                         "regime; default: models/policy_autonomous.npz if present")
    ap.add_argument("--record", default=None,
                    help="record the observer camera view to this MP4 file")
    ap.add_argument("--record-fps", type=float, default=15.0,
                    help="recording frame rate (default 15)")
    ap.add_argument("--record-size", default="960x540",
                    help="recording frame size WxH (default 960x540)")
    ap.add_argument("--log-level", default="INFO")
    return ap.parse_args(argv)


def _camera_pose(mode: str, drone: VirtualDrone, maze: Maze,
                 third_distance: float):
    """Return (target, distance, yaw, pitch, fov) for the observer camera."""
    if mode == "top":
        dist = max(maze.width, maze.height) * 1.0 + 2.0
        return (0.0, 0.0, 0.3), dist, 0.0, -89.0, 60.0
    if mode == "third":
        fx, fy = drone.forward[0], drone.forward[1]
        yaw = math.degrees(math.atan2(-fx, fy))
        return tuple(drone.position), float(third_distance), yaw, -32.0, 60.0
    tilt = math.radians(15.0)
    ct, st = math.cos(tilt), math.sin(tilt)
    f, u = drone.forward, drone.up
    vx = f[0] * ct + u[0] * st
    vy = f[1] * ct + u[1] * st
    vz = f[2] * ct + u[2] * st
    yaw = math.degrees(math.atan2(-vx, vy))
    pitch = math.degrees(math.asin(_clamp(vz, -1.0, 1.0)))
    eye = 0.12
    d = 3.0
    target = (drone.position[0] + vx * (d + eye),
              drone.position[1] + vy * (d + eye),
              drone.position[2] + vz * (d + eye))
    return target, d + eye, yaw, pitch, 70.0


def _short_tof(drone: VirtualDrone) -> str:
    def one(x: int) -> str:
        return "--" if x == SWARM_TOF_NONE else str(int(x))
    t = drone.tof_mm
    return (f"F{one(t[SWARM_TOF_FRONT])} L{one(t[SWARM_TOF_LEFT])} "
            f"R{one(t[SWARM_TOF_RIGHT])} B{one(t[SWARM_TOF_REAR])} "
            f"D{one(t[SWARM_TOF_DOWN])}")


def run_simulation(args: argparse.Namespace) -> int:
    if args.server or args.no_opponents:
        args.training = False
        args.assault = False
    elif args.pvo:
        args.training = False
        args.assault = False
        args.standalone = True
        if args.drones is None:
            args.drones = 3
    elif not args.training:
        # Default startup: opponents scene (building assault in progress).
        args.assault = True
        args.training = True
    if args.assault:
        args.training = True
    if args.training:
        args.standalone = True
        if args.drones is None:
            args.drones = 3
        if args.mannequins is None:
            args.mannequins = 5 if args.assault else 3
        if args.armed_ratio is None:
            args.armed_ratio = 1.0 if args.assault else 0.67
        if args.mannequin_speed is None:
            args.mannequin_speed = 0.7 if args.assault else 0.55
    if args.map_setup:
        # One-time optional setup sortie: no opponents and no threat response.
        args.training = True
        args.assault = False
        args.standalone = True
        args.mannequins = 0
        args.armed_ratio = 0.0
        args.mannequin_speed = 0.0
    if args.drones is None:
        args.drones = 1
    if args.mannequins is None:
        args.mannequins = 3
    if args.armed_ratio is None:
        args.armed_ratio = 0.67
    if args.mannequin_speed is None:
        args.mannequin_speed = 0.55
    args.drones = int(max(1, min(25, args.drones)))
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("sim_runner")

    # ------------------------------------------------------------ connect
    headless = args.headless
    if headless:
        client = p.connect(p.DIRECT)
    else:
        try:
            client = p.connect(p.GUI, options="--width=540 --height=620")
        except Exception:
            try:
                client = p.connect(p.GUI)
            except Exception:
                client = p.connect(p.DIRECT)
        if client < 0:
            log.warning("PyBullet GUI unavailable, falling back to DIRECT mode")
            client = p.connect(p.DIRECT)
            headless = True
    if client < 0:
        print("Failed to initialise PyBullet", file=sys.stderr)
        return 2

    try:
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=client)
        p.setTimeStep(PHYSICS_DT, physicsClientId=client)
        p.setPhysicsEngineParameter(
            fixedTimeStep=PHYSICS_DT, numSolverIterations=50, numSubSteps=1,
            physicsClientId=client)
        if not headless:
            for flag_name, value in (
                ("COV_ENABLE_GUI", 0),
                ("COV_ENABLE_KEYBOARD_SHORTCUTS", 0),
                ("COV_ENABLE_RENDERING", 1),
            ):
                flag = getattr(p, flag_name, None)
                if flag is not None:
                    try:
                        p.configureDebugVisualizer(flag, value, physicsClientId=client)
                    except Exception:
                        pass
    except Exception as exc:
        log.warning("PyBullet configuration warning: %s", exc)

    # --------------------------------------------------------------- maze
    maze: Maze = MazeBuilder(client).build(
        args.maze, seed=args.maze_seed, scale=max(0.2, float(args.maze_scale)))
    print(f"[scene] {maze.name} type={maze.scene_type} seed={maze.seed} "
          f"grid={maze.cols}x{maze.rows} cell={maze.cell_size:.2f} "
          f"ceiling={'yes' if maze.ceiling_collision_id is not None else 'no'}")
    for body_id in (maze.wall_ids | maze.obstacle_ids):
        try:
            p.changeDynamics(body_id, -1, restitution=0.45,
                             lateralFriction=0.55, physicsClientId=client)
        except Exception:
            pass
    for body_id in maze.floor_ids:
        try:
            p.changeDynamics(body_id, -1, restitution=0.15,
                             lateralFriction=0.7, physicsClientId=client)
        except Exception:
            pass
    # Collision groups: 1 = maze/target, 2 = mannequins, 4 = drones.
    # ToF raycasts use mask 1, so they see walls/floor but ignore mannequins.
    for body_id in (maze.wall_ids | maze.obstacle_ids | maze.floor_ids):
        try:
            p.setCollisionFilterGroupMask(body_id, -1, 1, 5, physicsClientId=client)
        except Exception:
            pass
    if maze.target_id is not None:
        try:
            p.setCollisionFilterGroupMask(maze.target_id, -1, 1, 5, physicsClientId=client)
        except Exception:
            pass

    # ----------------------------------------------------------- networking
    drone_ids = list(range(1, args.drones + 1))
    drones: Dict[int, VirtualDrone] = {}
    try:
        bridge = SwarmNetBridge(
            drone_ids, server_ip=args.server_ip,
            video_port=args.video_port, telem_port=args.telemetry_port,
            control_port=args.control_port,
            local_base_port=args.local_base_port)
    except OSError as exc:
        print(f"Cannot bind control port {args.control_port} "
              f"(another simulator/server running?): {exc}", file=sys.stderr)
        p.disconnect(physicsClientId=client)
        return 3
    bridge.start()

    csv_file = None
    csv_writer = None
    if args.csv_log:
        try:
            csv_file = open(args.csv_log, "w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow([
                "t_s", "drone_id", "state", "x", "y", "z", "roll_deg",
                "pitch_deg", "yaw_deg", "speed_mps", "wall_touches",
                "ping_ms", "fps", "battery_mv", "det_found", "det_dist_mm",
                "tof_front", "tof_left", "tof_right", "tof_rear", "tof_down",
                "target_onboard_s", "target_server_s", "armed_hits",
                "white_flag_found", "white_flags_recognized", "surrendered",
                "intercepted", "breaches", "mothership_online", "swarm_leader",
                "sprint_launches", "last_hit_speed_mps", "max_hit_speed_mps",
                "pyro_launches", "pyro_detonations", "pyro_hits",
                "gun_shots", "gun_hits", "evasions",
                "pvo_enemies", "pvo_intercepts", "pvo_impacts",
                "ir_fallback",
            ])
        except OSError as exc:
            log.warning("Cannot open CSV log %s: %s", args.csv_log, exc)
            csv_file = None
            csv_writer = None

    record_writer = None
    rec_w, rec_h = 960, 540
    rec_fps = max(1.0, float(args.record_fps))
    recorded_frames = 0
    if args.record:
        if cv2 is None:
            log.warning("--record requires opencv-python (cv2); recording disabled")
        else:
            try:
                rec_w, rec_h = [int(v) for v in str(args.record_size).lower().split("x")]
            except Exception:
                rec_w, rec_h = 960, 540
            rec_path = Path(args.record)
            try:
                rec_path.parent.mkdir(parents=True, exist_ok=True)
                record_writer = cv2.VideoWriter(
                    str(rec_path), cv2.VideoWriter_fourcc(*"mp4v"),
                    rec_fps, (rec_w, rec_h))
                if not record_writer.isOpened():
                    log.warning("cannot open video writer for %s", rec_path)
                    record_writer = None
                else:
                    print(f"[record] {rec_path} {rec_w}x{rec_h} @ {rec_fps:.1f} fps")
            except Exception as exc:
                log.warning("recording setup failed: %s", exc)
                record_writer = None

    spawn_positions = maze.spawn_positions(args.drones)
    for i, did in enumerate(drone_ids):
        drones[did] = VirtualDrone(
            did, client, spawn_positions[i],
            strict_failsafe=args.strict_failsafe,
            random_seed=did * 7919 + maze.seed,
        )
        if args.cam_fps is not None:
            drones[did].cam_fps_override = max(1.0, float(args.cam_fps))

    def _send_to_server(gateway_id: int, data: bytes, is_relay: bool) -> bool:
        client_net = bridge.clients.get(gateway_id)
        if client_net is None:
            return False
        return client_net.send_raw_telemetry(data, relay=is_relay)

    radio = SwarmRadio(
        range_m=args.espnow_range,
        ir_enabled=not args.no_ir_fallback,
        ir_range_m=args.ir_range,
        send_to_server=_send_to_server)

    training: Optional[TrainingScenario] = None
    if args.training:
        training = TrainingScenario(
            client, maze, rng=random.Random(777),
            count=args.mannequins, armed_ratio=args.armed_ratio,
            mannequin_speed=args.mannequin_speed,
            surrender_distance=args.surrender_distance,
            assault=args.assault,
            assault_headstart=args.assault_headstart,
            ram_sprint=not args.no_ram_sprint,
            shooters=args.shooters,
            robot_dogs=args.robot_dogs,
            evade=not args.no_evade,
            endless=args.endless_enemies,
        )
        # The training autopilot supplies the target; disable the HSV cube
        # detector and hide the normal target cube below the floor.
        maze.set_target_position((0.0, 0.0, -10.0))
        for d in drones.values():
            d.mission.flags = 0
        # Mixed-role swarm: ram attackers, pyro/firecracker carriers and
        # pure scouts. Explicit counts override the automatic split.
        total = len(drone_ids)
        n_ram, n_pyro, n_scout = args.ram_drones, args.pyro_drones, args.scout_drones
        if n_ram is None and n_pyro is None and n_scout is None:
            assign_mixed_roles(list(drones.values()), pyro_count=1)
            roles = [drones[did].swarm_role for did in drone_ids]
        else:
            n_ram = max(0, int(n_ram or 0))
            n_pyro = max(0, int(n_pyro or 0))
            n_scout = max(0, int(n_scout or 0))
            while n_ram + n_pyro + n_scout < total:
                n_scout += 1
            roles = (["ram"] * n_ram + ["pyro"] * n_pyro +
                     ["scout"] * n_scout)
            roles = (roles + ["ram"] * total)[:total]
            for did, role in zip(drone_ids, roles):
                drones[did].swarm_role = role
                if role == "pyro":
                    drones[did].install_pyro_payload()
        print(f"[roles] ram={roles.count('ram')} pyro={roles.count('pyro')} "
              f"scout={roles.count('scout')} shock={roles.count('shock')} -> "
              + " ".join(f"d{d}:{r}" for d, r in zip(drone_ids, roles)),
              flush=True)
        if args.payload == "pyro":
            carriers = sorted(drones)
            if args.payload_drones is not None:
                carriers = carriers[:max(0, int(args.payload_drones))]
            for did in carriers:
                drones[did].install_pyro_payload()
            print(f"[payload] pyrotechnic charge installed on {len(carriers)} "
                  f"drone(s): {carriers}")
        print(f"[training] {training.status_text()}")

    pvo: Optional[PvoScenario] = None
    if args.pvo:
        pvo = PvoScenario(client, maze, rng=random.Random(2024),
                          enemies=args.pvo_enemies, radar_range=args.pvo_range)
        print(f"[pvo] {pvo.status_text()}")

    # ---------------------------------------- swarm intellect / dead-hand mode
    swarm_cfg_path = args.swarm_model
    if swarm_cfg_path is None:
        default_swarm = _HERE / "models" / "swarm_mind.npz"
        swarm_cfg_path = str(default_swarm) if default_swarm.exists() else None
    elif str(swarm_cfg_path).lower() in ("off", "none", "0"):
        swarm_cfg_path = None
    swarm_cfg = SwarmConfig.load(swarm_cfg_path)
    if args.swarm_sensor_range is not None:
        swarm_cfg.sensor_range_m = float(args.swarm_sensor_range)
    if args.map_timeout is not None:
        swarm_cfg.map_setup_timeout_s = float(args.map_timeout)
    if args.map_coverage is not None:
        swarm_cfg.map_setup_target_coverage = float(args.map_coverage)
    if args.recon_timeout is not None:
        swarm_cfg.recon_timeout_s = float(args.recon_timeout)
    swarm_mind: Optional[SwarmMind] = None
    mothership_online = True
    map_path = (Path(args.map_file) if args.map_file else
                default_map_path(_HERE / "models", maze.name, maze.seed))
    map_setup_saved = False
    if training is not None:
        swarm_mind = SwarmMind(
            maze, training, drone_ids, launch_xy=maze.start_center,
            config=swarm_cfg)
        if args.map_setup:
            swarm_mind.start_map_setup()
            mothership_online = False
            training.mothership_online = False
            for d in drones.values():
                d.force_dead_hand(time.monotonic())
            print(f"[MAP-SETUP] one-time mapping sortie: "
                  f"coverage>={swarm_cfg.map_setup_target_coverage:.0%}, "
                  f"timeout={swarm_cfg.map_setup_timeout_s:.0f}s -> {map_path}")
        elif not args.no_map:
            saved = load_map(map_path)
            if saved is not None:
                swarm_mind.load_prebuilt_map(saved)
                print(f"[MAP] loaded prebuilt map {map_path}: "
                      f"{len(saved.get('cells', []))} cells, "
                      f"sectors={len(saved.get('sectors', {}))}")
            elif args.map_file:
                print(f"[MAP] prebuilt map not found: {map_path}")
        if args.dead_hand:
            mothership_online = False
            training.mothership_online = False
            for d in drones.values():
                d.force_dead_hand(time.monotonic())
            print("[DEAD-HAND] mothership offline from start: swarm fights "
                  "autonomously (ESP-NOW consensus, sector patrol, white flag)")
        elif swarm_cfg_path:
            print(f"[swarm] coordination config loaded: {swarm_cfg_path}")

    # ------------------------------------------------ learned models (optional)
    vision_path = args.vision_model
    if vision_path is None:
        default_vision = _HERE / "models" / "white_flag_mlp.npz"
        vision_path = str(default_vision) if default_vision.exists() else None
    elif str(vision_path).lower() in ("off", "none", "0"):
        vision_path = None
    if vision_path:
        if load_white_flag_classifier(vision_path):
            print(f"[vision] white-flag MLP classifier loaded: {vision_path}")
        else:
            log.warning("white-flag model not loaded; using HSV heuristic")

    def _load_policy(path: Optional[str], label: str):
        if not path or str(path).lower() in ("off", "none", "0"):
            return None
        try:
            data = np.load(str(path))
            w = np.asarray(data["weights"], dtype=np.float64)
            if w.shape == (3, 10):
                print(f"[policy] {label} loaded: {path}")
                return w
            log.warning("unexpected policy shape %s in %s", w.shape, path)
        except Exception as exc:
            log.warning("cannot load policy %s: %s", path, exc)
        return None

    def _auto_model(explicit: Optional[str], auto_name: str, fallback: Optional[str]):
        if explicit is not None:
            return explicit
        default = _HERE / "models" / auto_name
        if default.exists():
            return str(default)
        return fallback

    fallback_policy = args.policy
    if fallback_policy is None:
        default_policy = _HERE / "models" / "defense_policy.npz"
        fallback_policy = str(default_policy) if default_policy.exists() else None
    guided_path = _auto_model(args.policy_guided, "policy_guided.npz", fallback_policy)
    autonomous_path = _auto_model(args.policy_autonomous, "policy_autonomous.npz",
                                  fallback_policy)
    policy_online = _load_policy(guided_path, "guided defense policy")
    policy_deadhand = _load_policy(autonomous_path, "autonomous defense policy")
    if policy_deadhand is None and policy_online is not None and policy_online is not policy_deadhand:
        # No dedicated dead-hand policy yet: reuse the guided one.
        if autonomous_path != guided_path:
            policy_deadhand = policy_online
    policy_weights = policy_online if policy_online is not None else policy_deadhand
    for d in drones.values():
        d.policy_weights = None if policy_weights is None else policy_weights.copy()
    if training is not None and args.dead_hand and policy_deadhand is not None:
        for d in drones.values():
            d.policy_weights = policy_deadhand.copy()

    start_wall = time.monotonic()
    if args.standalone:
        for d in drones.values():
            d.force_autonomous(start_wall)

    if args.target_pos:
        try:
            vals = [float(v) for v in args.target_pos.replace(",", " ").split()]
            if len(vals) == 3:
                maze.set_target_position((vals[0], vals[1], vals[2]))
        except ValueError:
            log.warning("Invalid --target-pos value: %s", args.target_pos)
    target_pos = maze.target_position()
    rng = random.Random()
    frame_times: Dict[int, Deque[float]] = {did: deque(maxlen=512) for did in drone_ids}
    speed_ema: Dict[int, float] = {did: 0.0 for did in drone_ids}
    next_telemetry_sim = {did: start_wall + i * 0.002 for i, did in enumerate(drone_ids)}
    next_opponents_sim = start_wall + 0.2
    next_video = {did: start_wall + i * 0.013 for i, did in enumerate(drone_ids)}
    next_cam_status = {did: start_wall + 0.4 + i * 0.05 for i, did in enumerate(drone_ids)}
    next_debug = start_wall
    next_overlay = start_wall
    next_console = start_wall + 1.0
    next_record = start_wall
    last_rec_wall = start_wall
    dead_hand_at = (float(args.dead_hand_at)
                    if (args.dead_hand_at is not None and args.dead_hand_at >= 0.0)
                    else None)
    dead_hand_done = dead_hand_at is None
    rf_jam_at = (float(args.rf_jam_at)
                 if (args.rf_jam_at is not None and args.rf_jam_at >= 0.0)
                 else None)
    rf_jam_started = rf_jam_at is None
    rf_jam_ended = rf_jam_at is None or args.rf_jam_duration <= 0.0
    selected_id = drone_ids[0]
    camera_mode = str(args.camera_mode)
    CAMERA_MODES = ("top", "third", "fpv")
    running = True

    metrics = {
        "onboard_detect_time": None,
        "server_detect_time": None,
        "onboard_detect_drone": None,
        "t0": start_wall,
    }

    def reset_target_metrics() -> None:
        metrics["onboard_detect_time"] = None
        metrics["server_detect_time"] = None
        metrics["onboard_detect_drone"] = None
        for d in drones.values():
            d.detection = TargetDetection()
            d.server_tracking_config_seen = False
            d.server_tracking_time = 0.0

    def set_mothership(online: bool, now: float) -> None:
        """Switch the combat sortie between central guidance and dead-hand."""
        nonlocal mothership_online
        if training is None:
            return
        if online == mothership_online:
            return
        mothership_online = online
        training.mothership_online = online
        training._guidance.clear()
        if swarm_mind is not None:
            swarm_mind.reset()
        regime_policy = policy_online if online else policy_deadhand
        for d in drones.values():
            d.policy_weights = (None if regime_policy is None
                                else regime_policy.copy())
            if online:
                d.clear_dead_hand(now)
            else:
                d.force_dead_hand(now)
        if online:
            print("[DEAD-HAND] mothership link restored -> central guidance resumed",
                  flush=True)
        else:
            print("[DEAD-HAND] mothership link lost -> autonomous swarm combat "
                  "(ESP-NOW consensus, no central guidance)", flush=True)

    def respawn_swarm(now: float) -> None:
        positions = maze.spawn_positions(args.drones)
        for i, did in enumerate(drone_ids):
            drones[did].reset(positions[i], now)
            speed_ema[did] = 0.0
            frame_times[did].clear()
        reset_target_metrics()
        if training is not None and swarm_mind is not None:
            swarm_mind.reset()
            if not mothership_online:
                for d in drones.values():
                    d.force_dead_hand(now)

    fpv_wall = FpvWall(title="SWARM FPV WALL",
                       enabled=bool(args.fpv_wall and not headless))

    def handle_key(key: int, now: float) -> None:
        nonlocal selected_id, running, camera_mode
        if key in (ord('b'), ord('B')):
            bridge.set_control_blackhole(not bridge.blackhole_control)
            print(f"[KEY B] Server ControlPacket link: "
                  f"{'LOST (blackhole ON)' if bridge.blackhole_control else 'ONLINE'}")
        elif key in (ord('j'), ord('J')):
            radio.set_rf_jammed(not radio.rf_jammed(now))
            print(f"[KEY J] 2.4 GHz RF band: "
                  f"{'JAMMED (IR fallback arming)' if radio.rf_jammed(now) else 'CLEAR'}")
        elif key in (ord('t'), ord('T')):
            if training is not None:
                training.scatter_all(
                    avoid_xy=(drones[selected_id].position[0], drones[selected_id].position[1]))
                print("[KEY T] All mannequins scattered to random cells")
            else:
                pos = maze.move_target_random(rng)
                reset_target_metrics()
                print(f"[KEY T] Target moved to ({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:.2f})")
        elif key in (ord('m'), ord('M')) and training is not None:
            mq = training.teleport_next_random(
                avoid_xy=(drones[selected_id].position[0], drones[selected_id].position[1]))
            print(f"[KEY M] Mannequin #{mq.mannequin_id} "
                  f"({'ARMED' if mq.armed else 'decoy'}) moved to cell ({mq.row},{mq.col})")
        elif key in (ord('p'), ord('P')) and training is not None:
            training.patrol_paused = not training.patrol_paused
            print(f"[KEY P] Mannequin patrol "
                  f"{'PAUSED' if training.patrol_paused else 'RESUMED'}")
        elif key in (ord('h'), ord('H')):
            if training is not None:
                set_mothership(not mothership_online, now)
            else:
                bridge.set_control_blackhole(True)
                for d in drones.values():
                    d.force_dead_hand(now)
                print("[KEY H] Mothership loss emulated: ControlPacket blackholed, "
                      "dead-hand latched on all drones")
        elif key in (ord('w'), ord('W')) and training is not None:
            mq = training.surrender_nearest_armed(
                drones[selected_id].position, now)
            if mq is None:
                print("[KEY W] No armed mannequins left to surrender")
            else:
                print(f"[KEY W] Mannequin #{mq.mannequin_id} drops weapon "
                      f"and raises WHITE FLAG")
        elif key in (ord('f'), ord('F')) and training is not None:
            training.enemy_fire_enabled = not training.enemy_fire_enabled
            print(f"[KEY F] Enemy gunfire "
                  f"{'ON' if training.enemy_fire_enabled else 'OFF'}")
        elif key in (ord('r'), ord('R')):
            respawn_swarm(now)
            if training is not None:
                training._guidance.clear()
                if training.assault:
                    training.reset_assault(now)
            if pvo is not None:
                pvo.reset(now)
            print("[KEY R] Swarm respawned at launch room")
        elif key in (ord('c'), ord('C')):
            idx = drone_ids.index(selected_id)
            selected_id = drone_ids[(idx + 1) % len(drone_ids)]
            print(f"[KEY C] Observed unit -> drone {selected_id} "
                  f"(camera={camera_mode.upper()})")
        elif key in (ord('v'), ord('V')):
            idx = CAMERA_MODES.index(camera_mode)
            camera_mode = CAMERA_MODES[(idx + 1) % len(CAMERA_MODES)]
            print(f"[KEY V] Camera mode -> {camera_mode.upper()}")
        elif key in (ord('n'), ord('N')):
            fpv_wall.set_enabled(not fpv_wall.enabled)
            print(f"[KEY N] FPV wall {'ON' if fpv_wall.enabled else 'OFF'}")
        elif key in (ord('q'), ord('Q'), 27):
            running = False

    ray_line_ids: Dict[int, List[int]] = {
        did: [-1] * SWARM_TOF_COUNT for did in drone_ids}
    overlay_id = -1
    gui = not headless

    # ------------------------------------------------------------ main loop
    gui = not headless
    # FPV frames use TinyRenderer in both GUI and DIRECT modes: consistent
    # software shading across platforms (hardware OpenGL can leave white
    # surfaces nearly black on macOS) and matches the onboard CV tuning.
    renderer = p.ER_TINY_RENDERER
    last_wall = start_wall
    sim_now = start_wall
    accum = 0.0
    sim_steps = 0
    try:
        while running:
            try:
                if not p.isConnected(physicsClientId=client):
                    print("[sim] PyBullet window closed")
                    break
            except Exception:
                break
            wall_now = time.monotonic()
            accum += min(wall_now - last_wall, 0.60)
            last_wall = wall_now
            now = wall_now

            # 1. Drain server -> drone packets (once per outer iteration).
            for did, drone in drones.items():
                for kind, pkt, recv_time in bridge.client(did).poll():
                    drone.handle_packet(kind, pkt, recv_time, now)

            # 2. Fixed-step simulation catch-up: rendering can be expensive,
            # so multiple physics/control steps are executed to stay real-time.
            # In GUI mode rendering is disabled during the batch and re-enabled
            # for the final step so the viewer still refreshes every iteration.
            substeps = 0
            n_steps = min(40, int((accum + 1e-9) / PHYSICS_DT))
            if gui and n_steps > 1:
                try:
                    p.configureDebugVisualizer(
                        p.COV_ENABLE_RENDERING, 0, physicsClientId=client)
                except Exception:
                    pass
            for k in range(n_steps):
                try:
                    connected = p.isConnected(physicsClientId=client)
                except Exception:
                    connected = False
                if not connected:
                    print("[sim] PyBullet window closed")
                    running = False
                    break
                try:
                    if gui and n_steps > 1 and k == n_steps - 1:
                        try:
                            p.configureDebugVisualizer(
                                p.COV_ENABLE_RENDERING, 1, physicsClientId=client)
                        except Exception:
                            pass
                    sim_steps += 1
                    sim_now = start_wall + sim_steps * PHYSICS_DT
                    if (training is not None and dead_hand_at is not None and
                            not dead_hand_done and
                            sim_now >= start_wall + dead_hand_at):
                        dead_hand_done = True
                        set_mothership(False, sim_now)
                    if (rf_jam_at is not None and not rf_jam_started and
                            sim_now >= start_wall + rf_jam_at):
                        rf_jam_started = True
                        radio.set_rf_jammed(True, sim_now)
                        print(f"[RF-JAM] 2.4 GHz band suppressed at t="
                              f"{sim_now - start_wall:.1f}s; IR fallback will arm",
                              flush=True)
                    if (not rf_jam_ended and rf_jam_started and
                            sim_now >= start_wall + rf_jam_at + args.rf_jam_duration):
                        rf_jam_ended = True
                        radio.set_rf_jammed(False, sim_now)
                        print(f"[RF-JAM] 2.4 GHz band restored at t="
                              f"{sim_now - start_wall:.1f}s", flush=True)
                    if pvo is not None:
                        pvo.update_motion(sim_now, PHYSICS_DT)
                    if training is not None:
                        training.update_motion(sim_now, PHYSICS_DT)
                        training.update_fire(sim_now, drones.values())
                        training.update_role_actions(sim_now, drones.values())
                        if mothership_online and training.mothership_destroyed:
                            set_mothership(False, sim_now)
                        if mothership_online and not training.mothership_destroyed:
                            for did, drone in drones.items():
                                if not getattr(drone, "shot_down", False):
                                    training.guide_drone(drone, sim_now)
                        else:
                            training.update_surrender(sim_now, drones.values())
                            if swarm_mind is not None:
                                if args.map_setup:
                                    done = swarm_mind.update_mapping(
                                        sim_now, PHYSICS_DT, drones, radio)
                                    if done and not map_setup_saved:
                                        exported = swarm_mind.export_map()
                                        save_map(
                                            map_path,
                                            maze_name=maze.name,
                                            seed=maze.seed,
                                            rows=maze.rows,
                                            cols=maze.cols,
                                            cell_size=maze.cell_size,
                                            cells=exported["cells"],
                                            sectors=exported["sectors"],
                                            extra={"coverage": exported["coverage"]},
                                        )
                                        map_setup_saved = True
                                        print(
                                            f"[MAP-SETUP] saved {map_path}: "
                                            f"{len(exported['cells'])} cells, "
                                            f"coverage={exported['coverage']:.0%}",
                                            flush=True)
                                        running = False
                                else:
                                    swarm_mind.update(sim_now, PHYSICS_DT, drones, radio)
                    for did, drone in drones.items():
                        drone.step_control(sim_now, PHYSICS_DT, radio, target_pos)
                    p.stepSimulation(physicsClientId=client)
                    if training is not None:
                        for did, drone in drones.items():
                            if not getattr(drone, "shot_down", False):
                                training.check_hits(drone, sim_now)
                        training.update_pyro(sim_now, drones.values())
                    radio.update(sim_now, drones, target_pos)
                    for did, drone in drones.items():
                        if not getattr(drone, "shot_down", False):
                            drone.update_contacts(maze, sim_now)
                        if sim_now >= next_telemetry_sim[did]:
                            next_telemetry_sim[did] = sim_now + 0.02
                            pkt, raw = drone.make_telemetry(sim_now)
                            bridge.client(did).send_telemetry(pkt)
                    if training is not None and sim_now >= next_opponents_sim:
                        next_opponents_sim = sim_now + 0.2
                        lx, ly = maze.start_center
                        items = []
                        for mq in training.mannequins:
                            flags = 1 if training.is_threat(mq) else 0
                            if mq.surrendered:
                                flags |= 2
                            if getattr(mq, "down", False):
                                flags |= 4
                            items.append((mq.mannequin_id, mq.x - lx,
                                          mq.y - ly, flags))
                        client_net = bridge.clients.get(drone_ids[0])
                        if client_net is not None:
                            client_net.send_raw_telemetry(
                                pack_sim_opponents(items))
                    accum -= PHYSICS_DT
                    substeps += 1
                except Exception as exc:
                    try:
                        still_connected = p.isConnected(physicsClientId=client)
                    except Exception:
                        still_connected = False
                    if not still_connected:
                        print("[sim] PyBullet window closed")
                        running = False
                        break
                    raise
            if accum > 0.5:
                accum = 0.0
            if not running:
                break

            # 3. Metrics / detection tracking from the latest physics state.
            if training is not None:
                metrics["training_text"] = training.status_text()
                if swarm_mind is not None and not mothership_online:
                    metrics["swarm_text"] = swarm_mind.status_text()
                else:
                    metrics["swarm_text"] = ""
            if pvo is not None:
                metrics["pvo_text"] = pvo.status_text()
            for did, drone in drones.items():
                drone._read_pose()
                if drone.state in (SWARM_STATE_ARMED, SWARM_STATE_AUTONOMOUS_SWARM):
                    if not drone.touching_wall:
                        hv = math.hypot(drone.velocity[0], drone.velocity[1])
                        speed_ema[did] = speed_ema[did] * 0.98 + hv * 0.02
                det = drone.detection
                if det.found:
                    if metrics["onboard_detect_time"] is None:
                        metrics["onboard_detect_time"] = det.timestamp
                        metrics["onboard_detect_drone"] = did
                if drone.server_tracking_time > 0.0 and metrics["server_detect_time"] is None:
                    metrics["server_detect_time"] = drone.server_tracking_time

            # 4. Render at most one due FPV frame per outer iteration so a
            # slow software renderer cannot stall physics catch-up.
            if cv2 is not None and not args.no_video:
                due = [did for did in drone_ids if now >= next_video[did]]
                if due:
                    did = min(due, key=lambda d: next_video[d])
                    drone = drones[did]
                    fps, quality, frame_size, width, height, cvq = drone.effective_cam_config()
                    next_video[did] = now + 1.0 / max(1, fps)
                    frame = drone.render_fpv(width, height, renderer=renderer)
                    if frame is not None:
                        drone.process_camera_frame(frame, now)
                        if training is not None:
                            training.observe_white_flag(drone, now)
                        try:
                            ok, buf = cv2.imencode(
                                ".jpg", frame,
                                [int(cv2.IMWRITE_JPEG_QUALITY), int(cvq)])
                        except Exception:
                            ok, buf = False, None
                        if ok and buf is not None:
                            jpeg = buf.tobytes()
                            flags = VIDEO_FLAG_KEYFRAME if (drone.frames_sent % 30 == 0) else 0
                            bridge.client(did).send_video_frame(jpeg, drone.frames_sent, flags)
                            drone.frames_sent += 1
                            ft = frame_times[did]
                            ft.append(now)
                            while ft and (now - ft[0]) > 2.0:
                                ft.popleft()
                            if len(ft) >= 2 and (ft[-1] - ft[0]) > 1e-6:
                                drone.actual_fps = (len(ft) - 1) / (ft[-1] - ft[0])
                            else:
                                drone.actual_fps = 0.0

            # 5. CamStatus at 1 Hz.
            for did, drone in drones.items():
                if now >= next_cam_status[did]:
                    next_cam_status[did] = now + 1.0
                    fps_actual = int(round(getattr(drone, "actual_fps", 0.0)))
                    pkt, raw = drone.make_cam_status(now, fps_actual)
                    bridge.client(did).send_cam_status(pkt)

            # 6. Keyboard hotkeys.
            if gui:
                try:
                    events = p.getKeyboardEvents(physicsClientId=client)
                    for key, state in events.items():
                        if state & p.KEY_WAS_TRIGGERED:
                            handle_key(key, now)
                except Exception:
                    pass

            # 7. Debug ray visualisation (red = bumper < 450 mm).
            if gui and now >= next_debug:
                next_debug = now + 0.066
                for did, drone in drones.items():
                    ids = ray_line_ids[did]
                    for i in range(min(SWARM_TOF_COUNT, len(drone.ray_visuals))):
                        start, end, bumper = drone.ray_visuals[i]
                        color = [1.0, 0.1, 0.1] if bumper else [0.1, 1.0, 0.1]
                        try:
                            ids[i] = p.addUserDebugLine(
                                start, end, color, lineWidth=2.0, lifeTime=0.0,
                                replaceItemUniqueId=ids[i], physicsClientId=client)
                        except Exception:
                            pass
                # Gunfire tracers and PVO missile trails (short-lived lines).
                extra_lines = []
                if training is not None:
                    extra_lines.extend(training.debug_lines(sim_now))
                if pvo is not None:
                    extra_lines.extend(pvo.debug_lines(sim_now))
                for a, b, col in extra_lines[:64]:
                    try:
                        p.addUserDebugLine(
                            a, b, [float(col[0]), float(col[1]), float(col[2])],
                            lineWidth=2.5, lifeTime=0.16, physicsClientId=client)
                    except Exception:
                        pass

            # 8. Observer camera + overlay.
            if gui:
                sel = drones[selected_id]
                try:
                    # Top-down view: the ceiling visual becomes transparent
                    # (its collision stays solid for the drones).
                    maze.set_ceiling_visible(camera_mode != "top")
                    target, dist, yaw, pitch, _fov = _camera_pose(
                        camera_mode, sel, maze, args.camera_distance)
                    p.resetDebugVisualizerCamera(
                        dist, yaw, pitch, target, physicsClientId=client)
                except Exception:
                    pass
                if now >= next_overlay:
                    next_overlay = now + 0.2
                    text = build_overlay(
                        args, maze, drones, selected_id, bridge, radio,
                        speed_ema, metrics, now, start_wall, camera_mode)
                    pos = (sel.position[0], sel.position[1], sel.position[2] + 1.0)
                    try:
                        overlay_id = p.addUserDebugText(
                            text, pos, textColorRGB=[1.0, 1.0, 1.0],
                            textSize=0.65, lifeTime=0.0,
                            replaceItemUniqueId=overlay_id, physicsClientId=client)
                    except Exception:
                        pass
                    if fpv_wall.enabled:
                        fpv_wall.update(list(drones.values()),
                                        text.split("\n")[:3])

            # 8b. Video recording of the observer camera view (with HUD).
            if record_writer is not None and now >= next_record:
                next_record = now + 1.0 / rec_fps
                try:
                    # Match the GUI observer view: top-down recording needs
                    # the indoor ceiling visual hidden so it does not block
                    # the camera.
                    maze.set_ceiling_visible(camera_mode != "top")
                    rec_drone = drones[selected_id]
                    target, dist, yaw, pitch, fov = _camera_pose(
                        camera_mode, rec_drone, maze, args.camera_distance)
                    vm = p.computeViewMatrixFromYawPitchRoll(
                        target, dist, yaw, pitch, 0, 2)
                    pm = p.computeProjectionMatrixFOV(
                        fov, float(rec_w) / float(rec_h), 0.05, 150.0)
                    img = p.getCameraImage(
                        rec_w, rec_h, viewMatrix=vm, projectionMatrix=pm,
                        shadow=0, lightDirection=(-0.4, -0.3, -1.0),
                        lightColor=(1.0, 1.0, 1.0), lightDistance=20.0,
                        renderer=(p.ER_BULLET_HARDWARE_OPENGL if gui
                                  else p.ER_TINY_RENDERER),
                        flags=p.ER_NO_SEGMENTATION_MASK,
                        physicsClientId=client)
                    arr = np.asarray(img[2])
                    if arr.ndim == 1:
                        arr = arr.reshape(rec_h, rec_w, -1)
                    arr = arr[:, :, :3].astype(np.uint8)
                    frame = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                    overlay_text = build_overlay(
                        args, maze, drones, selected_id, bridge, radio,
                        speed_ema, metrics, now, start_wall, camera_mode)
                    for i, line in enumerate(overlay_text.split("\n")[:9]):
                        safe = line.encode("ascii", "replace").decode("ascii")
                        y = 20 + i * 16
                        cv2.putText(frame, safe, (10, y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                                    (0, 0, 0), 3, cv2.LINE_AA)
                        cv2.putText(frame, safe, (10, y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                                    (255, 255, 255), 1, cv2.LINE_AA)
                    # Duplicate frames when rendering is slower than the
                    # target fps so the video keeps real-time pacing.
                    elapsed = max(0.0, now - last_rec_wall)
                    last_rec_wall = now
                    copies = int(max(1, min(60, round(elapsed * rec_fps))))
                    for _ in range(copies):
                        record_writer.write(frame)
                    recorded_frames += copies
                except Exception as exc:
                    log.debug("record frame failed: %s", exc)

            # 9. Console statistics (and optional CSV log) at 1 Hz.
            if now >= next_console:
                next_console = now + 1.0
                print_console_stats(args, maze, drones, bridge, radio,
                                    speed_ema, metrics, now, start_wall)
                if csv_writer is not None:
                    t_rel = now - start_wall
                    ob_t = metrics.get("onboard_detect_time")
                    sv_t = metrics.get("server_detect_time")
                    ob_s = "" if ob_t is None else f"{ob_t - start_wall:.3f}"
                    sv_s = "" if sv_t is None else f"{sv_t - start_wall:.3f}"
                    for did in sorted(drones):
                        d = drones[did]
                        ping = (d.last_control_latency_ms
                                if d.have_server and (now - d.last_control_rx_time) < 0.5
                                else "")
                        tof = d.tof_mm
                        csv_writer.writerow([
                            f"{t_rel:.2f}", did,
                            STATE_NAMES.get(d.state, d.state),
                            f"{d.position[0]:.3f}", f"{d.position[1]:.3f}",
                            f"{d.position[2]:.3f}", f"{d.roll_deg:.1f}",
                            f"{d.pitch_deg:.1f}", f"{d.yaw_cw_deg:.1f}",
                            f"{speed_ema[did]:.3f}", d.wall_touches, ping,
                            f"{getattr(d, 'actual_fps', 0.0):.1f}",
                            d.battery_mv, int(d.detection.found),
                            d.detection.dist_mm, tof[SWARM_TOF_FRONT],
                            tof[SWARM_TOF_LEFT], tof[SWARM_TOF_RIGHT],
                            tof[SWARM_TOF_REAR], tof[SWARM_TOF_DOWN],
                            ob_s, sv_s,
                            "" if training is None else training.armed_hits,
                            int(d.white_flag.found),
                            "" if training is None else training.white_flag_recognitions,
                            "" if training is None else sum(
                                1 for m in training.mannequins if m.surrendered),
                            "" if training is None else training.intercepted,
                            "" if training is None else training.breaches,
                            ("" if training is None else
                             (1 if mothership_online else 0)),
                            ("" if (training is None or mothership_online or
                                    swarm_mind is None)
                             else swarm_mind.leader_id),
                            "" if training is None else training.sprint_launches,
                            "" if training is None else f"{training.last_hit_speed:.2f}",
                            "" if training is None else f"{training.max_hit_speed:.2f}",
                            "" if training is None else training.pyro_launches,
                            "" if training is None else training.pyro_detonations,
                            "" if training is None else training.pyro_hits,
                            "" if training is None else training.gun_shots,
                            "" if training is None else training.gun_hits,
                            "" if training is None else training.evasions,
                            ("" if pvo is None else
                             sum(1 for e in pvo.enemies if e.alive)),
                            "" if pvo is None else pvo.intercepts,
                            "" if pvo is None else pvo.impacts,
                            int(d.ir_fallback_active),
                        ])
                    try:
                        csv_file.flush()
                    except Exception:
                        pass

            if args.duration > 0.0 and (now - start_wall) >= args.duration:
                running = False

            if substeps == 0:
                time.sleep(max(0.001, PHYSICS_DT - accum))

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        bridge.stop()
        try:
            fpv_wall.close()
        except Exception:
            pass
        if record_writer is not None:
            try:
                record_writer.release()
            except Exception:
                pass
            print(f"[record] saved {recorded_frames} frames -> {args.record}")
        if csv_file is not None:
            try:
                csv_file.close()
            except Exception:
                pass
        try:
            p.disconnect(physicsClientId=client)
        except Exception:
            pass

    elapsed = time.monotonic() - start_wall
    print("\n=== SWARM SITL final summary ===")
    print_console_stats(args, maze, drones, bridge, radio, speed_ema, metrics,
                        time.monotonic(), start_wall, final=True)
    print(f"Simulation wall time: {elapsed:.1f} s")
    return 0


def _detect_text(metrics: dict) -> str:
    onboard = metrics.get("onboard_detect_time")
    server = metrics.get("server_detect_time")
    t0 = metrics.get("t0", 0.0)
    if onboard is None and server is None:
        return "TARGET: searching"
    parts = []
    if onboard is not None:
        parts.append(f"onboard {onboard - t0:.1f}s (d{metrics.get('onboard_detect_drone')})")
    if server is not None:
        parts.append(f"server {server - t0:.1f}s")
    return "TARGET: FOUND " + ", ".join(parts)


def _ping_value(bridge: SwarmNetBridge, drones: Dict[int, VirtualDrone],
                now: float) -> str:
    vals = []
    for did, d in drones.items():
        if d.have_server and (now - d.last_control_rx_time) < 0.5:
            vals.append(d.last_control_latency_ms)
    if not vals:
        return "--"
    return f"{sum(vals) / len(vals):.1f} ms"


def build_overlay(args, maze: Maze, drones: Dict[int, VirtualDrone], selected_id: int,
                  bridge: SwarmNetBridge, radio: SwarmRadio,
                  speed_ema: Dict[int, float], metrics: dict,
                  now: float, start_wall: float,
                  camera_mode: str = "top") -> str:
    sel = drones[selected_id]
    link = "LINK-LOST(B)" if bridge.blackhole_control else "ONLINE"
    if radio.rf_jammed(now):
        link += " RF-JAM"
    ir_act = radio.active_ir_drones()
    if ir_act:
        link += f" IR({len(ir_act)})"
    state = STATE_NAMES.get(sel.state, str(sel.state))
    lines = [
        f"SWARM SITL | {maze.name} | drones={len(drones)} | {link} | "
        f"cam={camera_mode.upper()}(V)",
        _detect_text(metrics),
        f"cam=drone{selected_id} [{state}] det={'YES' if sel.detection.found else 'no'} "
        f"wall={sel.wall_touches} v={speed_ema[selected_id]:.2f}m/s",
        f"ping={_ping_value(bridge, drones, now)}  fps={getattr(sel, 'actual_fps', 0.0):.1f}  "
        f"batt={sel.battery_mv / 1000.0:.2f}V",
        f"tof {_short_tof(sel)}",
        f"ESPNOW tx={radio.stats['tx_beacons']} relay={radio.stats['relay_originated']} "
        f"hops={radio.stats['relay_max_hops']}",
        f"IR active={len(ir_act)} tx={radio.stats['tx_ir_beacons']} "
        f"rx={radio.stats['rx_ir_beacons']}",
    ]
    if metrics.get("training_text"):
        lines.append(str(metrics["training_text"]))
    if metrics.get("swarm_text"):
        lines.append(str(metrics["swarm_text"]))
    if metrics.get("pvo_text"):
        lines.append(str(metrics["pvo_text"]))
    return "\n".join(lines)


def print_console_stats(args, maze: Maze, drones: Dict[int, VirtualDrone],
                        bridge: SwarmNetBridge, radio: SwarmRadio,
                        speed_ema: Dict[int, float], metrics: dict,
                        now: float, start_wall: float, final: bool = False) -> None:
    mode = "BLACKHOLE" if bridge.blackhole_control else "ONLINE"
    if radio.rf_jammed(now):
        mode += "+RF-JAM"
    rel = now - start_wall
    print(f"\n[t={rel:6.1f}s] maze={maze.name} mode={mode} "
          f"target={_detect_text(metrics)}")
    for did in sorted(drones):
        d = drones[did]
        ping = (f"{d.last_control_latency_ms:.1f}ms"
                if d.have_server and (now - d.last_control_rx_time) < 0.5 else "--")
        print(f"  d{did} {STATE_NAMES.get(d.state, d.state):<13} "
              f"z={d.position[2]:.2f} rp=({d.roll_deg:+.0f},{d.pitch_deg:+.0f}) "
              f"wall={d.wall_touches:<3} speed={speed_ema[did]:.2f}m/s "
              f"ping={ping:<8} fps={getattr(d, 'actual_fps', 0.0):4.1f} "
              f"batt={d.battery_mv}mV det={'Y' if d.detection.found else '-'} "
              f"tof[{_short_tof(d)}]")
    rs = radio.stats
    bs = bridge.stats
    print(f"  net: ctrl_rx={bs['control_rx']} blackholed={bs['control_blackholed']} "
          f"cam_cfg={bs['cam_config_rx']} mission={bs['mission_target_rx']} | "
          f"espnow tx={rs['tx_beacons']} rx={rs['rx_beacons']} "
          f"relay orig={rs['relay_originated']} fwd={rs['relay_forwarded']} "
          f"max_hops={rs['relay_max_hops']} | "
          f"IR active={len(radio.active_ir_drones())} "
          f"tx_b={rs['tx_ir_beacons']} rx_b={rs['rx_ir_beacons']} "
          f"tx_m={rs['tx_ir_missions']} rx_m={rs['rx_ir_missions']} "
          f"act={rs['ir_activations']}")
    if metrics.get("training_text"):
        print(f"  {metrics['training_text']}")
    if metrics.get("swarm_text"):
        print(f"  {metrics['swarm_text']}")
    if metrics.get("pvo_text"):
        print(f"  {metrics['pvo_text']}")
    if final:
        for did in sorted(drones):
            d = drones[did]
            print(f"  d{did} wall_touches={d.wall_touches} "
                  f"avg_corridor_speed={speed_ema[did]:.2f} m/s "
                  f"state={STATE_NAMES.get(d.state, d.state)} "
                  f"battery={d.battery_mv} mV")


def main(argv=None) -> int:
    args = parse_args(argv)
    return run_simulation(args)


if __name__ == "__main__":
    raise SystemExit(main())
