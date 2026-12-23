#!/usr/bin/env python3
"""Record zoomed, high-quality training videos for every SITL location.

Each location runs the building-assault training scenario with five drones,
trained guided policy, location-specific mannequins/weather and a zoomed
observer camera.  A 16x16-friendly HUD and projected drone/threat markers
make the action readable even in large locations.

Usage:
    python tools/record_training_videos.py
    python tools/record_training_videos.py --scenes apartment,labyrinth_1
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pybullet as p

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _p in (str(_SIM), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from maze_builder import MazeBuilder  # noqa: E402
from racing import _ensure_scene  # noqa: E402
from swarm_intellect import SwarmConfig, SwarmMind  # noqa: E402
from swarm_radio import SwarmRadio  # noqa: E402
from train_all_cycle import LOCATIONS  # noqa: E402
from training_scenario import TrainingScenario  # noqa: E402
from virtual_drone import (  # noqa: E402
    VirtualDrone,
    assign_mixed_roles,
    load_white_flag_classifier,
)
from weather import weather_for_scene  # noqa: E402

PHYSICS_DT = 0.01


def _load_policy(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    try:
        data = np.load(str(path))
        return np.asarray(data["weights"], dtype=np.float64)
    except Exception:
        return None


def _project(pos, vm: np.ndarray, pm: np.ndarray,
             width: int, height: int) -> Optional[Tuple[int, int]]:
    v = np.array([float(pos[0]), float(pos[1]), float(pos[2]), 1.0])
    clip = pm @ vm @ v
    if clip[3] <= 1e-5:
        return None
    ndc = clip[:3] / clip[3]
    if abs(ndc[0]) > 1.25 or abs(ndc[1]) > 1.25:
        return None
    x = int(round((ndc[0] + 1.0) * 0.5 * width))
    y = int(round((1.0 - ndc[1]) * 0.5 * height))
    return x, y


def _label(frame: np.ndarray, text: str, pos: Tuple[int, int],
           color=(255, 255, 255), scale: float = 0.62) -> None:
    x, y = pos
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2, cv2.LINE_AA)


def _draw_marker(frame: np.ndarray, xy: Tuple[int, int], label: str,
                 color: Tuple[int, int, int], radius: int = 4,
                 label_dy: int = 0) -> None:
    x, y = xy
    # Thin hollow ring + offset caption; never paint over the drone/target.
    cv2.circle(frame, (x, y), radius + 1, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), radius, color, 1, cv2.LINE_AA)
    tx, ty = x + radius + 3, y - radius - 4 + label_dy
    cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, color, 1, cv2.LINE_AA)


def _annotate(frame: np.ndarray, scene: str, seed: int, t: float,
              sc: TrainingScenario, drones: List[VirtualDrone],
              weather_name: str, camera_mode: str) -> np.ndarray:
    h, w = frame.shape[:2]
    threats = sum(1 for m in sc.mannequins if sc.is_threat(m))
    surrendered = sum(1 for m in sc.mannequins if m.surrendered)
    overlay = frame.copy()
    bar = 118 if h >= 800 else 96
    cv2.rectangle(overlay, (0, 0), (w, bar), (12, 14, 18), -1)
    frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0)
    title = f"SWARM TRAINING  |  {scene}  |  seed={seed}  |  {w}x{h}@{camera_mode} swarm-follow"
    line2 = (f"t={t:4.1f}s  drones={len(drones)}  threats={threats}  "
             f"surrendered={surrendered}  staggered={sc.stagger_events}  "
             f"losses={sc.drone_losses}  mothership="
             f"{'OFFLINE' if sc.mothership_destroyed else 'ON'}  "
             f"weather={weather_name}")
    line3 = ("rings: green=RAM orange=PYR yellow=SCT magenta=SHK; "
             "red=T armed; yellow=flag  "
             f"flash={sc.flashbangs} smoke={sc.smokes} "
             f"shock={sc.shock_zaps}")
    _label(frame, title, (18, 32), (255, 255, 255), 0.82 if h >= 800 else 0.64)
    _label(frame, line2, (18, 68), (190, 225, 255), 0.62 if h >= 800 else 0.50)
    _label(frame, line3, (18, 101 if h >= 800 else 86),
           (210, 210, 210), 0.48 if h >= 800 else 0.40)
    return frame


def _record_frame_markers(frame: np.ndarray, drones: List[VirtualDrone],
                          sc: TrainingScenario, vm: np.ndarray,
                          pm: np.ndarray, width: int, height: int) -> None:
    role_colors = {
        "ram": (80, 255, 120),
        "pyro": (0, 170, 255),
        "scout": (0, 230, 255),
        "shock": (255, 120, 255),
    }
    for d in drones:
        xy = _project(d.position, vm, pm, width, height)
        if xy is not None:
            role = str(getattr(d, "swarm_role", "ram"))
            down = bool(getattr(d, "shot_down", False))
            color = (90, 90, 90) if down else role_colors.get(role,
                                                               (80, 255, 120))
            _draw_marker(frame, xy, f"D{d.drone_id}", color, 4,
                         label_dy=-(int(getattr(d, "drone_id", 1)) % 3) * 9)
    for m in sc.mannequins:
        if getattr(m, "down", False):
            continue
        z = 0.95 if not m.surrendered else 1.35
        xy = _project((m.x, m.y, z), vm, pm, width, height)
        if xy is None:
            continue
        if m.surrendered:
            _draw_marker(frame, xy, f"F{m.mannequin_id}", (80, 230, 255), 5)
        elif sc.is_threat(m):
            _draw_marker(frame, xy, f"T{m.mannequin_id}", (70, 70, 255), 5)


def _write_video(out_path: Path, frames_iter, width: int, height: int,
                 fps: int) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        count = 0
        try:
            for frame in frames_iter:
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
                count += 1
        finally:
            proc.stdin.close()
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc}")
        return count
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer for {out_path}")
    count = 0
    try:
        for frame in frames_iter:
            writer.write(frame)
            count += 1
    finally:
        writer.release()
    return count


def record_location(scene: str, cond: dict, *, width: int, height: int,
                    fps: int, duration: float, drones: int,
                    out_dir: Path, policy: Optional[np.ndarray]) -> Path:
    seed = int(cond["seed"])
    camera_mode = "top"
    t0 = time.time()
    client = -1
    renderer = p.ER_TINY_RENDERER
    try:
        client = p.connect(p.GUI, options="--width=320 --height=240")
        renderer = p.ER_BULLET_HARDWARE_OPENGL
    except Exception:
        client = -1
    if client < 0:
        client = p.connect(p.DIRECT)
        renderer = p.ER_TINY_RENDERER
    else:
        try:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
            p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0,
                                       physicsClientId=client)
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0,
                                       physicsClientId=client)
        except Exception:
            pass
    try:
        maze = _ensure_scene(client, scene, seed,
                             scale=float(cond.get("scale", 1.0)))
        weather = weather_for_scene(scene, seed)
        sc = TrainingScenario(
            client, maze, rng=random.Random(seed * 13 + 5),
            count=int(cond["mannequins"]), armed_ratio=1.0,
            mannequin_speed=float(cond["speed"]), surrender_distance=2.0,
            assault=True, assault_headstart=float(cond["headstart"]),
            ram_sprint=True, shooters=2, evade=True,
            robot_dogs=int(cond.get("robot_dogs", 0)))
        spawn = maze.spawn_positions(drones)
        drone_list: List[VirtualDrone] = []
        for i in range(drones):
            d = VirtualDrone(i + 1, client, spawn[i], weather=weather,
                             random_seed=(i + 1) * 7919 + maze.seed)
            d.mission.flags = 0
            if policy is not None:
                d.policy_weights = policy.copy()
            d.force_autonomous(0.0)
            drone_list.append(d)
        assign_mixed_roles(drone_list, pyro_count=1)
        swarm_cfg = SwarmConfig.load(str(_SIM / "models" / "swarm_mind.npz"))
        radio = SwarmRadio(range_m=8.0)
        mind = None
        fallback_engaged = False

        n_frames = int(round(duration * fps))
        frame_dt = 1.0 / float(fps)
        out_path = out_dir / f"training_{scene}.mp4"
        # Keep the original full-map zoom/distance; only the look-at point
        # follows the live swarm centroid so the formation stays centred.
        fov = 60.0
        aspect = float(width) / float(height)
        margin = max(0.8, 0.06 * max(maze.width, maze.height))
        tan_half = math.tan(math.radians(fov * 0.5))
        fit_w = (maze.width + 2.0 * margin) / (2.0 * tan_half * aspect)
        fit_h = (maze.height + 2.0 * margin) / (2.0 * tan_half)
        dist = max(fit_w, fit_h)
        cam_x = sum(d.position[0] for d in drone_list) / len(drone_list)
        cam_y = sum(d.position[1] for d in drone_list) / len(drone_list)
        state = {"t": 0.0, "next_fpv": 0.0, "cam_x": cam_x, "cam_y": cam_y}

        def frames():
            nonlocal fallback_engaged, mind
            rng = random.Random(seed * 17 + 3)
            for idx in range(n_frames):
                target_t = idx * frame_dt
                while state["t"] < target_t - 1e-9:
                    state["t"] += PHYSICS_DT
                    sim_now = state["t"]
                    sc.update_motion(sim_now, PHYSICS_DT)
                    sc.update_fire(sim_now, drone_list)
                    sc.update_role_actions(sim_now, drone_list)
                    if not fallback_engaged and not sc.mothership_destroyed:
                        for d in drone_list:
                            if not getattr(d, "shot_down", False):
                                sc.guide_drone(d, sim_now)
                    else:
                        if not fallback_engaged:
                            fallback_engaged = True
                            sc.mothership_online = False
                            for d in drone_list:
                                if not getattr(d, "shot_down", False):
                                    d.force_dead_hand(sim_now)
                            mind = SwarmMind(
                                maze, sc, [d.drone_id for d in drone_list],
                                launch_xy=maze.start_center, config=swarm_cfg)
                        sc.update_surrender(sim_now, drone_list)
                        if mind is not None:
                            mind.update(sim_now, PHYSICS_DT,
                                        {d.drone_id: d for d in drone_list},
                                        radio)
                    for d in drone_list:
                        d.step_control(sim_now, PHYSICS_DT, None, (0.0, 0.0, -10.0))
                    p.stepSimulation(physicsClientId=client)
                    for d in drone_list:
                        if not getattr(d, "shot_down", False):
                            sc.check_hits(d, sim_now)
                            d.update_contacts(maze, sim_now)
                    sc.update_pyro(sim_now, drone_list)
                    if sim_now >= state["next_fpv"]:
                        state["next_fpv"] = sim_now + 0.10
                        for d in drone_list:
                            if (getattr(d, "shot_down", False) or
                                    not d.optics_available(sim_now)):
                                continue
                            if d.training_assess and not d.white_flag.found:
                                f = d.render_fpv(320, 240, renderer=p.ER_TINY_RENDERER)
                                if f is not None:
                                    d.process_camera_frame(f, sim_now)
                                    sc.observe_white_flag(d, sim_now)
                live = [d for d in drone_list
                        if not getattr(d, "shot_down", False)] or drone_list
                cx = sum(d.position[0] for d in live) / len(live)
                cy = sum(d.position[1] for d in live) / len(live)
                state["cam_x"] += (cx - state["cam_x"]) * 0.35
                state["cam_y"] += (cy - state["cam_y"]) * 0.35
                target = (state["cam_x"], state["cam_y"], 0.35)
                yaw, pitch = 0.0, -89.0
                try:
                    maze.set_ceiling_visible(camera_mode != "top")
                except Exception:
                    pass
                vm_list = p.computeViewMatrixFromYawPitchRoll(
                    target, dist, yaw, pitch, 0, 2)
                pm_list = p.computeProjectionMatrixFOV(
                    fov, float(width) / float(height), 0.05, 300.0)
                img = p.getCameraImage(
                    width, height, viewMatrix=vm_list, projectionMatrix=pm_list,
                    shadow=0, lightDirection=(-0.4, -0.3, -1.0),
                    lightColor=(1.0, 1.0, 1.0), lightDistance=20.0,
                    renderer=renderer, flags=p.ER_NO_SEGMENTATION_MASK,
                    physicsClientId=client)
                arr = np.asarray(img[2])
                if arr.ndim == 1:
                    arr = arr.reshape(height, width, -1)
                frame = cv2.cvtColor(arr[:, :, :3].astype(np.uint8),
                                     cv2.COLOR_RGB2BGR)
                vm = np.array(vm_list).reshape(4, 4).T
                pm = np.array(pm_list).reshape(4, 4).T
                _record_frame_markers(frame, drone_list, sc, vm, pm,
                                      width, height)
                frame = _annotate(frame, scene, seed, state["t"], sc,
                                  drone_list, weather.name, camera_mode)
                yield frame

        count = _write_video(out_path, frames(), width, height, fps)
        print(f"[video] {scene}: {count} frames, {width}x{height}@{fps}, "
              f"full-map, intercepted={sc.intercepted} "
              f"breached={sc.breaches} in {time.time() - t0:.1f}s -> {out_path}",
              flush=True)
        return out_path
    finally:
        try:
            p.disconnect(physicsClientId=client)
        except Exception:
            pass


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Record zoomed high-quality training videos")
    ap.add_argument("--out-dir", default=str(_SIM / "recordings"))
    ap.add_argument("--size", default="1600x900", help="frame size WxH")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--drones", type=int, default=4)
    ap.add_argument("--scenes", default="",
                    help="comma-separated subset; default: all 8 cycle locations")
    ap.add_argument("--policy", default=str(_SIM / "models" / "policy_guided.npz"))
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        width, height = [int(v) for v in str(args.size).lower().split("x")]
    except Exception:
        width, height = 1600, 900
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vision = _SIM / "models" / "white_flag_mlp.npz"
    if vision.exists():
        load_white_flag_classifier(str(vision))
    policy = _load_policy(Path(args.policy))
    by_name: Dict[str, dict] = {loc["name"]: loc for loc in LOCATIONS}
    wanted = [s.strip() for s in str(args.scenes).split(",") if s.strip()]
    names = wanted if wanted else [loc["name"] for loc in LOCATIONS]
    for name in names:
        if name not in by_name:
            print(f"[video] unknown location: {name}", file=sys.stderr)
            continue
        record_location(name, by_name[name], width=width, height=height,
                        fps=args.fps, duration=args.duration,
                        drones=args.drones, out_dir=out_dir, policy=policy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
