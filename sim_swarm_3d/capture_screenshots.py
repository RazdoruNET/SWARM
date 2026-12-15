#!/usr/bin/env python3
"""Render galleries of the training process: operator top view, chase and FPV.

For every procedural scene the script builds the building-assault training
scenario (3 defending drones, 5 armed mannequins with head-start), steps the
physics and captures three frames:

* ``*_top.png``   - operator view from above (transparent ceiling);
* ``*_third.png`` - third-person chase of the defending drone in action;
* ``*_fpv.png``   - onboard OV2640 FPV view (white-flag assessment if it
                    happens, otherwise the intercept approach).

Contact sheets ``operator_overview.png`` and ``action_overview.png`` combine
the shots into grids.

Usage:
    python capture_screenshots.py --size 1280x720
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

import pybullet as p

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_SHARED = _HERE.parent / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from maze_builder import MazeBuilder
from sim_runner import _camera_pose
from training_scenario import TrainingScenario
from virtual_drone import VirtualDrone, load_white_flag_classifier

SCENES = [
    ("apartment", 11),
    ("stairwell", 22),
    ("entrance", 33),
    ("outdoor", 44),
    ("parking", 55),
    ("labyrinth_1", 7),
]


def _setup_world(client: int, scene: str, seed: int):
    p.setGravity(0.0, 0.0, -9.81, physicsClientId=client)
    p.setTimeStep(0.01, physicsClientId=client)
    p.setPhysicsEngineParameter(
        fixedTimeStep=0.01, numSolverIterations=50, numSubSteps=1,
        physicsClientId=client)
    maze = MazeBuilder(client).build(scene, seed=seed)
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
    sc = TrainingScenario(
        client, maze, rng=random.Random(777), count=5, armed_ratio=1.0,
        mannequin_speed=0.7, surrender_distance=2.0, assault=True,
        assault_headstart=0.35)
    maze.set_target_position((0.0, 0.0, -10.0))
    spawn = maze.spawn_positions(3)
    drones: List[VirtualDrone] = []
    for i in range(3):
        d = VirtualDrone(i + 1, client, spawn[i],
                         random_seed=(i + 1) * 7919 + maze.seed)
        d.mission.flags = 0
        d.force_autonomous(0.0)
        drones.append(d)
    return maze, sc, drones


def _render(client: int, maze, mode: str, drone: VirtualDrone,
            width: int, height: int, renderer: int) -> np.ndarray:
    maze.set_ceiling_visible(mode != "top")
    target, dist, yaw, pitch, fov = _camera_pose(mode, drone, maze, 3.4)
    vm = p.computeViewMatrixFromYawPitchRoll(target, dist, yaw, pitch, 0, 2)
    pm = p.computeProjectionMatrixFOV(
        fov, float(width) / float(height), 0.05, 150.0)
    img = p.getCameraImage(
        width, height, viewMatrix=vm, projectionMatrix=pm, shadow=0,
        lightDirection=(-0.45, -0.35, -1.0), lightColor=(1.0, 1.0, 1.0),
        lightDistance=20.0, renderer=renderer,
        flags=p.ER_NO_SEGMENTATION_MASK, physicsClientId=client)
    arr = np.asarray(img[2]).reshape(height, width, -1)[:, :, :3]
    arr = arr.astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _annotate(frame: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    h, w = frame.shape[:2]
    bar = 62
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar), (w, h), (16, 18, 22), -1)
    frame = cv2.addWeighted(overlay, 0.74, frame, 0.26, 0.0)
    cv2.putText(frame, title, (18, h - bar + 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (18, h - bar + 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.50, (185, 208, 236), 1, cv2.LINE_AA)
    return frame


def _closest_drone_to_threat(sc: TrainingScenario, drones: List[VirtualDrone]):
    best = None
    best_d = 1e9
    for d in drones:
        for m in sc.mannequins:
            if not sc.is_threat(m):
                continue
            dist = math.hypot(d.position[0] - m.x, d.position[1] - m.y)
            if dist < best_d:
                best_d = dist
                best = d
    return best if best is not None else drones[0], best_d


def capture_scene(client: int, scene: str, seed: int, width: int, height: int,
                  renderer: int, out_dir: Path) -> List[Tuple[Path, str]]:
    maze, sc, drones = _setup_world(client, scene, seed)
    shots: Dict[str, Tuple[np.ndarray, str]] = {}
    t = 0.0
    limit = 18.0
    while t < limit and len(shots) < 3:
        t += 0.01
        sc.update_motion(t, 0.01)
        for d in drones:
            sc.guide_drone(d, t)
            d.step_control(t, 0.01, None, (0.0, 0.0, -10.0))
        p.stepSimulation(physicsClientId=client)
        for d in drones:
            sc.check_hits(d, t)
            d.update_contacts(maze, t)
        # Onboard white-flag assessment (needs an FPV frame to run the model).
        for d in drones:
            if d.training_assess and not d.white_flag.found:
                f = d.render_fpv(320, 240, renderer=p.ER_TINY_RENDERER)
                if f is not None:
                    d.process_camera_frame(f, t)
                    sc.observe_white_flag(d, t)

        if "top" not in shots and t >= 1.8:
            frame = _render(client, maze, "top", drones[0], width, height, renderer)
            threats = sum(1 for m in sc.mannequins if sc.is_threat(m))
            sub = (f"t={t:.1f}s | drones=3 | threats={threats} | "
                   f"intercepted={sc.intercepted} breached={sc.breaches} | "
                   f"zone={scene}")
            shots["top"] = (_annotate(frame, "OPERATOR VIEW (TOP, transparent ceiling)", sub), sub)

        if "third" not in shots and (sc.intercepted >= 1 or t >= 5.0):
            d, dist = _closest_drone_to_threat(sc, drones)
            if dist < 2.6 or sc.intercepted >= 1 or t >= 8.0:
                frame = _render(client, maze, "third", d, width, height, renderer)
                speed = math.hypot(d.velocity[0], d.velocity[1])
                sub = (f"t={t:.1f}s | drone {d.drone_id} | speed={speed:.2f} m/s | "
                       f"target {dist:.1f} m | intercepted={sc.intercepted}")
                shots["third"] = (_annotate(frame, "THIRD-PERSON CHASE (defending swarm)", sub), sub)

        if "fpv" not in shots:
            assessing = [d for d in drones if d.training_assess]
            d, dist = _closest_drone_to_threat(sc, drones)
            if assessing or (t >= 4.0 and dist < 1.9):
                dd = assessing[0] if assessing else d
                frame = _render(client, dd, "fpv", dd, width, height, renderer) if False else \
                    _render(client, maze, "fpv", dd, width, height, renderer)
                if assessing:
                    sub = (f"t={t:.1f}s | drone {dd.drone_id} | WHITE FLAG raised: "
                           f"weapon dropped, assessment standoff")
                else:
                    sub = (f"t={t:.1f}s | drone {dd.drone_id} | intercept approach | "
                           f"closest threat {dist:.1f} m")
                shots["fpv"] = (_annotate(frame, "FPV OV2640 (onboard camera)", sub), sub)

    # Fallbacks so every scene always yields all three shots.
    if "top" not in shots:
        frame = _render(client, maze, "top", drones[0], width, height, renderer)
        shots["top"] = (_annotate(frame, "OPERATOR VIEW (TOP, transparent ceiling)",
                                  f"t={t:.1f}s | zone={scene}"), "top")
    if "third" not in shots:
        d, dist = _closest_drone_to_threat(sc, drones)
        frame = _render(client, maze, "third", d, width, height, renderer)
        shots["third"] = (_annotate(frame, "THIRD-PERSON CHASE (defending swarm)",
                                    f"t={t:.1f}s | drone {d.drone_id}"), "third")
    if "fpv" not in shots:
        d, dist = _closest_drone_to_threat(sc, drones)
        frame = _render(client, maze, "fpv", d, width, height, renderer)
        shots["fpv"] = (_annotate(frame, "FPV OV2640 (onboard camera)",
                                  f"t={t:.1f}s | drone {d.drone_id}"), "fpv")

    written: List[Tuple[Path, str]] = []
    for kind in ("top", "third", "fpv"):
        img, _sub = shots[kind]
        path = out_dir / f"{scene}_{kind}.png"
        cv2.imwrite(str(path), img)
        written.append((path, kind))
    print(f"[shots] {scene}: t={t:.1f}s intercepted={sc.intercepted} "
          f"breaches={sc.breaches} -> {', '.join(k for _, k in written)}",
          flush=True)
    return written


def _label_tile(frame: np.ndarray, text: str, w: int, h: int) -> np.ndarray:
    tile = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (w, 28), (16, 18, 22), -1)
    cv2.putText(tile, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def build_overview(out_dir: Path, scenes: List[str], kind: str,
                   name: str, tile_w: int = 640, tile_h: int = 360) -> Path:
    tiles = []
    for scene in scenes:
        img = cv2.imread(str(out_dir / f"{scene}_{kind}.png"))
        if img is None:
            img = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        label = {"top": f"{scene} - operator top view",
                 "third": f"{scene} - third-person chase",
                 "fpv": f"{scene} - FPV onboard camera"}[kind]
        tiles.append(_label_tile(img, label, tile_w, tile_h))
    rows = []
    for i in range(0, len(tiles), 3):
        row = tiles[i:i + 3]
        while len(row) < 3:
            row.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    path = out_dir / name
    cv2.imwrite(str(path), sheet)
    return path


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Capture training-process screenshots")
    ap.add_argument("--size", default="1280x720", help="frame size WxH")
    ap.add_argument("--out-dir", default=str(_HERE / "screenshots"))
    ap.add_argument("--scenes", default=",".join(s for s, _ in SCENES),
                    help="comma-separated scene names")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        width, height = [int(v) for v in str(args.size).lower().split("x")]
    except Exception:
        width, height = 1280, 720
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = _HERE / "models" / "white_flag_mlp.npz"
    if model.exists():
        load_white_flag_classifier(str(model))

    wanted = [s.strip() for s in str(args.scenes).split(",") if s.strip()]
    scenes = [(name, seed) for name, seed in SCENES if name in wanted]
    if not scenes:
        scenes = SCENES

    client = p.connect(p.GUI)
    renderer = p.ER_BULLET_HARDWARE_OPENGL
    if client < 0:
        client = p.connect(p.DIRECT)
        renderer = p.ER_TINY_RENDERER
    t0 = time.time()
    done: List[str] = []
    try:
        try:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
        except Exception:
            pass
        for scene, seed in scenes:
            capture_scene(client, scene, seed, width, height, renderer, out_dir)
            done.append(scene)
            # Fresh world for the next scene.
            try:
                p.disconnect(physicsClientId=client)
            except Exception:
                pass
            client = p.connect(p.GUI)
            try:
                p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
            except Exception:
                pass
            renderer = p.ER_BULLET_HARDWARE_OPENGL
            if client < 0:
                client = p.connect(p.DIRECT)
                renderer = p.ER_TINY_RENDERER
        top_sheet = build_overview(out_dir, done, "top", "operator_overview.png")
        action_sheet = build_overview(out_dir, done, "third", "chase_overview.png")
        fpv_sheet = build_overview(out_dir, done, "fpv", "fpv_overview.png")
        print(f"[shots] overview sheets: {top_sheet.name}, "
              f"{action_sheet.name}, {fpv_sheet.name}", flush=True)
    finally:
        try:
            p.disconnect(physicsClientId=client)
        except Exception:
            pass
    print(f"[shots] done in {time.time() - t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
