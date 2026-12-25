#!/usr/bin/env python3
"""Record the guarded-owner raid scenario on the REAL simulator.

Unlike ``tools/swarm_battle_video.py`` (scripted kinematic figures) this tool
runs the real stack:

* PyBullet bodies from the procedural ``apartment`` scene (4 rooms + hall);
* ``VirtualDrone`` flight dynamics, ToF, ram sprint and pyro payload;
* the stock ``TrainingScenario`` mannequin mechanics (movement, gunfire,
  evasion, detonation);
* the real mothership guidance (the central control node) - and, once an
  intruder shoots the mothership node down, the real dead-hand autonomy
  (``SwarmMind`` + ESP-NOW ``SwarmRadio``).

Timeline (simulation seconds, 1:1 normalized video speed):

  0.0 ..  3.0  quiet: the owner patrols the guarded room, drones on duty near
               the entrance, intruders wait outside the perimeter;
  3.0          breach: three intruders move in (two gunners + a runner);
  ~4.6 .. 5.5  an infiltrator shoots the swarm mothership node -> destroyed,
               the swarm switches to dead-hand autonomy;
  ...          drones intercept with ram / pyro / electroshock, the owner runs
               for cover; the clip ends on the last neutralised intruder.

Writes one MP4 per camera plus a contact sheet:
  raid_real_top_view.mp4, raid_real_angle_entry.mp4,
  raid_real_angle_mothership.mp4, raid_real_pov_rammer.mp4,
  raid_real_pov_pyro.mp4, raid_real_pov_shock.mp4,
  raid_real_pov_saboteur.mp4, raid_real_contact.png

Usage:
    python tools/swarm_battle_real.py
    python tools/swarm_battle_real.py --no-render --max-seconds 30
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pybullet as p

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _path in (_SIM, _SHARED):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from maze_builder import SPAWN_Z, MazeBuilder  # noqa: E402
from raid_scenario import RaidScenario  # noqa: E402
from swarm_intellect import SwarmConfig, SwarmMind  # noqa: E402
from swarm_radio import SwarmRadio  # noqa: E402
from virtual_drone import VirtualDrone  # noqa: E402

PHYSICS_DT = 0.01
ROLES = ("ram", "ram", "pyro", "shock")


def _render(client, eye, target, fov, w, h, up=(0.0, 0.0, 1.0)):
    view = p.computeViewMatrix(cameraEyePosition=eye,
                               cameraTargetPosition=target,
                               cameraUpVector=up)
    proj = p.computeProjectionMatrixFOV(fov, float(w) / float(h), 0.04, 60.0)
    img = p.getCameraImage(
        width=w, height=h, viewMatrix=view, projectionMatrix=proj,
        shadow=0, lightDirection=(-0.35, 0.45, -1.0),
        lightColor=(1.0, 1.0, 1.0), lightDistance=30.0,
        renderer=p.ER_TINY_RENDERER, flags=p.ER_NO_SEGMENTATION_MASK,
        physicsClientId=client)
    arr = np.asarray(img[2])
    if arr.ndim == 1:
        arr = arr.reshape(h, w, -1)
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if float(arr.max(initial=0)) <= 1.001 else 1.0),
                      0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _label(img, text, org, color=(255, 255, 255), scale=0.52):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                1, cv2.LINE_AA)


def _room_cells(maze, cell: Tuple[int, int]) -> List[Tuple[int, int]]:
    """All cells of the room that contains ``cell`` (grid-connected only)."""
    if cell not in maze.room_cells:
        return [cell]
    seen = {cell}
    out = [cell]
    stack = [cell]
    while stack:
        r, c = stack.pop()
        nbrs = []
        if c + 1 < maze.cols and maze.open_east[r][c]:
            nbrs.append((r, c + 1))
        if c - 1 >= 0 and maze.open_east[r][c - 1]:
            nbrs.append((r, c - 1))
        if r + 1 < maze.rows and maze.open_north[r][c]:
            nbrs.append((r + 1, c))
        if r - 1 >= 0 and maze.open_north[r - 1][c]:
            nbrs.append((r - 1, c))
        for nb in nbrs:
            if nb in maze.room_cells and nb not in seen:
                seen.add(nb)
                out.append(nb)
                stack.append(nb)
    return out


def _saboteur_post(maze, mothership_cell, want_m: float = 3.4):
    mx, my = maze.cell_center(*mothership_cell)
    cells = _room_cells(maze, mothership_cell)
    return min(
        cells,
        key=lambda c: abs(math.hypot(maze.cell_center(*c)[0] - mx,
                                     maze.cell_center(*c)[1] - my) - want_m))


def _staging_cells(maze, scenario, count: int):
    entry = scenario.entry_cells[0]
    ex, ey = maze.cell_center(*entry)
    room = _room_cells(maze, entry)
    assault_cells = set(scenario.entry_cells[:3])
    cands = []
    for cell in room:
        if cell in assault_cells:
            continue
        if any(abs(cell[0] - e[0]) + abs(cell[1] - e[1]) <= 1
               for e in assault_cells):
            continue
        x, y = maze.cell_center(*cell)
        dist = math.hypot(x - ex, y - ey)
        if 5.0 <= dist <= 9.5:
            cands.append((dist, cell))
    cands.sort()
    picked: List[Tuple[int, int]] = []
    for _dist, cell in cands:
        if all(abs(cell[0] - p[0]) + abs(cell[1] - p[1]) >= 2 for p in picked):
            picked.append(cell)
            if len(picked) >= count:
                break
    while len(picked) < count and cands:
        picked.append(cands[len(picked) % len(cands)][1])
    return picked


def _parse_staging(text: str, maze, scenario) -> List[Tuple[int, int]]:
    """Duty stations near the entrance; falls back to an automatic pick."""
    cells: List[Tuple[int, int]] = []
    for part in str(text).split(";"):
        part = part.strip()
        if not part or part.lower() == "auto":
            continue
        try:
            row, col = (int(v) for v in part.split(","))
        except ValueError:
            continue
        if (row, col) in scenario.reachable_cells:
            cells.append((row, col))
    if len(cells) != len(ROLES):
        return _staging_cells(maze, scenario, len(ROLES))
    return cells


def _setup_world(client: int, seed: int, scale: float):
    p.setGravity(0.0, 0.0, -9.81, physicsClientId=client)
    p.setTimeStep(PHYSICS_DT, physicsClientId=client)
    p.setPhysicsEngineParameter(
        fixedTimeStep=PHYSICS_DT, numSolverIterations=50, numSubSteps=1,
        physicsClientId=client)
    maze = MazeBuilder(client).build("apartment", seed=seed, scale=scale)
    for bid in (maze.wall_ids | maze.obstacle_ids):
        try:
            p.changeDynamics(bid, -1, restitution=0.45, lateralFriction=0.55,
                             physicsClientId=client)
        except Exception:
            pass
    for bid in maze.floor_ids:
        try:
            p.changeDynamics(bid, -1, restitution=0.15, lateralFriction=0.7,
                             physicsClientId=client)
        except Exception:
            pass
    for bid in (maze.wall_ids | maze.obstacle_ids | maze.floor_ids):
        try:
            p.setCollisionFilterGroupMask(bid, -1, 1, 5,
                                          physicsClientId=client)
        except Exception:
            pass
    if maze.target_id is not None:
        try:
            p.setCollisionFilterGroupMask(maze.target_id, -1, 1, 5,
                                          physicsClientId=client)
        except Exception:
            pass
    # The observer cameras look into the building from above.
    maze.set_ceiling_visible(False)
    maze.set_target_position((0.0, 0.0, -10.0))
    return maze


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Record the real-sim raid scenario")
    ap.add_argument("--out-dir", default=str(_ROOT / "sim" / "recordings"))
    ap.add_argument("--prefix", default="raid_real")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--panel", default="480x270")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scale", type=float, default=1.4)
    ap.add_argument("--entry-delay", type=float, default=3.0)
    ap.add_argument("--mannequin-speed", type=float, default=0.8)
    ap.add_argument("--max-seconds", type=float, default=45.0)
    ap.add_argument("--drones", type=int, default=6,
                    help="coordinated swarm drones (supported 6..10)")
    ap.add_argument("--intruders", type=int, default=6,
                    help="assault team count, including the saboteur")
    ap.add_argument("--robot-dogs", type=int, default=2,
                    help="robot-dog opponents")
    ap.add_argument("--facility", default="CENTRAL RETAIL COMPLEX",
                    help="facility label in video metadata")
    ap.add_argument("--hold-after", type=float, default=0.9,
                    help="extra seconds recorded after the last intruder is down")
    ap.add_argument("--no-render", action="store_true",
                    help="headless behaviour check (no video files)")
    ap.add_argument("--staging", default="0,3;3,0;4,3;2,2",
                    help="duty stations (row,col; row,col; ...) for the "
                         "ram/ram/pyro/shock drones, or 'auto'")
    args = ap.parse_args(argv)

    pw, ph = (int(v) for v in args.panel.lower().split("x"))
    out_dir = Path(args.out_dir)
    video_names = [
        f"{args.prefix}_top_view.mp4",
        f"{args.prefix}_angle_entry.mp4",
        f"{args.prefix}_angle_mothership.mp4",
        f"{args.prefix}_pov_rammer.mp4",
        f"{args.prefix}_pov_pyro.mp4",
        f"{args.prefix}_pov_shock.mp4",
        f"{args.prefix}_pov_saboteur.mp4",
    ]
    cam_labels = [
        "TOP VIEW", "ENTRY ANGLE", "MOTHERSHIP ANGLE", "POV RAMMER",
        "POV PYRO", "POV SHOCK", "POV SABOTEUR",
    ]
    if not args.no_render:
        out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / f"{args.prefix}_contact.png"

    client = p.connect(p.DIRECT)
    try:
        maze = _setup_world(client, args.seed, args.scale)
        rooms = [maze.point_to_cell(*c) for c in maze.room_centers]
        owner_cell = max(
            rooms, key=lambda rc: maze.cell_center(*rc)[0]
            + maze.cell_center(*rc)[1])
        mothership_cell = min(
            rooms, key=lambda rc: maze.cell_center(*rc)[0]
            - maze.cell_center(*rc)[1])

        saboteur_post = _saboteur_post(maze, mothership_cell)
        drone_count = max(6, min(10, int(args.drones)))
        intruder_count = max(6, min(10, int(args.intruders)))
        dog_count = max(0, int(args.robot_dogs))
        scenario = RaidScenario(
            client, maze, rng=random.Random(args.seed * 31 + 7),
            assault_count=intruder_count, mannequin_speed=args.mannequin_speed,
            entry_delay_s=args.entry_delay, owner_cell=owner_cell,
            mothership_cell=mothership_cell,
            saboteur_post_cell=saboteur_post, shooters=intruder_count,
            robot_dogs=dog_count)

        roles = ("ram", "ram", "pyro", "shock") + tuple(
            ("ram", "scout", "pyro", "shock")[i % 4]
            for i in range(max(0, drone_count - 4)))
        staging = _staging_cells(maze, scenario, drone_count)
        drones: Dict[int, VirtualDrone] = {}
        for i, (cell, role) in enumerate(zip(staging, roles)):
            did = i + 1
            x, y = maze.cell_center(*cell)
            drone = VirtualDrone(
                did, client, (x, y, SPAWN_Z),
                random_seed=did * 7919 + maze.seed)
            drone.swarm_role = role
            drone.mission.flags = 0
            if role == "pyro":
                drone.install_pyro_payload()
            drone.force_autonomous(0.0)
            drones[did] = drone

        cfg = SwarmConfig.load(str(_SIM / "models" / "swarm_mind.npz"))
        launch_xy = (sum(maze.cell_center(*c)[0] for c in staging) / len(staging),
                     sum(maze.cell_center(*c)[1] for c in staging) / len(staging))
        mind = SwarmMind(maze, scenario, list(drones.keys()),
                         launch_xy=launch_xy, config=cfg)
        radio = SwarmRadio(range_m=8.0)

        print(f"[raid] owner room cell={owner_cell} "
              f"mothership cell={mothership_cell} "
              f"entries={scenario.entry_cells[:3]} "
              f"staging={staging} facility={args.facility}")
        print(f"[raid] saboteur post={scenario.saboteur_post_cell} "
              f"roles={roles} intruders={intruder_count} "
              f"robot_dogs={dog_count}")

        mothership_online = True

        def set_mothership_online(online: bool, now: float) -> None:
            nonlocal mothership_online
            if online == mothership_online:
                return
            mothership_online = online
            scenario.mothership_online = online
            scenario._guidance.clear()
            mind.reset()
            for drone in drones.values():
                if online:
                    drone.clear_dead_hand(now)
                else:
                    drone.force_dead_hand(now)
            print("[RAID] swarm -> dead hand (autonomous, no central node)",
                  flush=True)

        writers = []
        if not args.no_render:
            for name in video_names:
                w_tr = cv2.VideoWriter(
                    str(out_dir / name), cv2.VideoWriter_fourcc(*"mp4v"),
                    max(1.0, args.fps), (pw, ph))
                if not w_tr.isOpened():
                    print(f"[raid] cannot open VideoWriter for {name}",
                          file=sys.stderr)
                    for w_prev in writers:
                        w_prev.release()
                    return 2
                writers.append(w_tr)

        dt = 1.0 / max(1.0, args.fps)
        frame_dt = dt
        next_frame_t = 0.0
        t = 0.0
        frames_written = 0
        thumbs: List[Tuple[float, List[np.ndarray]]] = []
        next_thumb_t = 0.0
        end_time: Optional[float] = None

        while t < args.max_seconds:
            t += PHYSICS_DT

            if mothership_online and not scenario.mothership_alive:
                set_mothership_online(False, t)

            scenario.update_raid(t, PHYSICS_DT, list(drones.values()))
            scenario.update_motion(t, PHYSICS_DT)
            scenario.update_fire(t, list(drones.values()))
            if mothership_online:
                for drone in drones.values():
                    scenario.guide_drone(drone, t)
            else:
                mind.update(t, PHYSICS_DT, drones, radio)
            for drone in drones.values():
                drone.step_control(t, PHYSICS_DT, None, (0.0, 0.0, -10.0))
            p.stepSimulation(physicsClientId=client)
            for drone in drones.values():
                scenario.check_hits(drone, t)
                drone.update_contacts(maze, t)
            scenario.update_pyro(t, list(drones.values()))
            radio.update(t, drones, (0.0, 0.0, -10.0))

            if scenario.all_neutralized() and end_time is None:
                end_time = t + args.hold_after
                print(f"[RAID] all intruders neutralised at t={t:.2f}s "
                      f"(mothership_shots={scenario.mothership_shots}, "
                      f"shock_zaps={scenario.shock_zaps})", flush=True)

            if not args.no_render and t >= next_frame_t:
                next_frame_t += frame_dt
                panels = _render_panels(client, maze, scenario, drones,
                                        pw, ph)
                status = scenario.raid_status_text(t)
                status_color = ((120, 255, 120) if scenario.mothership_alive
                                else (90, 190, 255))
                for idx, panel in enumerate(panels):
                    _label(panel,
                           f"{args.facility}  REAL SIM  T+{t:05.2f}s  1.0x",
                           (10, 18),
                           color=(245, 245, 245), scale=0.42)
                    _label(panel, status, (10, 36), color=status_color,
                           scale=0.44)
                    _label(panel, cam_labels[idx], (10, ph - 8),
                           color=(255, 235, 120), scale=0.42)
                    writers[idx].write(panel)
                frames_written += 1
                if t >= next_thumb_t and panels:
                    next_thumb_t = t + 1.0
                    thumbs.append((t, [cv2.resize(p_, (240, 135))
                                       for p_ in panels]))

            if end_time is not None and t >= end_time:
                break

        if not args.no_render:
            for w_tr in writers:
                w_tr.release()
            print(f"[raid] recorded {frames_written} frames "
                  f"({t:.2f}s @ {args.fps:.0f} fps, 1:1 speed) -> {out_dir}")
            for name in video_names:
                print(f"[raid]   {out_dir / name}")
            if thumbs:
                picks = [0, len(thumbs) // 3, (2 * len(thumbs)) // 3,
                         len(thumbs) - 1]
                picks = sorted(set(max(0, min(len(thumbs) - 1, k))
                                   for k in picks))
                rows = [np.hstack(thumbs[k][1]) for k in picks]
                sheet = np.vstack(rows)
                cv2.imwrite(str(sheet_path), sheet)
                print(f"[raid] contact sheet -> {sheet_path}")

        print(f"[raid] summary: neutralised={len(scenario.neutralized)} "
              f"delays={sorted(round(v, 2) for v in scenario.neutralized.values())} "
              f"mothership_shots={scenario.mothership_shots} "
              f"shock_zaps={scenario.shock_zaps} "
              f"gun_shots={scenario.gun_shots} gun_hits={scenario.gun_hits} "
              f"sprints={scenario.sprint_launches} "
              f"pyro={scenario.pyro_detonations}/{scenario.pyro_hits} "
              f"breaches={scenario.breaches} "
              f"owner={scenario.owner.state if scenario.owner else '-'}")
        for ev_t, _kind, text in scenario.events():
            print(f"[raid] event t={ev_t:6.2f}s  {text}")
        return 0
    finally:
        p.disconnect(physicsClientId=client)


def _render_panels(client, maze, scenario: RaidScenario,
                   drones: Dict[int, VirtualDrone], pw: int, ph: int):
    panels = []
    # 0: overview from above
    panels.append(_render(client, (0.0, 0.0, 19.5), (0.0, 0.0, 0.0),
                          48.0, pw, ph, up=(0.0, 1.0, 0.0)))
    # 1: entry room oblique (breach team + drones on duty)
    entry = maze.cell_center(*scenario.entry_cells[0])
    panels.append(_render(client,
                          (entry[0] + 4.2, entry[1] + 3.6, 2.9),
                          (entry[0] + 1.2, entry[1] + 1.2, 0.8),
                          70.0, pw, ph))
    # 2: mothership room oblique
    mx, my = scenario.mothership_pos
    panels.append(_render(client, (mx + 3.4, my - 2.8, 3.3),
                          (mx + 0.3, my + 0.2, 0.8), 66.0, pw, ph))
    # 3..5: real onboard FPV of the rammer, pyro and shock drones
    for did in (1, 3, 4):
        frame = drones[did].render_fpv(pw, ph)
        if frame is None:
            frame = _render(client, (0.0, 0.0, 3.0), (1.0, 0.0, 1.0), 70.0,
                            pw, ph)
        panels.append(frame)
    # 6: saboteur's own view (standing by the mothership, then shooting)
    mq = scenario.saboteur
    down = mq.mannequin_id in scenario.neutralized
    eye_z = 0.55 if down else 1.58
    fwd = (math.cos(mq.yaw_rad), math.sin(mq.yaw_rad))
    eye = (mq.x + fwd[0] * 0.18, mq.y + fwd[1] * 0.18, eye_z)
    target = (mq.x + fwd[0] * 3.0, mq.y + fwd[1] * 3.0, eye_z - 0.05)
    panels.append(_render(client, eye, target, 76.0, pw, ph))
    return panels


if __name__ == "__main__":
    raise SystemExit(main())
