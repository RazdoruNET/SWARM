#!/usr/bin/env python3
"""Record the big multi-room SWARM battle scenario (normalized 1:1 speed).

Story (simulation seconds):
  0..3      quiet: the room owner patrols the central hall; 4 drones stand by
            near the south entrance; the swarm queen sits in the far NW room;
  3.0       the entrance double doors fall inward and 3 hostile soldiers enter;
  3.2+      drones scramble; enemy #1 (gunner) opens fire on the drones,
            enemy #2 (flanker) breaks west to the swarm queen, enemy #3 runs
            at the owner, who starts fleeing to the NE safe room;
  ~6.7      electroshock drone + rammer disable the gunner;
  ~8.5      pyro drone's firecracker neutralizes the runner;
  ~10.5     the flanker shoots and destroys the swarm queen;
  ~11.6     the last hostile (#2) is neutralized by the second rammer run;
  ~12.1     all hostiles down -> video ends.

Outputs 7 separate videos + contact sheet into --out-dir:
  swarm_battle_top_view.mp4, swarm_battle_angle_entry.mp4,
  swarm_battle_angle_queen.mp4, swarm_battle_pov_rammer.mp4,
  swarm_battle_pov_pyro.mp4, swarm_battle_pov_shocker.mp4,
  swarm_battle_pov_enemy2.mp4, swarm_battle_contact.png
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
for _p in (str(_HERE), str(_ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from room_breach_video import (  # noqa: E402
    Figure,
    _label,
    _make_box,
    _make_sphere,
    _polyline_point,
    _render,
    _rot_local,
    _wall_x,
    _wall_y,
    _yaw_angle,
)

DOOR_Y = -11.0
T_ENTER = 3.0
T_SCRAMBLE = 3.2
E1_FIRE_SHOTS = (5.45, 5.85, 6.25)
E1_DOWN = 6.75
ZAP_START, ZAP_END = 6.35, E1_DOWN
PYRO_RELEASE = 8.0
PYRO_FLIGHT = 0.55
E3_DOWN = PYRO_RELEASE + PYRO_FLIGHT
E2_ARRIVE = 10.1
QUEEN_SHOT = 10.5
QUEEN_DOWN = 10.55
RAM1_STRIKE_START = 11.1
E2_DOWN = 11.6
END_TIME = E2_DOWN + 0.55

EVENTS = [
    (T_ENTER, "BREACH: 3 HOSTILES ENTER THE FACILITY"),
    (T_SCRAMBLE, "DRONE QRF SCRAMBLES FROM THE ENTRANCE"),
    (3.1, "OWNER BREAKS FOR THE SAFE ROOM"),
    (E1_FIRE_SHOTS[0], "ENEMY 1 OPENS FIRE ON THE DRONES"),
    (ZAP_START, "ELECTROSHOCK DRONE + RAMMER ON ENEMY 1"),
    (E1_DOWN, "ENEMY 1 (GUNNER) NEUTRALIZED"),
    (PYRO_RELEASE, "PYRO DRONE RELEASES FIRECRACKER"),
    (E3_DOWN, "ENEMY 3 (RUNNER) NEUTRALIZED - PYRO"),
    (E2_ARRIVE, "ENEMY 2 REACHES THE SWARM QUEEN"),
    (QUEEN_SHOT, "ENEMY 2 FIRES AT THE SWARM QUEEN"),
    (QUEEN_DOWN, "SWARM QUEEN DESTROYED"),
    (RAM1_STRIKE_START, "RAMMER #1 LAUNCHES FINAL RUN AT ENEMY 2"),
    (E2_DOWN, "ENEMY 2 NEUTRALIZED - RAMMING RUN"),
    (E2_DOWN + 0.05, "AREA CLEAR - ALL HOSTILES DOWN"),
]


def _quat_from_z_to(d: Tuple[float, float, float]):
    n = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    if n < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    dx, dy, dz = d[0] / n, d[1] / n, d[2] / n
    dot = max(-1.0, min(1.0, dz))
    ax, ay = -dy, dx
    s = math.hypot(ax, ay)
    if s < 1e-7:
        if dot > 0:
            return (0.0, 0.0, 0.0, 1.0)
        return p.getQuaternionFromAxisAngle((1.0, 0.0, 0.0), math.pi)
    angle = math.acos(dot)
    return p.getQuaternionFromAxisAngle((ax / s, ay / s, 0.0), angle)


def _steer(pos, target, speed, dt):
    dx, dy = target[0] - pos[0], target[1] - pos[1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return pos, _yaw_angle(dx, dy), True
    step = min(d, speed * dt)
    return (pos[0] + dx / d * step, pos[1] + dy / d * step), _yaw_angle(dx, dy), step >= d - 1e-6


def _place_fallen(fig: Figure, x: float, y: float, yaw: float) -> None:
    """Lay a Figure flat on the floor at (x, y)."""
    pitch = math.pi / 2.0
    q = p.getQuaternionFromEuler((pitch, 0.0, yaw))
    cp, sp = math.cos(pitch), math.sin(pitch)
    for bid, (lx, ly, lz) in fig.parts:
        y1 = ly * cp - lz * sp
        z1 = ly * sp + lz * cp
        wx, wy = _rot_local(yaw, lx, y1)
        p.resetBasePositionAndOrientation(
            bid, (x + wx, y + wy, 0.16 + max(0.0, z1)),
            q, physicsClientId=fig.client)


class DroneFigure:
    """Small quadcopter visual (body + 4 rotors + coloured nose LED)."""

    def __init__(self, client, color):
        self.client = client
        self.parts: List[Tuple[int, Tuple[float, float, float]]] = []
        self.parts.append((_make_box(client, (0.16, 0.16, 0.05), (0, 0, 0),
                                     (*color, 1.0)), (0.0, 0.0, 0.0)))
        for sx in (-0.20, 0.20):
            for sy in (-0.20, 0.20):
                self.parts.append((_make_sphere(
                    client, 0.07, (0, 0, 0), (0.15, 0.15, 0.17, 1.0)),
                    (sx, sy, 0.04)))
        self.parts.append((_make_sphere(
            client, 0.05, (0, 0, 0), (1.0, 0.95, 0.4, 1.0)),
            (0.0, 0.22, 0.02)))
        self.z = 1.32

    def place(self, x: float, y: float, yaw: float, z: Optional[float] = None) -> None:
        zz = self.z if z is None else z
        q = p.getQuaternionFromEuler((0.0, 0.0, yaw))
        for bid, (lx, ly, lz) in self.parts:
            wx, wy = _rot_local(yaw, lx, ly)
            p.resetBasePositionAndOrientation(
                bid, (x + wx, y + wy, zz + lz), q,
                physicsClientId=self.client)


class QueenFigure:
    def __init__(self, client, pos):
        self.client = client
        x, y = pos
        self.parts = []
        self.parts.append((_make_sphere(
            client, 0.55, (x, y, 0.85), (0.78, 0.12, 0.62, 1.0)),
            (x, y, 0.85)))
        self.parts.append((_make_sphere(
            client, 0.36, (x, y + 0.55, 1.05), (1.0, 0.78, 0.15, 1.0)),
            (x, y + 0.55, 1.05)))
        self.parts.append((_make_sphere(
            client, 0.22, (x, y + 0.95, 1.1), (0.5, 0.08, 0.42, 1.0)),
            (x, y + 0.95, 1.1)))
        for sx in (-0.45, 0.45):
            self.parts.append((_make_sphere(
                client, 0.20, (x + sx, y - 0.25, 0.5),
                (0.65, 0.10, 0.55, 1.0)),
                (x + sx, y - 0.25, 0.5)))
        self.parts.append((_make_sphere(
            client, 0.26, (x, y + 0.2, 1.45), (1.0, 0.90, 0.35, 1.0)),
            (x, y + 0.2, 1.45)))

    def remove(self):
        for bid, _ in self.parts:
            try:
                p.removeBody(bid, physicsClientId=self.client)
            except Exception:
                pass
        self.parts = []


class Effects:
    def __init__(self, client):
        self.client = client
        self.items: List[Tuple[int, float]] = []

    def _track(self, bid, expire):
        self.items.append((bid, expire))

    def tracer(self, a, b, color, now, duration=0.14, radius=0.045):
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        L = math.sqrt(dx * dx + dy * dy + dz * dz)
        if L < 1e-3:
            return
        n = max(1, int(math.ceil(L / 0.9)))
        seg = L / n
        q = _quat_from_z_to((dx, dy, dz))
        for i in range(n):
            u = (i + 0.5) / n
            c = (a[0] + dx * u, a[1] + dy * u, a[2] + dz * u)
            col = _make_box(self.client, (radius, radius, seg * 0.5), c,
                            (*color, 1.0))
            p.resetBasePositionAndOrientation(
                col, c, q, physicsClientId=self.client)
            self._track(col, now + duration)

    def flash(self, pos, now, radius=0.12, color=(1.0, 0.8, 0.2),
              duration=0.10):
        bid = _make_sphere(self.client, radius, pos, (*color, 1.0))
        self._track(bid, now + duration)

    def explosion(self, pos, now, big=False):
        radii = (0.22, 0.36, 0.52, 0.66) if big else (0.16, 0.30, 0.44)
        colors = [(1.0, 0.95, 0.5), (1.0, 0.55, 0.1), (0.8, 0.18, 0.05),
                  (0.35, 0.32, 0.30)]
        for i, r in enumerate(radii):
            col = colors[min(i, len(colors) - 1)]
            off = (0.0, 0.0, 0.18 + 0.14 * i) if big else (0.0, 0.0, 0.15 * i)
            bid = _make_sphere(
                self.client, r, (pos[0] + off[0], pos[1] + off[1],
                                 pos[2] + off[2]), (*col, 1.0))
            self._track(bid, now + 0.34 + 0.05 * i)

    def arc(self, a, b, now, seed=1, duration=0.35, count=9):
        rng = random.Random(seed)
        for i in range(count):
            u = (i + 0.5) / count
            x = a[0] + (b[0] - a[0]) * u
            y = a[1] + (b[1] - a[1]) * u
            z = a[2] + (b[2] - a[2]) * u
            jitter = 0.16 * math.sin(math.pi * u) if 0 < i < count - 1 else 0.0
            x += rng.uniform(-jitter, jitter)
            y += rng.uniform(-jitter, jitter)
            z += rng.uniform(-jitter, jitter)
            bid = _make_sphere(
                self.client, 0.06, (x, y, z), (0.35, 0.85, 1.0, 1.0))
            self._track(bid, now + duration)

    def projectile(self, pos, radius=0.09):
        return _make_sphere(self.client, radius, pos, (0.95, 0.12, 0.08, 1.0))

    def move_body(self, bid, pos):
        p.resetBasePositionAndOrientation(
            bid, pos, (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)

    def remove_body(self, bid):
        try:
            p.removeBody(bid, physicsClientId=self.client)
        except Exception:
            pass

    def update(self, now):
        keep = []
        for bid, expire in self.items:
            if now >= expire:
                self.remove_body(bid)
            else:
                keep.append((bid, expire))
        self.items = keep


def _build_facility(client):
    # floor 32 x 22 m
    _make_box(client, (16.2, 11.2, 0.05), (0.0, 0.0, -0.05),
              (0.19, 0.20, 0.22, 1.0))
    wall = (0.55, 0.56, 0.58, 1.0)
    # outer shell with 3.2 m entrance gap in the south wall
    _wall_y(client, 11.0, -16.0, 16.0, rgba=wall)
    _wall_y(client, -11.0, -16.0, 16.0, gaps=[(0.0, 3.2)], rgba=wall)
    _wall_x(client, -16.0, -11.0, 11.0, rgba=wall)
    _wall_x(client, 16.0, -11.0, 11.0, rgba=wall)
    _make_box(client, (1.6, 0.075, 0.35), (0.0, -11.0, 2.85), wall)
    # main hall side walls: openings to SW/SE rooms and to the far rooms
    _wall_x(client, -8.0, -11.0, 11.0,
            gaps=[(-8.5, 1.8), (7.0, 2.4)], rgba=wall)
    _wall_x(client, 8.0, -11.0, 11.0,
            gaps=[(-8.5, 1.8), (7.0, 2.4)], rgba=wall)
    # far NW swarm-hub and NE safe room south walls + west/east partitions
    _wall_y(client, 4.0, -16.0, -8.0, rgba=wall)
    _wall_y(client, 4.0, 8.0, 16.0, rgba=wall)
    _wall_y(client, -3.0, -16.0, -8.0, gaps=[(-12.0, 2.2)], rgba=wall)
    _wall_y(client, -3.0, 8.0, 16.0, gaps=[(12.0, 2.2)], rgba=wall)

    # furniture
    crate = (0.45, 0.30, 0.16, 1.0)
    table = (0.36, 0.24, 0.14, 1.0)
    column = (0.30, 0.31, 0.34, 1.0)
    for cx, cy in [(-6.8, -4.5), (6.8, -4.5), (-6.8, 1.6), (6.8, 1.6),
                   (-6.8, 5.0), (6.8, 5.0), (-12.0, -6.5), (12.0, -6.5),
                   (-12.0, 1.8), (12.0, 1.8)]:
        _make_box(client, (0.18, 0.18, 1.55), (cx, cy, 1.55), column)
    crates = [(-9.0, -9.0), (-14.5, -8.5), (-14.5, 9.0), (-9.0, 9.8),
              (9.0, -9.0), (14.5, -8.5), (14.5, 9.0), (9.0, 9.8),
              (-7.2, 10.0), (7.2, 10.0), (-2.5, 10.2), (2.5, 10.2),
              (-14.5, 1.0), (14.5, 1.0), (-10.0, -9.8), (10.0, -9.8)]
    for cx, cy in crates:
        _make_box(client, (0.38, 0.38, 0.48), (cx, cy, 0.48), crate)
    for cx, cy in [(-12.5, -1.0), (-12.5, -7.5), (12.5, -1.0), (12.5, -7.5),
                   (-3.5, 6.0), (3.5, 6.0)]:
        _make_box(client, (0.85, 0.5, 0.42), (cx, cy, 0.42), table)

    # big entrance double doors (fall inward at T_ENTER)
    door_rgba = (0.45, 0.28, 0.14, 1.0)
    doors = []
    for sx in (-0.805, 0.805):
        bid = _make_box(client, (0.795, 0.04, 1.25),
                        (sx, DOOR_Y, 1.30), door_rgba)
        doors.append({"id": bid, "x": sx, "y": DOOR_Y, "h": 2.5, "t": 0.08})
    return doors


def _set_doors(doors, t, breach_at):
    for i, d in enumerate(doors):
        delay = 0.05 * i
        theta = max(0.0, min(1.0, (t - breach_at - delay) / 0.55)) * (math.pi / 2)
        half_h = d["h"] * 0.5
        hinge_y = d["y"] + d["t"] * 0.5
        cy = hinge_y + half_h * math.sin(theta)
        cz = 0.05 + half_h * math.cos(theta)
        q = p.getQuaternionFromEuler((-theta, 0.0, 0.0))
        p.resetBasePositionAndOrientation(
            d["id"], (d["x"], cy, cz), q, physicsClientId=doors[0]["client"])


def _recent_event(t):
    title = ""
    for et, text in EVENTS:
        if t >= et:
            title = text
        else:
            break
    return title


def _overlay(img, t, last_down):
    if t < T_ENTER:
        state, color = "QUIET - owner patrol, QRF at entrance", (120, 255, 120)
    elif t < last_down:
        state, color = "BREACH - interception in progress", (80, 80, 255)
    else:
        state, color = "AREA CLEAR - last hostile down", (120, 255, 120)
    _label(img, f"T+{t:05.2f}s  {state}", (10, 22), color=color, scale=0.52)
    ev = _recent_event(t)
    if ev:
        _label(img, ev, (10, img.shape[0] - 38),
               color=(255, 235, 140), scale=0.50)
    _label(img, "speed=1.0x (normalized)", (10, img.shape[0] - 14),
           color=(210, 210, 210), scale=0.45)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record the multi-room battle")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--panel", default="480x270")
    ap.add_argument("--out-dir", default=str(_ROOT / "sim" / "recordings"))
    ap.add_argument("--prefix", default="swarm_battle")
    ap.add_argument("--duration", type=float, default=END_TIME)
    ap.add_argument("--sheet", default=None)
    args = ap.parse_args(argv)

    pw, ph = [int(v) for v in args.panel.lower().split("x")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    sheet_path = Path(args.sheet) if args.sheet else (out_dir / f"{prefix}_contact.png")
    cam_names = [
        "top_view", "angle_entry", "angle_queen",
        "pov_rammer", "pov_pyro", "pov_shocker", "pov_enemy2",
    ]
    cam_labels = [
        "TOP VIEW - facility", "ANGLE - entrance / hall",
        "ANGLE - far room / swarm queen", "POV - rammer drone #1",
        "POV - pyro thrower drone", "POV - electroshock drone",
        "POV - enemy #2 (queen killer)",
    ]
    video_paths = [out_dir / f"{prefix}_{name}.mp4" for name in cam_names]

    client = p.connect(p.DIRECT)
    try:
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=client)
        p.setTimeStep(1.0 / max(1.0, args.fps), physicsClientId=client)
        doors = _build_facility(client)
        for d in doors:
            d["client"] = client
        fx = Effects(client)
        rng = random.Random(1234)

        # ------------------------------------------------------------ actors
        owner = Figure(client, color=(0.12, 0.62, 0.26), accent=(1.0, 0.82, 0.25))
        owner_path = [(-2.0, 1.0), (2.0, 1.0), (2.0, -1.0), (-2.0, -1.0)]
        owner_flee = [(4.0, 4.0), (7.6, 6.8), (12.5, 7.6)]
        owner_state = {"pos": (-2.0, 1.0), "yaw": 0.0, "flee_stage": 0,
                       "fleeing": False, "arrived": False}

        # drone QRF waiting right inside the entrance
        drone_specs = {
            "rammer1": ((-2.4, -9.0), (0.90, 0.10, 0.08)),
            "rammer2": ((2.4, -9.0), (1.0, 0.35, 0.05)),
            "pyro": ((0.0, -9.6), (1.0, 0.85, 0.12)),
            "shocker": ((0.0, -8.2), (0.15, 0.65, 1.0)),
        }
        drones = {}
        for name, (pos, color) in drone_specs.items():
            fig = DroneFigure(client, color)
            drones[name] = {"pos": pos, "yaw": math.pi / 2, "fig": fig,
                            "last_target": (0.0, -4.0, 1.2)}

        queen_pos = (-12.5, 7.2)
        queen = QueenFigure(client, queen_pos)
        queen_alive = True
        queen_debris = []

        enemy_colors = [(0.36, 0.29, 0.18), (0.34, 0.27, 0.17), (0.38, 0.30, 0.20)]
        enemies = {}
        for i, (name, start, role) in enumerate([
            ("e1", (-0.9, -10.9), "gunner"),
            ("e2", (0.9, -10.9), "flanker"),
            ("e3", (0.0, -10.9), "runner"),
        ], start=1):
            fig = Figure(client, color=enemy_colors[i - 1],
                         accent=(0.82, 0.32, 0.12))
            enemies[name] = {
                "id": i, "role": role, "fig": fig, "pos": start,
                "yaw": math.pi / 2, "down": False, "down_time": None,
                "stage": 0, "firing": role == "gunner",
            }

        e1_spot = (-3.0, -4.6)
        e2_path = [(-4.5, -6.0), (-6.0, 3.6), (-7.6, 7.0), (-9.7, 7.2)]
        e2_speed = 3.2
        # precompute E2 timeline distances for camera / timing
        e2_path_cum = [0.0]
        prev = enemies["e2"]["pos"]
        for wp in e2_path:
            e2_path_cum.append(e2_path_cum[-1] + math.hypot(wp[0] - prev[0],
                                                           wp[1] - prev[1]))
            prev = wp
        e2_total_len = e2_path_cum[-1]

        # ------------------------------------------------------------ writers
        writers = []
        for path in video_paths:
            w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                max(1.0, args.fps), (pw, ph))
            if not w.isOpened():
                print(f"[battle] cannot open {path}", file=sys.stderr)
                for pw_ in writers:
                    pw_.release()
                return 2
            writers.append(w)

        n_frames = int(round(args.duration * args.fps))
        dt = 1.0 / max(1.0, args.fps)
        sheet_times = [2.0, 4.8, 6.6, E3_DOWN + 0.02, QUEEN_SHOT + 0.02,
                       E2_DOWN + 0.05]
        sheet_times = [min(args.duration - 0.05, max(0.0, t))
                       for t in sheet_times]
        sheet_frames: Dict[float, List[np.ndarray]] = {}
        shots_fired = set()
        zap_done = False
        pyro_released = False
        pyro_target = None
        pyro_exploded = False
        projectile_bid = None
        pyro_start = None
        queen_destroyed = False

        for fi in range(n_frames):
            t = fi * dt
            _set_doors(doors, t, T_ENTER)

            # ---------------------------------------------------- owner
            if t < T_ENTER:
                op, _ = _polyline_point(owner_path, 0.6 * t)
                owner_state["pos"] = op
                owner_state["yaw"] = 0.0
            else:
                if not owner_state["fleeing"]:
                    owner_state["fleeing"] = True
                if not owner_state["arrived"]:
                    tx, ty = owner_flee[owner_state["flee_stage"]]
                    np_, yaw_, reached = _steer(
                        owner_state["pos"], (tx, ty), 2.6, dt)
                    owner_state["pos"] = np_
                    owner_state["yaw"] = yaw_
                    if reached:
                        owner_state["flee_stage"] += 1
                        if owner_state["flee_stage"] >= len(owner_flee):
                            owner_state["arrived"] = True
                            owner_state["yaw"] = math.pi  # look back at hall
            owner.place(owner_state["pos"][0], owner_state["pos"][1],
                        owner_state["yaw"])

            # ---------------------------------------------------- enemies
            for name, e in enemies.items():
                if e["down"]:
                    _place_fallen(e["fig"], e["pos"][0], e["pos"][1], e["yaw"])
                    continue
                if t < T_ENTER:
                    # hidden below the floor until the breach
                    for bid, _ in e["fig"].parts:
                        p.resetBasePositionAndOrientation(
                            bid, (e["pos"][0], e["pos"][1], -50.0),
                            (0, 0, 0, 1), physicsClientId=client)
                    continue
                if name == "e1":
                    if t < 5.2:
                        np_, yaw_, reached = _steer(e["pos"], e1_spot, 3.0, dt)
                        e["pos"], e["yaw"] = np_, yaw_
                    else:
                        # face nearest drone while firing
                        tgt = _nearest_drone_pos(drones, e["pos"])
                        e["yaw"] = _yaw_angle(tgt[0] - e["pos"][0],
                                              tgt[1] - e["pos"][1])
                elif name == "e2":
                    if not e.get("arrived"):
                        speed = e2_speed
                        if e["stage"] < len(e2_path):
                            wp = e2_path[e["stage"]]
                            np_, yaw_, reached = _steer(e["pos"], wp, speed, dt)
                            e["pos"], e["yaw"] = np_, yaw_
                            if reached:
                                e["stage"] += 1
                                if e["stage"] >= len(e2_path):
                                    e["arrived"] = True
                    if e.get("arrived"):
                        e["yaw"] = _yaw_angle(queen_pos[0] - e["pos"][0],
                                              queen_pos[1] - e["pos"][1])
                elif name == "e3":
                    np_, yaw_, _ = _steer(e["pos"], owner_state["pos"], 2.2, dt)
                    e["pos"], e["yaw"] = np_, yaw_
                e["fig"].place(e["pos"][0], e["pos"][1], e["yaw"])

            # ---------------------------------------------------- drones
            e1 = enemies["e1"]
            e2 = enemies["e2"]
            e3 = enemies["e3"]
            for name, d in drones.items():
                if t < T_SCRAMBLE:
                    d["pos"] = d["pos"]
                    d["yaw"] = math.pi / 2
                    bob = 0.03 * math.sin(2.0 * math.pi * 0.7 * t)
                    d["fig"].place(d["pos"][0], d["pos"][1], d["yaw"],
                                   z=d["fig"].z + bob)
                    continue
                if name == "shocker":
                    if not e1["down"]:
                        tgt = (e1["pos"][0] + 2.0, e1["pos"][1] - 1.8)
                    else:
                        tgt = (e1["pos"][0] + 2.2, e1["pos"][1] - 2.0)
                    np_, yaw_, _ = _steer(d["pos"], tgt, 5.2, dt)
                    d["pos"], d["yaw"] = np_, yaw_
                    d["last_target"] = (e1["pos"][0], e1["pos"][1], 1.15)
                elif name == "pyro":
                    tgt = (e3["pos"][0] + 0.0, e3["pos"][1] - 2.5)
                    np_, yaw_, _ = _steer(d["pos"], tgt, 4.6, dt)
                    d["pos"], d["yaw"] = np_, yaw_
                    if t < E3_DOWN:
                        d["last_target"] = (e3["pos"][0], e3["pos"][1], 1.15)
                    else:
                        d["last_target"] = (e3["pos"][0], e3["pos"][1], 0.4)
                elif name == "rammer2":
                    if t < 6.45:
                        tgt = (e1["pos"][0] + 1.9, e1["pos"][1] + 1.3)
                        spd = 5.0
                    else:
                        tgt = e1["pos"]
                        spd = 8.0
                    # Never sit inside the target body before the impact event.
                    if math.hypot(tgt[0] - d["pos"][0],
                                  tgt[1] - d["pos"][1]) > 1.35:
                        np_, yaw_, _ = _steer(d["pos"], tgt, spd, dt)
                        d["pos"], d["yaw"] = np_, yaw_
                    else:
                        d["yaw"] = _yaw_angle(tgt[0] - d["pos"][0],
                                              tgt[1] - d["pos"][1])
                    d["last_target"] = (e1["pos"][0], e1["pos"][1], 1.15)
                elif name == "rammer1":
                    if t < RAM1_STRIKE_START:
                        tgt = (e2["pos"][0] + 2.1, e2["pos"][1] - 1.8)
                        spd = 5.2
                    else:
                        tgt = e2["pos"]
                        spd = 9.5
                    if math.hypot(tgt[0] - d["pos"][0],
                                  tgt[1] - d["pos"][1]) > 1.35:
                        np_, yaw_, _ = _steer(d["pos"], tgt, spd, dt)
                        d["pos"], d["yaw"] = np_, yaw_
                    else:
                        d["yaw"] = _yaw_angle(tgt[0] - d["pos"][0],
                                              tgt[1] - d["pos"][1])
                    d["last_target"] = (e2["pos"][0], e2["pos"][1], 1.15)
                bob = 0.02 * math.sin(2.0 * math.pi * 1.3 * t + len(name))
                d["fig"].place(d["pos"][0], d["pos"][1], d["yaw"],
                               z=d["fig"].z + bob)

            # ---------------------------------------------------- events
            # enemy #1 gunfire bursts at the drones
            for si, ts in enumerate(E1_FIRE_SHOTS):
                if t >= ts and si not in shots_fired and not e1["down"]:
                    shots_fired.add(si)
                    tgt_drone = rng.choice(["rammer2", "shocker", "pyro"])
                    target_pos = (drones[tgt_drone]["pos"][0] + rng.uniform(-0.3, 0.3),
                                  drones[tgt_drone]["pos"][1] + rng.uniform(-0.3, 0.3),
                                  1.32)
                    muzzle = (e1["pos"][0], e1["pos"][1] + 0.28, 1.38)
                    fx.tracer(muzzle, target_pos, (1.0, 0.75, 0.2), t,
                              duration=0.12, radius=0.035)
                    fx.flash(muzzle, t, radius=0.14, color=(1.0, 0.85, 0.3))

            # electroshock + rammer #2 finish enemy #1
            if ZAP_START <= t <= ZAP_END and not e1["down"]:
                a = (drones["shocker"]["pos"][0], drones["shocker"]["pos"][1], 1.32)
                b = (e1["pos"][0], e1["pos"][1], 1.15)
                if not zap_done or int((t - ZAP_START) / 0.08) % 2 == 0:
                    fx.arc(a, b, t, seed=int(t * 100), duration=0.10, count=9)
                    fx.tracer(a, b, (0.4, 0.85, 1.0), t, duration=0.08,
                              radius=0.03)
                zap_done = True
            if t >= E1_DOWN and not e1["down"]:
                e1["down"] = True
                e1["down_time"] = t
                fx.explosion((e1["pos"][0], e1["pos"][1], 1.0), t, big=False)

            # pyro firecracker
            if t >= PYRO_RELEASE and not pyro_released:
                pyro_released = True
                pyro_start = (drones["pyro"]["pos"][0], drones["pyro"]["pos"][1], 1.30)
                pyro_target = (e3["pos"][0], e3["pos"][1], 0.75)
                projectile_bid = fx.projectile(pyro_start)
            if pyro_released and not pyro_exploded and projectile_bid is not None:
                u = min(1.0, (t - PYRO_RELEASE) / PYRO_FLIGHT)
                x = pyro_start[0] + (pyro_target[0] - pyro_start[0]) * u
                y = pyro_start[1] + (pyro_target[1] - pyro_start[1]) * u
                z = pyro_start[2] + (pyro_target[2] - pyro_start[2]) * u + \
                    0.55 * math.sin(math.pi * u)
                fx.move_body(projectile_bid, (x, y, z))
                if t >= E3_DOWN:
                    pyro_exploded = True
                    fx.remove_body(projectile_bid)
                    projectile_bid = None
                    fx.explosion((pyro_target[0], pyro_target[1], 0.7), t,
                                 big=True)
                    if not e3["down"]:
                        e3["down"] = True
                        e3["down_time"] = t
            if e3["down"] and pyro_released and not pyro_exploded:
                pyro_exploded = True  # safety if timestep skipped

            # enemy #2 shoots the swarm queen
            if t >= QUEEN_SHOT and queen_alive:
                muzzle = (e2["pos"][0] + 0.18, e2["pos"][1] + 0.2, 1.42)
                queen_c = (queen_pos[0], queen_pos[1], 1.05)
                if not queen_destroyed:
                    fx.tracer(muzzle, queen_c, (1.0, 0.35, 0.15), t,
                              duration=0.18, radius=0.055)
                    fx.flash(muzzle, t, radius=0.18, color=(1.0, 0.7, 0.25))
                if t >= QUEEN_DOWN:
                    queen_destroyed = True
                    queen_alive = False
                    fx.explosion(queen_c, t, big=True)
                    queen.remove()
                    # persistent debris heap
                    for dx, dy, rad, col in [
                        (-0.35, -0.2, 0.34, (0.72, 0.10, 0.55)),
                        (0.35, 0.15, 0.30, (0.78, 0.14, 0.62)),
                        (0.0, 0.45, 0.24, (0.95, 0.72, 0.15)),
                        (-0.1, -0.5, 0.20, (0.55, 0.10, 0.48)),
                    ]:
                        bid = _make_sphere(client, rad,
                                           (queen_pos[0] + dx, queen_pos[1] + dy,
                                            0.22), (*col, 1.0))
                        queen_debris.append(bid)
                    fx.explosion((queen_pos[0], queen_pos[1], 0.4), t + 0.12,
                                 big=False)

            # rammer #1 finishes enemy #2 -> last hostile down
            if t >= E2_DOWN and not e2["down"]:
                e2["down"] = True
                e2["down_time"] = t
                fx.explosion((e2["pos"][0], e2["pos"][1], 1.0), t, big=True)

            fx.update(t)

            # ---------------------------------------------------- cameras
            def _drone_eye(pos_xy, look, z):
                dx, dy = look[0] - pos_xy[0], look[1] - pos_xy[1]
                dist = math.hypot(dx, dy)
                if dist < 1e-6:
                    return (pos_xy[0], pos_xy[1], z + 0.30)
                # Stay above the drone body and at least 0.9 m from the target.
                off = min(0.35, dist - 0.9)
                return (pos_xy[0] + dx / dist * off,
                        pos_xy[1] + dy / dist * off, z + 0.30)

            def _look_eye(p_xy, look, z=1.62):
                dx, dy = look[0] - p_xy[0], look[1] - p_xy[1]
                n = math.hypot(dx, dy) or 1.0
                return (p_xy[0] + dx / n * 0.22, p_xy[1] + dy / n * 0.22, z)

            panels = []
            # 0 top view
            panels.append(_render(client, (0.0, 0.0, 21.0), (0.0, 0.0, 0.0),
                                  58.0, pw, ph, up=(0.0, 1.0, 0.0)))
            # 1 entrance/hall oblique
            panels.append(_render(client, (7.0, -11.5, 5.5), (-2.0, -3.0, 1.2),
                                  54.0, pw, ph))
            # 2 inside the far room, looking at the swarm queen + doorway
            panels.append(_render(client, (-15.0, 5.0, 4.0), (-11.2, 7.2, 1.0),
                                  60.0, pw, ph))
            # 3 pov rammer1
            d = drones["rammer1"]
            tgt = d["last_target"]
            eye = _drone_eye(d["pos"], tgt, d["fig"].z)
            panels.append(_render(client, eye, tgt, 78.0, pw, ph))
            # 4 pov pyro
            d = drones["pyro"]
            tgt = d["last_target"]
            if pyro_released and not pyro_exploded and pyro_target is not None:
                tgt = (d["pos"][0] + (pyro_target[0] - d["pos"][0]) * 0.5 + 0.0,
                       d["pos"][1] + (pyro_target[1] - d["pos"][1]) * 0.5,
                       0.8)
            eye = _drone_eye(d["pos"], tgt, d["fig"].z)
            panels.append(_render(client, eye, tgt, 78.0, pw, ph))
            # 5 pov shocker
            d = drones["shocker"]
            tgt = d["last_target"]
            eye = _drone_eye(d["pos"], tgt, d["fig"].z)
            panels.append(_render(client, eye, tgt, 78.0, pw, ph))
            # 6 pov enemy #2
            if t < T_ENTER:
                e2_eye = (0.9, -11.8, 1.62)
                e2_look = (0.0, -3.0, 1.3)
            else:
                if e2.get("arrived") or e2["stage"] >= len(e2_path):
                    e2_look = (queen_pos[0], queen_pos[1], 1.15)
                else:
                    nxt = e2_path[min(e2["stage"], len(e2_path) - 1)]
                    if math.hypot(nxt[0] - e2["pos"][0],
                                  nxt[1] - e2["pos"][1]) < 0.8:
                        e2_look = (queen_pos[0], queen_pos[1], 1.15)
                    else:
                        e2_look = (nxt[0], nxt[1], 1.35)
                if e2["down"]:
                    e2_eye = (e2["pos"][0], e2["pos"][1], 0.5)
                    e2_look = (e2["pos"][0], e2["pos"][1] + 1.0, 0.5)
                else:
                    e2_eye = _look_eye(e2["pos"], e2_look)
            panels.append(_render(client, e2_eye, e2_look, 78.0, pw, ph))

            for idx, panel in enumerate(panels):
                _label(panel, cam_labels[idx], (10, ph - 16),
                       color=(255, 235, 120), scale=0.52)
                _overlay(panel, t, E2_DOWN)
                writers[idx].write(panel)

            for st in sheet_times:
                if abs(t - st) <= dt * 0.52 and st not in sheet_frames:
                    sheet_frames[st] = [p_.copy() for p_ in panels]

            if fi % max(1, int(args.fps * 2)) == 0:
                print(f"[battle] t={t:5.2f}s / {args.duration:.2f}s", flush=True)

        for w in writers:
            w.release()
        saved_frames = fi + 1
        for path in video_paths:
            print(f"[battle] saved {saved_frames} frames -> {path} "
                  f"({pw}x{ph} @ {args.fps:.0f} fps, 1:1 speed)")

        if sheet_frames:
            order = sorted(sheet_frames)
            tw, th = 240, 135
            rows = []
            for st in order:
                rows.append(np.hstack([
                    cv2.resize(p_, (tw, th)) for p_ in sheet_frames[st]
                ]))
            sheet = np.vstack(rows)
            sheet_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(sheet_path), sheet)
            print(f"[battle] contact sheet -> {sheet_path}")
        return 0
    finally:
        p.disconnect(physicsClientId=client)


def _nearest_drone_pos(drones, pos):
    best = None
    best_d = 1e9
    for d in drones.values():
        dd = math.hypot(d["pos"][0] - pos[0], d["pos"][1] - pos[1])
        if dd < best_d:
            best_d = dd
            best = d["pos"]
    return best or pos


if __name__ == "__main__":
    raise SystemExit(main())
