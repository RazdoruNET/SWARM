#!/usr/bin/env python3
"""Record the "guarded room breach" scenario as a normalized-speed MP4.

Timeline (simulation seconds, 1:1 video speed):
  0 .. 30  quiet: the guarded asset walks inside the room, doors closed;
  31.0     the two door panels fall inward;
  31.4+    three mannequins burst into the room toward the asset.

Writes four separate videos plus a contact sheet:
  room_breach_top_view.mp4        - overall top-down view of room + corridor
  room_breach_mannequin1_pov.mp4  - POV of breaching mannequin #1
  room_breach_mannequin2_pov.mp4  - POV of breaching mannequin #2
  room_breach_mannequin3_pov.mp4  - POV of breaching mannequin #3
  room_breach_contact.png         - key frames, one column per camera
Every frame advances a fixed simulation step (no speed ramps), so playback is
time-normalized (1:1).

Usage:
    python tools/room_breach_video.py
    python tools/room_breach_video.py --quiet 30 --breach 31 --duration 40
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import pybullet as p

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_SIM = _ROOT / "sim"
if str(_SIM) not in sys.path:
    sys.path.insert(0, str(_SIM))


def _yaw_quat(dx: float, dy: float) -> Tuple[float, float, float, float]:
    a = math.atan2(-dx, dy) if (abs(dx) + abs(dy)) > 1e-9 else 0.0
    return p.getQuaternionFromEuler((0.0, 0.0, a))


def _yaw_angle(dx: float, dy: float) -> float:
    return math.atan2(-dx, dy) if (abs(dx) + abs(dy)) > 1e-9 else 0.0


def _rot_local(yaw: float, lx: float, ly: float) -> Tuple[float, float]:
    ca, sa = math.cos(yaw), math.sin(yaw)
    return (lx * ca - ly * sa, lx * sa + ly * ca)


def _make_box(client, half, pos, rgba, mass=0.0) -> int:
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half,
                                 physicsClientId=client)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba,
                              physicsClientId=client)
    return p.createMultiBody(mass, col, vis, basePosition=pos,
                             physicsClientId=client)


def _make_sphere(client, radius, pos, rgba, mass=0.0) -> int:
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=radius,
                                 physicsClientId=client)
    vis = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=rgba,
                              physicsClientId=client)
    return p.createMultiBody(mass, col, vis, basePosition=pos,
                             physicsClientId=client)


class Figure:
    """Simple kinematic humanoid built from boxes/spheres."""

    def __init__(self, client, color, accent=None, alpha=1.0):
        self.client = client
        accent = accent or color
        self.parts: List[Tuple[int, Tuple[float, float, float]]] = []
        # torso, head, two legs, two arms (local offsets: x right, y forward)
        self.parts.append((_make_box(
            client, (0.22, 0.14, 0.42), (0, 0, 1.05),
            (*color, alpha)), (0.0, 0.0, 1.05)))
        self.head = _make_sphere(
            client, 0.13, (0, 0, 1.64), (*accent, alpha))
        self.parts.append((self.head, (0.0, 0.0, 1.64)))
        for sx in (-0.11, 0.11):
            self.parts.append((_make_box(
                client, (0.075, 0.08, 0.30), (sx, 0, 0.32),
                (*color, alpha)), (sx, 0.0, 0.32)))
        for sx in (-0.30, 0.30):
            self.parts.append((_make_box(
                client, (0.07, 0.07, 0.34), (sx, 0, 1.05),
                (*color, alpha)), (sx, 0.0, 1.05)))

    def place(self, x: float, y: float, yaw: float) -> None:
        q = p.getQuaternionFromEuler((0.0, 0.0, yaw))
        for bid, (lx, ly, lz) in self.parts:
            wx, wy = _rot_local(yaw, lx, ly)
            p.resetBasePositionAndOrientation(
                bid, (x + wx, y + wy, lz), q,
                physicsClientId=self.client)

    def eye(self, x: float, y: float, look_at: Sequence[float]) -> Tuple[float, float, float]:
        dx, dy = look_at[0] - x, look_at[1] - y
        n = math.hypot(dx, dy) or 1.0
        return (x + dx / n * 0.20, y + dy / n * 0.20, 1.62)


DOOR_Y = -4.0


def _wall_y(client, y, x0, x1, gaps=(), height=2.8, thickness=0.15,
            rgba=(0.55, 0.56, 0.58, 1.0)):
    segs = [(x0, x1)]
    for gc, gw in sorted(gaps):
        g0, g1 = gc - gw * 0.5, gc + gw * 0.5
        out = []
        for a, b in segs:
            if g1 <= a or g0 >= b:
                out.append((a, b))
                continue
            if g0 > a:
                out.append((a, g0))
            if g1 < b:
                out.append((g1, b))
        segs = out
    for a, b in segs:
        if b - a <= 1e-3:
            continue
        _make_box(client, ((b - a) * 0.5, thickness * 0.5, height * 0.5),
                  ((a + b) * 0.5, y, height * 0.5), rgba)


def _wall_x(client, x, y0, y1, gaps=(), height=2.8, thickness=0.15,
            rgba=(0.55, 0.56, 0.58, 1.0)):
    segs = [(y0, y1)]
    for gc, gw in sorted(gaps):
        g0, g1 = gc - gw * 0.5, gc + gw * 0.5
        out = []
        for a, b in segs:
            if g1 <= a or g0 >= b:
                out.append((a, b))
                continue
            if g0 > a:
                out.append((a, g0))
            if g1 < b:
                out.append((g1, b))
        segs = out
    for a, b in segs:
        if b - a <= 1e-3:
            continue
        _make_box(client, (thickness * 0.5, (b - a) * 0.5, height * 0.5),
                  (x, (a + b) * 0.5, height * 0.5), rgba)


def _build_world(client):
    """Large multi-room facility: guarded hall, annexes, north rooms, staging."""
    _make_box(client, (11.2, 8.2, 0.05), (0.0, 0.0, -0.05),
              (0.20, 0.21, 0.23, 1.0))
    wall = (0.55, 0.56, 0.58, 1.0)
    # outer shell: x in [-11, 11], y in [-8, 8]
    _wall_y(client, 8.0, -11.0, 11.0, rgba=wall)
    _wall_y(client, -8.0, -11.0, 11.0, rgba=wall)
    _wall_x(client, -11.0, -8.0, 8.0, rgba=wall)
    _wall_x(client, 11.0, -8.0, 8.0, rgba=wall)
    # guarded hall front wall with the falling double door (1.8 m)
    _wall_y(client, DOOR_Y, -11.0, 11.0, gaps=[(0.0, 1.8)], rgba=wall)
    _make_box(client, (0.9, 0.075, 0.3), (0.0, DOOR_Y, 2.5), wall)
    # north wall of the guarded hall: 3 doorways into the north rooms
    _wall_y(client, 4.0, -11.0, 11.0,
            gaps=[(-7.5, 1.6), (0.0, 1.6), (7.5, 1.6)], rgba=wall)
    # side annexes connect to the guarded hall through 2 m openings
    _wall_x(client, -5.0, DOOR_Y, 4.0, gaps=[(0.0, 2.0)], rgba=wall)
    _wall_x(client, 5.0, DOOR_Y, 4.0, gaps=[(0.0, 2.0)], rgba=wall)
    # partitions of the three north rooms
    _wall_x(client, -4.0, 4.0, 8.0, rgba=wall)
    _wall_x(client, 4.0, 4.0, 8.0, rgba=wall)

    # furniture: crates, tables and columns (kinematic, purely visual/obstacle)
    crate = (0.45, 0.30, 0.16, 1.0)
    table = (0.36, 0.24, 0.14, 1.0)
    column = (0.30, 0.31, 0.34, 1.0)
    for cx, cy in [(-4.2, -3.2), (4.2, -3.2), (4.2, 3.2), (-4.2, 3.2)]:
        _make_box(client, (0.35, 0.35, 0.45), (cx, cy, 0.45), crate)
    for cx, cy in [(-10.0, -3.2), (-10.0, 3.2), (-6.1, -3.2),
                   (10.0, -3.2), (10.0, 3.2), (6.1, -3.2)]:
        _make_box(client, (0.35, 0.35, 0.45), (cx, cy, 0.45), crate)
    # north rooms furniture
    for cx, cy in [(-8.0, 6.2), (-2.5, 6.5), (1.0, 6.2), (7.5, 6.3),
                   (-9.5, 4.8), (9.5, 4.8)]:
        _make_box(client, (0.8, 0.45, 0.4), (cx, cy, 0.4), table)
    for cx, cy in [(-6.0, 5.2), (6.0, 5.2), (-8.0, -6.0), (8.0, -6.0),
                   (-4.0, -5.0), (4.0, -5.0)]:
        _make_box(client, (0.18, 0.18, 1.3), (cx, cy, 1.3), column)
    for cx, cy in [(-9.0, -7.2), (9.0, -7.2), (-6.5, -7.3), (6.5, -7.3)]:
        _make_box(client, (0.35, 0.35, 0.45), (cx, cy, 0.45), crate)

    # door panels (animated manually): half extents w/2, t/2, h/2
    door_rgba = (0.45, 0.28, 0.14, 1.0)
    doors = []
    for sx in (-0.452, 0.452):
        bid = _make_box(client, (0.445, 0.035, 1.1),
                        (sx, DOOR_Y, 1.15), door_rgba)
        doors.append({"id": bid, "x": sx, "y": DOOR_Y, "h": 2.2, "t": 0.07})
    return doors


def _set_doors(doors, t: float, breach_at: float) -> None:
    for i, d in enumerate(doors):
        delay = 0.06 * i
        theta = max(0.0, min(1.0, (t - breach_at - delay) / 0.65)) * (math.pi / 2.0)
        half_h = d["h"] * 0.5
        hinge = (d["x"], d["y"] + d["t"] * 0.5, 0.05)
        cy = hinge[1] + half_h * math.sin(theta)
        cz = hinge[2] + half_h * math.cos(theta)
        q = p.getQuaternionFromEuler((-theta, 0.0, 0.0))
        p.resetBasePositionAndOrientation(
            d["id"], (hinge[0], cy, cz), q, physicsClientId=doors[0]["client"])


def _polyline_point(points: Sequence[Tuple[float, float]], dist: float):
    """Position and heading along a closed polyline at arc distance ``dist``."""
    pts = list(points) + [points[0]]
    segs = []
    total = 0.0
    for a, b in zip(pts, pts[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        segs.append((a, b, L))
        total += L
    dist = dist % max(total, 1e-6)
    acc = 0.0
    for a, b, L in segs:
        if acc + L >= dist:
            u = (dist - acc) / max(L, 1e-6)
            x = a[0] + (b[0] - a[0]) * u
            y = a[1] + (b[1] - a[1]) * u
            return (x, y), (b[0] - a[0], b[1] - a[1])
        acc += L
    return points[0], (1.0, 0.0)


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


def _label(img, text, org, color=(255, 255, 255), scale=0.55):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                1, cv2.LINE_AA)


def _overlay(img, t, quiet_s, breach_s):
    if t < quiet_s:
        state = "QUIET - guarded asset patrol"
        color = (120, 255, 120)
    elif t < breach_s:
        state = "SILENCE"
        color = (120, 220, 255)
    else:
        state = "BREACH!"
        color = (60, 60, 255)
    _label(img, f"T+{t:06.2f}s   {state}   speed=1.0x (normalized)",
           (14, 26), color=color, scale=0.58)
    return img


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record guarded room breach POV")
    ap.add_argument("--quiet", type=float, default=30.0)
    ap.add_argument("--breach", type=float, default=31.0)
    ap.add_argument("--duration", type=float, default=40.0)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--panel", default="640x360")
    ap.add_argument("--out-dir", default=str(
        _ROOT / "sim" / "recordings"))
    ap.add_argument("--prefix", default="room_breach")
    ap.add_argument("--sheet", default=None,
                    help="contact sheet path (default: <out-dir>/<prefix>_contact.png)")
    args = ap.parse_args(argv)

    pw, ph = [int(v) for v in args.panel.lower().split("x")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    sheet_path = Path(args.sheet) if args.sheet else (out_dir / f"{prefix}_contact.png")
    video_names = [
        f"{prefix}_top_view.mp4",
        f"{prefix}_mannequin1_pov.mp4",
        f"{prefix}_mannequin2_pov.mp4",
        f"{prefix}_mannequin3_pov.mp4",
    ]
    video_paths = [out_dir / name for name in video_names]

    client = p.connect(p.DIRECT)
    try:
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=client)
        p.setTimeStep(1.0 / max(1.0, args.fps), physicsClientId=client)
        doors = _build_world(client)
        for d in doors:
            d["client"] = client

        # Guarded asset: bright blue/gold figure roaming the hall and annexes.
        asset = Figure(client, color=(0.18, 0.55, 1.0), accent=(1.0, 0.82, 0.2))
        asset_path = [
            (-3.0, -2.2), (3.0, -2.2), (3.0, 0.0), (7.5, 0.0),
            (3.0, 0.0), (3.0, 2.2), (-3.0, 2.2), (-3.0, 0.0),
            (-7.5, 0.0), (-3.0, 0.0),
        ]
        asset_speed = 0.60

        # Three mannequins waiting in the south staging hall outside the door.
        mannequins = []
        starts = [(-1.15, -7.0), (0.0, -7.25), (1.15, -7.0)]
        colors = [(0.36, 0.33, 0.22), (0.33, 0.30, 0.20), (0.38, 0.34, 0.24)]
        for i, (sx, sy) in enumerate(starts):
            fig = Figure(client, color=colors[i], accent=(0.75, 0.45, 0.30))
            fig.place(sx, sy, _yaw_angle(0.0 - sx, DOOR_Y - sy))
            mannequins.append({
                "id": i + 1, "fig": fig, "pos": (sx, sy), "yaw": 0.0,
                "stage": 0, "target": (0.0, DOOR_Y),
                "waypoints": [
                    (sx * 0.28, DOOR_Y + 0.45),
                    (sx * 0.28, DOOR_Y + 1.4),
                    ((i - 1) * 1.55, -1.2),
                ],
                "speed": 1.45,
            })

        writers = []
        for path in video_paths:
            w_tr = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                max(1.0, args.fps), (pw, ph))
            if not w_tr.isOpened():
                print(f"[record] cannot open VideoWriter for {path}",
                      file=sys.stderr)
                for w_prev in writers:
                    w_prev.release()
                return 2
            writers.append(w_tr)

        n_frames = int(round(args.duration * args.fps))
        sheet_times = [min(args.duration - 0.1, max(0.0, t)) for t in
                       [3.0, max(0.0, args.quiet - 1.0),
                        args.breach + 0.45, args.breach + 2.2,
                        min(args.duration - 0.1, args.breach + 5.5)]]
        sheet_frames = {}
        dt = 1.0 / max(1.0, args.fps)

        for fi in range(n_frames):
            t = fi * dt
            # asset patrol
            apos, adir = _polyline_point(asset_path, asset_speed * t)
            ayaw = _yaw_angle(adir[0], adir[1])
            asset.place(apos[0], apos[1], ayaw)

            # doors
            _set_doors(doors, t, args.breach)

            # mannequins: wait until breach + 0.4s, then storm the room
            move_start = args.breach + 0.4
            for m in mannequins:
                sx, sy = m["pos"]
                if t >= move_start:
                    # advance through door waypoints, then move toward the asset
                    if m["stage"] < len(m["waypoints"]):
                        tx, ty = m["waypoints"][m["stage"]]
                        dist = math.hypot(tx - sx, ty - sy)
                        if dist <= 0.28:
                            m["stage"] += 1
                        else:
                            m["speed"] = 1.45
                            step = min(dist, m["speed"] * dt)
                            nx = sx + (tx - sx) / dist * step
                            ny = sy + (ty - sy) / dist * step
                            m["yaw"] = _yaw_angle(tx - sx, ty - sy)
                            m["pos"] = (nx, ny)
                    if m["stage"] >= len(m["waypoints"]):
                        gx, gy = apos
                        dist = math.hypot(gx - sx, gy - sy)
                        if dist > 1.25:
                            step = min(dist - 1.25, 1.35 * dt)
                            nx = sx + (gx - sx) / dist * step
                            ny = sy + (gy - sy) / dist * step
                            m["yaw"] = _yaw_angle(gx - sx, gy - sy)
                            m["pos"] = (nx, ny)
                        else:
                            m["yaw"] = _yaw_angle(gx - sx, gy - sy)
                    m["target"] = (apos[0], apos[1], 1.35)
                else:
                    m["yaw"] = _yaw_angle(0.0 - sx, DOOR_Y - sy)
                    m["target"] = (0.0, DOOR_Y, 1.45)
                m["fig"].place(m["pos"][0], m["pos"][1], m["yaw"])

            # render top-down overview + 3 mannequin POVs (writer order matches)
            panels = []
            top_eye = (0.0, 0.0, 14.8)
            top_target = (0.0, 0.0, 0.0)
            panels.append(_render(client, top_eye, top_target,
                                  58.0, pw, ph, up=(0.0, 1.0, 0.0)))
            for m in mannequins:
                x, y = m["pos"]
                eye = m["fig"].eye(x, y, m["target"])
                panels.append(_render(client, eye, m["target"], 72.0, pw, ph))

            labels = [
                ("TOP VIEW - facility", (160, 220, 255)),
                ("MANNEQUIN 1 - POV", (255, 235, 120)),
                ("MANNEQUIN 2 - POV", (255, 235, 120)),
                ("MANNEQUIN 3 - POV", (255, 235, 120)),
            ]
            for idx, (text, color) in enumerate(labels):
                _label(panels[idx], text, (12, ph - 16), color=color, scale=0.6)
                _overlay(panels[idx], t, args.quiet, args.breach)
                writers[idx].write(panels[idx])

            for st in sheet_times:
                if abs(t - st) <= dt * 0.51 and st not in sheet_frames:
                    sheet_frames[st] = [p_.copy() for p_ in panels]
            if fi % max(1, int(args.fps * 5)) == 0:
                print(f"[record] t={t:5.1f}s / {args.duration:.0f}s", flush=True)

        for w_tr in writers:
            w_tr.release()
        for path in video_paths:
            print(f"[record] saved {n_frames} frames -> {path} "
                  f"({pw}x{ph} @ {args.fps:.0f} fps, 1:1 speed)")

        if sheet_frames:
            order = sorted(sheet_frames)
            thumb_w, thumb_h = 320, 180
            rows_img = []
            for st in order:
                row_cells = []
                for panel in sheet_frames[st]:
                    row_cells.append(cv2.resize(panel, (thumb_w, thumb_h)))
                rows_img.append(np.hstack(row_cells))
            sheet = np.vstack(rows_img)
            sheet_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(sheet_path), sheet)
            print(f"[record] contact sheet -> {sheet_path}")
        return 0
    finally:
        p.disconnect(physicsClientId=client)


if __name__ == "__main__":
    raise SystemExit(main())
