#!/usr/bin/env python3
"""Record one training video for every scenario x location variation.

The batch runs one worker subprocess per video, each with its own PyBullet
window, so several locations can render in parallel.  Every video keeps the
same full-map zoom as the single-location clips but the camera look-at follows
the active swarm/action.  Markers are small rings with offset captions so the
drones and opponents remain clearly visible.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
_TOOLS = _ROOT / "tools"
for _p in (str(_SIM), str(_SHARED), str(_TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pybullet as p  # noqa: E402

import train_all_cycle  # noqa: E402
from evasion_scenarios import (  # noqa: E402
    run_evasion_drone_episode,
    run_evasion_melee_episode,
)
from maze_builder import MazeBuilder  # noqa: E402
from racing import (  # noqa: E402
    PHYSICS_DT as RACE_PHYSICS_DT,
    _ensure_scene,
    run_race_episode,
)
from solo_pvo import run_solo_pvo_episode  # noqa: E402
from swarm_intellect import SwarmConfig, SwarmMind  # noqa: E402
from swarm_radio import SwarmRadio  # noqa: E402
from train_all_cycle import (  # noqa: E402
    LOCATIONS,
    SCENARIOS,
    ScenarioSpec,
    default_profile_weights,
    profile_shape,
    run_pvo_episode,
)
from training_scenario import TrainingScenario  # noqa: E402
from virtual_drone import (  # noqa: E402
    VirtualDrone,
    assign_mixed_roles,
    assign_unloaded_swarm,
    load_white_flag_classifier,
)
from weather import weather_for_scene  # noqa: E402

PHYSICS_DT = 0.01
MODELS_DIR = _SIM / "models"
CYCLE_DIR = MODELS_DIR / "cycle"

ROLE_COLORS = {
    "ram": (80, 255, 120),
    "pyro": (0, 170, 255),
    "scout": (0, 230, 255),
    "shock": (255, 120, 255),
    "emag": (255, 225, 40),
}


# --------------------------------------------------------------------- video
class _VideoSink:
    def __init__(self, path: Path, width: int, height: int, fps: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.count = 0
        self._last: Optional[np.ndarray] = None
        self._proc = None
        self._writer = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self._writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                float(fps), (width, height))
            if not self._writer.isOpened():
                raise RuntimeError(f"cannot open video writer for {path}")

    def write(self, frame: np.ndarray) -> None:
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        self._last = frame
        if self._proc is not None:
            self._proc.stdin.write(frame.tobytes())
        elif self._writer is not None:
            self._writer.write(frame)
        self.count += 1

    def pad_to(self, target: int) -> None:
        if self._last is None:
            return
        while self.count < target:
            self.write(self._last)

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            rc = self._proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed ({rc}) for {self.path}")
        if self._writer is not None:
            self._writer.release()


_VIEW_PRESETS = {
    "top": (0.0, -89.0, 0.0, 1.00),
    "iso": (35.0, -52.0, 0.0, 1.15),
    "side": (-40.0, -30.0, 0.0, 1.08),
    "reverse": (180.0, -55.0, 0.0, 1.15),
}


class _FollowCamera:
    """Full-map zoom kept constant; look-at tracks the active swarm centroid."""

    def __init__(self, maze, width: int, height: int, renderer: int,
                 view: str = "top", render_scale: float = 0.5,
                 zoom: float = 0.78) -> None:
        self.width = width
        self.height = height
        self.renderer = renderer
        self.view = view if view in _VIEW_PRESETS else "top"
        scale = max(0.25, min(1.0, float(render_scale)))
        self.rw = max(64, int(round(width * scale)))
        self.rh = max(64, int(round(height * scale)))
        self.yaw, self.pitch, self.roll, dist_mul = _VIEW_PRESETS[self.view]
        self.fov = 60.0
        aspect = float(width) / float(height)
        margin = max(0.8, 0.06 * max(maze.width, maze.height))
        tan_half = math.tan(math.radians(self.fov * 0.5))
        fit_w = (maze.width + 2.0 * margin) / (2.0 * tan_half * aspect)
        fit_h = (maze.height + 2.0 * margin) / (2.0 * tan_half)
        zoom = max(0.20, min(2.0, float(zoom)))
        self.dist = max(fit_w, fit_h) * dist_mul * zoom
        # Wide overview (default ~90% of the scene) stays centred on the whole
        # scene instead of following the swarm to a corner and cropping it.
        self.follow = zoom < 0.70
        if self.follow:
            self.cam_x, self.cam_y = maze.start_center
        else:
            self.cam_x = 0.5 * (float(maze.x0) + float(maze.x1))
            self.cam_y = 0.5 * (float(maze.y0) + float(maze.y1))
        self._ceiling_hidden = False

    def render(self, client: int, maze,
               focus: Sequence[Tuple[float, float, float]]
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._ceiling_hidden:
            try:
                maze.set_ceiling_visible(False)
            except Exception:
                pass
            self._ceiling_hidden = True
        if self.follow and focus:
            cx = sum(float(v[0]) for v in focus) / len(focus)
            cy = sum(float(v[1]) for v in focus) / len(focus)
            self.cam_x += (cx - self.cam_x) * 0.35
            self.cam_y += (cy - self.cam_y) * 0.35
        target = (self.cam_x, self.cam_y, 0.35)
        vm_list = p.computeViewMatrixFromYawPitchRoll(
            target, self.dist, self.yaw, self.pitch, self.roll, 2)
        pm_list = p.computeProjectionMatrixFOV(
            self.fov, float(self.width) / float(self.height), 0.05, 320.0)
        img = p.getCameraImage(
            self.rw, self.rh, viewMatrix=vm_list,
            projectionMatrix=pm_list, shadow=0,
            lightDirection=(-0.4, -0.3, -1.0), lightColor=(1.0, 1.0, 1.0),
            lightDistance=20.0, renderer=self.renderer,
            flags=p.ER_NO_SEGMENTATION_MASK, physicsClientId=client)
        arr = np.asarray(img[2])
        if arr.ndim == 1:
            arr = arr.reshape(self.rh, self.rw, -1)
        frame = cv2.cvtColor(arr[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
        if self.rw != self.width or self.rh != self.height:
            frame = cv2.resize(frame, (self.width, self.height),
                               interpolation=cv2.INTER_LINEAR)
        vm = np.array(vm_list).reshape(4, 4).T
        pm = np.array(pm_list).reshape(4, 4).T
        return frame, vm, pm


def _project(pos: Sequence[float], vm: np.ndarray, pm: np.ndarray,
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


def _ring(frame: np.ndarray, xy: Tuple[int, int], label: str,
          color: Tuple[int, int, int], radius: int = 4,
          label_dy: int = 0) -> None:
    x, y = xy
    r = max(1, int(round(float(radius) * 0.55)))
    cv2.circle(frame, (x, y), r + 1, (28, 28, 28), 1, cv2.LINE_AA)
    cv2.circle(frame, (x, y), r, color, 1, cv2.LINE_AA)
    if not label:
        return
    tx, ty = x + r + 2, y - r - 2 + label_dy
    cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                0.25, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                0.25, color, 1, cv2.LINE_AA)


def _banner(frame: np.ndarray, title: str, line2: str, line3: str) -> np.ndarray:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    bar = 126 if h >= 800 else 102
    cv2.rectangle(overlay, (0, 0), (w, bar), (12, 14, 18), -1)
    frame = cv2.addWeighted(overlay, 0.74, frame, 0.26, 0.0)
    lines = [
        (title, (20, 36), (255, 255, 255), 0.72 if h >= 800 else 0.56),
        (line2, (20, 73), (190, 225, 255), 0.56 if h >= 800 else 0.45),
        (line3, (20, 108), (205, 205, 205), 0.45 if h >= 800 else 0.37),
    ]
    for text, pos, color, scale in lines:
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 1, cv2.LINE_AA)
    return frame


class _FramePump:
    def __init__(self, sink: _VideoSink, width: int, height: int, fps: int,
                 duration: float, renderer: int,
                 title_prefix: str,
                 marker_fn: Callable,
                 hud_fn: Callable,
                 view: str = "top",
                 render_scale: float = 0.5,
                 zoom: float = 0.78) -> None:
        self.sink = sink
        self.width = width
        self.height = height
        self.fps = fps
        self.duration = duration
        self.renderer = renderer
        self.title_prefix = title_prefix
        self.marker_fn = marker_fn
        self.hud_fn = hud_fn
        self.view = view
        self.render_scale = render_scale
        self.zoom = zoom
        self.target_frames = int(round(duration * fps))
        self.next_t = 0.0
        self.cam: Optional[_FollowCamera] = None
        self.last_t = 0.0

    def __call__(self, t: float, client: int, view: dict) -> None:
        if t + 1e-9 < self.next_t:
            return
        self.next_t = t + 1.0 / float(self.fps)
        self.last_t = t
        maze = view.get("maze")
        if maze is None:
            return
        if self.cam is None:
            self.cam = _FollowCamera(maze, self.width, self.height,
                                     self.renderer, self.view,
                                     self.render_scale, self.zoom)
        focus = self._focus(view)
        frame, vm, pm = self.cam.render(client, maze, focus)
        self.marker_fn(frame, view, vm, pm, self.width, self.height)
        title = (f"SWARM TRAINING  |  {self.title_prefix}  |  "
                 f"{self.width}x{self.height}@{self.fps}fps "
                 f"view={self.view} zoom={self.zoom:.2f} swarm-follow")
        line2, line3 = self.hud_fn(t, view)
        frame = _banner(frame, title, line2, line3)
        self.sink.write(frame)

    @staticmethod
    def _focus(view: dict) -> List[Tuple[float, float, float]]:
        kind = view.get("kind")
        if kind in ("pvo", "pvo_swarm"):
            pvo = view.get("pvo")
            pts = [(e.x, e.y, e.z) for e in pvo.enemies if e.alive]
            if pvo is not None and hasattr(pvo, "drones"):
                pts.extend(tuple(d.position) for d in pvo.drones
                           if not getattr(d, "shot_down", False))
            elif pvo is not None:
                pts.extend((it.x, it.y, it.z) for it in
                           getattr(pvo, "interceptors", [])
                           if getattr(it, "alive", True))
            if not pts and pvo is not None:
                pts = [(pvo.asset_xy[0], pvo.asset_xy[1], 0.35)]
            return pts
        pts = []
        for d in view.get("drones", []):
            if getattr(d, "shot_down", False):
                continue
            pts.append(tuple(d.position))
        if not pts:
            for d in view.get("drones", []):
                pts.append(tuple(d.position))
        return pts

    def finish(self, pad: bool = True) -> None:
        if pad:
            self.sink.pad_to(self.target_frames)
        self.sink.close()


# ------------------------------------------------------------------ policies
def _load_policy(spec: ScenarioSpec) -> Optional[np.ndarray]:
    profile = spec.policy_profile
    if not profile or profile == "none":
        return None
    shape = profile_shape(profile)
    candidates: List[Path] = [CYCLE_DIR / f"policy_{spec.key}.npz"]
    if spec.canonical:
        candidates.append(MODELS_DIR / spec.canonical)
    if profile == "combat":
        if spec.regime == "guided":
            candidates.append(MODELS_DIR / "policy_guided.npz")
        else:
            candidates.append(MODELS_DIR / "policy_autonomous.npz")
            candidates.append(MODELS_DIR / "policy_guided.npz")
    for path in candidates:
        if not path.exists():
            continue
        try:
            data = np.load(str(path))
            w = np.asarray(data["weights"], dtype=np.float64)
            if w.size == int(np.prod(shape)):
                return w.reshape(shape)
        except Exception:
            continue
    return np.asarray(default_profile_weights(profile),
                      dtype=np.float64).reshape(shape)


# ------------------------------------------------------------------- markers
def _draw_drones(frame, drones, vm, pm, width, height,
                 label_fn: Optional[Callable] = None) -> None:
    for d in drones:
        xy = _project(d.position, vm, pm, width, height)
        if xy is None:
            continue
        role = str(getattr(d, "swarm_role", "ram"))
        color = ((90, 90, 90) if getattr(d, "shot_down", False)
                 else ROLE_COLORS.get(role, (80, 255, 120)))
        label = label_fn(d) if label_fn else f"D{d.drone_id}"
        _ring(frame, xy, label, color, 4,
              label_dy=-(int(d.drone_id) % 3) * 9)


def _combat_drone_label(d) -> str:
    if getattr(d, "shot_down", False):
        return f"D{d.drone_id}:LOST"
    if getattr(d, "kamikaze_mode", False):
        return f"D{d.drone_id}:KAMI"
    role = str(getattr(d, "swarm_role", "ram"))
    if role == "emag":
        return f"D{d.drone_id}:COIL{int(getattr(d, 'emag_ammo', 0))}"
    if role == "shock":
        return f"D{d.drone_id}:TAZ{int(getattr(d, 'taser_charges', 0))}"
    if role == "pyro":
        return f"D{d.drone_id}:PYRO"
    if role == "scout":
        return f"D{d.drone_id}:SCT"
    return f"D{d.drone_id}:RAM"


def _markers_combat(frame, view, vm, pm, w, h) -> None:
    sc: TrainingScenario = view["sc"]
    if getattr(sc, "base_xy", None) is not None:
        bx, by = sc.base_xy
        xy = _project((bx, by, 0.25), vm, pm, w, h)
        if xy is not None:
            stock = sc.payload_stock_text() if hasattr(
                sc, "payload_stock_text") else ""
            _ring(frame, xy, f"BASE[{stock}]", (60, 230, 140), 5)
    _draw_drones(frame, view["drones"], vm, pm, w, h,
                 label_fn=_combat_drone_label)
    if sc.assault and sc.mothership_alive:
        xy = _project((sc.objective_xy[0], sc.objective_xy[1], 0.35),
                      vm, pm, w, h)
        if xy is not None:
            _ring(frame, xy, "CORE", (255, 160, 60), 5)
    for start, end, _expire in getattr(sc, "emag_tracers", []):
        a = _project(start, vm, pm, w, h)
        b = _project(end, vm, pm, w, h)
        if a is not None and b is not None:
            cv2.line(frame, a, b, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.line(frame, a, b, (40, 230, 255), 1, cv2.LINE_AA)
    for m in sc.mannequins:
        if getattr(m, "dead", False) or getattr(m, "escaped", False):
            continue
        if getattr(m, "down", False) and not getattr(m, "fleeing", False):
            continue
        z = 0.55 if m.is_robot else 0.95
        if m.surrendered:
            z = 1.35
        xy = _project((m.x, m.y, z), vm, pm, w, h)
        if xy is None:
            continue
        if getattr(m, "fleeing", False):
            _ring(frame, xy, f"R{m.mannequin_id}", (0, 140, 255), 5)
        elif m.surrendered:
            _ring(frame, xy, f"F{m.mannequin_id}", (80, 230, 255), 5)
        elif m.is_robot:
            _ring(frame, xy, f"K{m.mannequin_id}", (255, 90, 220), 5)
        elif sc.is_threat(m):
            _ring(frame, xy, f"T{m.mannequin_id}", (70, 70, 255), 5)


def _hud_combat(t: float, view: dict) -> Tuple[str, str]:
    sc: TrainingScenario = view["sc"]
    drones = view["drones"]
    alive = sum(1 for d in drones if not getattr(d, "shot_down", False))
    threats = sum(1 for m in sc.mannequins if sc.is_threat(m))
    robots = sum(1 for m in sc.mannequins
                 if m.is_robot and sc.is_threat(m))
    stock = sc.payload_stock_text() if hasattr(sc, "payload_stock_text") else ""
    line2 = (f"t={t:4.1f}s drones={alive}/{len(drones)} base[{stock}] "
             f"picked={sc.payload_pickups} coil={sc.emag_shots}/{sc.emag_hits} "
             f"taser={sc.taser_zaps} kami={sc.kamikaze_rams} "
             f"threats={threats} kills={sc.enemies_dead} fled={sc.enemies_fled} "
             f"losses={sc.drone_losses} gun={sc.gun_hits}")
    line3 = ("loadout base: land to take 1 coilgun(3) / 3 pyro / "
             "1 taser(15); D:RAM/COIL#/TAZ#/PYRO/KAMI; red=T, orange=R")
    return line2, line3


def _markers_race(frame, view, vm, pm, w, h) -> None:
    _draw_drones(frame, view["drones"], vm, pm, w, h,
                 label_fn=lambda d: f"D{d.drone_id}")
    gate = view.get("gate")
    if gate is not None:
        xy = _project(gate, vm, pm, w, h)
        if xy is not None:
            _ring(frame, xy, "GATE", (80, 230, 255), 5)


def _hud_race(t: float, view: dict) -> Tuple[str, str]:
    d = view["drones"][0]
    v = math.hypot(d.velocity[0], d.velocity[1])
    line2 = (f"t={t:4.1f}s gates={view['gates']} laps={view['laps']} "
             f"prog={view['progress']:.1f}m v={v:.1f} "
             f"max={view['topspeed']:.1f}m/s mass={view['mass']:.2f}kg "
             f"crash={view['crashes']} walls={view['walls']} "
             f"weather={view['weather']}")
    line3 = "rings: green=D1 racing quad; yellow=GATE; camera zoom unchanged"
    return line2, line3


def _markers_solo_pvo(frame, view, vm, pm, w, h) -> None:
    _draw_drones(frame, view["drones"], vm, pm, w, h)
    asset = view.get("asset_xy")
    if asset is not None:
        xy = _project((asset[0], asset[1], 0.35), vm, pm, w, h)
        if xy is not None:
            _ring(frame, xy, "CORE", (255, 160, 60), 5)
    for i, pos in enumerate(view.get("perimeter_nodes") or [], 1):
        xy = _project(pos, vm, pm, w, h)
        if xy is not None:
            _ring(frame, xy, f"P{i}", (255, 230, 80), 5,
                  label_dy=-(i % 3) * 8)
    for i, e in enumerate(view.get("enemies") or [], 1):
        if not e.alive:
            continue
        xy = _project((e.x, e.y, e.z), vm, pm, w, h)
        if xy is not None:
            short = "FPV" if "fpv" in e.kind else "SR"
            _ring(frame, xy, f"A{i}:{short}", (70, 70, 255), 5,
                  label_dy=-(i % 3) * 8)


def _hud_solo_pvo(t: float, view: dict) -> Tuple[str, str]:
    alive = sum(1 for e in view.get("enemies", []) if e.alive)
    line2 = (f"t={t:4.1f}s mode={str(view.get('mode', '')).upper()} "
             f"intercepts={view.get('intercepts', 0)} "
             f"breaches={view.get('breaches', 0)} enemies={alive} "
             f"tracks={view.get('tracks', 0)} "
             f"mag_alert={view.get('mag_alerts', 0):.0f} "
             f"perim_fixes={view.get('perim_fixes', 0)} "
             f"walls={view.get('walls', 0)}")
    line3 = ("rings: green=D1; red=A enemy drone (FPV/SR); "
             "cyan=P perimeter posts; blue=CORE; sensors: mag+vision+acoustic")
    return line2, line3


def _draw_tracks(frame, suite, t, vm, pm, w, h) -> None:
    if suite is None:
        return
    for tr in getattr(suite.fusion, "tracks", [])[:8]:
        if t - tr.last_seen > 0.8:
            continue
        try:
            pos = tr.position_at(t)
        except Exception:
            continue
        xy = _project(pos, vm, pm, w, h)
        if xy is not None:
            _ring(frame, xy, f"TR{tr.track_id}",
                  (255, 255, 80), 3)


def _markers_evade_drone(frame, view, vm, pm, w, h) -> None:
    _draw_drones(frame, view["drones"], vm, pm, w, h)
    for i, a in enumerate(view.get("attackers") or [], 1):
        if getattr(a, "resolved", False):
            continue
        xy = _project((a.x, a.y, a.z), vm, pm, w, h)
        if xy is not None:
            short = "FPV" if "fpv" in a.kind else "SR"
            _ring(frame, xy, f"A{i}:{short}", (70, 70, 255), 5,
                  label_dy=-(i % 3) * 8)
    _draw_tracks(frame, view.get("suite"), view.get("_t", 0.0), vm, pm, w, h)


def _hud_evade_drone(t: float, view: dict) -> Tuple[str, str]:
    tracks = view.get("tracks", 0)
    line2 = (f"t={t:4.1f}s strikes={view.get('strikes', 0)} "
             f"dodges={view.get('dodges', 0)} "
             f"hits={view.get('hits', 0)} runs={view.get('runs', 0)} "
             f"tracks={tracks} senses={view.get('senses', '-')} "
             f"mag_alert={view.get('mag_alerts', 0):.0f} "
             f"walls={view.get('walls', 0)} weather={view.get('weather', '')}")
    line3 = ("rings: green=D1; red=A attack drone (FPV/SR); "
             "yellow=TR fused mag+vision+acoustic track")
    return line2, line3


def _markers_evade_melee(frame, view, vm, pm, w, h) -> None:
    _draw_drones(frame, view["drones"], vm, pm, w, h)
    for i, a in enumerate(view.get("attackers") or [], 1):
        xy = _project((a.x, a.y, 1.15), vm, pm, w, h)
        if xy is not None:
            _ring(frame, xy, f"H{i}:{a.kind}", (0, 150, 255), 5,
                  label_dy=-(i % 3) * 8)
    for s in view.get("stones") or []:
        if getattr(s, "resolved", False):
            continue
        xy = _project((s.x, s.y, s.z), vm, pm, w, h)
        if xy is not None:
            _ring(frame, xy, s.kind[:2].upper(), (80, 230, 255), 4)
    _draw_tracks(frame, view.get("suite"), view.get("_t", 0.0), vm, pm, w, h)


def _hud_evade_melee(t: float, view: dict) -> Tuple[str, str]:
    stones = sum(1 for s in view.get("stones", [])
                 if not getattr(s, "resolved", False))
    line2 = (f"t={t:4.1f}s strikes={view.get('strikes', 0)} "
             f"dodges={view.get('dodges', 0)} "
             f"hits={view.get('hits', 0)} attacks={view.get('attacks', 0)} "
             f"stones={stones} senses={view.get('senses', '-')} "
             f"walls={view.get('walls', 0)} weather={view.get('weather', '')}")
    line3 = ("rings: green=D1; orange=H human attacker (weapon kind); "
             "yellow=stone/brick; cyan=TR visual+acoustic track")
    return line2, line3


def _markers_pvo(frame, view, vm, pm, w, h) -> None:
    pvo = view["pvo"]
    xy = _project((pvo.asset_xy[0], pvo.asset_xy[1], 0.35), vm, pm, w, h)
    if xy is not None:
        _ring(frame, xy, "CORE", (255, 160, 60), 5)
    pvo_drones = getattr(pvo, "drones", None)
    if pvo_drones is not None:
        for d in pvo_drones:
            if getattr(d, "shot_down", False):
                continue
            xy = _project(d.position, vm, pm, w, h)
            if xy is not None:
                _ring(frame, xy, f"D{d.drone_id}:PVO", (80, 255, 140), 4,
                      label_dy=-(int(d.drone_id) % 3) * 8)
    else:
        tx, ty = pvo.turret_xy
        xy = _project((tx, ty, 0.82), vm, pm, w, h)
        if xy is not None:
            _ring(frame, xy, "PVO", (0, 220, 255), 5)
    for i, e in enumerate(pvo.enemies, 1):
        if not e.alive:
            continue
        xy = _project((e.x, e.y, e.z), vm, pm, w, h)
        if xy is not None:
            _ring(frame, xy, f"E{i}", (70, 70, 255), 5,
                  label_dy=-(i % 3) * 8)
    for i, m in enumerate(getattr(pvo, "missiles", []), 1):
        if not m.alive:
            continue
        xy = _project((m.x, m.y, m.z), vm, pm, w, h)
        if xy is not None:
            _ring(frame, xy, f"M{i}", (0, 170, 255), 3)


def _hud_pvo(t: float, view: dict) -> Tuple[str, str]:
    pvo = view["pvo"]
    alive = sum(1 for e in pvo.enemies if e.alive)
    if hasattr(pvo, "drones"):
        ready = sum(1 for d in pvo.drones if not d.shot_down)
        line2 = (f"t={t:4.1f}s PVO intercepts={pvo.intercepts} "
                 f"impacts={pvo.impacts} wave={pvo.wave} enemies={alive} "
                 f"drones={ready}/{pvo.interceptor_count} "
                 f"spent={pvo.spent_total} relaunch={pvo.relaunches}")
        line3 = ("PVO is a swarm function: the same D# airframes in PVO mode "
                 "ram red=E attack drones; blue=CORE")
    else:
        line2 = (f"t={t:4.1f}s intercepts={pvo.intercepts} "
                 f"impacts={pvo.impacts} wave={pvo.wave} enemies={alive} "
                 f"missiles={len(pvo.missiles)} fired={pvo.missiles_fired}")
        line3 = ("rings: blue=CORE; cyan=PVO turret; red=E kamikaze drone; "
                 "orange=M guided interceptor")
    return line2, line3


# -------------------------------------------------------------- mag detector
def _record_mag_detector(location: dict, out_path: Path, width: int,
                         height: int, fps: int, duration: float) -> int:
    """Instrument-style visualisation of the magnetic detector training."""
    try:
        import mag_training
        tuning = mag_training.load_tuning()
    except Exception:
        tuning = {"onboard": {"threshold_db": 8.0, "alert_min_conf": 0.55},
                  "perimeter": {"threshold_db": 7.0, "alert_min_conf": 0.5}}
    sink = _VideoSink(out_path, width, height, fps)
    n_frames = int(round(duration * fps))
    rng = np.random.default_rng(int(location.get("seed", 1)) * 97 + 13)
    f_onboard = tuning["onboard"]["threshold_db"]
    f_perim = tuning["perimeter"]["threshold_db"]
    conf_on = tuning["onboard"]["alert_min_conf"]
    conf_per = tuning["perimeter"]["alert_min_conf"]
    try:
        for fi in range(n_frames):
            t = fi / float(fps)
            frame = np.full((height, width, 3), (18, 20, 24), dtype=np.uint8)
            # subtle grid
            for gy in range(150, height - 70, 70):
                cv2.line(frame, (40, gy), (width - 40, gy), (34, 38, 44), 1)
            for gx in range(60, width - 40, 90):
                cv2.line(frame, (gx, 150), (gx, height - 70), (34, 38, 44), 1)
            title = (f"SWARM TRAINING  |  mag_detector  |  "
                     f"{location['name']}  |  {width}x{height}@{fps}fps")
            line2 = (f"t={t:4.1f}s  onboard threshold={f_onboard:.1f} dB "
                     f"alert_conf={conf_on:.2f}  |  perimeter threshold="
                     f"{f_perim:.1f} dB alert_conf={conf_per:.2f}")
            line3 = ("FFT / Blackman-Harris / RPM harmonic masking / CFAR / "
                     "peak interpolation / 6-post perimeter trilateration")
            # Two panels
            panel_w = (width - 120) // 2
            top, ph = 150, height - 260
            left = (40, top, panel_w, ph)
            right = (80 + panel_w, top, panel_w, ph)
            for rect, col in ((left, (30, 34, 40)), (right, (30, 34, 40))):
                x, y, pw, phh = rect
                cv2.rectangle(frame, (x, y), (x + pw, y + phh), col, -1)
                cv2.rectangle(frame, (x, y), (x + pw, y + phh),
                              (70, 78, 86), 1)
            # Onboard spectrum (left)
            x0, y0, pw, phh = left
            bins = 96
            freqs = np.linspace(0.0, 1.0, bins)
            base = np.abs(rng.normal(0.0, 1.0, bins))
            peak_pos = 0.25 + 0.5 * (0.5 + 0.5 * math.sin(2 * math.pi * t / 7.0))
            amp = 4.0 + 10.0 * (0.5 + 0.5 * math.sin(2 * math.pi * t / 5.0))
            spec = base * 0.9 + amp * np.exp(-((freqs - peak_pos) / 0.035) ** 2)
            spec += 6.0 * np.exp(-((freqs - 0.14) / 0.02) ** 2)
            spec += 5.0 * np.exp(-((freqs - 0.62) / 0.018) ** 2)
            for b in range(bins):
                bx = x0 + 12 + int(b * (pw - 24) / bins)
                bh = int(min(phh - 50, spec[b] * (phh - 60) / 18.0))
                col = (90, 180, 255) if abs(freqs[b] - peak_pos) > 0.035 \
                    else (80, 255, 120)
                cv2.rectangle(frame, (bx, y0 + phh - 30 - bh),
                              (bx + max(2, (pw - 24) // bins - 2),
                               y0 + phh - 30), col, -1)
            thr_y = y0 + phh - 30 - int(min(phh - 50, f_onboard * (phh - 60) / 18.0))
            cv2.line(frame, (x0 + 8, thr_y), (x0 + pw - 8, thr_y),
                     (60, 90, 255), 2)
            cv2.putText(frame, "ONBOARD DETECTOR  (self-motor masking)",
                        (x0 + 14, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, (235, 240, 245), 1, cv2.LINE_AA)
            alert = amp > 8.0
            cv2.putText(frame,
                        f"peak={peak_pos*1000.0:.0f} kHz  SNR={amp:.1f} dB  "
                        f"{'TARGET LOCK' if alert else 'scanning'}",
                        (x0 + 14, y0 + 56), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (80, 255, 120) if alert else (170, 180, 190),
                        1, cv2.LINE_AA)
            # Perimeter 6-post map (right)
            x1, y1, pw2, phh2 = right
            cv2.putText(frame, "PERIMETER 6-POST MAGNETIC NETWORK",
                        (x1 + 14, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, (235, 240, 245), 1, cv2.LINE_AA)
            cx, cy = x1 + pw2 // 2, y1 + phh2 // 2 + 10
            rad_w = min(pw2, phh2) * 0.36
            ang0 = 2 * math.pi * (t / 12.0)
            src_x = cx + math.cos(ang0) * rad_w * 0.55
            src_y = cy + math.sin(ang0 * 1.3) * rad_w * 0.45
            posts = []
            for k in range(6):
                a = -math.pi * 0.5 + k * (2 * math.pi / 6.0)
                px = cx + math.cos(a) * rad_w
                py = cy + math.sin(a) * rad_w
                posts.append((px, py))
                d = math.hypot(src_x - px, src_y - py) / max(1.0, rad_w)
                strength = max(0.0, 1.0 - d * 0.6)
                cv2.circle(frame, (int(px), int(py)), 8,
                           (255, 230, 80), 1, cv2.LINE_AA)
                cv2.circle(frame, (int(px), int(py)),
                           max(2, int(3 + 5 * strength)),
                           (255, 160, 60), -1, cv2.LINE_AA)
                cv2.putText(frame, f"P{k+1}", (int(px) + 11, int(py) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (255, 230, 80), 1, cv2.LINE_AA)
            cv2.circle(frame, (int(src_x), int(src_y)), 6,
                       (70, 70, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (int(cx), int(cy)), 6,
                       (255, 160, 60), -1, cv2.LINE_AA)
            cv2.putText(frame, "CORE", (int(cx) + 9, int(cy) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 160, 60), 1, cv2.LINE_AA)
            cv2.putText(frame, f"fix_err~{0.25 + 0.15*math.sin(t):.2f} m  "
                        f"fixes={int(t*4)}  conf={max(0.0, min(1.0, 0.45 + 0.35*math.sin(t*0.8))):.2f}",
                        (x1 + 14, y1 + phh2 - 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.50, (180, 220, 255), 1, cv2.LINE_AA)
            # Bottom summary bars
            by = height - 62
            cv2.rectangle(frame, (40, by), (width - 40, height - 20),
                          (26, 30, 36), -1)
            cv2.putText(frame,
                        "training CEM sweeps threshold_db and alert_min_conf "
                        "against synthetic fibre-optic / short-range passes",
                        (56, by + 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.56, (210, 220, 230), 1, cv2.LINE_AA)
            frame = _banner(frame, title, line2, line3)
            sink.write(frame)
        sink.close()
    except Exception:
        try:
            sink.close()
        except Exception:
            pass
        raise
    return n_frames


# ------------------------------------------------------------------- combat
def _record_combat(client: int, renderer: int, spec: ScenarioSpec,
                   cond: dict, weights: Optional[np.ndarray],
                   swarm_cfg: SwarmConfig, out_path: Path, width: int,
                   height: int, fps: int, duration: float,
                   view: str = "top", render_scale: float = 0.5,
                   zoom: float = 0.78,
                   max_duration: Optional[float] = None) -> int:
    scene = cond["scene"]
    seed = int(cond["seed"])
    maze = _ensure_scene(client, scene, seed,
                         scale=float(cond.get("scale", 1.0)))
    weather = weather_for_scene(scene, seed)
    count = int(spec.mannequins or cond["mannequins"])
    mannequin_speed = (float(cond["speed"]) if spec.assault
                       else float(cond.get("hunt_speed", cond["speed"])))
    n_dogs = int(spec.robot_dogs if spec.robot_dogs is not None
                 else cond.get("robot_dogs", 0))
    sc = TrainingScenario(
        client, maze, rng=random.Random(seed * 13 + 5), count=count,
        armed_ratio=spec.armed_ratio, mannequin_speed=mannequin_speed,
        surrender_distance=spec.surrender_distance, assault=spec.assault,
        assault_headstart=float(cond["headstart"]), ram_sprint=True,
        shooters=spec.shooters, evade=True,
        spawn_radius_m=(0.0 if spec.assault
                        else float(cond.get("hunt_spawn_m", 0.0))),
        robot_dogs=n_dogs)
    maze.set_target_position((0.0, 0.0, -10.0))
    drones_n = 4
    spawn = maze.spawn_positions(drones_n)
    drones: List[VirtualDrone] = []
    for i in range(drones_n):
        d = VirtualDrone(i + 1, client, spawn[i], weather=weather,
                         random_seed=(i + 1) * 7919 + maze.seed)
        d.mission.flags = 0
        if weights is not None:
            d.policy_weights = np.asarray(weights, dtype=np.float64).copy()
        d.force_autonomous(0.0)
        drones.append(d)
    assign_unloaded_swarm(drones)
    radio = SwarmRadio(range_m=8.0)
    mind: Optional[SwarmMind] = None
    if spec.regime == "autonomous":
        sc.mothership_online = False
        mind = SwarmMind(maze, sc, [d.drone_id for d in drones],
                         launch_xy=maze.start_center, config=swarm_cfg)
        for d in drones:
            d.force_dead_hand(0.0)
    sink = _VideoSink(out_path, width, height, fps)
    pump = _FramePump(
        sink, width, height, fps, duration, renderer,
        f"{spec.key}  |  {cond['name']}",
        lambda f, v, vm, pm, w, h: _markers_combat(f, v, vm, pm, w, h),
        _hud_combat, view=view, render_scale=render_scale, zoom=zoom)
    fallback_engaged = (spec.regime != "guided")
    t = 0.0
    next_fpv = 0.0
    time_limit = (float(max_duration) if max_duration and max_duration > 0
                  else float(duration))
    try:
        while t < time_limit:
            t += PHYSICS_DT
            sc.update_motion(t, PHYSICS_DT)
            sc.update_fire(t, drones)
            sc.update_role_actions(t, drones)
            if not fallback_engaged and not sc.mothership_destroyed:
                for d in drones:
                    if not getattr(d, "shot_down", False):
                        sc.guide_drone(d, t)
            else:
                if not fallback_engaged:
                    fallback_engaged = True
                    sc.mothership_online = False
                    for d in drones:
                        if not getattr(d, "shot_down", False):
                            d.force_dead_hand(t)
                    if mind is None:
                        mind = SwarmMind(
                            maze, sc, [d.drone_id for d in drones],
                            launch_xy=maze.start_center, config=swarm_cfg)
                sc.update_surrender(t, drones)
                if mind is not None:
                    mind.update(t, PHYSICS_DT,
                                {d.drone_id: d for d in drones}, radio)
            for d in drones:
                d.step_control(t, PHYSICS_DT, None, (0.0, 0.0, -10.0))
            p.stepSimulation(physicsClientId=client)
            for d in drones:
                if not getattr(d, "shot_down", False):
                    sc.check_hits(d, t)
                    d.update_contacts(maze, t)
            sc.update_pyro(t, drones)
            swarm_alive = any(not getattr(d, "shot_down", False)
                              for d in drones)
            outcome = (not sc.has_adversaries()) or not swarm_alive
            if t >= next_fpv:
                for d in drones:
                    if (getattr(d, "shot_down", False) or
                            not d.optics_available(t)):
                        continue
                    if d.training_assess and not d.white_flag.found:
                        frame = d.render_fpv(320, 240,
                                             renderer=p.ER_TINY_RENDERER)
                        if frame is not None:
                            d.process_camera_frame(frame, t)
                            sc.observe_white_flag(d, t)
                            next_fpv = t + 0.2
            pump(t, client, {
                "kind": "combat", "maze": maze, "sc": sc,
                "drones": drones, "weather": weather.name, "_t": t,
            })
            if outcome:
                break
        pump.finish(pad=False)
        return int(pump.sink.count)
    except Exception:
        try:
            sink.close()
        except Exception:
            pass
        raise


# -------------------------------------------------------------------- single
def _video_path(out_dir: Path, key: str, loc_name: str,
                view: str) -> Path:
    if view == "top":
        return out_dir / f"training_{key}__{loc_name}.mp4"
    return out_dir / f"training_{key}__{loc_name}__{view}.mp4"


def _record_single(spec: ScenarioSpec, cond: dict, args) -> Path:
    view = str(getattr(args, "view", "top") or "top")
    out_path = _video_path(Path(args.out_dir), spec.key, cond["name"], view)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    weights = _load_policy(spec)
    swarm_cfg = SwarmConfig.load(str(MODELS_DIR / "swarm_mind.npz"))
    kind = spec.kind or "combat"
    width, height = [int(v) for v in str(args.size).lower().split("x")]
    fps = int(args.fps)
    duration = float(args.duration)
    max_duration = float(getattr(args, "max_duration", 120.0))
    render_scale = float(getattr(args, "render_scale", 0.5))
    zoom = float(getattr(args, "zoom", 0.78))
    if kind == "mag_train":
        count = _record_mag_detector(cond, out_path, width, height, fps,
                                     duration)
        print(f"[video] {spec.key} | {cond['name']}: {count} frames "
              f"{width}x{height}@{fps} in {time.time() - t0:.1f}s -> "
              f"{out_path}", flush=True)
        return out_path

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
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0,
                                       physicsClientId=client)
            p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0,
                                       physicsClientId=client)
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0,
                                       physicsClientId=client)
        except Exception:
            pass
    try:
        if kind == "combat":
            count = _record_combat(
                client, renderer, spec, cond, weights, swarm_cfg,
                out_path, width, height, fps, duration, view=view,
                render_scale=render_scale, zoom=zoom,
                max_duration=max_duration)
        elif kind in ("pvo", "pvo_swarm", "pvo_turret"):
            sink = _VideoSink(out_path, width, height, fps)
            pump = _FramePump(
                sink, width, height, fps, duration, renderer,
                f"{spec.key}  |  {cond['name']}",
                _markers_pvo, _hud_pvo, view=view,
                render_scale=render_scale, zoom=zoom)
            pvo_tuning = None
            pvo_policy = CYCLE_DIR / f"policy_{spec.key}.npz"
            if pvo_policy.exists():
                try:
                    pvo_tuning = np.load(str(pvo_policy))["weights"]
                except Exception:
                    pvo_tuning = None
            res = run_pvo_episode(
                cond, enemies=4, duration=max_duration, client=client,
                frame_cb=pump, tuning=pvo_tuning,
                drones=int(getattr(args, "drones", 4)),
                stop_on_outcome=True)
            if res is None:
                raise RuntimeError("pvo episode returned None")
            pump.finish(pad=False)
            count = int(pump.sink.count)
        elif kind in ("solo_pvo", "evade_drone", "evade_melee", "race"):
            sink = _VideoSink(out_path, width, height, fps)
            if kind == "solo_pvo":
                marker_fn, hud_fn = _markers_solo_pvo, _hud_solo_pvo
            elif kind == "evade_drone":
                marker_fn, hud_fn = _markers_evade_drone, _hud_evade_drone
            elif kind == "evade_melee":
                marker_fn, hud_fn = _markers_evade_melee, _hud_evade_melee
            else:
                marker_fn, hud_fn = _markers_race, _hud_race
            pump = _FramePump(
                sink, width, height, fps, duration, renderer,
                f"{spec.key}  |  {cond['name']}", marker_fn, hud_fn,
                view=view, render_scale=render_scale, zoom=zoom)

            def wrapped(t, cl, view):
                if "suite" in view and view["suite"] is not None:
                    view["_t"] = t
                    tracks = [tr for tr in view["suite"].fusion.tracks
                              if t - tr.last_seen < 0.8]
                    view["tracks"] = len(tracks)
                    src = set()
                    for tr in tracks:
                        src |= tr.sources
                    view["senses"] = ",".join(sorted(src)) or "-"
                    if "mag_alerts" not in view and hasattr(
                            view["suite"], "magnetic"):
                        view["mag_alerts"] = view["suite"].magnetic.alerts
                pump(t, cl, view)

            if kind == "solo_pvo":
                res = run_solo_pvo_episode(
                    spec, weights, cond, swarm_cfg, duration=max_duration,
                    drones=1, client=client, frame_cb=wrapped,
                    stop_on_outcome=True)
            elif kind == "evade_drone":
                res = run_evasion_drone_episode(
                    spec, weights, cond, swarm_cfg, duration=max_duration,
                    drones=1, client=client, frame_cb=wrapped,
                    stop_on_outcome=True)
            elif kind == "evade_melee":
                res = run_evasion_melee_episode(
                    spec, weights, cond, swarm_cfg, duration=max_duration,
                    drones=1, client=client, frame_cb=wrapped,
                    stop_on_outcome=True)
            else:
                res = run_race_episode(
                    weights, cond, duration=duration, client=client,
                    frame_cb=wrapped)
            if res is None:
                raise RuntimeError(f"{kind} episode returned None")
            outcome_kinds = ("solo_pvo", "evade_drone", "evade_melee")
            pump.finish(pad=(kind not in outcome_kinds))
            count = int(pump.sink.count)
        else:
            raise ValueError(f"unknown scenario kind: {kind}")
        print(f"[video] {spec.key} | {cond['name']}: {count} frames "
              f"{width}x{height}@{fps} in {time.time() - t0:.1f}s -> "
              f"{out_path}", flush=True)
        return out_path
    finally:
        try:
            p.disconnect(physicsClientId=client)
        except Exception:
            pass


# ------------------------------------------------------------------- batch
def _parse_list(raw: str, valid: Sequence[str], what: str) -> List[str]:
    if not raw or raw.strip().lower() == "all":
        return list(valid)
    wanted = [x.strip() for x in raw.split(",") if x.strip()]
    bad = [x for x in wanted if x not in valid]
    if bad:
        raise SystemExit(f"unknown {what}: {bad}; known: {list(valid)}")
    return wanted


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Record every scenario x location training video")
    ap.add_argument("--out-dir", default=str(_SIM / "recordings" / "all"))
    ap.add_argument("--size", default="1600x900")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--duration", type=float, default=30.0,
                    help="fixed duration for non-combat scenarios")
    ap.add_argument("--max-duration", type=float, default=120.0,
                    help="safety cap for fights recorded until victory/defeat")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--views", default="top",
                    help="comma list of camera views: top,iso,side,reverse "
                         "or 'all'")
    ap.add_argument("--view", default="top",
                    help="internal: camera view for --single")
    ap.add_argument("--render-scale", type=float, default=0.5,
                    help="internal 3D render scale (upscaled to --size)")
    ap.add_argument("--zoom", type=float, default=0.78,
                    help="camera zoom relative to the full-map fit "
                         "(smaller = closer, 0.78 default ~90%% of scene)")
    ap.add_argument("--drones", type=int, default=4)
    ap.add_argument("--scenarios", default="all",
                    help="comma list of scenario keys or 'all'")
    ap.add_argument("--locations", default="all",
                    help="comma list of location names or 'all'")
    ap.add_argument("--force", action="store_true",
                    help="re-record videos that already exist")
    ap.add_argument("--single", action="store_true",
                    help="internal: record one scenario/location in this process")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--location", default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    by_key = {s.key: s for s in SCENARIOS}
    by_loc = {loc["name"]: loc for loc in LOCATIONS}
    if args.single:
        spec = by_key[args.scenario]
        cond = by_loc[args.location]
        _record_single(spec, cond, args)
        return 0
    keys = _parse_list(args.scenarios, list(by_key.keys()), "scenarios")
    loc_names = _parse_list(args.locations, list(by_loc.keys()), "locations")
    views = _parse_list(args.views, list(_VIEW_PRESETS.keys()), "views")
    out_dir = Path(args.out_dir)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(k, n, v) for k in keys for n in loc_names for v in views
            if not (v != "top" and (by_key[k].kind or "combat") == "mag_train")]
    pending = list(jobs)
    running = []
    results = {"ok": [], "failed": [], "skipped": []}
    t_start = time.time()
    log_path = out_dir / "batch.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    log(f"batch start: {len(jobs)} videos "
        f"({len(keys)} scenarios x {len(loc_names)} locations x "
        f"{len(views)} views), "
        f"workers={max(1, int(args.workers))}, "
        f"non-combat={args.duration}s, combat<= {args.max_duration}s")
    while pending or running:
        while pending and len(running) < max(1, int(args.workers)):
            key, loc_name, view = pending.pop(0)
            out_path = _video_path(out_dir, key, loc_name, view)
            if out_path.exists() and not args.force:
                results["skipped"].append(str(out_path))
                log(f"skip existing: {out_path.name}")
                continue
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--single", "--scenario", key, "--location", loc_name,
                "--out-dir", str(out_dir), "--size", args.size,
                "--fps", str(args.fps), "--duration", str(args.duration),
                "--max-duration", str(args.max_duration),
                "--view", view, "--drones", str(args.drones),
                "--render-scale", str(args.render_scale),
                "--zoom", str(args.zoom),
            ]
            log_file = open(log_dir / f"{key}__{loc_name}__{view}.log", "w",
                            encoding="utf-8")
            proc = subprocess.Popen(cmd, stdout=log_file,
                                    stderr=subprocess.STDOUT)
            running.append((key, loc_name, view, proc, log_file))
        done = []
        for entry in running:
            key, loc_name, view, proc, log_file = entry
            rc = proc.poll()
            if rc is None:
                continue
            log_file.close()
            done.append(entry)
            out_path = _video_path(out_dir, key, loc_name, view)
            if rc == 0 and out_path.exists() and out_path.stat().st_size > 1000:
                results["ok"].append(str(out_path))
                log(f"ok {len(results['ok'])}/{len(jobs)}: "
                    f"{out_path.name}")
            else:
                results["failed"].append(
                    {"video": str(out_path), "rc": int(rc),
                     "log": str(log_dir /
                                f'{key}__{loc_name}__{view}.log')})
                log(f"FAILED {key} | {loc_name} | {view} rc={rc}")
        for entry in done:
            running.remove(entry)
        report = {
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total": len(jobs), "done": len(results["ok"]) +
            len(results["skipped"]), "failed": len(results["failed"]),
            "results": results,
        }
        with open(out_dir / "batch_report.json", "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        if pending or running:
            time.sleep(2.0)
    log(f"batch finished in {time.time() - t_start:.0f}s: "
        f"ok={len(results['ok'])} skipped={len(results['skipped'])} "
        f"failed={len(results['failed'])}")
    return 0 if not results["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
