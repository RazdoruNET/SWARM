"""OpenCV wall of first-person-view (FPV) tiles for every drone + HUD text.

Used by the training viewer (`train_all_cycle.py --show`) and optionally by
`sim_runner.py --fpv-wall`: the PyBullet window shows the 3D scene, while this
window shows the live OV2640 FPV stream of every virtual drone in a grid with
per-drone labels and a text HUD.  Tiles are rendered round-robin with the
software TinyRenderer so the wall stays responsive even with 5 drones.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Iterable, List, Optional

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

import pybullet as p


class FpvWall:
    def __init__(self, tile_w: int = 176, tile_h: int = 132,
                 max_cols: int = 3, title: str = "SWARM FPV WALL",
                 enabled: bool = True) -> None:
        self.tile_w = int(tile_w)
        self.tile_h = int(tile_h)
        self.max_cols = max(1, int(max_cols))
        self.title = title
        self.enabled = bool(enabled and cv2 is not None and
                           hasattr(cv2, "imshow"))
        self.closed = False
        self.order: List[int] = []
        self.frames: Dict[int, np.ndarray] = {}
        self.lines: List[str] = []
        self._next_tile = 0
        self._last_tile_time = 0.0
        self._last_show_time = 0.0
        self._last_prop_time = 0.0
        self._dirty = True
        self._window_created = False
        self._tile_period_s = 0.22
        self._show_period_s = 0.33
        self._prop_period_s = 1.0

    # ------------------------------------------------------------- helpers
    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled and cv2 is not None)
        if not self.enabled and self._window_created:
            try:
                cv2.destroyWindow(self.title)
            except Exception:
                pass
            self._window_created = False

    def _sync_order(self, drones) -> List:
        ids = [d.drone_id for d in drones]
        if ids != self.order:
            self.order = ids
            self.frames = {}
        return list(drones)

    def _render_tile(self, drone) -> None:
        if drone is None or getattr(drone, "shot_down", False):
            return
        try:
            frame = drone.render_fpv(
                self.tile_w, self.tile_h, renderer=p.ER_TINY_RENDERER)
        except Exception:
            frame = None
        if frame is not None:
            self.frames[drone.drone_id] = frame

    def _compose(self, drones) -> np.ndarray:
        n = max(1, len(self.order))
        cols = min(self.max_cols, n)
        rows = (n + cols - 1) // cols
        hud_h = 24 * max(1, len(self.lines)) + 6
        w = cols * self.tile_w
        h = rows * self.tile_h + hud_h
        canvas = np.full((h, w, 3), 24, dtype=np.uint8)
        by_id = {d.drone_id: d for d in drones}
        for i, did in enumerate(self.order):
            r, c = divmod(i, cols)
            x0, y0 = c * self.tile_w, r * self.tile_h
            fr = self.frames.get(did)
            if fr is not None:
                try:
                    canvas[y0:y0 + self.tile_h, x0:x0 + self.tile_w] = fr
                except Exception:
                    pass
            # Tile border + label.
            cv2.rectangle(canvas, (x0, y0),
                          (x0 + self.tile_w - 1, y0 + self.tile_h - 1),
                          (70, 70, 70), 1)
            drone = by_id.get(did)
            label = f"D{did} FPV"
            if drone is not None:
                try:
                    v = math.hypot(drone.velocity[0], drone.velocity[1])
                    label += f"  {v:.1f}m/s  z={drone.position[2]:.2f}"
                    is_ev = getattr(drone, "is_evading", None)
                    if callable(is_ev) and is_ev():
                        label += "  FIGHT!"
                except Exception:
                    pass
            cv2.rectangle(canvas, (x0, y0), (x0 + self.tile_w - 1, y0 + 18),
                          (0, 0, 0), -1)
            cv2.putText(canvas, label, (x0 + 4, y0 + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1,
                        cv2.LINE_AA)
        y = rows * self.tile_h + 4
        for line in self.lines:
            cv2.putText(canvas, str(line)[:120], (6, y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 255, 255), 1,
                        cv2.LINE_AA)
            y += 24
        return canvas

    # --------------------------------------------------------------- update
    def update(self, drones: Iterable, lines: Optional[List[str]] = None,
               now: Optional[float] = None, force_tile: bool = False) -> None:
        if not self.enabled or self.closed:
            return
        drones = self._sync_order(list(drones))
        if lines is not None:
            self.lines = list(lines)
        now = time.time() if now is None else now
        # Render one tile per call (round-robin) at a bounded rate.
        if force_tile or (now - self._last_tile_time >= self._tile_period_s):
            if drones:
                idx = self._next_tile % len(drones)
                self._next_tile += 1
                self._render_tile(drones[idx])
            self._last_tile_time = now
            self._dirty = True
        # Redraw the composited wall a few times per second (cv2.imshow and
        # especially the event pump are expensive on macOS).
        if not force_tile and (now - self._last_show_time < self._show_period_s
                               or not self._dirty):
            return
        self._last_show_time = now
        self._dirty = False
        try:
            canvas = self._compose(drones)
            cv2.imshow(self.title, canvas)
            self._window_created = True
            cv2.waitKey(1)
            if now - self._last_prop_time >= self._prop_period_s:
                self._last_prop_time = now
                try:
                    vis = cv2.getWindowProperty(
                        self.title, cv2.WND_PROP_VISIBLE)
                    if vis is not None and vis < 1:
                        self.closed = True
                except Exception:
                    pass
        except Exception:
            # No GUI backend for OpenCV: disable the wall quietly.
            self.enabled = False

    def close(self) -> None:
        if self._window_created and cv2 is not None:
            try:
                cv2.destroyWindow(self.title)
                cv2.waitKey(1)
            except Exception:
                pass
        self._window_created = False
