"""Operator HUD: video mosaic, ToF radar, telemetry and keyboard control."""

from __future__ import annotations

import logging
import math
import time
from typing import Dict, Optional

try:
    from . import config as _config_module
except ImportError:
    import config as _config_module

from protocol import (
    SWARM_TOF_DOWN,
    SWARM_TOF_FRONT,
    SWARM_TOF_LEFT,
    SWARM_TOF_NONE,
    SWARM_TOF_REAR,
    SWARM_TOF_RIGHT,
)

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

log = logging.getLogger("hud")


class HudDashboard:
    def __init__(self, cfg: _config_module.Config, coordinator, vision) -> None:
        self.cfg = cfg
        self.coordinator = coordinator
        self.vision = vision
        self.enabled = bool(cfg.hud_enabled and cv2 is not None and np is not None)
        self.headless = not self.enabled
        self.window_name = "SWARM HUD"
        self._window_created = False
        self._last_render = 0.0
        self.quit_requested = False

    def _ensure_window(self) -> None:
        if not self._window_created and not self.headless:
            try:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                self._window_created = True
            except Exception as exc:
                log.warning("OpenCV GUI unavailable (%s); HUD disabled", exc)
                self.headless = True

    def close(self) -> None:
        if cv2 is not None and self._window_created:
            try:
                cv2.destroyWindow(self.window_name)
            except Exception:
                pass
            self._window_created = False

    @staticmethod
    def _nice_dist(mm: int) -> str:
        if mm == SWARM_TOF_NONE or mm <= 0:
            return "--"
        return str(int(mm))

    def _draw_radar(self, tile, distances, cx: int, cy: int, radius: int = 42) -> None:
        """Draw 5-sector ToF radar: down, front, left, right, rear."""
        if len(distances) < 5:
            distances = (SWARM_TOF_NONE,) * 5
        cv2.circle(tile, (cx, cy), radius, (70, 70, 70), 1, cv2.LINE_AA)
        cv2.circle(tile, (cx, cy), 2, (200, 200, 200), -1)
        # order: down center dot, front up, rear down, left/rear, right
        dirs = {
            SWARM_TOF_FRONT: (0, -1),
            SWARM_TOF_REAR: (0, 1),
            SWARM_TOF_LEFT: (-1, 0),
            SWARM_TOF_RIGHT: (1, 0),
        }
        for idx, (dx, dy) in dirs.items():
            mm = distances[idx]
            if mm == SWARM_TOF_NONE or mm <= 0:
                length = 0
                color = (90, 90, 90)
            else:
                length = int(max(4, min(radius, radius * min(mm, 2000) / 2000.0)))
                color = (0, 220, 0) if mm > 450 else ((0, 200, 255) if mm > 250 else (0, 0, 255))
            if length > 0:
                cv2.line(tile, (cx, cy), (cx + dx * length, cy + dy * length),
                         color, 2, cv2.LINE_AA)
        down = distances[SWARM_TOF_DOWN]
        down_color = (0, 0, 255) if (down != SWARM_TOF_NONE and down < 120) else (0, 220, 0)
        cv2.circle(tile, (cx, cy), 3, down_color, -1)
        cv2.putText(tile, "D" + self._nice_dist(down), (cx - 12, cy + radius + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 200, 200), 1, cv2.LINE_AA)

    def _render_tile(self, drone, frame, index: int, now: float, selected: bool):
        tw, th = self.cfg.hud_tile_width, self.cfg.hud_tile_height
        tile = np.zeros((th, tw, 3), dtype=np.uint8)
        tile[:] = (20, 20, 20)

        if frame is not None:
            img = frame
            try:
                if drone.detection.found:
                    img = self.vision.annotate(frame.copy(), drone.detection)
                fh, fw = img.shape[:2]
                scale = min(tw / float(fw), (th - 24) / float(fh))
                nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
                resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
                x0 = (tw - nw) // 2
                y0 = 22 + (th - 24 - nh) // 2
                tile[y0:y0 + nh, x0:x0 + nw] = resized
            except Exception:
                pass
        else:
            cv2.putText(tile, "NO VIDEO", (tw // 2 - 60, th // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2, cv2.LINE_AA)

        border = (0, 255, 255) if selected else ((0, 255, 0) if drone.target_found else (80, 80, 80))
        cv2.rectangle(tile, (1, 1), (tw - 2, th - 2), border, 2)

        status = drone.status_label()
        color = (0, 255, 0) if status == "SERVER_GUIDED" else (
            (0, 200, 255) if status == "AUTONOMOUS" else (
                (0, 0, 255) if status in ("ESTOP", "ERROR", "LAND") else (200, 200, 200)))
        title = f"[{index + 1}] ID {drone.drone_id}  {status}"
        if drone.ip:
            title += f"  {drone.ip}"
        cv2.putText(tile, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

        link_ms = int(max(0.0, (now - drone.last_packet_time) * 1000.0)) if drone.last_packet_time else 999999
        lines = [
            f"BAT {drone.battery_mv} mV  FPS {drone.video_fps:.1f}  LINK {link_ms} ms",
            f"R/P/Y {drone.roll_deg:+.1f}/{drone.pitch_deg:+.1f}/{drone.yaw_deg:+.1f} deg",
        ]
        if drone.detection.found:
            det = drone.detection
            lines.append(f"DET {det.label} conf={det.confidence:.2f} err=({det.err_x:+.2f},{det.err_y:+.2f}) d={det.distance_mm}mm")
        else:
            lines.append("DET --")
        tof = drone.dist_mm
        lines.append("TOF D/F/L/R/B " + "/".join(self._nice_dist(x) for x in tof[:5]))

        for i, text in enumerate(lines):
            cv2.putText(tile, text, (8, th - 78 + i * 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)

        self._draw_radar(tile, tof, tw - 60, th - 72)
        return tile

    def render(self, frames: Dict[int, object], now: Optional[float] = None):
        if now is None:
            now = time.monotonic()
        if not self.enabled or self.headless:
            return None
        self._ensure_window()
        if self.headless:
            return None

        drones = sorted(self.coordinator.drones.values(), key=lambda d: d.drone_id)
        # Prefer active/selected drones but keep stable ordering by id.
        drones = drones[:max(1, self.cfg.hud_max_drones)]
        tiles = []
        for idx, drone in enumerate(drones):
            frame = frames.get(drone.drone_id)
            selected = drone.drone_id == self.coordinator.selected_drone_id
            tiles.append(self._render_tile(drone, frame, idx, now, selected))
        if not tiles:
            tile = np.zeros((self.cfg.hud_tile_height, self.cfg.hud_tile_width, 3), dtype=np.uint8)
            cv2.putText(tile, "WAITING FOR DRONES...", (40, tile.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2, cv2.LINE_AA)
            tiles = [tile]

        cols = 1 if len(tiles) == 1 else (2 if len(tiles) <= 4 else 3)
        rows = int(math.ceil(len(tiles) / float(cols)))
        th, tw = self.cfg.hud_tile_height, self.cfg.hud_tile_width
        footer_h = 48
        mosaic = np.zeros((rows * th + footer_h, cols * tw, 3), dtype=np.uint8)
        for i, tile in enumerate(tiles):
            r, c = divmod(i, cols)
            mosaic[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
        help_text = ("KEYS: A=ARM all  D=DISARM all  S=toggle selected  SPACE=ESTOP  "
                     "R=autonomous  L=LAND  N/1-9=select  0=clear  Q=quit")
        cv2.putText(mosaic, help_text, (8, mosaic.shape[0] - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        try:
            cv2.imshow(self.window_name, mosaic)
        except cv2.error as exc:
            log.warning("OpenCV imshow failed (%s); HUD disabled", exc)
            self.headless = True
            return None
        self._last_render = now
        return mosaic

    def poll_keys(self) -> Optional[int]:
        if not self.enabled or self.headless:
            return None
        try:
            key = cv2.waitKey(1) & 0xFF
        except cv2.error:
            self.headless = True
            return None
        if key == 255:
            return None
        if not self.handle_key(key):
            self.quit_requested = True
        return key

    def handle_key(self, key: int) -> bool:
        """Process one OpenCV key; returns False on quit."""
        coord = self.coordinator
        if key == ord('q') or key == 27:
            return False
        if key == ord('a'):
            coord.arm_all()
        elif key == ord('d'):
            coord.disarm_all()
        elif key == ord('s'):
            coord.toggle_selected_arm()
        elif key == 32:  # SPACE
            coord.estop_all()
        elif key in (ord('r'), ord('R')):
            coord.force_autonomous()
        elif key in (ord('l'), ord('L')):
            coord.land()
        elif key == ord('n'):
            coord.cycle_selected()
        elif key == ord('0'):
            coord.set_selected_drone(None)
        elif ord('1') <= key <= ord('9'):
            coord.select_by_index(key - ord('1'))
        return True
