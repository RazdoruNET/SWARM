"""Operator HUD: video mosaic, ToF radar, telemetry and keyboard control."""

from __future__ import annotations

import logging
import math
import os
import subprocess
import sys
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
    def __init__(self, cfg: _config_module.Config, coordinator, vision,
                 wifi_sensing=None) -> None:
        self.cfg = cfg
        self.coordinator = coordinator
        self.vision = vision
        self.wifi_sensing = wifi_sensing
        self.enabled = bool(cfg.hud_enabled and cv2 is not None and np is not None)
        self.headless = not self.enabled
        self.window_name = "SWARM HUD"
        self._window_created = False
        self._last_render = 0.0
        self._show_map = bool(getattr(cfg, "hud_show_map", True))
        self._snapshot_path = os.environ.get("SWARM_HUD_SNAPSHOT", "")
        self._last_snapshot = 0.0
        try:
            self._initial_w = max(160, int(os.environ.get("SWARM_HUD_WINDOW_W", "800")))
        except ValueError:
            self._initial_w = 800
        try:
            self._initial_h = max(120, int(os.environ.get("SWARM_HUD_WINDOW_H", "458")))
        except ValueError:
            self._initial_h = 458
        self._window_pos = os.environ.get("SWARM_HUD_POS", "")
        self._window_moved = False
        self._window_rect = None
        self._last_window_query = -10.0
        self._quartz_python = None
        if sys.platform == "darwin":
            self._quartz_python = self._find_quartz_python()
        self._video_path = os.environ.get("SWARM_HUD_VIDEO", "")
        try:
            self._video_fps = max(1.0, float(os.environ.get("SWARM_HUD_VIDEO_FPS", "15")))
        except (TypeError, ValueError):
            self._video_fps = 15.0
        self._video_writer = None
        self._video_size = None
        self.quit_requested = False

    def _ensure_window(self) -> None:
        if not self._window_created and not self.headless:
            try:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.window_name, self._initial_w,
                                 self._initial_h)
                self._window_created = True
            except Exception as exc:
                log.warning("OpenCV GUI unavailable (%s); HUD disabled", exc)
                self.headless = True

    @staticmethod
    def _find_quartz_python():
        """Locate a Python interpreter able to query native macOS window
        bounds (used to make the tile grid follow manual window resizes)."""
        try:
            import shutil
            candidates = [shutil.which("python3"), "/usr/local/bin/python3",
                          "/usr/bin/python3"]
            me = os.path.abspath(sys.executable)
            for cand in candidates:
                if not cand or os.path.abspath(cand) == me:
                    continue
                try:
                    proc = subprocess.run(
                        [cand, "-c", "import Quartz"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, timeout=2.0)
                    if proc.returncode == 0:
                        return cand
                except Exception:
                    continue
        except Exception:
            pass
        return None

    def _window_content_size(self):
        if self._quartz_python and sys.platform == "darwin":
            now = time.monotonic()
            if now - self._last_window_query >= 0.4:
                self._last_window_query = now
                code = (
                    "import Quartz,sys\n"
                    "pid=int(sys.argv[1])\n"
                    "for w in Quartz.CGWindowListCopyWindowInfo("
                    "Quartz.kCGWindowListOptionOnScreenOnly,"
                    "Quartz.kCGNullWindowID):\n"
                    "    if w.get('kCGWindowOwnerPID')==pid:\n"
                    "        b=w['kCGWindowBounds']\n"
                    "        print(int(b['Width']), int(b['Height']))\n"
                    "        break\n"
                )
                try:
                    out = subprocess.check_output(
                        [self._quartz_python, "-c", code, str(os.getpid())],
                        timeout=0.5, text=True).strip()
                    if out:
                        bw_s, bh_s = out.split()[:2]
                        bw, bh = int(bw_s), int(bh_s)
                        if bw > 80 and bh > 80:
                            # subtract the title bar to get the content area
                            self._window_rect = (bw, max(80, bh - 30))
                except Exception:
                    pass
        if self._window_rect:
            return self._window_rect
        return (self._initial_w, self._initial_h)

    def _adaptive_grid(self, count: int, aspect: float):
        """Pick columns/rows whose mosaic aspect best matches the window."""
        th, tw = self.cfg.hud_tile_height, self.cfg.hud_tile_width
        footer_h = 48
        aspect = max(0.05, min(20.0, aspect))
        best = None
        for cols in range(1, count + 1):
            rows = int(math.ceil(count / float(cols)))
            mosaic_aspect = (cols * tw) / float(rows * th + footer_h)
            empty = cols * rows - count
            score = abs(math.log(mosaic_aspect / aspect)) + empty * 0.05
            if best is None or score < best[0]:
                best = (score, cols, rows)
        return (best[1], best[2]) if best else (1, count)

    def _write_video_frame(self, mosaic) -> None:
        if not self._video_path:
            return
        try:
            shape = (mosaic.shape[1], mosaic.shape[0])
            if self._video_writer is not None and shape != self._video_size:
                self._video_writer.release()
                self._video_writer = None
            if self._video_writer is None:
                parent = os.path.dirname(self._video_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                writer = cv2.VideoWriter(
                    self._video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                    self._video_fps, shape)
                if writer.isOpened():
                    self._video_writer = writer
                    self._video_size = shape
                else:
                    log.warning("Cannot open HUD video writer %s", self._video_path)
                    self._video_path = ""
                    return
            self._video_writer.write(mosaic)
        except Exception as exc:
            log.warning("HUD video write failed: %s", exc)
            self._video_path = ""

    def close(self) -> None:
        if self._video_writer is not None:
            try:
                self._video_writer.release()
            except Exception:
                pass
            self._video_writer = None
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

    def _draw_rf_status(self, tile, now: float) -> None:
        sensing = self.wifi_sensing
        if sensing is None:
            return
        try:
            st = sensing.summary(now)
        except Exception:
            return
        if st.get("motion"):
            label = f"RF MOTION l{st.get('active_links', 0)} s={st.get('max_score', 0.0):.2f}"
            color = (0, 0, 255)
        elif st.get("presence"):
            label = "RF PRESENCE"
            color = (0, 165, 255)
        else:
            label = f"RF IDLE l{st.get('links', 0)}"
            color = (150, 150, 150)
        cv2.putText(tile, label, (tile.shape[1] - 180, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

    def _render_map_tile(self, now: float):
        """Top-down map built by the drones (free cells, walls, drone poses)."""
        tw, th = self.cfg.hud_tile_width, self.cfg.hud_tile_height
        tile = np.zeros((th, tw, 3), dtype=np.uint8)
        tile[:] = (16, 18, 22)
        cv2.putText(tile, "SWARM MAP (ToF + dead reckoning)", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 230, 230), 1, cv2.LINE_AA)
        self._draw_rf_status(tile, now)
        omap = getattr(self.coordinator, "map", None)
        if omap is None:
            cv2.putText(tile, "MAP DISABLED (SWARM_MAP=0)",
                        (tw // 2 - 140, th // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (120, 120, 120), 1, cv2.LINE_AA)
            return tile
        free = set(omap.free_cells)
        walls = set(omap.wall_cells)
        poses = omap.poses() if hasattr(omap, "poses") else {}
        opps = list(getattr(self.coordinator, "opponents", {}).values())
        cells = list(free) + list(walls)
        if not cells:
            cv2.putText(tile, "MAP: waiting for telemetry...",
                        (tw // 2 - 140, th // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (140, 140, 140), 1, cv2.LINE_AA)
            return tile

        cell_m = max(1e-3, float(omap.cell_m))
        xs = [c[0] for c in cells] + [
            int(math.floor(p[0] / cell_m)) for p in poses.values()] + [
            int(math.floor(o["x"] / cell_m)) for o in opps]
        ys = [c[1] for c in cells] + [
            int(math.floor(p[1] / cell_m)) for p in poses.values()] + [
            int(math.floor(o["y"] / cell_m)) for o in opps]
        min_x, max_x = min(xs) - 1, max(xs) + 1
        min_y, max_y = min(ys) - 1, max(ys) + 1
        plot_x0, plot_y0 = 10, 26
        plot_w, plot_h = tw - 20, th - 56
        span_x = max(1, max_x - min_x + 1)
        span_y = max(1, max_y - min_y + 1)
        scale = min(plot_w / float(span_x), plot_h / float(span_y))
        used_w, used_h = span_x * scale, span_y * scale
        ox = plot_x0 + (plot_w - used_w) * 0.5
        oy = plot_y0 + (plot_h - used_h) * 0.5

        def to_px(cx: float, cy: float):
            px = int(round(ox + (cx - min_x + 0.5) * scale))
            py = int(round(oy + used_h - (cy - min_y + 0.5) * scale))
            return px, py

        for gx in range(min_x, max_x + 1):
            x1, y1 = to_px(gx, min_y)
            x2, y2 = to_px(gx, max_y)
            cv2.line(tile, (x1, y1), (x2, y2), (38, 40, 46), 1)
        for gy in range(min_y, max_y + 1):
            x1, y1 = to_px(min_x, gy)
            x2, y2 = to_px(max_x, gy)
            cv2.line(tile, (x1, y1), (x2, y2), (38, 40, 46), 1)

        half = max(1.0, scale * 0.5 - max(1.0, scale * 0.12))
        for c in free:
            px, py = to_px(*c)
            cv2.rectangle(tile, (int(px - half), int(py - half)),
                          (int(px + half), int(py + half)), (52, 78, 52), -1)
        for c in walls:
            px, py = to_px(*c)
            cv2.rectangle(tile, (int(px - half), int(py - half)),
                          (int(px + half), int(py + half)), (0, 140, 255), -1)

        for did, (wx, wy) in poses.items():
            px, py = to_px(wx / cell_m, wy / cell_m)
            drone = self.coordinator.drones.get(did)
            selected = did == self.coordinator.selected_drone_id
            color = (0, 255, 255) if selected else (0, 255, 0)
            cv2.circle(tile, (px, py), 4, color, -1)
            yaw = drone.yaw_deg if drone is not None else 0.0
            psi = math.radians(yaw)
            fx, fy = math.cos(psi), -math.sin(psi)
            reach = max(8.0, scale * 0.7)
            cv2.line(tile, (px, py),
                     (int(px + fx * reach), int(py - fy * reach)), color, 2)
            cv2.putText(tile, f"d{did}", (px + 5, py - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

        for opp in opps:
            px, py = to_px(opp["x"] / cell_m, opp["y"] / cell_m)
            flags = int(opp.get("flags", 0))
            if flags & 1:
                color = (0, 0, 255)
            elif flags & 2:
                color = (0, 200, 255)
            else:
                color = (160, 160, 160)
            cv2.drawMarker(tile, (px, py), color, cv2.MARKER_TRIANGLE_UP, 9, 2)
            cv2.putText(tile, f"E{opp['id']}", (px + 6, py + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

        summary = omap.summary() if hasattr(omap, "summary") else {}
        legend_y = th - 28
        cv2.rectangle(tile, (8, legend_y - 6), (16, legend_y), (52, 78, 52), -1)
        cv2.putText(tile, "free", (20, legend_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.rectangle(tile, (66, legend_y - 6), (74, legend_y), (0, 140, 255), -1)
        cv2.putText(tile, "wall", (78, legend_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.circle(tile, (124, legend_y - 3), 3, (0, 255, 0), -1)
        cv2.putText(tile, "drone", (132, legend_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.drawMarker(tile, (190, legend_y - 3), (0, 0, 255),
                       cv2.MARKER_TRIANGLE_UP, 7, 2)
        cv2.putText(tile, "enemy", (198, legend_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(
            tile,
            f"cells={summary.get('known_cells', 0)} "
            f"area={summary.get('known_area_m2', 0.0):.1f}m2",
            (tw - 178, legend_y), cv2.FONT_HERSHEY_SIMPLEX,
            0.36, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.rectangle(tile, (1, 1), (tw - 2, th - 2), (90, 90, 120), 2)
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
        if self._show_map:
            tiles.append(self._render_map_tile(now))
        if not tiles:
            tile = np.zeros((self.cfg.hud_tile_height, self.cfg.hud_tile_width, 3), dtype=np.uint8)
            cv2.putText(tile, "WAITING FOR DRONES...", (40, tile.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2, cv2.LINE_AA)
            tiles = [tile]

        win_w, win_h = self._window_content_size()
        aspect = win_w / float(max(1, win_h))
        cols, rows = self._adaptive_grid(len(tiles), aspect)
        th, tw = self.cfg.hud_tile_height, self.cfg.hud_tile_width
        footer_h = 48
        mosaic = np.zeros((rows * th + footer_h, cols * tw, 3), dtype=np.uint8)
        for i, tile in enumerate(tiles):
            r, c = divmod(i, cols)
            mosaic[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
        if cols == 1:
            help_text = "A/D arm  S sel  SPACE estop  R auto  L land  M map  Q quit"
            help_scale = 0.32
        else:
            help_text = ("KEYS: A=ARM all  D=DISARM all  S=toggle selected  "
                         "SPACE=ESTOP  R=autonomous  L=LAND  N/1-9=select  "
                         "M=map  0=clear  Q=quit")
            help_scale = 0.45
        cv2.putText(mosaic, help_text, (8, mosaic.shape[0] - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, help_scale, (200, 200, 200), 1,
                    cv2.LINE_AA)
        if self._snapshot_path and (now - self._last_snapshot) >= 1.0:
            self._last_snapshot = now
            try:
                cv2.imwrite(self._snapshot_path, mosaic)
            except Exception:
                pass
        self._write_video_frame(mosaic)
        display = mosaic
        if display.shape[1] != win_w or display.shape[0] != win_h:
            display = cv2.resize(mosaic, (max(1, int(win_w)), max(1, int(win_h))),
                                 interpolation=cv2.INTER_AREA)
        try:
            cv2.imshow(self.window_name, display)
            if not self._window_moved and self._window_pos:
                try:
                    x_s, y_s = self._window_pos.split(",", 1)
                    cv2.moveWindow(self.window_name, int(x_s), int(y_s))
                    self._window_moved = True
                except Exception:
                    pass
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
        elif key in (ord('m'), ord('M')):
            self._show_map = not self._show_map
        elif key == ord('0'):
            coord.set_selected_drone(None)
        elif ord('1') <= key <= ord('9'):
            coord.select_by_index(key - ord('1'))
        return True
