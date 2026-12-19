"""Lightweight LAN web console for the SWARM mothership server.

Serves a single-page operator UI plus a small JSON API using only the Python
standard library (asyncio HTTP server), so the mothership needs no extra web
framework. Bind address/port: ``SWARM_WEB_HOST`` / ``SWARM_WEB_PORT``.
"""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import math
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Deque, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

try:
    from . import config as _config_module
except ImportError:
    import config as _config_module

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 is a server requirement
    cv2 = None

log = logging.getLogger("web")

_WEB_DIR = Path(__file__).resolve().parent / "web"
_MAX_HEADER_BYTES = 16 * 1024
_MAX_BODY_BYTES = 64 * 1024
_FRAME_RE = re.compile(r"^/api/frame/(\d+)\.jpg$")

_STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}

_REASONS = {
    200: "OK",
    204: "No Content",
    400: "Bad Request",
    404: "Not Found",
    405: "Method Not Allowed",
    413: "Payload Too Large",
    500: "Internal Server Error",
    503: "Service Unavailable",
}


class WebConsole:
    """Asyncio HTTP server exposing state and controls for the swarm."""

    def __init__(self, cfg, coordinator, sensing,
                 frames_getter: Optional[Callable[[], Dict[int, object]]] = None,
                 latency_getter: Optional[Callable[[], Optional[float]]] = None,
                 radar=None) -> None:
        self.cfg = cfg
        self.coordinator = coordinator
        self.sensing = sensing
        self.radar = radar
        self.frames_getter = frames_getter or (lambda: {})
        self.latency_getter = latency_getter or (lambda: None)
        self._server: Optional[asyncio.AbstractServer] = None
        self._events: Deque[dict] = deque(maxlen=80)
        self._jpeg_cache: Dict[int, Tuple[object, bytes]] = {}
        self._static_cache: Dict[str, bytes] = {}
        self._executor = ThreadPoolExecutor(max_workers=1,
                                            thread_name_prefix="web-jpeg")
        self._feedback_seq = 0
        self._target_points: Dict[int, dict] = {}
        self.running = False
        self.bound_port: Optional[int] = None

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.cfg, "web_enabled", True))

    # ------------------------------------------------------------- lifecycle
    async def start(self) -> bool:
        if not self.enabled:
            log.info("Web console disabled (SWARM_WEB=0)")
            return False
        host = getattr(self.cfg, "web_host", "0.0.0.0")
        port = int(getattr(self.cfg, "web_port", 8080))
        try:
            self._server = await asyncio.start_server(self._handle_client, host, port)
        except OSError as exc:
            log.warning("Web console failed to bind %s:%d: %s", host, port, exc)
            self._server = None
            return False
        self.running = True
        try:
            self.bound_port = int(self._server.sockets[0].getsockname()[1])
        except Exception:
            self.bound_port = port
        log.info("Web console listening on http://%s:%d", host, self.bound_port)
        self.add_event("system", f"Веб-консоль запущена на {host}:{self.bound_port}")
        return True

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None
        self.running = False
        try:
            self._executor.shutdown(wait=False)
        except Exception:
            pass

    def add_event(self, kind: str, text: str) -> None:
        self._events.append({
            "t": round(time.time(), 3),
            "kind": kind,
            "text": text,
        })

    # ----------------------------------------------------------- HTTP server
    async def _handle_client(self, reader: asyncio.StreamReader,
                             writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        client = peer[0] if isinstance(peer, tuple) and peer else "?"
        try:
            try:
                raw_head = await asyncio.wait_for(
                    reader.readuntil(b"\r\n\r\n"), timeout=5.0)
            except asyncio.LimitOverrunError:
                await self._send(writer, 413, "application/json",
                                 b'{"error":"header too large"}')
                return
            except (asyncio.IncompleteReadError, asyncio.TimeoutError,
                    ConnectionError):
                return
            if len(raw_head) > _MAX_HEADER_BYTES:
                await self._send(writer, 413, "application/json",
                                 b'{"error":"header too large"}')
                return
            try:
                lines = raw_head.decode("iso-8859-1").split("\r\n")
                method, target, _version = lines[0].split(" ", 2)
            except ValueError:
                await self._send(writer, 400, "application/json",
                                 b'{"error":"bad request line"}')
                return
            headers: Dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    key, value = line.split(":", 1)
                    headers[key.strip().lower()] = value.strip()
            try:
                content_length = int(headers.get("content-length", "0") or 0)
            except ValueError:
                content_length = -1
            if content_length < 0 or content_length > _MAX_BODY_BYTES:
                await self._send(writer, 413, "application/json",
                                 b'{"error":"bad content length"}')
                return
            body = b""
            if content_length > 0:
                try:
                    body = await asyncio.wait_for(
                        reader.readexactly(content_length), timeout=5.0)
                except (asyncio.IncompleteReadError, asyncio.TimeoutError,
                        ConnectionError):
                    return
            await self._route(method.upper(), target, body, writer, client)
        except asyncio.CancelledError:
            raise
        except (ConnectionError, BrokenPipeError):
            pass
        except Exception:
            log.exception("Web request from %s failed", client)
            try:
                await self._send(writer, 500, "application/json",
                                 b'{"error":"internal"}')
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _route(self, method: str, target: str, body: bytes,
                     writer: asyncio.StreamWriter, client: str) -> None:
        parsed = urlparse(target)
        path = parsed.path or "/"
        if method == "GET":
            if path in _STATIC:
                name, ctype = _STATIC[path]
                await self._serve_static(writer, name, ctype)
                return
            if path == "/favicon.ico":
                await self._send(writer, 204, "image/x-icon", b"")
                return
            if path == "/api/state":
                await self._send_json(writer, self.build_state(time.monotonic()))
                return
            if path == "/api/health":
                await self._send_json(writer, {"ok": True, "running": self.running})
                return
            match = _FRAME_RE.match(path)
            if match:
                await self._serve_frame(writer, int(match.group(1)))
                return
            await self._send_json(writer, {"error": "not found"}, status=404)
            return
        if method == "POST":
            if path not in ("/api/control", "/api/reinforce"):
                await self._send_json(writer, {"error": "not found"}, status=404)
                return
            try:
                query = parse_qs(parsed.query)
                payload = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(payload, dict):
                    raise ValueError("JSON object expected")
                if path == "/api/control":
                    result = self.handle_control(payload, client=client,
                                                 query=query)
                else:
                    result = self.handle_reinforce(payload, client=client)
            except (ValueError, UnicodeDecodeError) as exc:
                await self._send_json(writer, {"ok": False, "error": str(exc)},
                                      status=400)
                return
            await self._send_json(writer, result)
            return
        await self._send_json(writer, {"error": "method not allowed"}, status=405)

    async def _send(self, writer: asyncio.StreamWriter, status: int,
                    content_type: str, body: bytes,
                    extra: Optional[Dict[str, str]] = None) -> None:
        reason = _REASONS.get(status, "OK")
        lines = [
            f"HTTP/1.1 {status} {reason}",
            f"Content-Type: {content_type}",
            f"Content-Length: {len(body)}",
            "Cache-Control: no-store",
            "X-Content-Type-Options: nosniff",
            "Connection: close",
        ]
        if extra:
            for key, value in extra.items():
                lines.append(f"{key}: {value}")
        head = ("\r\n".join(lines) + "\r\n\r\n").encode("iso-8859-1")
        writer.write(head + body)
        await writer.drain()

    async def _send_json(self, writer: asyncio.StreamWriter, payload,
                         status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False,
                          separators=(",", ":"), default=str).encode("utf-8")
        await self._send(writer, status, "application/json; charset=utf-8", body)

    async def _serve_static(self, writer: asyncio.StreamWriter, name: str,
                            content_type: str) -> None:
        data = self._static_cache.get(name)
        if data is None:
            try:
                data = (_WEB_DIR / name).read_bytes()
            except OSError:
                await self._send_json(writer, {"error": f"missing {name}"},
                                      status=404)
                return
            self._static_cache[name] = data
        await self._send(writer, 200, content_type, data)

    async def _serve_frame(self, writer: asyncio.StreamWriter,
                           drone_id: int) -> None:
        frames = self.frames_getter() or {}
        frame = frames.get(drone_id)
        if frame is None:
            await self._send_json(writer, {"error": "no frame"}, status=404)
            return
        d = self.coordinator.drones.get(drone_id)
        now = time.monotonic()
        if d is not None and d.last_video_time > 0.0 and not d.has_fresh_video(now):
            await self._send_json(writer, {"error": "stale frame"}, status=404)
            return
        sig = self._danger_signature(d)
        cached = self._jpeg_cache.get(drone_id)
        data: Optional[bytes]
        if cached is not None and cached[0] is frame and cached[1] == sig:
            data = cached[2]
        else:
            if cv2 is None:
                await self._send_json(writer, {"error": "cv2 unavailable"},
                                      status=503)
                return
            loop = asyncio.get_running_loop()
            data = await loop.run_in_executor(
                self._executor, self._encode_frame, frame, d, sig)
            if data is None:
                await self._send_json(writer, {"error": "encode failed"},
                                      status=500)
                return
            self._jpeg_cache[drone_id] = (frame, sig, data)
        await self._send(writer, 200, "image/jpeg", data)

    @staticmethod
    def _danger_signature(drone) -> Optional[tuple]:
        if drone is None or not bool(getattr(drone, "target_found", False)):
            return None
        det = getattr(drone, "detection", None)
        if det is None or not bool(getattr(det, "found", False)):
            return None
        bbox = tuple(int(v) for v in getattr(det, "bbox", (0, 0, 0, 0)))
        return (bbox, round(float(getattr(det, "confidence", 0.0)), 2),
                int(getattr(det, "distance_mm", 0) or 0),
                str(getattr(det, "label", "")),
                bool(getattr(drone, "estop_hold", False)))

    @staticmethod
    def _draw_danger_overlay(frame, drone):
        """Return a copy of the frame with combat danger markers drawn."""
        if cv2 is None or frame is None or drone is None:
            return frame
        det = getattr(drone, "detection", None)
        if det is None or not bool(getattr(det, "found", False)):
            return frame
        img = frame.copy()
        h_img, w_img = img.shape[:2]
        try:
            x, y, w, h = [int(v) for v in det.bbox]
        except Exception:
            return img
        x = max(0, min(w_img - 1, x))
        y = max(0, min(h_img - 1, y))
        w = max(1, min(w_img - x, w))
        h = max(1, min(h_img - y, h))
        red = (40, 40, 255)
        white = (245, 245, 245)
        dark = (10, 10, 90)

        # Outer threat frame + corner brackets.
        cv2.rectangle(img, (2, 2), (w_img - 3, h_img - 3), (30, 30, 170), 1)
        cv2.rectangle(img, (x, y), (x + w, y + h), red, 2)
        arm = max(6, min(18, min(w, h) // 4))
        for (px, py, dx, dy) in (
                (x, y, 1, 1), (x + w, y, -1, 1),
                (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
            cv2.line(img, (px, py), (px + dx * arm, py), red, 2)
            cv2.line(img, (px, py), (px, py + dy * arm), red, 2)

        # Targeting crosshair through the box centre.
        cx, cy = x + w // 2, y + h // 2
        cross = max(10, min(28, max(w, h) // 2))
        cv2.line(img, (cx - cross, cy), (cx + cross, cy), red, 1)
        cv2.line(img, (cx, cy - cross), (cx, cy + cross), red, 1)
        cv2.circle(img, (cx, cy), 3, red, 1)

        label = str(getattr(det, "label", "") or "").lower()
        if label in ("weapon", "weapon_shape", "shape", ""):
            label_ru = "УГРОЗА: ОРУЖИЕ"
        elif label in ("hsv",):
            label_ru = "ЦЕЛЬ"
        else:
            label_ru = label.upper()
        conf = float(getattr(det, "confidence", 0.0) or 0.0) * 100.0
        dist = int(getattr(det, "distance_mm", 0) or 0)
        text = f"! {label_ru}  {conf:.0f}%"
        if dist > 0:
            text += f"  {dist} мм"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.42
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        tx = max(2, min(w_img - tw - 8, x))
        ty = y - 6 if y > th + 12 else y + h + th + 8
        cv2.rectangle(img, (tx - 2, ty - th - 5),
                      (tx + tw + 6, ty + baseline), dark, -1)
        cv2.putText(img, text, (tx + 2, ty - 2), font, scale, white,
                    thickness, cv2.LINE_AA)
        return img

    def _encode_frame(self, frame, drone, sig) -> Optional[bytes]:
        out = frame
        if sig is not None:
            out = self._draw_danger_overlay(frame, drone)
        return self._encode_jpeg(out)

    @staticmethod
    def _encode_jpeg(frame) -> Optional[bytes]:
        if cv2 is None:
            return None
        try:
            ok, buf = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            return buf.tobytes() if ok else None
        except Exception:
            return None

    # -------------------------------------------------------------- controls
    def handle_control(self, payload: dict, client: str = "",
                       query: Optional[dict] = None) -> dict:
        action = str(payload.get("action", "")).strip().lower()
        raw_id = payload.get("drone_id")
        if raw_id is None:
            raw_id = payload.get("id")
        drone_id: Optional[int] = None
        if raw_id is not None:
            try:
                drone_id = int(raw_id)
            except (TypeError, ValueError):
                raise ValueError("drone_id must be an integer")
        coord = self.coordinator
        if action == "arm_all":
            coord.arm_all()
        elif action == "disarm_all":
            coord.disarm_all()
        elif action == "arm_selected_or_all":
            coord.arm_selected_or_all()
        elif action == "toggle_selected":
            coord.toggle_selected_arm()
        elif action == "estop_all":
            coord.estop_all()
        elif action == "reset_cam_estop":
            ids = [drone_id] if drone_id is not None else None
            if drone_id is not None and drone_id not in coord.drones:
                raise ValueError("unknown drone_id")
            coord.reset_cam_estop(ids)
        elif action == "land_all":
            coord.land_all()
        elif action == "force_autonomous_all":
            coord.force_autonomous_all()
        elif action in ("battery_policy_return", "battery_policy_last_pass"):
            coord.set_battery_policy(
                1 if action == "battery_policy_last_pass" else 0)
        elif action == "set_battery_policy":
            coord.set_battery_policy(int(payload.get("policy", 0)))
        elif action == "cycle_selected":
            drone_id = coord.cycle_selected()
        elif action == "select":
            coord.set_selected_drone(drone_id)
        elif action == "select_index":
            try:
                index = int(payload.get("index", -1))
            except (TypeError, ValueError):
                raise ValueError("index must be an integer")
            drone_id = coord.select_by_index(index)
        elif action in ("arm_drone", "disarm_drone", "land_drone"):
            if drone_id is None or drone_id not in coord.drones:
                raise ValueError("unknown drone_id")
            if action == "arm_drone":
                coord.arm([drone_id])
            elif action == "disarm_drone":
                coord.disarm([drone_id])
            else:
                coord.land([drone_id])
        else:
            raise ValueError(f"unknown action: {action or '(empty)'}")
        text = f"Веб-команда: {action}"
        if drone_id is not None:
            text += f" (борт {drone_id})"
        if client and client != "?":
            text += f" от {client}"
        self.add_event("control", text)
        log.info("Web control from %s: %s drone_id=%s", client or "?", action,
                 drone_id)
        return {"ok": True, "action": action, "drone_id": drone_id}

    def handle_reinforce(self, payload: dict, client: str = "") -> dict:
        """Save the current camera frame as a labeled weapon feedback sample.

        The operator presses "+ weapon" or "- no weapon" in the web console
        while standing/aiming/running in front of the drone.  Frames are
        stored with the active detection bbox so ``sim/train_weapon_cnn.py``
        can fine-tune the colour-invariant weapon CNN on real observations.
        """
        raw = str(payload.get("label", payload.get("value", ""))).strip().lower()
        if raw in ("weapon", "armed", "positive", "pos", "1", "true", "yes"):
            label = "weapon"
        elif raw in ("negative", "background", "unarmed", "empty", "0",
                     "false", "no"):
            label = "negative"
        else:
            raise ValueError("label must be 'weapon' or 'negative'")
        coord = self.coordinator
        raw_id = payload.get("drone_id")
        drone_id: Optional[int] = None
        if raw_id is not None and raw_id != "":
            try:
                drone_id = int(raw_id)
            except (TypeError, ValueError):
                raise ValueError("drone_id must be an integer")
        frames = self.frames_getter() or {}
        if not frames:
            raise ValueError("no camera frames available yet")
        if drone_id is None:
            drone_id = coord.selected_drone_id or coord.active_tracker_id
            if drone_id is None or drone_id not in frames:
                drone_id = sorted(frames.keys())[0]
        frame = frames.get(drone_id)
        if frame is None:
            raise ValueError(f"no frame for drone {drone_id}")
        if cv2 is None:
            raise ValueError("OpenCV is unavailable on the server")
        try:
            ok, buf = cv2.imencode(".jpg", frame,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        except Exception as exc:
            raise ValueError(f"frame encode failed: {exc}")
        if not ok:
            raise ValueError("frame encode failed")

        root = Path(getattr(self.cfg, "weapon_feedback_dir",
                            "sim/models/weapon_feedback"))
        images_dir = root / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        self._feedback_seq += 1
        ts = time.time()
        name = f"{int(ts * 1000)}_{label}_{drone_id}_{self._feedback_seq}.jpg"
        rel_path = f"images/{name}"
        (root / rel_path).write_bytes(buf.tobytes())

        d = coord.drones.get(drone_id)
        det = getattr(d, "detection", None) if d is not None else None
        found = bool(getattr(det, "found", False)) if det is not None else False
        bbox = getattr(det, "bbox", (0, 0, 0, 0)) if det is not None else (0, 0, 0, 0)
        confidence = float(getattr(det, "confidence", 0.0) or 0.0)
        labels_path = root / "labels.csv"
        fields = ["timestamp", "path", "label", "drone_id", "note",
                  "detected", "confidence", "bbox_x", "bbox_y", "bbox_w",
                  "bbox_h", "client"]
        need_header = not labels_path.exists()
        with open(labels_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            if need_header:
                writer.writeheader()
            writer.writerow({
                "timestamp": f"{ts:.3f}",
                "path": rel_path,
                "label": label,
                "drone_id": drone_id,
                "note": str(payload.get("note", ""))[:200],
                "detected": int(found),
                "confidence": f"{confidence:.3f}",
                "bbox_x": int(bbox[0]), "bbox_y": int(bbox[1]),
                "bbox_w": int(bbox[2]), "bbox_h": int(bbox[3]),
                "client": client or "?",
            })
        text = ("Подкрепление: ОРУЖИЕ" if label == "weapon"
                else "Подкрепление: НЕТ ОРУЖИЯ")
        text += f" (борт {drone_id})" + (f" от {client}" if client and client != "?" else "")
        self.add_event("reinforce", text)
        log.info("Weapon feedback from %s: label=%s drone=%s saved=%s",
                 client or "?", label, drone_id, rel_path)
        return {"ok": True, "label": label, "drone_id": drone_id,
                "saved": rel_path, "detected": found,
                "confidence": round(confidence, 3)}

    # --------------------------------------------------------------- state
    _MAP_TARGET_TTL_S = 8.0
    _CAMERA_HALF_HFOV_DEG = 30.0

    def _update_target_points(self, coord, now: float) -> None:
        """Project fresh camera detections onto the dead-reckoned map.

        The point is only approximate: bearing comes from the bbox horizontal
        error inside an assumed ~60 deg HFOV and range from the bbox size.
        """
        omap = getattr(coord, "map", None)
        for did, d in list((getattr(coord, "drones", {}) or {}).items()):
            if not getattr(d, "target_found", False):
                continue
            det = getattr(d, "detection", None)
            if det is None or not getattr(det, "found", False):
                continue
            if (now - float(getattr(d, "detection_time", 0.0))) > 0.75:
                continue
            dist_m = float(getattr(det, "distance_mm", 0) or 0) / 1000.0
            if dist_m <= 0.0:
                continue
            dist_m = max(0.15, min(12.0, dist_m))
            x, y = (0.0, 0.0)
            if omap is not None and hasattr(omap, "pose"):
                x, y = omap.pose(did)
            heading_deg = (float(getattr(d, "yaw_deg", 0.0)) +
                           float(getattr(det, "err_x", 0.0)) *
                           self._CAMERA_HALF_HFOV_DEG)
            psi = math.radians(heading_deg)
            self._target_points[int(did)] = {
                "drone_id": int(did),
                "x": round(float(x) + dist_m * math.cos(psi), 2),
                "y": round(float(y) - dist_m * math.sin(psi), 2),
                "range_m": round(dist_m, 2),
                "label": str(getattr(det, "label", "") or "цель"),
                "confidence": round(float(getattr(det, "confidence", 0.0)), 3),
                "t": now,
            }
        cutoff = now - self._MAP_TARGET_TTL_S
        for did in [k for k, v in self._target_points.items() if v["t"] < cutoff]:
            self._target_points.pop(did, None)

    def build_state(self, now: float) -> dict:
        coord = self.coordinator
        frames = self.frames_getter() or {}
        status_map = {}
        try:
            status_map = coord.status_summary(now)[1]
        except Exception:
            status_map = {}
        drones = []
        for did in sorted(coord.drones.keys()):
            d = coord.drones[did]
            st = status_map.get(did, {}) if isinstance(status_map, dict) else {}
            age = None
            if d.last_packet_time:
                age = max(0.0, now - d.last_packet_time)
            alt = None
            if d.altitude_m is not None and d.altitude_m >= 0.0:
                alt = round(float(d.altitude_m), 3)
            det = d.detection
            fresh_video = d.has_fresh_video(now)
            ri = getattr(d, "radar_intercept", None)
            ri_active = (ri is not None and
                         (now - float(getattr(ri, "last_seen", 0.0))) <=
                         float(getattr(self.cfg, "radar_track_ttl_s", 2.0)))
            drones.append({
                "drone_id": did,
                "ip": d.ip,
                "status": d.status_label(),
                "state": int(getattr(d, "state", 0)),
                "charging": bool(getattr(d, "state", 0) == 9),
                "phase": d.phase,
                "role": d.role,
                "battery_mv": int(d.battery_mv),
                "roll_deg": round(float(d.roll_deg), 2),
                "pitch_deg": round(float(d.pitch_deg), 2),
                "yaw_deg": round(float(d.yaw_deg), 2),
                "altitude_m": alt,
                "link_age_ms": int(age * 1000.0) if age is not None else None,
                "last_packet_age_s": round(age, 3) if age is not None else None,
                "video_fps": round(d.fresh_video_fps(now), 1),
                "tof_mm": [int(v) for v in d.dist_mm],
                "target_found": bool(d.target_found),
                "threat": bool(d.target_found),
                # True while the coordinator tells the CAM to blink its weapon
                # alarm LED (ControlPacket / MissionTargetPacket flag).
                "target_alert": bool(coord.shared_contact_active(now)),
                "detection_label": (str(getattr(det, "label", "") or "")
                                    if bool(getattr(det, "found", False)) else ""),
                "detection_bbox": ([int(v) for v in getattr(det, "bbox", (0, 0, 0, 0))]
                                   if bool(getattr(det, "found", False)) else []),
                "detection_confidence": round(float(getattr(det, "confidence", 0.0)), 3),
                "detection_distance_mm": int(getattr(det, "distance_mm", 0) or 0),
                "selected": did == coord.selected_drone_id,
                "tracking": did == coord.active_tracker_id,
                "lost": did in getattr(coord, "lost_drones", {}),
                "recon": ({
                    "task_id": int(d.recon_task_id),
                    "target": ([round(float(d.recon_target[0]), 2),
                                round(float(d.recon_target[1]), 2)]
                               if d.recon_target else None),
                    "assigned_at": float(d.recon_assigned_at),
                } if getattr(d, "recon_task_id", None) is not None else None),
                "mapping": ({
                    "active": True,
                    "goal": ([round(float(d.mapping_goal[0]), 2),
                              round(float(d.mapping_goal[1]), 2)]
                             if d.mapping_goal else None),
                    "waypoints": [[round(float(x), 2), round(float(y), 2)]
                                  for x, y in d.mapping_waypoints],
                    "wp_index": int(d.mapping_wp_index),
                } if getattr(d, "mapping_active", False) else None),
                "estop": bool(getattr(d, "estop_hold", False) or
                              getattr(d, "estop_pulse_left", 0) > 0),
                "force_autonomous": bool(getattr(d, "force_autonomous", False)),
                "has_frame": did in frames and fresh_video,
                "has_stale_frame": did in frames and not fresh_video,
                "control_age_ms": (int(max(0.0, now - d.last_control_time) * 1000.0)
                                   if getattr(d, "last_control_time", 0.0) else None),
                "radar_intercept": ({
                    "node_id": int(getattr(ri, "node_id", 0)),
                    "target_id": int(getattr(ri, "target_id", 0)),
                    "range_m": round(float(getattr(ri, "range_m", 0.0)), 2),
                } if ri_active else None),
                "lease_epoch": int(getattr(d, "lease_epoch", 0)),
                "lease_altitude_mm": int(getattr(d, "lease_altitude_mm", 0)),
                "assessment_state": st.get("assessment_state", "unknown"),
                "assessment_confidence": int(st.get("assessment_confidence", 0) or 0),
                "assessment_fresh": bool(st.get("assessment_fresh", False)),
                "assessment_non_threat": bool(st.get("assessment_non_threat", False)),
                "contact_assessment": st.get("contact_assessment", "unknown"),
            })

        self._update_target_points(coord, now)
        points = [{k: v for k, v in point.items() if k != "t"} |
                  {"age_s": round(max(0.0, now - point["t"]), 2)}
                  for point in self._target_points.values()]

        sensing = self.sensing
        csi = {"summary": {}, "links": [], "localization": {},
               "spectrograms": [], "spectrogram": None}
        if sensing is not None:
            summary = sensing.summary(now)
            links = sensing.links_summary(now)
            localization = {}
            loc_fn = getattr(sensing, "localization_summary", None)
            if callable(loc_fn):
                try:
                    localization = loc_fn(now)
                except Exception:
                    localization = {}
            if not localization and isinstance(summary, dict):
                localization = summary.get("localization") or {}
            spectrograms = []
            spec_fn = getattr(sensing, "spectrograms", None)
            if callable(spec_fn):
                try:
                    spectrograms = spec_fn(now)
                except Exception:
                    spectrograms = []
            strongest_spec = None
            for item in links:
                if isinstance(item, dict) and item.get("spectrogram"):
                    strongest_spec = item["spectrogram"]
                    break
            csi = {
                "summary": summary,
                "links": links,
                "localization": localization,
                "spectrograms": spectrograms,
                "spectrogram": strongest_spec,
            }

        map_data = {"enabled": False, "cell_m": None, "cells": [],
                    "poses": {}, "summary": {}, "points": points,
                    "csi_overlay": None, "visibility": {},
                    "visible_cells": [], "mapping": {}}
        omap = getattr(coord, "map", None)
        if omap is not None:
            overlay = None
            overlay_fn = getattr(omap, "csi_overlay", None)
            if callable(overlay_fn):
                try:
                    overlay = overlay_fn(csi.get("localization") or {})
                except Exception:
                    overlay = None
            try:
                map_summary = omap.summary(now)
            except TypeError:
                map_summary = omap.summary()
            visibility = {}
            vis_fn = getattr(omap, "visibility_summary", None)
            if callable(vis_fn):
                try:
                    visibility = vis_fn(now)
                except Exception:
                    visibility = {}
            visible_cells = []
            vis_cells_fn = getattr(omap, "visibility_snapshot", None)
            if callable(vis_cells_fn):
                try:
                    visible_cells = vis_cells_fn(now)
                except Exception:
                    visible_cells = []
            mapping_summary = {}
            map_fn = getattr(coord, "mapping_summary", None)
            if callable(map_fn):
                try:
                    mapping_summary = map_fn(now)
                except Exception:
                    mapping_summary = {}
            map_data = {
                "enabled": True,
                "cell_m": float(omap.cell_m),
                "cells": omap.snapshot(),
                "poses": {str(int(k)): [round(float(v[0]), 3),
                                        round(float(v[1]), 3)]
                          for k, v in omap.poses().items()},
                "summary": map_summary,
                "visibility": visibility,
                "visible_cells": visible_cells,
                "mapping": mapping_summary,
                "points": points,
                "csi_overlay": overlay,
            }

        latency = self.latency_getter()
        latency_ms = (int(round(float(latency) * 1000.0))
                      if latency is not None else None)
        for drone in drones:
            if latency_ms is not None:
                drone["video_latency_ms"] = latency_ms

        threats = []
        for drone in drones:
            if drone.get("threat"):
                threats.append({
                    "drone_id": drone["drone_id"],
                    "label": drone.get("detection_label", ""),
                    "confidence": drone.get("detection_confidence", 0.0),
                    "distance_mm": drone.get("detection_distance_mm", 0),
                    "bbox": drone.get("detection_bbox", []),
                })
        shared_active = bool(coord.shared_contact_active(now))

        return {
            "now": round(now, 3),
            "wall_time": round(time.time(), 3),
            "drones": drones,
            "threats": threats,
            "threat_level": "high" if threats else (
                "medium" if shared_active else "none"),
            "selected_drone_id": coord.selected_drone_id,
            "active_tracker_id": coord.active_tracker_id,
            "shared_contact": {
                "active": shared_active,
                "source": coord.shared_contact_source,
                "assessment": (coord.contact_assessment_label(now)
                               if hasattr(coord, "contact_assessment_label")
                               else "unknown"),
            },
            "estop_all_latch": bool(getattr(coord, "estop_all_latch", False)),
            "map": map_data,
            "mapping": (coord.mapping_summary(now)
                        if callable(getattr(coord, "mapping_summary", None))
                        else {}),
            "opponents": [dict(o) for o in
                          getattr(coord, "opponents", {}).values()],
            "recon": (coord.recon_summary(now)
                      if callable(getattr(coord, "recon_summary", None))
                      else []),
            "recon_stats": (coord.recon_stats()
                            if callable(getattr(coord, "recon_stats", None))
                            else {}),
            "csi": csi,
            "radar": ({
                "summary": self.radar.summary(now),
                "tracks": self.radar.tracks_summary(now),
                "global_tracks": (self.radar.global_tracks_summary(now)
                                  if callable(getattr(self.radar,
                                                      "global_tracks_summary",
                                                      None)) else []),
            } if self.radar is not None else {
                "summary": {"enabled": False},
                "tracks": [],
                "global_tracks": [],
            }),
            "config": {
                "control_hz": float(getattr(self.cfg, "control_hz", 30.0)),
                "vision_mode": getattr(self.cfg, "vision_mode", "classic"),
                "classic_mode": getattr(self.cfg, "classic_mode", "hsv"),
                "target_type": int(getattr(self.cfg, "target_type", 0)),
                "battery_policy": (int(coord.battery_policy())
                                   if callable(getattr(coord, "battery_policy", None))
                                   else int(getattr(self.cfg, "battery_policy", 0))),
                "map_enabled": bool(getattr(self.cfg, "map_enabled", False)),
                "mapping_mode": bool(getattr(self.cfg, "mapping_mode", False)),
                "recon_dispatch_enabled": bool(getattr(
                    self.cfg, "recon_dispatch_enabled", True)),
                "csi_enabled": bool(getattr(self.cfg, "csi_enabled", False)),
                "radar_enabled": bool(getattr(self.cfg, "radar_enabled", False)),
                "web_port": int(getattr(self.cfg, "web_port", 8080)),
            },
            "events": list(self._events),
        }
