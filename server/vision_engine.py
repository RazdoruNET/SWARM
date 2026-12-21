"""Real-time target detection backends: classic OpenCV and ultralytics YOLO."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Optional, Tuple

try:
    from . import config as _config_module
except ImportError:
    import config as _config_module

from protocol import (
    TARGET_TYPE_ARUCO,
    TARGET_TYPE_CNN_FLAG,
    TARGET_TYPE_DRONE_CHARGE,
    TARGET_TYPE_HSV_COLOR,
    TARGET_TYPE_WEAPON_SHAPE,
)

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

log = logging.getLogger("vision")


@dataclass
class TargetDetection:
    found: bool = False
    err_x: float = 0.0          # normalized [-1..1], + = target right of center
    err_y: float = 0.0          # normalized [-1..1], + = target below center
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h
    area_px: int = 0
    confidence: float = 0.0     # 0..1
    label: str = ""
    distance_mm: int = 0
    frame_width: int = 0
    frame_height: int = 0

    def bbox_center(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return x + w * 0.5, y + h * 0.5


class VisionEngine:
    def __init__(self, cfg: _config_module.Config) -> None:
        self.cfg = cfg
        self.mode = cfg.vision_mode
        self._yolo_active = False
        self._yolo_model = None
        self._yolo_device = "cpu"
        self._yolo_names = {}
        self._weapon_model = None
        self._weapon_input = 16
        self._charge_model = None
        self._charge_input = 16
        if self.mode == "yolo":
            self._init_yolo()
        if self.mode not in ("yolo", "classic"):
            log.warning("Unknown vision_mode=%s, using classic", self.mode)
            self.mode = "classic"
        if getattr(cfg, "target_type", None) == TARGET_TYPE_WEAPON_SHAPE:
            self._init_weapon_model()
        if getattr(cfg, "target_type", None) == TARGET_TYPE_DRONE_CHARGE:
            self._init_charge_model()

    def _init_yolo(self) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:
            log.warning("ultralytics unavailable (%s); falling back to classic vision", exc)
            self.mode = "classic"
            return

        device = self.cfg.yolo_device
        if device == "auto":
            try:
                import torch  # type: ignore
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        try:
            self._yolo_model = YOLO(self.cfg.yolo_model)
            self._yolo_device = device
            self._yolo_active = True
            log.info("YOLO model %s loaded on %s", self.cfg.yolo_model, device)
        except Exception as exc:
            log.warning("Failed to load YOLO model %s (%s); using classic",
                        self.cfg.yolo_model, exc)
            self.mode = "classic"

    def _load_window_cnn(self, path: str, kind: str):
        try:
            data = np.load(path)
            model = {
                "w1": np.asarray(data["w1"], dtype=np.float64),
                "b1": np.asarray(data["b1"], dtype=np.float64),
                "w2": np.asarray(data["w2"], dtype=np.float64),
                "b2": np.asarray(data["b2"], dtype=np.float64),
                "w3": np.asarray(data["w3"], dtype=np.float64).reshape(-1),
                "b3": float(np.asarray(data["b3"], dtype=np.float64).reshape(-1)[0]),
                "threshold": float(np.asarray(data["threshold"]).reshape(-1)[0]),
                "crop": int(np.asarray(data["crop"]).reshape(-1)[0])
                        if "crop" in data else 16,
            }
            if model["crop"] != 16:
                raise ValueError(f"unsupported {kind} CNN crop {model['crop']}")
            log.info("%s CNN %s loaded (threshold=%.2f)",
                     kind, path, model["threshold"])
            return model
        except Exception as exc:
            log.warning("Cannot load %s CNN %s (%s); detector disabled",
                        kind, path, exc)
            return None

    def _init_weapon_model(self) -> None:
        path = getattr(self.cfg, "weapon_model_path", "")
        self._weapon_model = self._load_window_cnn(path, "Weapon silhouette")

    def _init_charge_model(self) -> None:
        path = getattr(self.cfg, "charge_model_path", "")
        if not path:
            path = str(Path(__file__).resolve().parents[1] / "sim" / "models"
                       / "charge_cnn.npz")
        self._charge_model = self._load_window_cnn(path, "Drone-charge")

    @staticmethod
    def _conv3x3(x, w, b):
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(2, 3))
        out = np.tensordot(win, w, axes=([1, 4, 5], [1, 2, 3]))
        return np.maximum(out.transpose(0, 3, 1, 2) + b[None, :, None, None], 0.0)

    @staticmethod
    def _pool2x2(x):
        n, c, h, w = x.shape
        return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))

    def _cnn_probabilities(self, windows: "np.ndarray", m) -> "np.ndarray":
        x = windows.astype(np.float64).reshape(-1, 1, 16, 16)
        h1 = self._pool2x2(self._conv3x3(x, m["w1"], m["b1"]))
        h2 = self._pool2x2(self._conv3x3(h1, m["w2"], m["b2"]))
        logit = h2.reshape(h2.shape[0], -1) @ m["w3"] + m["b3"]
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))

    def _weapon_probabilities(self, windows: "np.ndarray") -> "np.ndarray":
        return self._cnn_probabilities(windows, self._weapon_model)

    def _detect_window_shape(self, frame, width: int, height: int,
                             m, label: str) -> TargetDetection:
        """Colour-invariant sliding-window CNN detector.

        The frame is reduced to grayscale, resized to several working scales
        (the 16x16 level is the whole-frame threat view, the finer scales
        localize a weapon) and scanned with 16x16 windows.  Each window is
        zero-mean / unit-variance normalized before the tiny CNN, so paint
        colour and lighting brightness do not affect the prediction.
        """
        if m is None or frame is None:
            return TargetDetection(frame_width=width, frame_height=height)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        thr = max(float(m["threshold"]),
                  min(0.95, float(self.cfg.target_min_confidence) / 100.0))

        best = None  # (prob, bx, by, bw, bh)
        full_prob = 0.0
        for target_w in (16, 32, 64, 96):
            if target_w == 16:
                target_h = 16
            else:
                scale = float(target_w) / float(max(1, width))
                target_h = max(16, int(round(height * scale)))
            resized = cv2.resize(gray, (target_w, target_h),
                                 interpolation=cv2.INTER_AREA)
            stride = max(2, target_w // 16)
            win_list = []
            coords = []
            for wy in range(0, target_h - 16 + 1, stride):
                for wx in range(0, target_w - 16 + 1, stride):
                    win = resized[wy:wy + 16, wx:wx + 16]
                    std = float(win.std())
                    if std < (1.0 / 255.0):
                        # A flat patch normalizes to all zeros, which the CNN
                        # scores as a target; a blank wall must not fire.
                        continue
                    win = (win - float(win.mean())) / (std + 1e-6)
                    win_list.append(win.reshape(-1))
                    coords.append((wx, wy))
            if not win_list:
                continue
            probs = self._cnn_probabilities(np.asarray(win_list), m)
            idx = int(np.argmax(probs))
            prob = float(probs[idx])
            if target_w == 16:
                full_prob = max(full_prob, float(probs.max()))
            if best is None or prob > best[0]:
                wx, wy = coords[idx]
                sx = float(width) / float(target_w)
                sy = float(height) / float(target_h)
                bx = int(round(wx * sx))
                by = int(round(wy * sy))
                bw = max(1, int(round(16.0 * sx)))
                bh = max(1, int(round(16.0 * sy)))
                bx = max(0, min(width - 1, bx))
                by = max(0, min(height - 1, by))
                bw = max(1, min(width - bx, bw))
                bh = max(1, min(height - by, bh))
                best = (prob, bx, by, bw, bh)

        # The whole-frame view decides whether the scene is a threat; finer
        # scales only localize when that gate passes.
        if best is None or best[0] < thr or full_prob < thr:
            return TargetDetection(frame_width=width, frame_height=height)
        prob, bx, by, bw, bh = best
        cx = bx + bw * 0.5
        cy = by + bh * 0.5
        return TargetDetection(
            found=True,
            err_x=self._norm_error(cx, width),
            err_y=self._norm_error(cy, height),
            bbox=(bx, by, bw, bh),
            area_px=int(bw * bh),
            confidence=float(prob),
            label=label,
            distance_mm=self._estimate_distance(bw, bh),
            frame_width=width,
            frame_height=height,
        )

    def _detect_weapon_shape(self, frame, width: int,
                             height: int) -> TargetDetection:
        """Colour-invariant weapon detector."""
        return self._detect_window_shape(frame, width, height,
                                         self._weapon_model, "weapon")

    def _detect_charge_shape(self, frame, width: int,
                             height: int) -> TargetDetection:
        """Colour-invariant drone-with-payload/charge detector."""
        return self._detect_window_shape(frame, width, height,
                                         self._charge_model, "drone_charge")

    def detect(self, frame) -> TargetDetection:
        if frame is None or cv2 is None or np is None:
            return TargetDetection()
        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return TargetDetection()

        if (getattr(self.cfg, "target_type", None) == TARGET_TYPE_WEAPON_SHAPE
                and self._weapon_model is not None):
            return self._detect_weapon_shape(frame, w, h)
        if (getattr(self.cfg, "target_type", None) == TARGET_TYPE_DRONE_CHARGE
                and self._charge_model is not None):
            return self._detect_charge_shape(frame, w, h)

        if self.mode == "yolo" and self._yolo_active:
            try:
                return self._detect_yolo(frame, w, h)
            except Exception as exc:
                log.warning("YOLO inference failed: %s; falling back to classic", exc)
                return self._detect_classic(frame, w, h)

        if self.cfg.classic_mode == "aruco" or self.cfg.target_type == TARGET_TYPE_ARUCO:
            return self._detect_aruco(frame, w, h)
        return self._detect_classic(frame, w, h)

    # ------------------------------------------------------------------ YOLO
    def _class_matches(self, cls_id: int, name: str) -> bool:
        wanted = self.cfg.yolo_classes
        if not wanted:
            return True
        low_name = (name or "").lower()
        for item in wanted:
            if isinstance(item, int) and item == cls_id:
                return True
            if isinstance(item, str) and item.lower() == low_name:
                return True
        return False

    def _detect_yolo(self, frame, width: int, height: int) -> TargetDetection:
        results = self._yolo_model.predict(
            frame,
            conf=self.cfg.yolo_conf,
            imgsz=self.cfg.yolo_imgsz,
            device=self._yolo_device,
            verbose=False,
        )
        if not results:
            return TargetDetection(frame_width=width, frame_height=height)
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return TargetDetection(frame_width=width, frame_height=height)
        names = getattr(result, "names", {}) or {}

        best = None
        best_conf = -1.0
        for i in range(len(boxes)):
            try:
                conf = float(boxes.conf[i].item())
                cls_id = int(boxes.cls[i].item())
                xyxy = boxes.xyxy[i].tolist()
            except Exception:
                continue
            name = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(cls_id)
            if not self._class_matches(cls_id, name):
                continue
            if conf <= best_conf:
                continue
            x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
            bw = max(1, int(round(x2 - x1)))
            bh = max(1, int(round(y2 - y1)))
            best = (conf, int(round(x1)), int(round(y1)), bw, bh, name)
            best_conf = conf

        if best is None:
            return TargetDetection(frame_width=width, frame_height=height)
        conf, bx, by, bw, bh, name = best
        cx = bx + bw * 0.5
        cy = by + bh * 0.5
        det = TargetDetection(
            found=True,
            err_x=self._norm_error(cx, width),
            err_y=self._norm_error(cy, height),
            bbox=(bx, by, bw, bh),
            area_px=bw * bh,
            confidence=conf,
            label=name,
            distance_mm=self._estimate_distance(bw, bh),
            frame_width=width,
            frame_height=height,
        )
        return det

    # --------------------------------------------------------------- classic
    def _detect_classic(self, frame, width: int, height: int) -> TargetDetection:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if self.cfg.target_type in (TARGET_TYPE_HSV_COLOR, TARGET_TYPE_CNN_FLAG):
            h_min, h_max = self.cfg.h_min, self.cfg.h_max
            if h_min <= h_max:
                mask = cv2.inRange(
                    hsv,
                    np.array([h_min, self.cfg.s_min, self.cfg.v_min], dtype=np.uint8),
                    np.array([h_max, self.cfg.s_max, self.cfg.v_max], dtype=np.uint8),
                )
            else:
                lo = cv2.inRange(
                    hsv,
                    np.array([h_min, self.cfg.s_min, self.cfg.v_min], dtype=np.uint8),
                    np.array([179, self.cfg.s_max, self.cfg.v_max], dtype=np.uint8),
                )
                hi = cv2.inRange(
                    hsv,
                    np.array([0, self.cfg.s_min, self.cfg.v_min], dtype=np.uint8),
                    np.array([h_max, self.cfg.s_max, self.cfg.v_max], dtype=np.uint8),
                )
                mask = cv2.bitwise_or(lo, hi)
        else:
            # CONTRAST_BLOB / THERMAL_LIGHT: brightness range only.
            mask = cv2.inRange(
                hsv,
                np.array([0, 0, self.cfg.v_min], dtype=np.uint8),
                np.array([179, 255, self.cfg.v_max], dtype=np.uint8),
            )

        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = -1.0
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self.cfg.target_min_area_px or area > self.cfg.target_max_area_px:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w <= 1 or h <= 1:
                continue
            fill = area / float(max(1, w * h))
            confidence = min(1.0, max(0.0, 0.35 + 0.65 * fill))
            if confidence * 100.0 < self.cfg.target_min_confidence:
                continue
            score = area * confidence
            if score <= best_score:
                continue
            best_score = score
            best = (x, y, w, h, area, confidence)

        if best is None:
            return TargetDetection(frame_width=width, frame_height=height)
        x, y, w, h, area, confidence = best
        cx = x + w * 0.5
        cy = y + h * 0.5
        return TargetDetection(
            found=True,
            err_x=self._norm_error(cx, width),
            err_y=self._norm_error(cy, height),
            bbox=(int(x), int(y), int(w), int(h)),
            area_px=int(area),
            confidence=float(confidence),
            label="hsv",
            distance_mm=self._estimate_distance(w, h),
            frame_width=width,
            frame_height=height,
        )

    # ---------------------------------------------------------------- ArUco
    def _detect_aruco(self, frame, width: int, height: int) -> TargetDetection:
        if not hasattr(cv2, "aruco"):
            log.warning("OpenCV ArUco module unavailable; using HSV fallback")
            return self._detect_classic(frame, width, height)
        try:
            dictionary_id = getattr(cv2.aruco, self.cfg.aruco_dictionary)
            if hasattr(cv2.aruco, "ArucoDetector"):
                dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
                params = cv2.aruco.DetectorParameters()
                detector = cv2.aruco.ArucoDetector(dictionary, params)
                corners, ids, _ = detector.detectMarkers(frame)
            else:
                dictionary = cv2.aruco.Dictionary_get(dictionary_id)
                corners, ids, _ = cv2.aruco.detectMarkers(frame, dictionary)
        except Exception as exc:
            log.warning("ArUco detection failed: %s; using HSV fallback", exc)
            return self._detect_classic(frame, width, height)

        if ids is None or len(ids) == 0:
            return TargetDetection(frame_width=width, frame_height=height)

        wanted = self.cfg.aruco_marker_id
        best = None
        for idx, marker_id in enumerate(ids.flatten().tolist()):
            if wanted >= 0 and int(marker_id) != wanted:
                continue
            pts = corners[idx][0]
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            x1, x2 = max(0.0, min(xs)), min(float(width - 1), max(xs))
            y1, y2 = max(0.0, min(ys)), min(float(height - 1), max(ys))
            bw = max(1, int(round(x2 - x1)))
            bh = max(1, int(round(y2 - y1)))
            area = float(cv2.contourArea(pts.reshape(-1, 1, 2).astype("float32")))
            if area < self.cfg.target_min_area_px or area > self.cfg.target_max_area_px:
                continue
            if best is None or area > best[4]:
                best = (int(x1), int(y1), bw, bh, area, int(marker_id))

        if best is None:
            return TargetDetection(frame_width=width, frame_height=height)
        bx, by, bw, bh, area, marker_id = best
        cx = bx + bw * 0.5
        cy = by + bh * 0.5
        return TargetDetection(
            found=True,
            err_x=self._norm_error(cx, width),
            err_y=self._norm_error(cy, height),
            bbox=(bx, by, bw, bh),
            area_px=int(area),
            confidence=0.9,
            label=f"aruco:{marker_id}",
            distance_mm=self._estimate_distance(bw, bh),
            frame_width=width,
            frame_height=height,
        )

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _norm_error(coord: float, size: int) -> float:
        half = max(1.0, size * 0.5)
        return max(-1.5, min(1.5, (coord - half) / half))

    def _estimate_distance(self, bbox_w: int, bbox_h: int) -> int:
        if self.mode == "yolo":
            size_mm = float(max(1, self.cfg.target_height_mm))
            pixels = float(max(bbox_w, bbox_h))
        else:
            size_mm = float(self.cfg.target_width_mm or self.cfg.target_height_mm or 100)
            pixels = float(max(bbox_w, bbox_h))
        if pixels <= 1.0 or size_mm <= 0.0:
            return 0
        mm = self.cfg.camera_focal_px * size_mm / pixels
        return int(max(100, min(30000, round(mm))))

    def annotate(self, frame, det: TargetDetection, color=(0, 255, 0)):
        """Draw a lightweight detection overlay in place (returns frame)."""
        if frame is None or cv2 is None:
            return frame
        if det.found:
            x, y, w, h = det.bbox
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cx, cy = det.bbox_center()
            cv2.drawMarker(frame, (int(cx), int(cy)), (0, 0, 255),
                           cv2.MARKER_CROSS, 18, 2)
            label = f"{det.label} {det.confidence * 100:.0f}% {det.distance_mm}mm"
            cv2.putText(frame, label, (x, max(18, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return frame
