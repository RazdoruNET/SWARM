#!/usr/bin/env python3
"""Train a colour-invariant weapon-silhouette CNN for the SWARM vision server.

The detector must recognise a weapon regardless of its paint/lighting colour.
We therefore convert every 16x16 sliding-window crop to grayscale and
per-crop normalize it (zero mean, unit variance) before classification, so
hue/saturation/brightness do not matter.  The tiny CNN has the same topology
as the ESP32-CAM white-flag model (``train_cnn_vision.TinyCnn``), which keeps
inference cheap on the server as well.

Synthetic positives are rendered from several weapon silhouettes (pistol,
revolver, rifle, SMG, knife) painted in random colours on random backgrounds,
then downscaled to 16x16 to mimic sliding windows on a QVGA FPV frame.

Usage:
    python train_weapon_cnn.py --samples 3000 --epochs 30
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from train_cnn_vision import (  # noqa: E402
    TinyCnn,
    _conv_forward,
    _pool_forward,
    _relu,
    _sigmoid,
    train_cnn,
)

CNN_INPUT = 16
WINDOW_SCENE = 64  # render at 64x64, downsample to 16x16

# Weapon silhouettes in a 100x70 coordinate box.  A few distinct profiles are
# enough for the tiny 16x16 classifier to learn "weapon-shaped object".
_TEMPLATES: List[List[Tuple[float, float]]] = [
    # pistol: slide + grip
    [(4, 20), (70, 12), (78, 24), (44, 28), (42, 64), (26, 64), (26, 34), (4, 32)],
    # revolver: barrel + cylinder + grip
    [(8, 24), (74, 20), (80, 30), (54, 34), (56, 44), (64, 46), (58, 64),
     (42, 62), (42, 44), (30, 44), (28, 62), (12, 60)],
    # rifle: long stock, receiver, magazine
    [(2, 28), (98, 22), (99, 30), (64, 33), (62, 46), (52, 46), (50, 34),
     (34, 36), (30, 44), (14, 46), (10, 34), (2, 34)],
    # SMG: compact body, magazine, stock
    [(8, 26), (70, 22), (84, 30), (86, 40), (72, 42), (66, 58), (54, 58),
     (54, 44), (28, 46), (24, 62), (12, 62), (12, 40), (8, 38)],
    # knife: blade + handle
    [(18, 30), (94, 24), (96, 30), (24, 38), (18, 46), (10, 42)],
]


def _weapon_polygon(template: List[Tuple[float, float]], rng: random.Random,
                    width_px: float, height_px: float):
    pts = np.asarray(template, dtype=np.float64)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    w = max(1e-6, x1 - x0)
    h = max(1e-6, y1 - y0)
    scale = min(width_px / w, height_px / h)
    centered = (pts - [(x0 + x1) * 0.5, (y0 + y1) * 0.5]) * scale
    if rng.random() < 0.5:
        centered[:, 0] *= -1.0  # mirror
    angle = rng.uniform(-45.0, 45.0)
    ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
    return centered @ rot.T


def _render_scene(rng: random.Random, with_weapon: bool) -> np.ndarray:
    size = WINDOW_SCENE
    bgr = np.zeros((size, size, 3), dtype=np.uint8)
    base = np.array([rng.randrange(256) for _ in range(3)], dtype=np.float32)
    bgr[:] = base

    # Low-frequency gradient / blotches approximate walls, floor and shadows.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size - 1)
    grad_amp = rng.uniform(-45.0, 45.0)
    gx = rng.uniform(-1.0, 1.0)
    gy = rng.uniform(-1.0, 1.0)
    grad = grad_amp * (gx * (xx - 0.5) + gy * (yy - 0.5))
    bgr = np.clip(bgr.astype(np.float32) + grad[..., None], 0, 255).astype(np.uint8)

    for _ in range(rng.randrange(0, 4)):
        color = [rng.randrange(256) for _ in range(3)]
        x0, y0 = rng.randrange(size), rng.randrange(size)
        x1 = min(size, x0 + rng.randrange(4, 40))
        y1 = min(size, y0 + rng.randrange(4, 40))
        cv2.rectangle(bgr, (x0, y0), (x1, y1), color, -1)

    if with_weapon:
        template = rng.choice(_TEMPLATES)
        width_px = rng.uniform(16.0, 52.0)
        height_px = rng.uniform(10.0, 34.0)
        pts = _weapon_polygon(template, rng, width_px, height_px)
        cx = rng.uniform(0.25, 0.75) * size
        cy = rng.uniform(0.25, 0.75) * size
        pts = pts + np.array([cx, cy])
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
        # Random paint colour.  Enforce a minimum grayscale contrast against
        # the local background so the shape is still visible in grayscale.
        color = [rng.randrange(256) for _ in range(3)]
        gray_bg = (77 * base[2] + 150 * base[1] + 29 * base[0]) / 256.0
        gray_fg = (77 * color[2] + 150 * color[1] + 29 * color[0]) / 256.0
        if abs(gray_fg - gray_bg) < 30.0:
            delta = 75.0 if gray_fg < gray_bg else -75.0
            color = [int(np.clip(c + delta, 0, 255)) for c in color]
        bgr[mask > 0] = color

    # Camera-like degradation: slight blur + sensor noise.
    if rng.random() < 0.8:
        k = rng.choice([3, 3, 5])
        bgr = cv2.GaussianBlur(bgr, (k, k), 0)
    noise = rng.uniform(0.0, 10.0)
    if noise > 0.0:
        bgr = np.clip(bgr + np.random.RandomState(rng.randrange(1 << 30))
                      .normal(0.0, noise, bgr.shape), 0, 255)
    return bgr.astype(np.uint8)


def weapon_window_features(window_bgr: np.ndarray) -> np.ndarray:
    """16x16 BGR patch -> normalized grayscale vector (colour invariant)."""
    b = window_bgr[..., 0].astype(np.float32)
    g = window_bgr[..., 1].astype(np.float32)
    r = window_bgr[..., 2].astype(np.float32)
    gray = (77.0 * r + 150.0 * g + 29.0 * b) / 256.0 / 255.0
    gray = (gray - float(gray.mean())) / (float(gray.std()) + 1e-6)
    return gray.reshape(-1).astype(np.float32)


def _render_negative_texture(rng: random.Random) -> np.ndarray:
    """Hard negatives: noise, stripes, glare, wires and head silhouettes."""
    size = WINDOW_SCENE
    rs = np.random.RandomState(rng.randrange(1 << 30))
    kind = rng.randrange(8)
    if kind == 0:  # raw camera/sensor noise
        return rs.randint(0, 256, (size, size, 3), dtype=np.uint8)
    if kind == 1:  # smooth low-frequency noise
        coarse = rs.randint(0, 256, (8, 8, 3), dtype=np.uint8)
        return cv2.resize(coarse, (size, size), interpolation=cv2.INTER_LINEAR)
    if kind == 2:  # stripes / slats
        img = np.zeros((size, size, 3), dtype=np.uint8)
        period = rng.randrange(2, 9)
        color_a = [rng.randrange(256) for _ in range(3)]
        color_b = [rng.randrange(256) for _ in range(3)]
        for i in range(0, size, period * 2):
            img[i:i + period, :] = color_a
            img[i + period:i + 2 * period, :] = color_b
        return img
    if kind in (4, 5):
        # Specular glare: bright gaussian blobs on a darker background.
        base = rng.randrange(15, 110)
        img = np.full((size, size, 3), base, dtype=np.uint8)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        for _ in range(rng.randrange(1, 4)):
            cx = rng.uniform(4, size - 4)
            cy = rng.uniform(4, size - 4)
            sigma = rng.uniform(1.6, 5.0)
            amp = rng.uniform(130.0, 255.0 - base)
            blob = amp * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) /
                                  (2.0 * sigma * sigma)))
            tone = rng.randrange(-6, 7)
            added = np.clip(img.astype(np.float32) + blob[..., None] +
                            np.array([0, tone, -tone]), 0, 255).astype(np.uint8)
            img = added
        if kind == 5:  # lens-flare streak across the highlight
            ang = rng.uniform(0, math.pi)
            cx, cy = size // 2, size // 2
            dx, dy = math.cos(ang), math.sin(ang)
            p1 = (int(cx - dx * size), int(cy - dy * size))
            p2 = (int(cx + dx * size), int(cy + dy * size))
            cv2.line(img, p1, p2, (230, 230, 230), rng.randrange(1, 3))
        return cv2.GaussianBlur(img, (3, 3), 0)
    if kind == 6:
        # Wire / cable in front of the lens: thin lines over textured bg.
        img = rs.randint(30, 190, (size, size, 3), dtype=np.uint8)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        for _ in range(rng.randrange(1, 4)):
            x0, y0 = rng.randrange(size), rng.randrange(size)
            x1, y1 = rng.randrange(size), rng.randrange(size)
            gray = rng.randrange(8, 245)
            thick = rng.randrange(1, 4)
            cv2.line(img, (x0, y0), (x1, y1), (gray, gray, gray), thick)
        return img
    if kind == 7:
        # Human head/shoulder silhouette, often with a forehead glare spot.
        bg = rng.randrange(30, 200)
        img = np.full((size, size, 3), bg, dtype=np.uint8)
        skin = int(np.clip(bg + rng.randrange(-90, 90), 0, 255))
        cx = rng.uniform(size * 0.3, size * 0.7)
        cy = rng.uniform(size * 0.3, size * 0.55)
        rx = rng.uniform(6, 12)
        ry = rng.uniform(8, 15)
        cv2.ellipse(img, (int(cx), int(cy)), (int(rx), int(ry)),
                    rng.uniform(-20, 20), 0, 360, (skin,) * 3, -1)
        shoulder_y = int(cy + ry * rng.uniform(0.8, 1.3))
        cv2.rectangle(img, (int(cx - rx * 2.2), shoulder_y),
                      (int(cx + rx * 2.2), size),
                      (rng.randrange(256),) * 3, -1)
        if rng.random() < 0.6:
            hl = (int(cx + rng.uniform(-rx * 0.4, rx * 0.4)),
                  int(cy - ry * rng.uniform(0.2, 0.6)))
            cv2.circle(img, hl, rng.randrange(2, 5), (250, 250, 250), -1)
        return cv2.GaussianBlur(img, (3, 3), 0)
    # random blobs / bars / circles
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:] = [rng.randrange(256) for _ in range(3)]
    for _ in range(rng.randrange(2, 7)):
        color = [rng.randrange(256) for _ in range(3)]
        if rng.random() < 0.5:
            x0, y0 = rng.randrange(size), rng.randrange(size)
            x1 = min(size, x0 + rng.randrange(3, 45))
            y1 = min(size, y0 + rng.randrange(3, 45))
            cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
        else:
            cv2.circle(img, (rng.randrange(size), rng.randrange(size)),
                       rng.randrange(3, 20), color, -1)
    return img


def _render_full_frame_scene(rng: random.Random) -> np.ndarray:
    """Wide scene matching the CAM/server whole-frame 16x16 threat level."""
    width, height = 320, 240
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (rng.randrange(40, 180), rng.randrange(60, 200),
              rng.randrange(40, 160))
    if rng.random() < 0.5:
        for _ in range(rng.randrange(1, 5)):
            x0, y0 = rng.randrange(width), rng.randrange(height)
            x1 = min(width, x0 + rng.randrange(20, 160))
            y1 = min(height, y0 + rng.randrange(10, 100))
            color = (rng.randrange(256), rng.randrange(256),
                     rng.randrange(256))
            cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (7, 7), 0)
    template = rng.choice(_TEMPLATES)
    pts = _weapon_polygon(template, rng,
                          width * rng.uniform(0.10, 0.34),
                          height * rng.uniform(0.10, 0.30))
    cx = width * rng.uniform(0.28, 0.72)
    cy = height * rng.uniform(0.30, 0.72)
    pts = pts + np.array([cx, cy])
    color = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
    cv2.fillPoly(img, [np.round(pts).astype(np.int32)], color)
    return cv2.GaussianBlur(img, (3, 3), 0)


def make_sample(rng: random.Random, positive: bool) -> np.ndarray:
    if positive and rng.random() < 0.5:
        scene = _render_full_frame_scene(rng)
    elif not positive and rng.random() < 0.6:
        scene = _render_negative_texture(rng)
    else:
        scene = _render_scene(rng, with_weapon=positive)
    small = cv2.resize(scene, (CNN_INPUT, CNN_INPUT),
                       interpolation=cv2.INTER_AREA)
    if float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).std()) < 1.0:
        return make_sample(rng, positive)
    return weapon_window_features(small)


def collect_weapon_dataset(samples: int, seed: int,
                           positive_ratio: float = 0.5):
    rng = random.Random(seed)
    xs: List[np.ndarray] = []
    ys: List[float] = []
    positives = 0
    negatives = 0
    n_pos = int(round(samples * positive_ratio))
    for i in range(samples):
        positive = i < n_pos
        xs.append(make_sample(rng, positive))
        ys.append(1.0 if positive else 0.0)
        if positive:
            positives += 1
        else:
            negatives += 1
    return xs, ys, positives, negatives


# ----------------------------------------------------- live feedback loader
def _parse_label(raw: str) -> Optional[float]:
    value = str(raw or "").strip().lower()
    if value in ("weapon", "armed", "positive", "pos", "1", "true", "yes"):
        return 1.0
    if value in ("negative", "background", "unarmed", "empty", "0", "false", "no"):
        return 0.0
    return None


# Firmware CAM weapon scan scales (edge_cv.cpp kWeaponLevels): 16x16 window
# over 16x16/32x24/64x48/96x72 frames with stride /4.  The 16x16 level is the
# whole-frame threat view; training uses the same scales and strides so the
# classifier sees realistic deployment crops.
WEAPON_SCAN_WIDTHS = (16, 32, 64, 96)


def _read_bgr(path: Path) -> Optional[np.ndarray]:
    frame = cv2.imread(str(path))
    if frame is not None:
        return frame
    try:  # AVIF/WebP fallback through Pillow when OpenCV lacks a codec.
        from PIL import Image
        arr = np.asarray(Image.open(path).convert("RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _frame_window_candidates(frame: np.ndarray):
    """Firmware-aligned 16x16 sliding windows from one full frame.

    Returns ``(features, meta)`` where meta rows are
    ``(cx_norm, cy_norm, contrast, edge, window_width_norm)`` in normalized
    frame coordinates.  The first scale (16x16) is the whole-frame threat view.
    """
    if frame is None or frame.ndim != 3:
        return np.zeros((0, CNN_INPUT * CNN_INPUT), dtype=np.float32), []
    h, w = frame.shape[:2]
    feats: List[np.ndarray] = []
    meta: List[Tuple[float, float, float, float, float]] = []
    for tw in WEAPON_SCAN_WIDTHS:
        stride = max(2, tw // 4)
        scale = float(tw) / float(max(1, w))
        # The 16-wide level is one whole-frame view (matching firmware).
        th = 16 if tw == 16 else max(16, int(round(h * scale)))
        resized = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        for y in range(0, th - 16 + 1, stride):
            for x in range(0, tw - 16 + 1, stride):
                patch = resized[y:y + 16, x:x + 16]
                gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                raw_std = float(gray.std())
                if raw_std < 1.0:
                    # Matches the inference guard against flat walls/glare.
                    continue
                feats.append(weapon_window_features(patch))
                edge = float(cv2.Laplacian(gray, cv2.CV_32F).var())
                meta.append(((x + 8.0) / float(tw),
                             (y + 8.0) / float(th),
                             min(1.0, raw_std / 80.0),
                             min(1.0, edge / 2500.0),
                             16.0 / float(tw)))
    if not feats:
        return np.zeros((0, CNN_INPUT * CNN_INPUT), dtype=np.float32), []
    return np.asarray(feats, dtype=np.float32), meta


def _frame_probs(frame: np.ndarray, state):
    if state is None or frame is None:
        return None
    feats, _meta = _frame_window_candidates(frame)
    if len(feats) == 0:
        return None
    return _window_probabilities(feats, state)


def _window_probabilities(feats, state) -> np.ndarray:
    """Score candidate windows with an existing TinyCnn weight dict."""
    x = np.asarray(feats, dtype=np.float64).reshape(-1, 1, CNN_INPUT, CNN_INPUT)
    w1 = np.asarray(state["w1"], dtype=np.float64)
    b1 = np.asarray(state["b1"], dtype=np.float64)
    w2 = np.asarray(state["w2"], dtype=np.float64)
    b2 = np.asarray(state["b2"], dtype=np.float64)
    w3 = np.asarray(state["w3"], dtype=np.float64).reshape(-1)
    b3 = float(np.asarray(state["b3"], dtype=np.float64).reshape(-1)[0])
    h1 = _pool_forward(_relu(_conv_forward(x, w1, b1)))[0]
    h2 = _pool_forward(_relu(_conv_forward(h1, w2, b2)))[0]
    logit = h2.reshape(h2.shape[0], -1) @ w3 + b3
    return _sigmoid(logit).reshape(-1)


def _select_frame_windows(frame: np.ndarray, label: float,
                          rng: random.Random, localizer_state=None,
                          bbox: Optional[Tuple[float, float, float, float]] = None,
                          max_pos: int = 9, max_neg: int = 6,
                          full_frame_only: bool = False
                          ) -> Tuple[List[np.ndarray], List[float]]:
    """Extract labels from a full photo/frame using deployment-aligned windows.

    With ``full_frame_only`` the 16x16 whole-frame scale is used for real
    photos and live feedback.  This matches the CAM/server whole-frame threat
    assessment level and avoids conflicting weak labels on body/background
    crops.  Otherwise the sliding-window weak-label path is retained.
    """
    feats, meta = _frame_window_candidates(frame)
    if len(feats) == 0:
        return [], []
    if full_frame_only:
        full = [i for i, m in enumerate(meta) if m[4] >= 0.98]
        return [feats[i] for i in full], [float(label)] * len(full)
    probs = (_window_probabilities(feats, localizer_state)
             if localizer_state is not None else None)
    n = len(feats)
    full_idx = [i for i, m in enumerate(meta) if m[4] >= 0.98]
    # Normalized spatial prior: armed subjects are usually framed near centre.
    center_score = np.asarray([
        math.exp(-(((m[0] - 0.5) / 0.48) ** 2 + ((m[1] - 0.5) / 0.55) ** 2))
        for m in meta], dtype=np.float64)
    contrast_score = np.asarray([m[2] for m in meta], dtype=np.float64)
    edge_score = np.asarray([m[3] for m in meta], dtype=np.float64)
    if probs is not None:
        score = (0.48 * probs + 0.22 * center_score +
                 0.16 * contrast_score + 0.14 * edge_score)
    else:
        score = (0.44 * center_score + 0.28 * contrast_score +
                 0.28 * edge_score)

    xs: List[np.ndarray] = []
    ys: List[float] = []
    taken: List[int] = []

    if label > 0.5:
        if bbox is not None:
            bx, by, bw, bh = bbox
            h, w = frame.shape[:2]
            bw_n = bw / float(max(1, w))
            bh_n = bh / float(max(1, h))
            bcx = (bx + bw * 0.5) / float(max(1, w))
            bcy = (by + bh * 0.5) / float(max(1, h))
            # Prefer window centres inside the annotated weapon box; allow a
            # small margin so firmware grid alignment still yields overlaps.
            margin = max(0.05, 0.18 * max(bw_n, bh_n))
            near = [i for i, m in enumerate(meta)
                    if abs(m[0] - bcx) <= bw_n * 0.5 + margin and
                    abs(m[1] - bcy) <= bh_n * 0.5 + margin]
            if not near:
                nearest = sorted(range(len(meta)),
                                 key=lambda i: math.hypot(meta[i][0] - bcx,
                                                          meta[i][1] - bcy))
                near = nearest[:max(3, max_pos // 2)]
            near.sort(key=lambda i: (
                math.hypot(meta[i][0] - bcx, meta[i][1] - bcy) * 0.55 -
                float(score[i]) * 0.45))
            taken = near[:max_pos]
        else:
            order = list(np.argsort(-score))
            # Up to two well-separated clusters (multiple people in frame).
            seeds: List[Tuple[float, float]] = []
            for idx in order:
                cx, cy = meta[idx][0], meta[idx][1]
                if any(math.hypot(cx - sx, cy - sy) < 0.26 for sx, sy in seeds):
                    continue
                seeds.append((cx, cy))
                cluster = [j for j in order
                           if math.hypot(meta[j][0] - cx, meta[j][1] - cy) <= 0.22]
                for j in cluster:
                    if j not in taken:
                        taken.append(int(j))
                    if len(taken) >= max_pos:
                        break
                if len(taken) >= max_pos or len(seeds) >= 2:
                    break
        # The whole-frame view carries scene/person context (armed vs civilian).
        for fi in full_idx:
            if fi not in taken:
                taken.append(fi)
        if not taken:
            taken = [int(np.argmax(score))]
        taken = taken[:max_pos + len(full_idx)]
        xs.extend(feats[taken])
        ys.extend([1.0] * len(taken))
        # Background windows far from the selected person/weapon clusters.
        rest = [i for i in range(n) if i not in set(taken)]
        far = [i for i in rest
               if min(math.hypot(meta[i][0] - meta[j][0],
                                 meta[i][1] - meta[j][1]) for j in taken) >= 0.24]
        pool = far if len(far) >= max_neg else rest
        if probs is not None and pool:
            pool.sort(key=lambda i: float(probs[i]))
        else:
            pool.sort(key=lambda i: float(score[i]))
        neg_take = pool[:max_neg]
        if neg_take:
            xs.extend(feats[neg_take])
            ys.extend([0.0] * len(neg_take))
        return xs, ys

    # Negative frame: hard negatives where the localizer currently fires plus
    # a few random background samples across the frame.
    order = list(np.argsort(-probs)) if probs is not None else list(range(n))
    hard = order[:max_neg]
    for fi in full_idx:
        if fi not in hard:
            hard.append(fi)
    rest = [i for i in range(n) if i not in set(hard)]
    rng.shuffle(rest)
    take = hard + rest[:max(1, max_neg // 2)]
    take = take[:max_neg + 3 + len(full_idx)]
    xs.extend(feats[take])
    ys.extend([0.0] * len(take))
    return xs, ys


def load_feedback_dataset(feedback_dir, rng: random.Random,
                          localizer_state=None, max_per_label: int = 0):
    """Turn labeled full-frame captures into firmware-aligned training windows."""
    root = Path(feedback_dir)
    labels_path = root / "labels.csv"
    xs: List[np.ndarray] = []
    ys: List[float] = []
    if not labels_path.exists():
        return xs, ys, 0, 0
    with open(labels_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    parsed = []
    for row in rows:
        label = _parse_label(row.get("label", ""))
        if label is None:
            continue
        rel = row.get("path", "")
        path = Path(rel)
        if not path.is_absolute():
            path = root / rel
        bbox = None
        try:
            bw = int(float(row.get("bbox_w") or 0))
            bh = int(float(row.get("bbox_h") or 0))
            if bw > 1 and bh > 1:
                bbox = (float(row.get("bbox_x") or 0),
                        float(row.get("bbox_y") or 0), float(bw), float(bh))
        except (TypeError, ValueError):
            bbox = None
        parsed.append((label, path, bbox))
    if max_per_label and max_per_label > 0:
        kept = []
        for label in (1.0, 0.0):
            subset = [x for x in parsed if x[0] == label]
            if len(subset) > max_per_label:
                rng.shuffle(subset)
                subset = subset[:max_per_label]
            kept.extend(subset)
        parsed = kept
    for label, path, bbox in parsed:
        frame = _read_bgr(path)
        if frame is None:
            continue
        fx, fy = _select_frame_windows(frame, label, rng,
                                       localizer_state=localizer_state,
                                       bbox=bbox, full_frame_only=True)
        fxf, fyf = _select_frame_windows(frame[:, ::-1], label, rng,
                                         full_frame_only=True)
        xs.extend(fx)
        ys.extend(fy)
        xs.extend(fxf)
        ys.extend(fyf)
    pos = int(sum(1 for y in ys if y > 0.5))
    return xs, ys, pos, len(ys) - pos


def _frame_training_windows(frame: np.ndarray, label: float,
                           rng: random.Random, probs=None,
                           localizer_state=None):
    """Compatibility wrapper for older callers/tests."""
    xs, ys = _select_frame_windows(frame, label, rng,
                                   localizer_state=localizer_state)
    return xs, ys


def load_image_folder_dataset(root, rng: random.Random,
                              localizer_state=None, max_images: int = 0,
                              flat_label: float = 1.0,
                              repeat: int = 1):
    """Train on photos of armed people (flat folder or weapon/ + negative/).

    Layout accepted::

        <root>/*.jpg|png|webp|avif          flat folder of armed-person photos
        <root>/weapon/*.jpg ...             positives
        <root>/negative/*.jpg ...           unarmed people / interiors / glare

    Each real photo contributes its whole-frame 16x16 view, matching the CAM
    and server whole-frame threat level.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        return [], [], 0, 0
    positive_names = ("weapon", "weapons", "armed", "positive", "threat", "threats")
    negative_names = ("negative", "negatives", "unarmed", "civilian", "background")
    pos_dirs = [root_path / n for n in positive_names if (root_path / n).is_dir()]
    neg_dirs = [root_path / n for n in negative_names if (root_path / n).is_dir()]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".avif"}
    flat_files = [p for p in sorted(root_path.iterdir())
                  if p.is_file() and p.suffix.lower() in exts]
    entries = []
    for folder in pos_dirs:
        entries.append((1.0, [p for p in sorted(folder.iterdir())
                              if p.is_file() and p.suffix.lower() in exts]))
    for folder in neg_dirs:
        entries.append((0.0, [p for p in sorted(folder.iterdir())
                              if p.is_file() and p.suffix.lower() in exts]))
    if flat_files:
        entries.append((float(flat_label), flat_files))
    xs: List[np.ndarray] = []
    ys: List[float] = []
    for label, files in entries:
        if max_images and max_images > 0 and len(files) > max_images:
            rng.shuffle(files)
            files = files[:max_images]
        for path in files:
            frame = _read_bgr(path)
            if frame is None:
                continue
            fx, fy = _select_frame_windows(frame, label, rng,
                                           localizer_state=localizer_state,
                                           full_frame_only=True)
            fxf, fyf = _select_frame_windows(frame[:, ::-1], label, rng,
                                             full_frame_only=True)
            for _ in range(max(1, int(repeat))):
                xs.extend(fx)
                ys.extend(fy)
                xs.extend(fxf)
                ys.extend(fyf)
    pos = int(sum(1 for y in ys if y > 0.5))
    return xs, ys, pos, len(ys) - pos


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train colour-invariant weapon-silhouette CNN")
    ap.add_argument("--samples", type=int, default=3000,
                    help="synthetic windows (0 = feedback only)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=4321)
    ap.add_argument("--out", default=str(_HERE / "models" / "weapon_cnn.npz"))
    ap.add_argument("--history",
                    default=str(_HERE / "models" / "weapon_cnn_history.csv"))
    ap.add_argument("--feedback-dir",
                    default=str(_HERE / "models" / "weapon_feedback"),
                    help="directory with labels.csv + images/ from the web console")
    ap.add_argument("--no-feedback", action="store_true",
                    help="ignore live feedback captures")
    ap.add_argument("--feedback-repeat", type=int, default=2,
                    help="oversampling factor for real feedback windows")
    ap.add_argument("--init-model", default=None,
                    help="existing .npz to fine-tune from (e.g. models/weapon_cnn.npz)")
    ap.add_argument("--dataset-dir", default=None,
                    help="folder with weapon/ and negative/ subfolders, or a flat "
                         "folder of armed-person photos (weak positives)")
    ap.add_argument("--negative-dir", action="append", default=[],
                    help="flat folder(s) of non-threat/surrendering/unarmed photos "
                         "(hard negatives, e.g. raised hands / dropped weapon)")
    ap.add_argument("--dataset-repeat", type=int, default=1,
                    help="oversampling factor for --dataset-dir photos")
    ap.add_argument("--negative-repeat", type=int, default=1,
                    help="oversampling factor for --negative-dir photos")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the trained decision threshold")
    ap.add_argument("--feedback-max-per-label", type=int, default=0,
                    help="limit live feedback frames per class (0 = all)")
    ap.add_argument("--dataset-max-images", type=int, default=0,
                    help="limit images per dataset class (0 = all)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    rng = random.Random(args.seed)
    xs: List[np.ndarray] = []
    ys: List[float] = []
    pos = neg = 0
    init_state = None
    if args.init_model:
        try:
            data = np.load(args.init_model)
            init_state = {k: np.asarray(data[k]) for k in
                          ("w1", "b1", "w2", "b2", "w3", "b3")}
            print(f"[weapon] fine-tuning from {args.init_model}", flush=True)
        except Exception as exc:
            print(f"[weapon] cannot load init model {args.init_model}: {exc}",
                  file=sys.stderr)
            return 2
    if args.samples > 0:
        print(f"[weapon] generating {args.samples} synthetic colour-random windows ...",
              flush=True)
        sxs, sys_, pos, neg = collect_weapon_dataset(args.samples, args.seed)
        xs.extend(sxs)
        ys.extend(sys_)
    if not args.no_feedback:
        fxs, fys, fpos, fneg = load_feedback_dataset(
            args.feedback_dir, rng, localizer_state=init_state,
            max_per_label=args.feedback_max_per_label)
        if fxs:
            repeat = max(1, int(args.feedback_repeat))
            xs.extend(fxs * repeat)
            ys.extend(fys * repeat)
            pos += fpos * repeat
            neg += fneg * repeat
            print(f"[weapon] live feedback: {len(fxs)} windows "
                  f"(+{fpos} weapon / +{fneg} negative) x{repeat} "
                  f"from {args.feedback_dir}", flush=True)
        else:
            print(f"[weapon] no live feedback in {args.feedback_dir} yet", flush=True)
    if args.dataset_dir:
        dxs, dys, dpos, dneg = load_image_folder_dataset(
            args.dataset_dir, rng, localizer_state=init_state,
            max_images=args.dataset_max_images,
            repeat=args.dataset_repeat)
        if dxs:
            xs.extend(dxs)
            ys.extend(dys)
            pos += dpos
            neg += dneg
            print(f"[weapon] image folders: {len(dxs)} windows "
                  f"(+{dpos} weapon / +{dneg} negative) from {args.dataset_dir}",
                  flush=True)
        else:
            print(f"[weapon] no images found in {args.dataset_dir} "
                  f"(expected flat photos or weapon/ + negative/ folders)", flush=True)
    for neg_dir in (args.negative_dir or []):
        nxs, nys, npos, nneg = load_image_folder_dataset(
            neg_dir, rng, localizer_state=init_state,
            max_images=args.dataset_max_images, flat_label=0.0,
            repeat=args.negative_repeat)
        if nxs:
            xs.extend(nxs)
            ys.extend(nys)
            pos += npos
            neg += nneg
            print(f"[weapon] negative photos: {len(nxs)} windows "
                  f"(+{npos} weapon / +{nneg} negative) from {neg_dir}",
                  flush=True)
        else:
            print(f"[weapon] no images found in {neg_dir} "
                  f"(expected non-threat photo folder)", flush=True)
    print(f"[weapon] dataset: {len(xs)} windows, positives={pos}, negatives={neg} "
          f"({time.time() - t0:.1f}s)", flush=True)
    if pos < 8 or neg < 8:
        print("[weapon] need both classes; collect feedback and retry",
              file=sys.stderr)
        return 2
    stats = train_cnn(
        xs, ys, epochs=args.epochs, lr=args.lr, batch=args.batch,
        seed=args.seed, augment=True, brightness_aug=False,
        weight_decay=1e-3, standardize=False, init_state=init_state,
        history_path=Path(args.history), out_path=Path(args.out))
    if args.threshold is not None:
        thr = float(min(0.95, max(0.05, args.threshold)))
        data = dict(np.load(args.out))
        data["threshold"] = np.array(thr, dtype=np.float32)
        np.savez(args.out, **data)
        stats["threshold"] = thr
    print(f"[weapon] saved model {args.out} "
          f"(threshold={stats['threshold']:.2f}, "
          f"acc={stats['metrics']['acc']:.3f}, f1={stats['metrics']['f1']:.3f}) "
          f"in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
