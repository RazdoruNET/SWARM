#!/usr/bin/env python3
"""Train a colour-invariant "drone with payload/charge" CNN for SWARM.

The target is an armed multirotor silhouette: airframe + arms + rotors with a
suspended payload/charge body underneath.  Every 16x16 sliding-window crop is
converted to grayscale and normalized per crop (zero mean, unit variance), so
paint colour, sky/wall colour and lighting brightness do not affect the
prediction.  The tiny CNN has the same topology as the white-flag and weapon
models (``train_cnn_vision.TinyCnn``) and is exported to int8 firmware tables by
``tools/export_cnn_to_firmware.py --kind charge``.

Synthetic positives are rendered with OpenCV primitives (quad/hex frames,
rotated arms, rotor discs, tether and box/cylinder/sphere charge bodies),
downscaled to 16x16 to mimic sliding windows on a QVGA FPV frame.  Negatives
cover camera noise, glare, wires, people, weapons, background-only scenes and
hard negatives (a drone without payload, or a payload without a drone).

Usage:
    python3 sim/train_charge_cnn.py --samples 2400 --epochs 30
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from train_cnn_vision import (  # noqa: E402
    TinyCnn,  # noqa: F401  (re-exported for tests/consistency)
    train_cnn,
)
from train_weapon_cnn import (  # noqa: E402
    _render_negative_texture,
    _render_scene,
)

CNN_INPUT = 16
WINDOW_SCENE = 64  # render at 64x64, downsample to 16x16


def _gray_luma(bgr: Tuple[int, int, int]) -> float:
    b, g, r = bgr
    return (77.0 * r + 150.0 * g + 29.0 * b) / 256.0


def _contrast_colour(rng: random.Random, base_bgr: Tuple[int, int, int],
                     delta: float = 65.0) -> Tuple[int, int, int]:
    color = [rng.randrange(256) for _ in range(3)]
    gray_bg = _gray_luma((int(base_bgr[0]), int(base_bgr[1]), int(base_bgr[2])))
    gray_fg = _gray_luma((color[0], color[1], color[2]))
    if abs(gray_fg - gray_bg) < 30.0:
        shift = delta if gray_fg < gray_bg else -delta
        color = [int(np.clip(c + shift, 0, 255)) for c in color]
    return (color[0], color[1], color[2])


def _rotate(points: np.ndarray, angle: float) -> np.ndarray:
    ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return points @ np.array([[ca, -sa], [sa, ca]], dtype=np.float64).T


def _draw_charge(img: np.ndarray, cx: float, cy: float, size: float,
                 color: Tuple[int, int, int], rng: random.Random) -> None:
    """Draw a suspended payload/charge body (box, cylinder or sphere)."""
    kind = rng.randrange(3)
    half = max(2.0, size * 0.5)
    if kind == 0:  # box / satchel
        p0 = (int(round(cx - half * 0.85)), int(round(cy - half)))
        p1 = (int(round(cx + half * 0.85)), int(round(cy + half)))
        cv2.rectangle(img, p0, p1, color, -1)
        cv2.line(img, (p0[0], int(round(cy))), (p1[0], int(round(cy))),
                 color, max(1, int(round(half * 0.35))))
    elif kind == 1:  # cylinder / canister
        p0 = (int(round(cx - half * 0.65)), int(round(cy - half)))
        p1 = (int(round(cx + half * 0.65)), int(round(cy + half)))
        cv2.rectangle(img, p0, p1, color, -1)
        cv2.ellipse(img, (int(round(cx)), p1[1]),
                    (max(2, int(round(half * 0.65))), max(1, int(round(half * 0.3)))),
                    0, 0, 360, color, -1)
    else:  # sphere / bundled charge
        radius = max(2, int(round(half)))
        cv2.circle(img, (int(round(cx)), int(round(cy))), radius, color, -1)


def _draw_drone(img: np.ndarray, rng: random.Random, with_payload: bool) -> None:
    """Draw an armed (or unarmed) multirotor silhouette onto a BGR scene."""
    size = img.shape[0]
    base = tuple(int(v) for v in img[min(size - 1, int(size * 0.1)),
                                     min(size - 1, int(size * 0.1))])
    body_color = _contrast_colour(rng, base, 70.0)
    # Keep the payload visually distinct from the airframe but contrasted with
    # the background: one is darker, the other lighter where possible.
    pay_delta = -55.0 if _gray_luma(body_color) < _gray_luma(base) else 55.0
    payload_color = _contrast_colour(rng, base, pay_delta)
    if abs(_gray_luma(payload_color) - _gray_luma(body_color)) < 25.0:
        payload_color = _contrast_colour(
            rng, base, 55.0 if _gray_luma(body_color) < _gray_luma(base) else -55.0)

    span = rng.uniform(28.0, 54.0)
    cx = rng.uniform(0.30, 0.70) * size
    cy = rng.uniform(0.28, 0.58) * size
    angle = rng.uniform(-28.0, 28.0)
    mirror = -1.0 if rng.random() < 0.5 else 1.0
    thick = max(1, int(round(span / 16.0)))

    arm_len = span * 0.46
    rotor_r = max(2, int(round(span * 0.14)))
    if rng.random() < 0.15:  # hexacopter
        arm_angles = [-150.0, -90.0, -30.0, 30.0, 90.0, 150.0]
    elif rng.random() < 0.5:  # X layout
        arm_angles = [-135.0, -45.0, 45.0, 135.0]
    else:  # + layout
        arm_angles = [0.0, 90.0, 180.0, 270.0]

    for a in arm_angles:
        rad = math.radians(a + angle)
        ax = cx + math.cos(rad) * arm_len * mirror
        ay = cy + math.sin(rad) * arm_len * 0.62
        cv2.line(img, (int(round(cx)), int(round(cy))),
                 (int(round(ax)), int(round(ay))), body_color, thick)
        # Rotor disc: thin hub plus a filled ellipse for the propeller blur.
        cv2.ellipse(img, (int(round(ax)), int(round(ay))),
                    (rotor_r, max(2, int(round(rotor_r * 0.55)))),
                    a + angle, 0, 360, body_color, -1)

    # Central airframe body.
    bw = max(2.0, span * 0.20)
    bh = max(2.0, span * 0.11)
    body_pts = np.array([[-bw, -bh], [bw, -bh], [bw, bh], [-bw, bh]],
                        dtype=np.float64)
    body_pts = _rotate(body_pts, angle) + np.array([cx, cy])
    cv2.fillPoly(img, [np.round(body_pts).astype(np.int32)], body_color)

    if not with_payload:
        return
    payload_size = max(4.0, span * rng.uniform(0.20, 0.30))
    drop = span * rng.uniform(0.28, 0.45)
    px = cx + math.sin(math.radians(angle)) * drop * 0.25
    py = cy + drop
    cv2.line(img, (int(round(cx)), int(round(cy))),
             (int(round(px)), int(round(py))), body_color, max(1, thick - 1))
    _draw_charge(img, px, py, payload_size, payload_color, rng)


def _render_drone_scene(rng: random.Random, with_payload: bool) -> np.ndarray:
    scene = _render_scene(rng, with_weapon=False)
    _draw_drone(scene, rng, with_payload)
    if rng.random() < 0.8:
        k = rng.choice([3, 3, 5])
        scene = cv2.GaussianBlur(scene, (k, k), 0)
    noise = rng.uniform(0.0, 10.0)
    if noise > 0.0:
        scene = np.clip(scene + np.random.RandomState(rng.randrange(1 << 30))
                        .normal(0.0, noise, scene.shape), 0, 255)
    return scene.astype(np.uint8)


def _render_payload_only(rng: random.Random) -> np.ndarray:
    scene = _render_scene(rng, with_weapon=False)
    base = tuple(int(v) for v in scene[4, 4])
    color = _contrast_colour(rng, base, 65.0)
    size = rng.uniform(14.0, 34.0)
    _draw_charge(scene, rng.uniform(0.35, 0.65) * WINDOW_SCENE,
                 rng.uniform(0.35, 0.65) * WINDOW_SCENE, size, color, rng)
    if rng.random() < 0.7:
        scene = cv2.GaussianBlur(scene, (3, 3), 0)
    return scene.astype(np.uint8)


def charge_window_features(window_bgr: np.ndarray) -> np.ndarray:
    """16x16 BGR patch -> normalized grayscale vector (colour invariant)."""
    b = window_bgr[..., 0].astype(np.float32)
    g = window_bgr[..., 1].astype(np.float32)
    r = window_bgr[..., 2].astype(np.float32)
    gray = (77.0 * r + 150.0 * g + 29.0 * b) / 256.0 / 255.0
    gray = (gray - float(gray.mean())) / (float(gray.std()) + 1e-6)
    return gray.reshape(-1).astype(np.float32)


def make_sample(rng: random.Random, positive: bool) -> np.ndarray:
    if positive:
        scene = _render_drone_scene(rng, with_payload=True)
    else:
        roll = rng.random()
        if roll < 0.42:
            scene = _render_negative_texture(rng)
        elif roll < 0.62:
            scene = _render_scene(rng, with_weapon=False)
        elif roll < 0.78:
            scene = _render_drone_scene(rng, with_payload=False)
        elif roll < 0.90:
            scene = _render_payload_only(rng)
        else:
            scene = _render_scene(rng, with_weapon=True)
    small = cv2.resize(scene, (CNN_INPUT, CNN_INPUT),
                       interpolation=cv2.INTER_AREA)
    return charge_window_features(small)


def collect_charge_dataset(samples: int, seed: int,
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


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Train colour-invariant drone-with-charge CNN")
    ap.add_argument("--samples", type=int, default=2400)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=5150)
    ap.add_argument("--out", default=str(_HERE / "models" / "charge_cnn.npz"))
    ap.add_argument("--history", default="",
                    help="optional CSV path for per-epoch metrics")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    print(f"[charge] generating {args.samples} synthetic windows ...",
          flush=True)
    xs, ys, pos, neg = collect_charge_dataset(args.samples, args.seed)
    print(f"[charge] dataset: {len(xs)} windows, positives={pos}, "
          f"negatives={neg} ({time.time() - t0:.1f}s)", flush=True)
    if pos < 8 or neg < 8:
        print("[charge] need both classes; aborting", file=sys.stderr)
        return 2
    history = Path(args.history) if args.history else None
    stats = train_cnn(
        xs, ys, epochs=args.epochs, lr=args.lr, batch=args.batch,
        seed=args.seed, augment=True, brightness_aug=False,
        weight_decay=1e-3, standardize=False,
        history_path=history, out_path=Path(args.out))
    print(f"[charge] saved model {args.out} "
          f"(threshold={stats['threshold']:.2f}, "
          f"acc={stats['metrics']['acc']:.3f}, "
          f"f1={stats['metrics']['f1']:.3f}) in {time.time() - t0:.1f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
