#!/usr/bin/env python3
"""Train a tiny CNN white-flag detector for the ESP32-CAM.

Reuses the synthetic FPV dataset from ``train_vision.collect_dataset`` but
feeds 16x16 grayscale crops instead of the 768-dim RGB vector.  The model is
small enough to run in float on an ESP32-CAM without external ML runtime:

    input   16x16x1 grayscale (0..1)
    conv1   3x3, pad 1, 1 -> 8, ReLU, maxpool 2   -> 8x8x8
    conv2   3x3, pad 1, 8 -> 16, ReLU, maxpool 2  -> 4x4x16
    dense   256 -> 1, sigmoid

Training is pure numpy (im2col via sliding_window_view + manual backprop),
matching the rest of the project's no-framework training scripts.  Weights
are saved to ``models/white_flag_cnn.npz`` and turned into a firmware header
by ``tools/export_cnn_to_firmware.py``.

Usage:
    python train_cnn_vision.py --samples 1200 --epochs 40
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from train_vision import _metrics, collect_dataset  # noqa: E402

CNN_INPUT = 16
CONV1_OUT = 8
CONV2_OUT = 16


# --------------------------------------------------------------- preprocessing
def gray_flag_crop_features(frame_bgr, bbox: Tuple[int, int, int, int],
                            size: int = CNN_INPUT):
    """Crop around a candidate bbox and return 16x16 grayscale (0..1).

    Grayscale uses the same integer weights as ``edge_cnn.cpp``:
    gray = (77*R + 150*G + 29*B) >> 8.  ``frame_bgr`` is OpenCV BGR order.
    """
    try:
        import cv2
    except ImportError:  # pragma: no cover - cv2 is required for dataset gen
        return None
    if frame_bgr is None:
        return None
    H, W = frame_bgr.shape[:2]
    x, y, w, h = bbox
    pad = max(2, int(0.25 * max(w, h)))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    small = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    b = small[..., 0].astype(np.int32)
    g = small[..., 1].astype(np.int32)
    r = small[..., 2].astype(np.int32)
    gray = (77 * r + 150 * g + 29 * b) >> 8
    return (gray.astype(np.float32) / 255.0).reshape(-1)


# ------------------------------------------------------------------ numpy CNN
def _relu(x):
    return np.maximum(x, 0.0)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _conv_forward(x, w, b):
    """x: (N,Cin,H,W), w: (Cout,Cin,3,3), b: (Cout,)."""
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(2, 3))
    out = np.tensordot(win, w, axes=([1, 4, 5], [1, 2, 3]))
    return out.transpose(0, 3, 1, 2) + b[None, :, None, None]


def _conv_backward(x, w, dout):
    """Returns (dx, dw, db) for a 3x3 pad-1 convolution."""
    N, Cin, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(2, 3))
    db = dout.sum(axis=(0, 2, 3))
    dw = np.tensordot(dout, win, axes=([0, 2, 3], [0, 2, 3]))
    dp = np.pad(dout, ((0, 0), (0, 0), (2, 2), (2, 2)))
    dx = np.zeros_like(x)
    for ky in range(3):
        for kx in range(3):
            seg = dp[:, :, 3 - ky:3 - ky + H, 3 - kx:3 - kx + W]
            dx += np.tensordot(seg, w[:, :, ky, kx], axes=([1], [0])
                               ).transpose(0, 3, 1, 2)
    return dx, dw, db


def _pool_forward(x):
    """2x2 max pool; returns (out, argmax_idx)."""
    N, C, H, W = x.shape
    xr = x.reshape(N, C, H // 2, 2, W // 2, 2)
    xr = xr.transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H // 2, W // 2, 4)
    idx = xr.argmax(axis=-1)
    out = np.take_along_axis(xr, idx[..., None], axis=-1).squeeze(-1)
    return out, idx


def _pool_backward(dout, idx, shape):
    N, C, H, W = shape
    h, w = H // 2, W // 2
    dxr = np.zeros((N, C, h, w, 4), dtype=dout.dtype)
    np.put_along_axis(dxr, idx[..., None], dout[..., None], axis=-1)
    dxr = dxr.reshape(N, C, h, w, 2, 2).transpose(0, 1, 2, 4, 3, 5)
    return dxr.reshape(N, C, H, W)


class TinyCnn:
    def __init__(self, seed: int = 0):
        rng = np.random.RandomState(seed)
        self.w1 = rng.randn(CONV1_OUT, 1, 3, 3) * math.sqrt(2.0 / 9.0)
        self.b1 = np.zeros(CONV1_OUT)
        self.w2 = rng.randn(CONV2_OUT, CONV1_OUT, 3, 3) * math.sqrt(
            2.0 / (CONV1_OUT * 9.0))
        self.b2 = np.zeros(CONV2_OUT)
        self.w3 = rng.randn(1, CONV2_OUT * 4 * 4) * math.sqrt(
            2.0 / (CONV2_OUT * 16.0))
        self.b3 = np.zeros(1)

    def params(self):
        return [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]

    def forward(self, x):
        """x: (N,1,16,16) -> probs (N,1), cache."""
        h1 = _relu(_conv_forward(x, self.w1, self.b1))
        p1, idx1 = _pool_forward(h1)
        h2 = _relu(_conv_forward(p1, self.w2, self.b2))
        p2, idx2 = _pool_forward(h2)
        flat = p2.reshape(p2.shape[0], -1)
        logit = flat @ self.w3.T + self.b3
        prob = _sigmoid(logit)
        cache = (x, h1, idx1, p1, h2, idx2, p2, flat, prob)
        return prob, cache

    def backward(self, cache, y):
        x, h1, idx1, p1, h2, idx2, p2, flat, prob = cache
        n = max(1, x.shape[0])
        dlogit = (prob - y) / n
        gw3 = dlogit.T @ flat
        gb3 = dlogit.sum(axis=0)
        dflat = dlogit @ self.w3
        dp2 = dflat.reshape(p2.shape)
        dh2 = _pool_backward(dp2, idx2, h2.shape) * (h2 > 0.0)
        dp1, gw2, gb2 = _conv_backward(p1, self.w2, dh2)
        dh1 = _pool_backward(dp1, idx1, h1.shape) * (h1 > 0.0)
        _, gw1, gb1 = _conv_backward(x, self.w1, dh1)
        return [gw1, gb1, gw2, gb2, gw3, gb3]

    def state_dict(self):
        return {
            "w1": self.w1.astype(np.float32),
            "b1": self.b1.astype(np.float32),
            "w2": self.w2.astype(np.float32),
            "b2": self.b2.astype(np.float32),
            "w3": self.w3.astype(np.float32),
            "b3": self.b3.astype(np.float32),
        }

    def load_state_dict(self, state):
        for key in ("w1", "b1", "w2", "b2", "w3", "b3"):
            setattr(self, key, np.asarray(state[key], dtype=np.float64).copy())


def _augment(xb: np.ndarray, rng: np.random.RandomState,
             brightness: bool = True) -> np.ndarray:
    flip = rng.rand(xb.shape[0]) < 0.5
    xb = xb.copy()
    xb[flip] = xb[flip, :, :, ::-1]
    if brightness:
        scale = rng.uniform(0.85, 1.20, size=(xb.shape[0], 1, 1, 1))
        bias = rng.uniform(-0.06, 0.06, size=(xb.shape[0], 1, 1, 1))
        xb = np.clip(xb * scale + bias, 0.0, 1.0)
    return xb


def train_cnn(xs, ys, *, epochs: int = 40, lr: float = 0.005,
              batch: int = 32, seed: int = 0, augment: bool = True,
              brightness_aug: bool = True, weight_decay: float = 0.0,
              standardize: bool = True,
              init_state: Optional[dict] = None,
              history_path: Optional[Path] = None,
              out_path: Path) -> dict:
    X = np.asarray(xs, dtype=np.float64).reshape(-1, 1, CNN_INPUT, CNN_INPUT)
    Y = np.asarray(ys, dtype=np.float64).reshape(-1, 1)
    rng = np.random.RandomState(seed)
    idx = np.arange(len(Y))
    rng.shuffle(idx)
    n_val = max(16, int(round(0.2 * len(Y))))
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]
    Xtr, Ytr = X[tr_idx], Y[tr_idx]
    Xv, Yv = X[val_idx], Y[val_idx]

    if standardize:
        pix_mean = Xtr.mean(axis=(0, 1), keepdims=True)
        pix_std = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    else:
        pix_mean = np.zeros((1, 1, CNN_INPUT, CNN_INPUT))
        pix_std = np.ones((1, 1, CNN_INPUT, CNN_INPUT))

    def _norm(z):
        return (z - pix_mean) / pix_std

    Xtr_n = _norm(Xtr)
    Xv_n = _norm(Xv)

    model = TinyCnn(seed=seed)
    if init_state is not None:
        model.load_state_dict(init_state)
    params = model.params()
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    history = []
    best = None

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(Ytr))
        n = len(Ytr)
        for start in range(0, n, batch):
            sel = order[start:start + batch]
            xb = Xtr[sel]
            yb = Ytr[sel]
            if augment:
                xb = _augment(xb, rng, brightness_aug)
            xb = _norm(xb)
            prob, cache = model.forward(xb)
            grads = model.backward(cache, yb)
            if weight_decay > 0.0:
                for i in (0, 2, 4):
                    grads[i] = grads[i] + weight_decay * params[i]
            step += 1
            for i, (param, grad) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1.0 - beta1) * grad
                v[i] = beta2 * v[i] + (1.0 - beta2) * (grad * grad)
                mhat = m[i] / (1.0 - beta1 ** step)
                vhat = v[i] / (1.0 - beta2 ** step)
                param -= lr * mhat / (np.sqrt(vhat) + eps)

        def _bce(y, p, n_items):
            e = 1e-9
            return float(-np.mean(y * np.log(p + e) +
                                  (1.0 - y) * np.log(1.0 - p + e)))

        tr_prob, _ = model.forward(Xtr_n)
        val_prob, _ = model.forward(Xv_n)
        tr_loss = _bce(Ytr, tr_prob, len(Ytr))
        val_loss = _bce(Yv, val_prob, len(Yv))
        met = _metrics(Yv, val_prob.reshape(-1), 0.5)
        row = {"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
               "val_acc": met["acc"], "val_f1": met["f1"]}
        history.append(row)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"[cnn] epoch {epoch:3d} train_loss={tr_loss:.4f} "
                  f"val_loss={val_loss:.4f} val_acc={met['acc']:.3f} "
                  f"f1={met['f1']:.3f}", flush=True)
        if best is None or val_loss < best[0]:
            best = (val_loss, model.state_dict())

    model.load_state_dict(best[1])
    val_prob, _ = model.forward(Xv_n)
    val_probs = val_prob.reshape(-1)
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.2, 0.85, 27):
        met = _metrics(Yv, val_probs, float(thr))
        if met["f1"] > best_f1:
            best_f1 = met["f1"]
            best_thr = float(thr)
    final = _metrics(Yv, val_probs, best_thr)
    print(f"[cnn] chosen threshold={best_thr:.2f} "
          f"val acc={final['acc']:.3f} precision={final['precision']:.3f} "
          f"recall={final['recall']:.3f} f1={final['f1']:.3f}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    np.savez(
        str(out_path),
        w1=state["w1"], b1=state["b1"], w2=state["w2"], b2=state["b2"],
        w3=state["w3"], b3=state["b3"],
        mean=pix_mean.reshape(CNN_INPUT, CNN_INPUT).astype(np.float32),
        std=pix_std.reshape(CNN_INPUT, CNN_INPUT).astype(np.float32),
        threshold=np.array(best_thr, dtype=np.float32),
        val_acc=np.array(final["acc"], dtype=np.float32),
        val_f1=np.array(final["f1"], dtype=np.float32),
        crop=np.array(CNN_INPUT, dtype=np.int32),
    )
    if history_path is not None:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(history_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    return {"threshold": best_thr, "metrics": final, "samples": len(Y),
            "positives": int(Y.sum()), "negatives": int(len(Y) - Y.sum())}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train the ESP32-CAM white-flag CNN")
    ap.add_argument("--samples", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--brightness-aug", action="store_true",
                    help="also jitter brightness/contrast during training")
    ap.add_argument("--no-standardize", action="store_true")
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--render-width", type=int, default=320)
    ap.add_argument("--render-height", type=int, default=240)
    ap.add_argument("--out", default=str(_HERE / "models" / "white_flag_cnn.npz"))
    ap.add_argument("--history",
                    default=str(_HERE / "models" / "white_flag_cnn_history.csv"))
    ap.add_argument("--dataset", default=None,
                    help="optional .npz cache: loaded if it exists, else the "
                         "generated dataset is saved there")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    xs = None
    ys = None
    if args.dataset and Path(args.dataset).exists():
        cached = np.load(args.dataset)
        xs = cached["x"]
        ys = cached["y"]
        pos = int(np.sum(ys > 0.5))
        neg = int(len(ys) - pos)
        print(f"[cnn] loaded cached dataset {args.dataset}: {len(xs)} crops, "
              f"positives={pos}, negatives={neg}", flush=True)
    else:
        print(f"[cnn] generating synthetic FPV dataset (target {args.samples} crops) ...",
              flush=True)
        xs, ys, pos, neg = collect_dataset(
            args.samples, args.seed, args.render_width, args.render_height,
            feature_fn=gray_flag_crop_features)
        if args.dataset:
            Path(args.dataset).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.dataset,
                                x=np.asarray(xs, dtype=np.float32),
                                y=np.asarray(ys, dtype=np.float32))
        print(f"[cnn] dataset: {len(xs)} crops, positives={pos}, negatives={neg} "
              f"({time.time() - t0:.1f}s)", flush=True)
    if len(xs) < 80 or pos < 15 or neg < 15:
        print("[cnn] not enough data (need both classes); aborting", file=sys.stderr)
        return 2
    stats = train_cnn(xs, ys, epochs=args.epochs, lr=args.lr,
                      batch=args.batch, seed=args.seed,
                      augment=not args.no_augment,
                      brightness_aug=args.brightness_aug,
                      weight_decay=args.weight_decay,
                      standardize=not args.no_standardize,
                      history_path=Path(args.history),
                      out_path=Path(args.out))
    print(f"[cnn] saved model {args.out} "
          f"(threshold={stats['threshold']:.2f}, acc={stats['metrics']['acc']:.3f}) "
          f"in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
