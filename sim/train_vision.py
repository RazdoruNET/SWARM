#!/usr/bin/env python3
"""Synthetic FPV dataset generation + MLP training for the white-flag detector.

The simulator renders first-person OV2640-like frames from procedurally
generated scenes containing armed / unarmed / surrendered mannequins.  The
white-flag cloth is projected into the image with the exact camera matrices
and visibility-checked with a raycast, which yields ground-truth labels for
every achromatic candidate blob produced by ``white_flag_candidates()``.

A small MLP (numpy, no external ML framework) is trained on the candidate
crops and exported to ``models/white_flag_mlp.npz``.  When the file exists,
``VirtualDrone.detect_white_flag`` scores candidate crops with the learned
model instead of the hand-written HSV heuristic.

Usage:
    python train_vision.py --samples 900 --epochs 30
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

import pybullet as p

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_SHARED = _HERE.parent / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from maze_builder import MazeBuilder
from training_scenario import TrainingScenario
from virtual_drone import (
    WHITE_FLAG_CROP,
    VirtualDrone,
    white_flag_candidates,
    white_flag_crop_features,
)

SCENES = ["apartment", "entrance", "labyrinth_1", "stairwell"]


def project_point(view, proj, pt, width: int, height: int):
    """Project a world point through the FPV camera; None if outside view."""
    V = np.asarray(view, dtype=np.float64).reshape(4, 4).T
    P = np.asarray(proj, dtype=np.float64).reshape(4, 4).T
    clip = P @ V @ np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float64)
    if clip[3] <= 1e-6:
        return None
    ndc = clip[:3] / clip[3]
    if not (-1.0 <= ndc[0] <= 1.0 and -1.0 <= ndc[1] <= 1.0 and
            0.0 <= ndc[2] <= 1.0):
        return None
    x = (ndc[0] * 0.5 + 0.5) * width
    y = (1.0 - (ndc[1] * 0.5 + 0.5)) * height
    return (float(x), float(y))


def _flag_world_points(scenario: TrainingScenario, mq) -> List[Tuple[float, float, float]]:
    pts = []
    for lx, ly in ((0.24, 0.0), (0.0, 0.24)):
        wx, wy = scenario._local_to_world(mq, lx, ly)
        pts.append((wx, wy, 1.52))
    return pts


def collect_dataset(samples: int, seed: int, width: int, height: int,
                    feature_fn=None):
    if feature_fn is None:
        feature_fn = white_flag_crop_features
    rng = random.Random(seed)
    xs: List[np.ndarray] = []
    ys: List[float] = []
    positives = 0
    negatives = 0
    scene_idx = 0
    views_per_scene = 30
    attempts = 0
    while len(xs) < samples and attempts < samples * 6:
        attempts += 1
        scene = SCENES[scene_idx % len(SCENES)]
        scene_idx += 1
        scene_seed = rng.randrange(1, 100000)
        client = p.connect(p.DIRECT)
        try:
            p.setGravity(0.0, 0.0, -9.81, physicsClientId=client)
            p.setTimeStep(0.01, physicsClientId=client)
            maze = MazeBuilder(client).build(scene, seed=scene_seed)
            for bid in (maze.wall_ids | maze.obstacle_ids | maze.floor_ids):
                try:
                    p.setCollisionFilterGroupMask(bid, -1, 1, 5, physicsClientId=client)
                except Exception:
                    pass
            if maze.target_id is not None:
                try:
                    p.setCollisionFilterGroupMask(maze.target_id, -1, 1, 5,
                                                  physicsClientId=client)
                except Exception:
                    pass
            sc = TrainingScenario(
                client, maze, rng=random.Random(scene_seed + 1),
                count=3, armed_ratio=1.0, mannequin_speed=0.0,
                surrender_distance=0.0, assault=True)
            drone = VirtualDrone(1, client, maze.spawn_positions(1)[0],
                                 random_seed=scene_seed)
            drone.force_autonomous(0.0)
            cells = [(r, c) for r in range(maze.rows)
                     for c in range(maze.cols) if (r, c) in sc.reachable_cells]

            for _view in range(views_per_scene):
                if len(xs) >= samples:
                    break
                # First half of the scene views: no white flag anywhere
                # (pure negatives).  Second half: one mannequin surrendered
                # and raises its flag (mostly positives + hard negatives).
                if _view == views_per_scene // 2:
                    sc.surrender_mannequin(rng.choice(sc.mannequins), 0.0,
                                           "dataset")
                surrendered = [m for m in sc.mannequins if m.surrendered]
                if not surrendered or _view < views_per_scene // 2:
                    pool = [m for m in sc.mannequins if not m.surrendered]
                    mq = rng.choice(pool or sc.mannequins)
                elif rng.random() < 0.75:
                    mq = rng.choice(surrendered)
                else:
                    mq = rng.choice(sc.mannequins)

                candidates_cells = list(cells)
                rng.shuffle(candidates_cells)
                frame = None
                placed_cell = None
                for (r, c) in candidates_cells[:16]:
                    cx, cy = maze.cell_center(r, c)
                    d = math.hypot(mq.x - cx, mq.y - cy)
                    if not (1.0 <= d <= 4.5):
                        continue
                    base_yaw = math.atan2(mq.y - cy, mq.x - cx)
                    if rng.random() < 0.7:
                        yaw = base_yaw + rng.uniform(-0.6, 0.6)
                    else:
                        yaw = rng.uniform(-math.pi, math.pi)
                    p.resetBasePositionAndOrientation(
                        drone.body_id, (cx, cy, 0.6),
                        p.getQuaternionFromEuler((0.0, 0.0, yaw)),
                        physicsClientId=client)
                    p.resetBaseVelocity(drone.body_id, (0, 0, 0), (0, 0, 0),
                                        physicsClientId=client)
                    drone._read_pose()
                    frame = drone.render_fpv(width, height,
                                             renderer=p.ER_TINY_RENDERER)
                    if frame is not None:
                        placed_cell = (r, c)
                        break
                if frame is None or placed_cell is None:
                    continue

                # Project ground-truth white-flag cloth points into the image.
                cam_pos, view, proj = drone.fpv_view_proj(width, height)
                proj_pts = []
                for m in sc.mannequins:
                    if not m.surrendered:
                        continue
                    for pt in _flag_world_points(sc, m):
                        pp = project_point(view, proj, pt, width, height)
                        if pp is None:
                            continue
                        dist = math.dist(cam_pos, pt)
                        if dist < 1e-3:
                            continue
                        try:
                            hit = p.rayTestBatch(
                                [cam_pos], [pt], collisionFilterMask=1,
                                physicsClientId=client)[0]
                        except Exception:
                            hit = (-1, -1, 1.0, (0, 0, 0), (0, 0, 0))
                        if hit[0] != -1 and float(hit[2]) < 0.97:
                            continue  # occluded by maze geometry
                        proj_pts.append(pp)

                cands = white_flag_candidates(frame)
                pos_feats = []
                neg_feats = []
                for (fx, fy, fw, fh, area, conf) in cands:
                    bbox = (int(fx), int(fy), int(fw), int(fh))
                    positive = any(
                        (fx - 0.25 * fw) <= px <= (fx + 1.25 * fw) and
                        (fy - 0.25 * fh) <= py <= (fy + 1.25 * fh)
                        for (px, py) in proj_pts)
                    feats = feature_fn(frame, bbox)
                    if feats is None:
                        continue
                    (pos_feats if positive else neg_feats).append(feats)
                # Keep the dataset roughly balanced: at most 3 positives and
                # up to 4 negatives per rendered frame.
                rng.shuffle(pos_feats)
                rng.shuffle(neg_feats)
                for feats in pos_feats[:3]:
                    xs.append(feats)
                    ys.append(1.0)
                    positives += 1
                for feats in neg_feats[:4]:
                    xs.append(feats)
                    ys.append(0.0)
                    negatives += 1
        finally:
            try:
                p.disconnect(physicsClientId=client)
            except Exception:
                pass
    return xs, ys, positives, negatives


# --------------------------------------------------------------- numpy MLP
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _bce(y, p):
    eps = 1e-9
    return float(-np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)))


def _metrics(y_true, probs, threshold):
    y_true = np.asarray(y_true).reshape(-1)
    probs = np.asarray(probs).reshape(-1)
    pred = (probs >= threshold).astype(np.float64)
    tp = float(np.sum((pred == 1) & (y_true == 1)))
    fp = float(np.sum((pred == 1) & (y_true == 0)))
    fn = float(np.sum((pred == 0) & (y_true == 1)))
    tn = float(np.sum((pred == 0) & (y_true == 0)))
    acc = (tp + tn) / max(1.0, tp + tn + fp + fn)
    precision = tp / max(1.0, tp + fp)
    recall = tp / max(1.0, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {"acc": acc, "precision": precision, "recall": recall,
            "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def train_mlp(xs, ys, *, hidden: int = 32, epochs: int = 30,
              lr: float = 0.01, batch: int = 32, seed: int = 0,
              history_path: Optional[Path] = None, out_path: Path) -> dict:
    X = np.asarray(xs, dtype=np.float64)
    Y = np.asarray(ys, dtype=np.float64).reshape(-1, 1)
    rng = np.random.RandomState(seed)
    idx = np.arange(len(Y))
    rng.shuffle(idx)
    n_val = max(8, int(round(0.2 * len(Y))))
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]
    Xtr, Ytr = X[tr_idx], Y[tr_idx]
    Xv, Yv = X[val_idx], Y[val_idx]
    mean = Xtr.mean(axis=0)
    std = Xtr.std(axis=0) + 1e-6
    Xtr_n = (Xtr - mean) / std
    Xv_n = (Xv - mean) / std
    d = Xtr_n.shape[1]

    W1 = rng.randn(d, hidden) * math.sqrt(1.0 / d)
    b1 = np.zeros((1, hidden))
    W2 = rng.randn(hidden, 1) * math.sqrt(1.0 / hidden)
    b2 = np.zeros((1, 1))
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(x) for x in params]
    v = [np.zeros_like(x) for x in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    def forward(Xb):
        h = np.tanh(Xb @ W1 + b1)
        logit = h @ W2 + b2
        return h, _sigmoid(logit)

    history = []
    best = None
    n = Xtr_n.shape[0]
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            sel = order[start:start + batch]
            xb, yb = Xtr_n[sel], Ytr[sel]
            h, out = forward(xb)
            grad_logit = (out - yb) / max(1, len(sel))
            gW2 = h.T @ grad_logit
            gb2 = grad_logit.sum(axis=0, keepdims=True)
            dh = (grad_logit @ W2.T) * (1.0 - h * h)
            gW1 = xb.T @ dh
            gb1 = dh.sum(axis=0, keepdims=True)
            grads = [gW1, gb1, gW2, gb2]
            step += 1
            for i, (param, grad) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1.0 - beta1) * grad
                v[i] = beta2 * v[i] + (1.0 - beta2) * (grad * grad)
                mhat = m[i] / (1.0 - beta1 ** step)
                vhat = v[i] / (1.0 - beta2 ** step)
                param -= lr * mhat / (np.sqrt(vhat) + eps)
        _, tr_out = forward(Xtr_n)
        _, val_out = forward(Xv_n)
        tr_loss = _bce(Ytr, tr_out)
        val_loss = _bce(Yv, val_out)
        met = _metrics(Yv, val_out.reshape(-1), 0.5)
        row = {"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
               "val_acc": met["acc"], "val_f1": met["f1"]}
        history.append(row)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"[vision] epoch {epoch:3d} train_loss={tr_loss:.4f} "
                  f"val_loss={val_loss:.4f} val_acc={met['acc']:.3f} "
                  f"f1={met['f1']:.3f}", flush=True)
        if best is None or val_loss < best[0]:
            best = (val_loss, [p.copy() for p in params])
    # Restore the best validation-loss weights.
    W1, b1, W2, b2 = best[1]
    _, val_out = forward(Xv_n)
    val_probs = val_out.reshape(-1)
    # Choose the decision threshold maximising F1 on the validation split.
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.2, 0.85, 27):
        met = _metrics(Yv, val_probs, float(thr))
        if met["f1"] > best_f1:
            best_f1 = met["f1"]
            best_thr = float(thr)
    final = _metrics(Yv, val_probs, best_thr)
    print(f"[vision] chosen threshold={best_thr:.2f} "
          f"val acc={final['acc']:.3f} precision={final['precision']:.3f} "
          f"recall={final['recall']:.3f} f1={final['f1']:.3f}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_path),
        mean=mean, std=std, w1=W1, b1=b1.reshape(-1), w2=W2.reshape(-1),
        b2=np.array(float(b2.reshape(-1)[0])), threshold=np.array(best_thr),
        crop=np.array(WHITE_FLAG_CROP),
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
    ap = argparse.ArgumentParser(description="Train the white-flag FPV classifier")
    ap.add_argument("--samples", type=int, default=900,
                    help="number of candidate crops in the synthetic dataset")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--render-width", type=int, default=320)
    ap.add_argument("--render-height", type=int, default=240)
    ap.add_argument("--out", default=str(_HERE / "models" / "white_flag_mlp.npz"))
    ap.add_argument("--history", default=str(_HERE / "models" / "vision_training_history.csv"))
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    print(f"[vision] generating synthetic FPV dataset (target {args.samples} crops) ...",
          flush=True)
    xs, ys, pos, neg = collect_dataset(args.samples, args.seed,
                                       args.render_width, args.render_height)
    print(f"[vision] dataset: {len(xs)} crops, positives={pos}, negatives={neg} "
          f"({time.time() - t0:.1f}s)", flush=True)
    if len(xs) < 80 or pos < 15 or neg < 15:
        print("[vision] not enough data (need both classes); aborting", file=sys.stderr)
        return 2
    stats = train_mlp(xs, ys, hidden=args.hidden, epochs=args.epochs,
                      lr=args.lr, batch=args.batch, seed=args.seed,
                      history_path=Path(args.history), out_path=Path(args.out))
    print(f"[vision] saved model {args.out} "
          f"(threshold={stats['threshold']:.2f}, acc={stats['metrics']['acc']:.3f}) "
          f"in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
