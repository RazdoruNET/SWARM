"""CEM training of the magnetic detector's runtime decision parameters.

The DSP/tracker internals mirror firmware exactly; this stage trains the
runtime-configurable thresholds (``threshold_db`` and ``alert_min_conf``) for
the onboard and perimeter detectors against detailed synthetic attack runs:

* own-motor RPM harmonics are present on the onboard sensor and masked using
  TelemetryRpmPacket-equivalent motor commands;
* enemy drones approach with fibre-optic / short-range signatures (different
  frequencies, moments and speeds);
* no-source segments measure false-alert cost;
* perimeter posts run the full multi-post frequency association and
  trilateration, scoring localization error as well as detection latency.

The tuned values are saved to ``sim/models/mag_tuned.json`` and consumed by
the solo-PVO / evasion scenarios.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from mag_detector import (
    MagneticSource,
    MagSensorSim,
    PerimeterMagNetwork,
    make_rpm_state,
)

MODELS_DIR = Path(__file__).resolve().parent / "models"
TUNING_PATH = MODELS_DIR / "mag_tuned.json"
BOUNDS = {
    "onboard_threshold_db": (8.0, 22.0),
    "onboard_alert_conf": (18.0, 75.0),
    "perimeter_threshold_db": (8.0, 22.0),
    "perimeter_alert_conf": (18.0, 75.0),
}
PARAM_NAMES = tuple(BOUNDS.keys())
DEFAULTS = (12.0, 35.0, 12.0, 35.0)


def default_tuning() -> Dict[str, Dict[str, float]]:
    return {
        "onboard": {"threshold_db": DEFAULTS[0],
                    "alert_min_conf": DEFAULTS[1]},
        "perimeter": {"threshold_db": DEFAULTS[2],
                      "alert_min_conf": DEFAULTS[3]},
    }


def load_tuning(path: Path = TUNING_PATH) -> Dict[str, Dict[str, float]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        out = default_tuning()
        for variant in ("onboard", "perimeter"):
            sec = data.get(variant) or {}
            if "threshold_db" in sec:
                out[variant]["threshold_db"] = float(sec["threshold_db"])
            if "alert_min_conf" in sec:
                out[variant]["alert_min_conf"] = float(sec["alert_min_conf"])
        return out
    except Exception:
        return default_tuning()


def save_tuning(tuning: Dict[str, Dict[str, float]],
                extra: Optional[dict] = None,
                path: Path = TUNING_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "onboard": {k: float(v) for k, v in tuning["onboard"].items()},
        "perimeter": {k: float(v) for k, v in tuning["perimeter"].items()},
    }
    if extra:
        data["metrics"] = extra
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _clip_params(v: Sequence[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=float).copy()
    for i, name in enumerate(PARAM_NAMES):
        lo, hi = BOUNDS[name]
        arr[i] = min(hi, max(lo, arr[i]))
    return arr


def evaluate_tuning(params: Sequence[float], seed: int = 31) -> Dict[str, float]:
    thr_on, conf_on, thr_pe, conf_pe = [float(x) for x in params]
    rng = np.random.default_rng(seed)

    # ------------------------------------------------ onboard detector runs
    on_scores = []
    for rep in range(2):
        sim = MagSensorSim("onboard", seed=seed * 13 + rep * 7 + 1,
                           threshold_db=thr_on, alert_min_conf=conf_on)
        # Own motors spin around hover (~500 +/- 40) => RPM telemetry active.
        base_rpm = random.Random(seed + rep).randint(470, 560)
        noise_dt = 0.04
        alert_noise = 0
        for k in range(45):  # 1.8 s noise-only baseline
            rpm = make_rpm_state([base_rpm, base_rpm, base_rpm, base_rpm])
            tr = sim.update(noise_dt, (k + 1) * noise_dt, [], rpm)
            if tr.alert:
                alert_noise += 1
        # Attack run: target approaches from 9.5 m to 0.8 m over 2.8 s.
        freq = 2140.0 if rep == 0 else 2710.0
        moment = 0.62 if rep == 0 else 1.0
        first_alert_t = None
        alert_count = 0
        min_range = None
        steps = 70
        t = 0.0
        for k in range(steps):
            t += 0.04
            frac = (k + 1) / steps
            dist = 9.5 * (1.0 - frac) + 0.8 * frac
            src = [MagneticSource("e", dist, 0.1, 0.0, freq, moment)]
            rpm = make_rpm_state([base_rpm, base_rpm, base_rpm, base_rpm])
            tr = sim.update(0.04, t + 1.8, src, rpm)
            if tr.alert:
                alert_count += 1
                if first_alert_t is None:
                    first_alert_t = t
                    min_range = dist
        if first_alert_t is None:
            detection = 0.0
            latency_pen = 4.0
        else:
            detection = 1.0
            latency_pen = min(2.5, first_alert_t)
        false_pen = 0.25 * alert_noise
        on_scores.append(3.5 * detection - 0.55 * latency_pen - 0.02 * alert_count
                         - false_pen)
    onboard_score = float(np.mean(on_scores))

    # ----------------------------------------------- perimeter network runs
    pe_scores = []
    nodes = [(-4.0, 0.0, 1.2), (4.0, 0.0, 1.2),
             (0.0, 4.0, 1.2), (0.0, -4.0, 1.2)]
    for rep in range(2):
        net = PerimeterMagNetwork(nodes, seed=seed * 17 + rep * 5 + 2,
                                  threshold_db=thr_pe,
                                  alert_min_conf=conf_pe)
        # Noise-only segment.
        dummy = []
        false_fix = 0
        for k in range(20):
            fx = net.update(0.08, (k + 1) * 0.08, [])
            if fx.valid:
                false_fix += 1
        # Approach from 18 m to 4 m.
        freq = 2140.0 if rep == 0 else 2710.0
        moment = 0.62 if rep == 0 else 1.0
        fixes = 0
        good = 0
        err_sum = 0.0
        first_fix_t = None
        t = 0.0
        steps = 46
        for k in range(steps):
            t += 0.08
            frac = (k + 1) / steps
            dist = 18.0 * (1.0 - frac) + 4.0 * frac
            angle = 0.4 + 0.11 * k
            sx = math.cos(angle) * dist
            sy = math.sin(angle) * dist
            src = [MagneticSource("e", sx, sy, 1.2, freq, moment)]
            fxs = net.update_all(0.08, t + 1.6, src)
            for fx in fxs:
                fixes += 1
                if first_fix_t is None:
                    first_fix_t = t
                err = math.hypot(fx.x - sx, fx.y - sy)
                err_sum += err
                if err <= 2.5:
                    good += 1
        if fixes == 0:
            detection = 0.0
            accuracy = 0.0
            latency_pen = 4.0
        else:
            detection = 1.0
            accuracy = good / fixes
            latency_pen = min(3.0, first_fix_t or 3.0)
        mean_err = (err_sum / fixes) if fixes else 8.0
        pe_scores.append(4.0 * detection + 2.0 * accuracy
                         - 0.45 * latency_pen - 0.20 * mean_err
                         - 0.25 * false_fix)
    perimeter_score = float(np.mean(pe_scores))
    total = onboard_score + perimeter_score
    return {
        "reward": float(total),
        "onboard_score": onboard_score,
        "perimeter_score": perimeter_score,
    }


def train_mag_generation(ckpt: Optional[dict], *, gen: int = 1,
                         population: int = 6, elites: int = 2,
                         seed: int = 31,
                         tuning_path: Optional[Path] = None) -> dict:
    if ckpt is None:
        mean = np.asarray(DEFAULTS, dtype=float)
        sigma = np.asarray([3.0, 12.0, 3.0, 12.0], dtype=float)
        best_reward = -1e18
        best = mean.copy()
        policy = mean.copy()
        policy_reward = -1e18
    else:
        mean = _clip_params(ckpt["mean"])
        sigma = np.asarray(ckpt["sigma"], dtype=float)
        best_reward = float(ckpt["best_reward"])
        best = _clip_params(ckpt["best_weights"])
        policy = _clip_params(ckpt.get("policy_weights", mean))
        policy_reward = float(ckpt.get("policy_val_reward", -1e18))
    rng = np.random.RandomState((seed * 97 + gen * 53) % (2 ** 31 - 1))
    candidates = [_clip_params(mean)]
    if np.max(np.abs(policy - mean)) > 1e-9:
        candidates.append(_clip_params(policy))
    while len(candidates) < max(2, population):
        candidates.append(_clip_params(mean + sigma * rng.randn(4)))
    results = []
    t0 = time.time()
    for i, cand in enumerate(candidates):
        res = evaluate_tuning(cand, seed=seed + gen * 11 + i * 3)
        results.append(res)
    order = sorted(range(len(candidates)),
                   key=lambda i: results[i]["reward"], reverse=True)
    ec = max(1, min(elites, len(candidates)))
    elite_w = np.stack([candidates[i] for i in order[:ec]], axis=0)
    new_mean = _clip_params(elite_w.mean(axis=0))
    new_sigma = np.maximum(0.6, elite_w.std(axis=0) + 0.55 * sigma)
    best_stats = results[order[0]]
    if best_stats["reward"] > best_reward:
        best_reward = best_stats["reward"]
        best = candidates[order[0]].copy()
    # Validate the elite mean against the current policy on a held-out seed.
    val_new = evaluate_tuning(new_mean, seed=seed + 900 + gen * 7)
    val_cur = evaluate_tuning(policy, seed=seed + 900 + gen * 7)
    accepted = val_new["reward"] >= val_cur["reward"]
    if accepted:
        policy = new_mean.copy()
        policy_reward = float(val_new["reward"])
    tuning = {
        "onboard": {
            "threshold_db": float(policy[0]),
            "alert_min_conf": float(policy[1]),
        },
        "perimeter": {
            "threshold_db": float(policy[2]),
            "alert_min_conf": float(policy[3]),
        },
    }
    metrics = {
        "generation": gen,
        "train_best": best_stats["reward"],
        "train_mean": float(np.mean([r["reward"] for r in results])),
        "val_candidate": val_new["reward"],
        "val_current": val_cur["reward"],
        "accepted": bool(accepted),
        "onboard_score": best_stats["onboard_score"],
        "perimeter_score": best_stats["perimeter_score"],
    }
    save_tuning(tuning, metrics,
                path=Path(tuning_path) if tuning_path else TUNING_PATH)
    wall_s = time.time() - t0
    return {
        "generation": gen,
        "mean": new_mean,
        "sigma": new_sigma,
        "best_reward": best_reward,
        "best_weights": best,
        "policy_weights": policy,
        "policy_val_reward": policy_reward,
        "tuning": tuning,
        "metrics": metrics,
        "wall_s": wall_s,
    }
