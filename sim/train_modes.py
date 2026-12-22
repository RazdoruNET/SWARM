#!/usr/bin/env python3
"""Series training: 5-drone defense in two regimes across different conditions.

Two regimes are trained separately with the Cross-Entropy Method:

* ``guided``     - mothership ONLINE: central planner (scenario guidance)
                   assigns waypoints, the onboard learned defense policy
                   (10-feature linear autopilot) flies the drones;
* ``autonomous`` - mothership UNAVAILABLE, but a combat alert/target exists
                   (dead-hand sortie): :class:`swarm_intellect.SwarmMind`
                   coordinates 5 drones over ESP-NOW (shared contacts,
                   distributed auction, leader, sector patrol) and the
                   onboard policy flies them.

"Different conditions" = six procedural scenes with different attacker counts,
speeds and head-starts (see ``CONDITIONS``).  The policy weights are optimised
on training conditions and model-selected on held-out validation conditions;
the trained weights are saved per regime:

    models/policy_guided.npz
    models/policy_autonomous.npz
    models/modes_guided_history.csv
    models/modes_autonomous_history.csv
    models/modes_training_results.csv   (prior vs trained on every condition)

Usage:
    python train_modes.py --mode guided --generations 4 --population 6
    python train_modes.py --mode autonomous --generations 4 --population 6
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import pybullet as p

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_SHARED = _HERE.parent / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from maze_builder import MazeBuilder
from policy_runtime import combat_weights_in_trust_region
from swarm_intellect import SwarmConfig, SwarmMind
from swarm_radio import SwarmRadio
from train_policy import default_policy_weights
from training_scenario import TrainingScenario
from virtual_drone import VirtualDrone, load_white_flag_classifier

PHYSICS_DT = 0.01
POLICY_SHAPE = (3, 10)

# Six different conditions (scene / attackers / speed / head-start).
CONDITIONS: List[dict] = [
    {"name": "apartment",  "scene": "apartment",   "seed": 11, "mannequins": 5, "speed": 0.70, "headstart": 0.35},
    {"name": "stairwell",  "scene": "stairwell",   "seed": 22, "mannequins": 4, "speed": 0.80, "headstart": 0.30},
    {"name": "entrance",   "scene": "entrance",    "seed": 33, "mannequins": 5, "speed": 0.85, "headstart": 0.35},
    {"name": "outdoor",    "scene": "outdoor",     "seed": 44, "mannequins": 6, "speed": 0.75, "headstart": 0.35},
    {"name": "parking",    "scene": "parking",     "seed": 55, "mannequins": 5, "speed": 0.90, "headstart": 0.30},
    {"name": "labyrinth",  "scene": "labyrinth_1", "seed": 7,  "mannequins": 5, "speed": 0.75, "headstart": 0.35},
]
TRAIN_CONDITIONS = ["apartment", "entrance", "parking"]
VAL_CONDITIONS = ["stairwell", "outdoor", "labyrinth"]

ROW_BOUNDS = [(-12.0, 12.0), (-12.0, 12.0), (-120.0, 120.0)]


def clip_weights(W: np.ndarray) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64).reshape(POLICY_SHAPE).copy()
    for row, (lo, hi) in enumerate(ROW_BOUNDS):
        W[row] = np.clip(W[row], lo, hi)
    return W


def run_episode(mode: str, weights: Optional[np.ndarray], condition: dict,
                swarm_cfg: SwarmConfig, *, duration: float = 8.0,
                drones: int = 5, render_fpv: bool = True) -> Dict[str, float]:
    scene = condition["scene"]
    seed = int(condition["seed"])
    client = p.connect(p.DIRECT)
    try:
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=client)
        p.setTimeStep(PHYSICS_DT, physicsClientId=client)
        p.setPhysicsEngineParameter(
            fixedTimeStep=PHYSICS_DT, numSolverIterations=50, numSubSteps=1,
            physicsClientId=client)
        maze = MazeBuilder(client).build(scene, seed=seed)
        for bid in (maze.wall_ids | maze.obstacle_ids):
            try:
                p.changeDynamics(bid, -1, restitution=0.45,
                                 lateralFriction=0.55, physicsClientId=client)
            except Exception:
                pass
        for bid in maze.floor_ids:
            try:
                p.changeDynamics(bid, -1, restitution=0.15,
                                 lateralFriction=0.7, physicsClientId=client)
            except Exception:
                pass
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
            client, maze, rng=random.Random(seed * 13 + 5),
            count=int(condition["mannequins"]), armed_ratio=1.0,
            mannequin_speed=float(condition["speed"]), surrender_distance=2.0,
            assault=True, assault_headstart=float(condition["headstart"]))
        maze.set_target_position((0.0, 0.0, -10.0))
        spawn = maze.spawn_positions(drones)
        drone_list: List[VirtualDrone] = []
        for i in range(drones):
            d = VirtualDrone(i + 1, client, spawn[i],
                             random_seed=(i + 1) * 7919 + maze.seed)
            d.mission.flags = 0
            if weights is not None:
                d.policy_weights = np.asarray(weights, dtype=np.float64).copy()
            d.force_autonomous(0.0)
            drone_list.append(d)
        drones_map = {d.drone_id: d for d in drone_list}

        mind: Optional[SwarmMind] = None
        radio = SwarmRadio(range_m=8.0)
        if mode == "autonomous":
            # Mothership unavailable, but the combat alert/target is present.
            sc.mothership_online = False
            mind = SwarmMind(maze, sc, list(drones_map.keys()),
                             launch_xy=maze.start_center, config=swarm_cfg)
            for d in drone_list:
                d.force_dead_hand(0.0)

        renderer = p.ER_TINY_RENDERER
        t = 0.0
        next_fpv = 0.0
        while t < duration:
            t += PHYSICS_DT
            sc.update_motion(t, PHYSICS_DT)
            if mode == "guided":
                for d in drone_list:
                    sc.guide_drone(d, t)
            else:
                sc.update_surrender(t, drone_list)
                if mind is not None:
                    mind.update(t, PHYSICS_DT, drones_map, radio)
            for d in drone_list:
                d.step_control(t, PHYSICS_DT, None, (0.0, 0.0, -10.0))
            p.stepSimulation(physicsClientId=client)
            for d in drone_list:
                sc.check_hits(d, t)
                d.update_contacts(maze, t)
            if render_fpv and t >= next_fpv:
                for d in drone_list:
                    if d.training_assess and not d.white_flag.found:
                        frame = d.render_fpv(320, 240, renderer=renderer)
                        if frame is not None:
                            d.process_camera_frame(frame, t)
                            sc.observe_white_flag(d, t)
                            next_fpv = t + 0.2
            if sc.breaches >= 4:
                break

        walls = sum(d.wall_touches for d in drone_list)
        flags_ok = float(sc.white_flag_recognitions)
        reward = (15.0 * sc.intercepted - 25.0 * sc.breaches
                  - 0.3 * walls + 20.0 * flags_ok)
        return {
            "reward": float(reward),
            "intercepted": float(sc.intercepted),
            "breaches": float(sc.breaches),
            "walls": float(walls),
            "flags": flags_ok,
            "time": float(t),
        }
    finally:
        try:
            p.disconnect(physicsClientId=client)
        except Exception:
            pass


def evaluate(mode: str, weights: Optional[np.ndarray], conditions: List[dict],
             swarm_cfg: SwarmConfig, **kwargs) -> Dict[str, float]:
    rs = [run_episode(mode, weights, c, swarm_cfg, **kwargs) for c in conditions]
    keys = ("reward", "intercepted", "breaches", "walls", "flags")
    return {k: sum(r[k] for r in rs) / len(rs) for k in keys}


def cond_by_name(name: str) -> dict:
    for c in CONDITIONS:
        if c["name"] == name:
            return c
    raise KeyError(name)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train 5-drone defense in guided and autonomous modes")
    ap.add_argument("--mode", choices=("guided", "autonomous", "both"), default="both")
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--population", type=int, default=6)
    ap.add_argument("--elites", type=int, default=2)
    ap.add_argument("--episode-seconds", type=float, default=8.0)
    ap.add_argument("--drones", type=int, default=15)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--policy", default=str(_HERE / "models" / "defense_policy.npz"),
                    help="prior policy weights to start from")
    ap.add_argument("--vision-model", default=str(_HERE / "models" / "white_flag_mlp.npz"))
    ap.add_argument("--swarm-model", default=str(_HERE / "models" / "swarm_mind.npz"))
    ap.add_argument("--results", default=str(_HERE / "models" / "modes_training_results.csv"))
    ap.add_argument("--fresh", action="store_true",
                    help="ignore checkpoints/previous session policy and train "
                         "from scratch (default: continue the previous session)")
    return ap.parse_args(argv)


def _load_history(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows: List[dict] = []
    try:
        with open(path, "r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                rows.append(row)
    except Exception:
        return []
    return rows


def _write_history(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_mode(mode: str, args, prior: np.ndarray,
               swarm_cfg: SwarmConfig) -> Tuple[np.ndarray, dict]:
    rng = np.random.RandomState(args.seed + (0 if mode == "guided" else 101))
    ep_kwargs = dict(duration=args.episode_seconds, drones=args.drones)
    train_conds = [cond_by_name(n) for n in TRAIN_CONDITIONS]
    val_conds = [cond_by_name(n) for n in VAL_CONDITIONS]
    out_npz = _HERE / "models" / f"policy_{mode}.npz"
    hist_csv = _HERE / "models" / f"modes_{mode}_history.csv"
    ckpt_path = _HERE / "models" / f"checkpoint_{mode}.npz"
    t0 = time.time()

    print(f"[modes:{mode}] training 5 drones across conditions "
          f"train={TRAIN_CONDITIONS} val={VAL_CONDITIONS}", flush=True)

    # ------------------------------------------------ resume / continue
    default_sigma = np.zeros(POLICY_SHAPE, dtype=np.float64)
    default_sigma[0:2, :] = 1.2
    default_sigma[2, :] = 12.0
    start_gen = 1
    mean = prior.copy()
    sigma = default_sigma.copy()
    best_train = (-1e18, prior.copy(), {})
    history: List[dict] = []
    resumed = False
    prev_weights: Optional[np.ndarray] = None

    if not args.fresh:
        if ckpt_path.exists():
            try:
                data = np.load(str(ckpt_path))
                raw_mean = np.asarray(data["mean"], dtype=np.float64)
                raw_policy = (np.asarray(data["policy_weights"], dtype=np.float64)
                              if "policy_weights" in data.files else raw_mean)
                if (not combat_weights_in_trust_region(raw_mean) or
                        not combat_weights_in_trust_region(raw_policy)):
                    raise ValueError("checkpoint weights outside trust region")
                mean = clip_weights(raw_mean)
                sigma = np.asarray(data["sigma"], dtype=np.float64).reshape(POLICY_SHAPE)
                sigma = np.clip(sigma, 0.15, np.maximum(0.15, default_sigma))
                start_gen = int(data["generation"]) + 1
                best_train = (float(data["best_reward"]),
                              clip_weights(data["best_weights"]), {})
                if "policy_weights" in data.files:
                    prev_weights = clip_weights(data["policy_weights"])
                history = _load_history(hist_csv)
                resumed = True
                print(f"[modes:{mode}] RESUMING checkpoint {ckpt_path.name}: "
                      f"continuing from generation {start_gen} "
                      f"(best_train_reward={best_train[0]:.1f}, "
                      f"history_rows={len(history)})", flush=True)
            except Exception as exc:
                print(f"[modes:{mode}] cannot resume checkpoint ({exc}); "
                      f"falling back to prior", flush=True)
        if prev_weights is None and out_npz.exists():
            # No CEM checkpoint (or no saved policy in it), but a previous
            # session's policy exists: fine-tune from its weights.
            try:
                data = np.load(str(out_npz))
                if not combat_weights_in_trust_region(data["weights"]):
                    raise ValueError("weights outside trust region")
                loaded = clip_weights(data["weights"])
                prev_weights = loaded.copy()
                if not resumed:
                    mean = loaded.copy()
                    sigma = default_sigma * 0.7
                    history = _load_history(hist_csv)
                    start_gen = 1 + len(history)
                    best_train = (-1e18, loaded.copy(), {})
                    resumed = True
                print(f"[modes:{mode}] CONTINUING previous session: fine-tuning "
                      f"{out_npz.name} (history_rows={len(history)} -> "
                      f"generation {start_gen})", flush=True)
            except Exception as exc:
                print(f"[modes:{mode}] cannot continue previous policy ({exc}); "
                      f"training from prior", flush=True)
    if prev_weights is None:
        prev_weights = prior.copy()

    base_val = evaluate(mode, prior, val_conds, swarm_cfg, **ep_kwargs)
    if resumed:
        resume_val = evaluate(mode, mean, val_conds, swarm_cfg, **ep_kwargs)
        print(f"[modes:{mode}] resuming-policy val reward={resume_val['reward']:.1f} "
              f"(int={resume_val['intercepted']:.1f} breach={resume_val['breaches']:.1f} "
              f"flags={resume_val['flags']:.1f})", flush=True)
    else:
        print(f"[modes:{mode}] prior val reward={base_val['reward']:.1f} "
              f"(int={base_val['intercepted']:.1f} breach={base_val['breaches']:.1f} "
              f"flags={base_val['flags']:.1f} walls={base_val['walls']:.1f})", flush=True)

    elites_count = max(1, min(args.elites, args.population))
    for gen in range(start_gen, start_gen + args.generations):
        cond = train_conds[(gen - 1) % len(train_conds)]
        candidates = [clip_weights(mean), prior.copy()]
        while len(candidates) < args.population:
            noise = sigma * rng.randn(*POLICY_SHAPE)
            candidates.append(clip_weights(mean + noise))
        results = []
        for cand in candidates:
            stats = evaluate(mode, cand, [cond], swarm_cfg, **ep_kwargs)
            results.append(stats)
            if stats["reward"] > best_train[0]:
                best_train = (stats["reward"], cand.copy(), stats)
        order = sorted(range(len(candidates)),
                       key=lambda i: results[i]["reward"], reverse=True)
        elite_weights = np.stack([candidates[i] for i in order[:elites_count]],
                                 axis=0)
        mean = clip_weights(elite_weights.mean(axis=0))
        sigma = np.clip(0.7 * elite_weights.std(axis=0) + 0.3 * sigma,
                        0.15, np.maximum(0.15, default_sigma))
        best_stats = results[order[0]]
        mean_reward = sum(r["reward"] for r in results) / max(1, len(results))
        row = {
            "generation": gen,
            "condition": cond["name"],
            "best_reward": round(best_stats["reward"], 2),
            "mean_reward": round(mean_reward, 2),
            "best_intercepted": int(best_stats["intercepted"]),
            "best_breaches": int(best_stats["breaches"]),
            "best_flags": int(best_stats["flags"]),
            "best_walls": int(best_stats["walls"]),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(row)
        print(f"[modes:{mode}] gen {gen} cond={cond['name']} "
              f"best={row['best_reward']:+.1f} mean={row['mean_reward']:+.1f} "
              f"(int={row['best_intercepted']} breach={row['best_breaches']} "
              f"flags={row['best_flags']} walls={row['best_walls']}) "
              f"[{row['elapsed_s']:.0f}s]", flush=True)
        # Crash-safe checkpoint + appended history after every generation so
        # the next launch continues this session instead of starting over.
        try:
            np.savez(str(ckpt_path), mean=mean, sigma=sigma,
                     generation=np.array(gen),
                     best_weights=best_train[1],
                     best_reward=np.array(best_train[0]))
            _write_history(hist_csv, history)
        except Exception as exc:
            print(f"[modes:{mode}] checkpoint save failed: {exc}", flush=True)

    # Model selection on held-out validation conditions.  The previous
    # session's selected policy is always a candidate, so continuation can
    # only improve (or at least keep) the best known policy.
    candidates_to_check = [("previous-session", prev_weights), ("prior", prior),
                           ("search-best", best_train[1]),
                           ("final-mean", mean)]
    best_val = None
    for name, cand in candidates_to_check:
        val = evaluate(mode, cand, val_conds, swarm_cfg, **ep_kwargs)
        print(f"[modes:{mode}] validate {name}: val reward={val['reward']:.1f} "
              f"(int={val['intercepted']:.1f} breach={val['breaches']:.1f} "
              f"flags={val['flags']:.1f} walls={val['walls']:.1f})", flush=True)
        if best_val is None or val["reward"] > best_val[0]:
            best_val = (val["reward"], name, cand.copy(), val)
    assert best_val is not None
    chosen_name, chosen_weights, chosen_val = best_val[1], best_val[2], best_val[3]
    print(f"[modes:{mode}] selected '{chosen_name}' "
          f"(prior val {base_val['reward']:.1f} -> {chosen_val['reward']:.1f})",
          flush=True)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_npz), weights=chosen_weights, mode=mode,
             selected=np.array(chosen_name),
             prior_val_reward=np.array(base_val["reward"]),
             val_reward=np.array(chosen_val["reward"]))
    # Persist the best-ever selected policy in the checkpoint too so the next
    # continuation session starts from / protects it.
    try:
        last_gen = int(history[-1]["generation"]) if history else 0
        np.savez(str(ckpt_path), mean=mean, sigma=sigma,
                 generation=np.array(last_gen),
                 best_weights=best_train[1],
                 best_reward=np.array(best_train[0]),
                 policy_weights=chosen_weights,
                 policy_val_reward=np.array(chosen_val["reward"]))
    except Exception as exc:
        print(f"[modes:{mode}] checkpoint update failed: {exc}", flush=True)
    _write_history(hist_csv, history)
    print(f"[modes:{mode}] saved {out_npz.name}, {hist_csv.name} "
          f"(checkpoint {ckpt_path.name}) in {time.time() - t0:.0f}s", flush=True)
    return chosen_weights, {
        "mode": mode,
        "selected": chosen_name,
        "prior_val_reward": base_val["reward"],
        "val_reward": chosen_val["reward"],
        "prior_val": base_val,
        "trained_val": chosen_val,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.vision_model and Path(args.vision_model).exists():
        if load_white_flag_classifier(args.vision_model):
            print(f"[modes] white-flag MLP loaded: {args.vision_model}", flush=True)
    swarm_cfg = SwarmConfig.load(args.swarm_model)
    prior = default_policy_weights()
    if args.policy and Path(args.policy).exists():
        try:
            w = np.load(args.policy)["weights"]
            if w.shape == POLICY_SHAPE and combat_weights_in_trust_region(w):
                prior = clip_weights(w)
                print(f"[modes] prior policy loaded: {args.policy}", flush=True)
            elif w.shape == POLICY_SHAPE:
                print(f"[modes] prior policy {args.policy} outside trust region; "
                      f"using heuristic prior", flush=True)
        except Exception as exc:
            print(f"[modes] cannot load prior policy ({exc}); heuristic used", flush=True)

    modes = ["guided", "autonomous"] if args.mode == "both" else [args.mode]
    summaries = []
    trained: Dict[str, np.ndarray] = {}
    t0 = time.time()
    for mode in modes:
        weights, summary = train_mode(mode, args, prior, swarm_cfg)
        trained[mode] = weights
        summaries.append(summary)

    # Final results over ALL conditions: prior vs trained for each mode.
    rows = []
    ep_kwargs = dict(duration=args.episode_seconds, drones=args.drones)
    for mode in modes:
        weights = trained[mode]
        for cond in CONDITIONS:
            for stage, w in (("prior", prior), ("trained", weights)):
                stats = run_episode(mode, w, cond, swarm_cfg, **ep_kwargs)
                rows.append({
                    "mode": mode,
                    "condition": cond["name"],
                    "scene": cond["scene"],
                    "mannequins": cond["mannequins"],
                    "mannequin_speed": cond["speed"],
                    "stage": stage,
                    "reward": round(stats["reward"], 2),
                    "intercepted": int(stats["intercepted"]),
                    "breaches": int(stats["breaches"]),
                    "flags": int(stats["flags"]),
                    "walls": int(stats["walls"]),
                })
                print(f"[modes] {mode:10s} cond={cond['name']:10s} "
                      f"stage={stage:8s} reward={stats['reward']:+.1f} "
                      f"(int={stats['intercepted']:.0f} "
                      f"breach={stats['breaches']:.0f} "
                      f"flags={stats['flags']:.0f} walls={stats['walls']:.0f})",
                      flush=True)
    results_path = Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[modes] results saved: {results_path} (total {time.time() - t0:.0f}s)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
