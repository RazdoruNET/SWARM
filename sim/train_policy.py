#!/usr/bin/env python3
"""Learning a swarm defense policy in the PyBullet simulator (CEM / ES).

The defense autopilot is a linear feedback policy on 10 onboard features
(target vector, velocity, 5x ToF rays, yaw error, chase flag, bias) that outputs
forward/right velocity commands and yaw rate.  The policy is optimised with
the Cross-Entropy Method on real simulator episodes of the building-assault
scenario (``training_scenario.TrainingScenario`` + ``VirtualDrone``) without
wall-clock pacing:

    reward = 12 * intercepted - 20 * breaches - 0.5 * wall_touches

The search is initialised from the hand-written heuristic controller, so
training starts from a working prior and improves it.  The best weights are
saved to ``models/defense_policy.npz``; ``sim_runner.py`` loads them with
``--policy`` (or automatically when the file exists).

Usage:
    python train_policy.py --generations 4 --population 10 --episode 10
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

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
from virtual_drone import VirtualDrone

PHYSICS_DT = 0.01
POLICY_FEATURES = 10


def default_policy_weights() -> np.ndarray:
    """Heuristic-initialised weights (rows: v_fwd, v_right, yaw_sp)."""
    W = np.zeros((3, POLICY_FEATURES), dtype=np.float64)
    # Forward/back velocity command: PD on the target vector + wall brake.
    W[0, 0] = 8.8      # target_fwd / 4
    W[0, 2] = -1.5     # -kd * v_fwd
    W[0, 4] = -2.0     # brake when the front ToF is blocked
    W[0, 8] = 2.0      # chase flag
    W[0, 9] = 0.2      # bias
    # Lateral velocity command.
    W[1, 1] = 8.8      # target_right / 4
    W[1, 3] = -1.5     # -kd * v_right
    W[1, 9] = 0.0
    # Yaw rate command.
    W[2, 5] = -90.0    # steer to the more open side (side_bias)
    W[2, 6] = 90.0     # yaw error / 60
    W[2, 8] = 20.0     # chase flag
    W[2, 9] = 0.0
    return W


def run_episode(weights: Optional[np.ndarray], seed: int, *,
                scene: str = "testing_arena", duration: float = 10.0,
                drones: int = 3, attackers: int = 4,
                mannequin_speed: float = 0.7) -> Dict[str, float]:
    """Run one fast headless assault episode and return reward + stats."""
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
                p.changeDynamics(bid, -1, restitution=0.45, lateralFriction=0.55,
                                 physicsClientId=client)
            except Exception:
                pass
        for bid in maze.floor_ids:
            try:
                p.changeDynamics(bid, -1, restitution=0.15, lateralFriction=0.7,
                                 physicsClientId=client)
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
            client, maze, rng=random.Random(seed * 17 + 3),
            count=attackers, armed_ratio=1.0, mannequin_speed=mannequin_speed,
            surrender_distance=0.0, assault=True)
        spawn = maze.spawn_positions(drones)
        ds: List[VirtualDrone] = []
        for i in range(drones):
            d = VirtualDrone(i + 1, client, spawn[i],
                             random_seed=(i + 1) * 7919 + maze.seed)
            d.policy_weights = None if weights is None else np.asarray(weights, dtype=np.float64).copy()
            d.force_autonomous(0.0)
            ds.append(d)
        target_pos = (0.0, 0.0, -10.0)
        t = 0.0
        steps = int(duration / PHYSICS_DT)
        for _ in range(steps):
            t += PHYSICS_DT
            sc.update_motion(t, PHYSICS_DT)
            for d in ds:
                sc.guide_drone(d, t)
                d.step_control(t, PHYSICS_DT, None, target_pos)
            p.stepSimulation(physicsClientId=client)
            for d in ds:
                sc.check_hits(d, t)
            for d in ds:
                d.update_contacts(maze, t)
            if sc.breaches >= attackers:
                break
        walls = sum(d.wall_touches for d in ds)
        reward = (12.0 * sc.intercepted - 20.0 * sc.breaches - 0.5 * walls)
        return {
            "reward": float(reward),
            "intercepted": float(sc.intercepted),
            "breaches": float(sc.breaches),
            "walls": float(walls),
            "time": float(t),
        }
    finally:
        try:
            p.disconnect(physicsClientId=client)
        except Exception:
            pass


def evaluate(weights: Optional[np.ndarray], seeds: Sequence[int],
             **kwargs) -> Dict[str, float]:
    rs = [run_episode(weights, s, **kwargs) for s in seeds]
    keys = ("reward", "intercepted", "breaches", "walls")
    return {k: sum(r[k] for r in rs) / len(rs) for k in keys}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train the defense autopilot policy (CEM)")
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--population", type=int, default=8)
    ap.add_argument("--elites", type=int, default=3)
    ap.add_argument("--episode-seconds", type=float, default=13.0)
    ap.add_argument("--scene", default="testing_arena")
    ap.add_argument("--drones", type=int, default=3)
    ap.add_argument("--attackers", type=int, default=4)
    ap.add_argument("--mannequin-speed", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train-seeds", default="1,2")
    ap.add_argument("--val-seeds", default="101,102,103")
    ap.add_argument("--out", default=str(_HERE / "models" / "defense_policy.npz"))
    ap.add_argument("--history", default=str(_HERE / "models" / "policy_training_history.csv"))
    return ap.parse_args(argv)


def _parse_seeds(text: str) -> List[int]:
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out or [1]


def main(argv=None) -> int:
    args = parse_args(argv)
    rng = np.random.RandomState(args.seed)
    train_seeds = _parse_seeds(args.train_seeds)
    val_seeds = _parse_seeds(args.val_seeds)
    ep_kwargs = dict(scene=args.scene, duration=args.episode_seconds,
                     drones=args.drones, attackers=args.attackers,
                     mannequin_speed=args.mannequin_speed)

    base = default_policy_weights()
    print(f"[policy] scene={args.scene} episode={args.episode_seconds}s "
          f"population={args.population} generations={args.generations} "
          f"train_seeds={train_seeds} val_seeds={val_seeds}", flush=True)
    t0 = time.time()
    baseline_train = evaluate(base, train_seeds, **ep_kwargs)
    baseline_val = evaluate(base, val_seeds, **ep_kwargs)
    print(f"[policy] heuristic baseline train={baseline_train['reward']:.1f} "
          f"(int={baseline_train['intercepted']:.1f} "
          f"breach={baseline_train['breaches']:.1f} walls={baseline_train['walls']:.1f}) "
          f"val={baseline_val['reward']:.1f} ({time.time() - t0:.0f}s)", flush=True)

    mean = base.copy()
    sigma = 0.12 * np.abs(base) + 0.15
    elites_count = max(1, min(args.elites, args.population))
    history = []
    best_train = (-1e18, mean.copy(), None)

    for gen in range(1, args.generations + 1):
        # The heuristic-initialised prior is always part of the population so
        # the search cannot drift below the starting controller on the
        # training seeds.
        candidates = [mean.copy(), base.copy()]
        for _ in range(args.population - 2):
            candidates.append(mean + sigma * rng.randn(*mean.shape))
        results = []
        for cand in candidates:
            stats = evaluate(cand, train_seeds, **ep_kwargs)
            results.append(stats)
            if stats["reward"] > best_train[0]:
                best_train = (stats["reward"], cand.copy(), stats)
        order = sorted(range(len(candidates)), key=lambda i: results[i]["reward"],
                       reverse=True)
        elite_idx = order[:elites_count]
        elite_weights = np.stack([candidates[i] for i in elite_idx], axis=0)
        mean = elite_weights.mean(axis=0)
        sigma = np.maximum(0.03, 0.7 * elite_weights.std(axis=0) + 0.3 * sigma)
        best_stats = results[order[0]]
        mean_reward = sum(r["reward"] for r in results) / len(results)
        row = {
            "generation": gen,
            "best_reward": round(best_stats["reward"], 3),
            "mean_reward": round(mean_reward, 3),
            "best_intercepted": int(best_stats["intercepted"]),
            "best_breaches": int(best_stats["breaches"]),
            "best_walls": int(best_stats["walls"]),
            "sigma_mean": round(float(np.mean(sigma)), 3),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(row)
        print(f"[policy] gen {gen}/{args.generations} best={row['best_reward']:+.1f} "
              f"mean={row['mean_reward']:+.1f} "
              f"(int={row['best_intercepted']} breach={row['best_breaches']} "
              f"walls={row['best_walls']}) sigma={row['sigma_mean']:.2f} "
              f"[{row['elapsed_s']:.0f}s]", flush=True)
    # Validate the best candidates found during the search and keep the
    # one with the best reward on the held-out validation seeds.
    candidates_to_check = [
        ("prior", base),
        ("search-best", best_train[1]),
        ("final-mean", mean),
    ]
    best_val = None
    for name, cand in candidates_to_check:
        val = evaluate(cand, val_seeds, **ep_kwargs)
        print(f"[policy] validate {name}: val reward={val['reward']:.1f} "
              f"(int={val['intercepted']:.1f} breach={val['breaches']:.1f} "
              f"walls={val['walls']:.1f})", flush=True)
        if best_val is None or val["reward"] > best_val[0]:
            best_val = (val["reward"], name, cand, val)
    assert best_val is not None
    final_weights = best_val[2]
    final_val = best_val[3]
    print(f"[policy] prior(heuristic-init) val reward={baseline_val['reward']:.1f} -> "
          f"selected '{best_val[1]}' val reward={final_val['reward']:.1f} "
          f"(int={final_val['intercepted']:.1f} breach={final_val['breaches']:.1f} "
          f"walls={final_val['walls']:.1f})", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_path), weights=final_weights,
             baseline_val_reward=np.array(baseline_val["reward"]),
             learned_val_reward=np.array(final_val["reward"]))
    hist_path = Path(args.history)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f"[policy] saved {out_path} and {hist_path} in {time.time() - t0:.0f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
