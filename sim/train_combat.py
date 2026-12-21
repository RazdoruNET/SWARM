#!/usr/bin/env python3
"""Full combat training: guided assault -> dead-hand autonomous swarm defense.

Each episode runs the building-assault scenario across procedural scenes:

* phase 1 (``--switch-seconds``): the "mothership" (central planner / server)
  guides the swarm, as in normal combat;
* phase 2: the mothership goes OFFLINE (dead hand triggered).  The swarm must
  continue the sortie using only onboard sensors + ESP-NOW consensus
  (:class:`swarm_intellect.SwarmMind`): shared contacts, distributed target
  auction, leader election, sector combat air patrol, white-flag assessment.

The swarm-intellect parameters (sensor range, auction weights, latency,
hysteresis, RTB battery threshold) are optimised with the Cross-Entropy Method
on real headless simulator episodes with the trained white-flag MLP active:

    combat_reward = 15*intercepted - 25*breaches - 0.3*wall_touches
                    + 20*white_flags_recognized

The best configuration on held-out validation seeds is saved to
``models/swarm_mind.npz`` (auto-loaded by ``sim_runner.py``) and the whole
learning curve to ``models/combat_training_history.csv``.

Usage:
    python train_combat.py --generations 4 --population 6 --episode-seconds 12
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

import numpy as np

import pybullet as p

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_SHARED = _HERE.parent / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from maze_builder import MazeBuilder
from swarm_intellect import SwarmConfig, SwarmMind
from swarm_radio import SwarmRadio
from training_scenario import TrainingScenario
from virtual_drone import (
    VirtualDrone,
    load_white_flag_classifier,
)

PHYSICS_DT = 0.01
SCENES = ["apartment", "stairwell", "entrance", "outdoor", "parking", "labyrinth_1"]

# Vector encoding of the SwarmConfig for CEM: [sensor_range, cost_w,
# urgency_w, hysteresis, critical_battery_kv].
PARAM_BOUNDS = [
    (2.0, 6.0),      # sensor_range_m
    (0.3, 2.5),      # cost_w
    (0.0, 2.0),      # urgency_w
    (0.0, 4.0),      # hysteresis
    (6.80, 7.60),    # critical/last-pass battery (kV)
]


def config_to_vec(cfg: SwarmConfig) -> np.ndarray:
    return np.array([
        cfg.sensor_range_m, cfg.cost_w, cfg.urgency_w, cfg.hysteresis,
        cfg.rtb_battery_mv / 1000.0,
    ], dtype=np.float64)


def vec_to_config(vec: np.ndarray, base: Optional[SwarmConfig] = None) -> SwarmConfig:
    cfg = SwarmConfig(**(base.to_dict() if base else {}))
    vals = []
    for v, (lo, hi) in zip(vec, PARAM_BOUNDS):
        vals.append(float(min(hi, max(lo, v))))
    cfg.sensor_range_m = vals[0]
    cfg.cost_w = vals[1]
    cfg.urgency_w = vals[2]
    cfg.hysteresis = vals[3]
    cfg.rtb_battery_mv = vals[4] * 1000.0
    return cfg


def run_combat_episode(cfg: SwarmConfig, policy_weights: Optional[np.ndarray],
                       seed: int, *, duration: float = 12.0,
                       switch_seconds: float = 4.0,
                       mannequins: int = 5, drones: int = 3,
                       mannequin_speed: float = 0.7) -> Dict[str, float]:
    scene = SCENES[seed % len(SCENES)]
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
            client, maze, rng=random.Random(seed * 31 + 7),
            count=mannequins, armed_ratio=1.0, mannequin_speed=mannequin_speed,
            surrender_distance=2.0, assault=True, assault_headstart=0.35)
        maze.set_target_position((0.0, 0.0, -10.0))
        spawn = maze.spawn_positions(drones)
        drone_list: List[VirtualDrone] = []
        for i in range(drones):
            d = VirtualDrone(i + 1, client, spawn[i],
                             random_seed=(i + 1) * 7919 + maze.seed)
            d.mission.flags = 0
            if policy_weights is not None:
                d.policy_weights = np.asarray(policy_weights, dtype=np.float64).copy()
            d.force_autonomous(0.0)
            drone_list.append(d)
        drones_map = {d.drone_id: d for d in drone_list}
        mind = SwarmMind(maze, sc, list(drones_map.keys()),
                         launch_xy=maze.start_center, config=cfg)
        radio = SwarmRadio(range_m=8.0)
        renderer = p.ER_TINY_RENDERER

        t = 0.0
        dead = switch_seconds <= 0.0
        if dead:
            sc.mothership_online = False
            for d in drone_list:
                d.force_dead_hand(0.0)
        rendered_frames = 0
        next_fpv = 0.0
        while t < duration:
            t += PHYSICS_DT
            if not dead and t >= switch_seconds:
                dead = True
                sc.mothership_online = False
                sc._guidance.clear()
                mind.reset()
                for d in drone_list:
                    d.force_dead_hand(t)
            sc.update_motion(t, PHYSICS_DT)
            if not dead:
                for d in drone_list:
                    sc.guide_drone(d, t)
            else:
                sc.update_surrender(t, drone_list)
                mind.update(t, PHYSICS_DT, drones_map, radio)
            for d in drone_list:
                d.step_control(t, PHYSICS_DT, None, (0.0, 0.0, -10.0))
            p.stepSimulation(physicsClientId=client)
            for d in drone_list:
                sc.check_hits(d, t)
                d.update_contacts(maze, t)
            # White-flag assessment needs an FPV frame for the learned model.
            # Throttle to ~5 Hz: software rendering is the dominant cost.
            if t >= next_fpv:
                for d in drone_list:
                    if d.training_assess and not d.white_flag.found:
                        frame = d.render_fpv(320, 240, renderer=renderer)
                        if frame is not None:
                            d.process_camera_frame(frame, t)
                            sc.observe_white_flag(d, t)
                            rendered_frames += 1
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
            "dead_hand": 1.0 if dead else 0.0,
        }
    finally:
        try:
            p.disconnect(physicsClientId=client)
        except Exception:
            pass


def evaluate(cfg: SwarmConfig, policy_weights, seeds: List[int],
             **kwargs) -> Dict[str, float]:
    rs = [run_combat_episode(cfg, policy_weights, s, **kwargs) for s in seeds]
    keys = ("reward", "intercepted", "breaches", "walls", "flags")
    return {k: sum(r[k] for r in rs) / len(rs) for k in keys}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Full combat training (dead-hand swarm)")
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--population", type=int, default=6)
    ap.add_argument("--elites", type=int, default=2)
    ap.add_argument("--episode-seconds", type=float, default=12.0)
    ap.add_argument("--switch-seconds", type=float, default=4.0,
                    help="time before the mothership goes offline (dead hand)")
    ap.add_argument("--mannequins", type=int, default=5)
    ap.add_argument("--drones", type=int, default=3)
    ap.add_argument("--mannequin-speed", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--train-seeds", default="1,2")
    ap.add_argument("--val-seeds", default="101,102,103")
    ap.add_argument("--policy", default=str(_HERE / "models" / "defense_policy.npz"))
    ap.add_argument("--vision-model", default=str(_HERE / "models" / "white_flag_mlp.npz"))
    ap.add_argument("--out", default=str(_HERE / "models" / "swarm_mind.npz"))
    ap.add_argument("--history", default=str(_HERE / "models" / "combat_training_history.csv"))
    return ap.parse_args(argv)


def _seeds(text: str) -> List[int]:
    return [int(x) for x in str(text).split(",") if x.strip()] or [1]


def main(argv=None) -> int:
    args = parse_args(argv)
    rng = np.random.RandomState(args.seed)
    train_seeds = _seeds(args.train_seeds)
    val_seeds = _seeds(args.val_seeds)
    ep_kwargs = dict(
        duration=args.episode_seconds, switch_seconds=args.switch_seconds,
        mannequins=args.mannequins, drones=args.drones,
        mannequin_speed=args.mannequin_speed)

    if args.vision_model and Path(args.vision_model).exists():
        if load_white_flag_classifier(args.vision_model):
            print(f"[combat] white-flag MLP loaded: {args.vision_model}", flush=True)
    policy_weights = None
    if args.policy and Path(args.policy).exists():
        try:
            policy_weights = np.load(args.policy)["weights"]
            print(f"[combat] defense policy loaded: {args.policy}", flush=True)
        except Exception as exc:
            print(f"[combat] no defense policy ({exc}); using heuristic", flush=True)

    base_cfg = SwarmConfig()
    base_vec = config_to_vec(base_cfg)
    print(f"[combat] scenes={SCENES} episode={args.episode_seconds}s "
          f"switch={args.switch_seconds}s (mothership -> dead hand) "
          f"train_seeds={train_seeds} val_seeds={val_seeds}", flush=True)
    t0 = time.time()
    base_train = evaluate(base_cfg, policy_weights, train_seeds, **ep_kwargs)
    base_val = evaluate(base_cfg, policy_weights, val_seeds, **ep_kwargs)
    print(f"[combat] baseline train reward={base_train['reward']:.1f} "
          f"(int={base_train['intercepted']:.1f} breach={base_train['breaches']:.1f} "
          f"flags={base_train['flags']:.1f} walls={base_train['walls']:.1f}) "
          f"val={base_val['reward']:.1f} [{time.time() - t0:.0f}s]", flush=True)

    mean = base_vec.copy()
    sigma = np.array([0.5, 0.25, 0.25, 0.5, 0.12], dtype=np.float64)
    elites_count = max(1, min(args.elites, args.population))
    history = []
    best_train = (-1e18, base_cfg, base_train)

    for gen in range(1, args.generations + 1):
        candidates = [vec_to_config(mean), base_cfg]
        for _ in range(args.population - 2):
            vec = mean + sigma * rng.randn(len(mean))
            candidates.append(vec_to_config(vec))
        results = []
        for cand in candidates:
            stats = evaluate(cand, policy_weights, train_seeds, **ep_kwargs)
            results.append(stats)
            if stats["reward"] > best_train[0]:
                best_train = (stats["reward"], cand, stats)
        order = sorted(range(len(candidates)),
                       key=lambda i: results[i]["reward"], reverse=True)
        elite_vecs = np.stack([config_to_vec(candidates[i])
                               for i in order[:elites_count]], axis=0)
        mean = elite_vecs.mean(axis=0)
        sigma = np.maximum(0.02, 0.7 * elite_vecs.std(axis=0) + 0.3 * sigma)
        best_stats = results[order[0]]
        mean_reward = sum(r["reward"] for r in results) / len(results)
        cfg_best = candidates[order[0]]
        row = {
            "generation": gen,
            "best_reward": round(best_stats["reward"], 3),
            "mean_reward": round(mean_reward, 3),
            "best_intercepted": int(best_stats["intercepted"]),
            "best_breaches": int(best_stats["breaches"]),
            "best_flags": int(best_stats["flags"]),
            "best_walls": int(best_stats["walls"]),
            "sensor_range_m": round(cfg_best.sensor_range_m, 2),
            "cost_w": round(cfg_best.cost_w, 2),
            "urgency_w": round(cfg_best.urgency_w, 2),
            "hysteresis": round(cfg_best.hysteresis, 2),
            "rtb_battery_mv": int(cfg_best.rtb_battery_mv),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(row)
        print(f"[combat] gen {gen}/{args.generations} best={row['best_reward']:+.1f} "
              f"mean={row['mean_reward']:+.1f} "
              f"(int={row['best_intercepted']} breach={row['best_breaches']} "
              f"flags={row['best_flags']} walls={row['best_walls']}) "
              f"sensor={row['sensor_range_m']}m urg={row['urgency_w']} "
              f"hyst={row['hysteresis']} [{row['elapsed_s']:.0f}s]", flush=True)

    final_cfg = vec_to_config(mean)
    candidates_to_check = [
        ("prior", base_cfg),
        ("search-best", best_train[1]),
        ("final-mean", final_cfg),
    ]
    best_val = None
    for name, cand in candidates_to_check:
        val = evaluate(cand, policy_weights, val_seeds, **ep_kwargs)
        print(f"[combat] validate {name}: val reward={val['reward']:.1f} "
              f"(int={val['intercepted']:.1f} breach={val['breaches']:.1f} "
              f"flags={val['flags']:.1f} walls={val['walls']:.1f})", flush=True)
        if best_val is None or val["reward"] > best_val[0]:
            best_val = (val["reward"], name, cand, val)
    assert best_val is not None
    chosen_cfg = best_val[2]
    chosen_val = best_val[3]
    print(f"[combat] prior val={base_val['reward']:.1f} -> selected "
          f"'{best_val[1]}' val={chosen_val['reward']:.1f} "
          f"(int={chosen_val['intercepted']:.1f} breach={chosen_val['breaches']:.1f} "
          f"flags={chosen_val['flags']:.1f} walls={chosen_val['walls']:.1f})", flush=True)

    chosen_cfg.save(args.out)
    hist_path = Path(args.history)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f"[combat] saved {args.out} and {hist_path} in {time.time() - t0:.0f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
