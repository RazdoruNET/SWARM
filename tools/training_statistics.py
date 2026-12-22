#!/usr/bin/env python3
"""Build the SWARM training statistics report and the video manifest."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[1]
_SIM = _ROOT / "sim"
for _p in (str(_SIM), str(_ROOT / "shared")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_all_cycle import LOCATIONS, SCENARIOS  # noqa: E402


def _f(row: dict, key: str) -> float:
    try:
        v = row.get(key, "")
        if v is None or v == "":
            return 0.0
        out = float(v)
        return out if math.isfinite(out) else 0.0
    except Exception:
        return 0.0


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _fmt(v: float, digits: int = 2) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    if abs(v) >= 1000.0:
        return f"{v:,.0f}"
    return f"{v:.{digits}f}"


def load_history(path: Path) -> List[dict]:
    rows: List[dict] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if not row or not row.get("scenario"):
                continue
            rows.append(row)
    return rows


def split_sessions(rows: List[dict]) -> List[List[dict]]:
    sessions: List[List[dict]] = []
    cur: List[dict] = []
    prev_elapsed = -1.0
    for row in rows:
        elapsed = _f(row, "elapsed_s")
        if cur and elapsed + 1.0 < prev_elapsed:
            sessions.append(cur)
            cur = []
        cur.append(row)
        prev_elapsed = elapsed
    if cur:
        sessions.append(cur)
    return sessions


SCENARIO_METRICS = {
    "combat": [
        "intercepted", "breaches", "flags", "gun_shots", "gun_hits",
        "drone_losses", "flashbangs", "smokes", "staggered", "shock_zaps",
        "pyro_hits", "emag_shots", "emag_hits", "taser_zaps",
        "taser_hits", "payload_pickups", "payload_lost", "kamikaze_rams",
        "enemies_dead", "enemies_fled", "victory",
    ],
    "pvo_swarm": [
        "pvo_intercepts", "pvo_impacts", "pvo_spent", "pvo_relaunches",
        "victory",
    ],
    "pvo_turret": ["pvo_intercepts", "pvo_impacts"],
    "solo_pvo": [
        "solo_intercepts", "solo_breaches", "victory", "mag_alerts",
        "perimeter_fixes", "perimeter_error_m", "sensor_mag_obs",
        "sensor_vis_obs", "sensor_audio_obs", "sensor_perimeter_obs",
    ],
    "mag_train": [
        "mag_score", "mag_threshold_onboard", "mag_conf_onboard",
        "mag_threshold_perimeter", "mag_conf_perimeter", "mag_alerts",
    ],
    "evade_drone": [
        "evade_hits", "evade_dodges", "evade_strikes", "evade_runs",
        "sensor_mag_obs", "sensor_vis_obs", "sensor_audio_obs",
        "sensor_detect_latency",
    ],
    "evade_melee": [
        "evade_hits", "evade_dodges", "evade_strikes", "evade_attacks",
        "sensor_vis_obs", "sensor_audio_obs",
    ],
    "race": [
        "race_gates", "race_laps", "race_progress_m", "race_top_speed",
        "race_mass_kg", "race_crashes",
    ],
}


def _spec_kind(key: str) -> str:
    spec = next((s for s in SCENARIOS if s.key == key), None)
    if spec is None:
        return "combat"
    return spec.kind or "combat"


def _summarize(rows: List[dict], metrics: List[str]) -> dict:
    accepted = sum(1 for r in rows if str(r.get("accepted", "0")) == "1")
    recent = rows[-100:]
    out = {
        "generations": len(rows),
        "accepted": accepted,
        "accept_rate_pct": (100.0 * accepted / len(rows)) if rows else 0.0,
        "best_train_reward": max((_f(r, "train_best") for r in rows),
                                 default=0.0),
        "mean_train_reward": _mean([_f(r, "train_mean") for r in rows]),
        "recent_train_reward": _mean([_f(r, "train_mean") for r in recent]),
        "best_val_candidate": max((_f(r, "val_candidate") for r in rows),
                                  default=0.0),
        "recent_val_reward": _mean([_f(r, "val_current") for r in recent]),
        "total_wall_s": sum(_f(r, "wall_s") for r in rows),
        "total_episode_s": sum(_f(r, "episode_seconds") for r in rows),
        "metrics_all": {m: _mean([_f(r, m) for r in rows]) for m in metrics},
        "metrics_recent": {m: _mean([_f(r, m) for r in recent])
                           for m in metrics},
    }
    return out


def build_video_manifest(videos_dir: Path) -> dict:
    entries = []
    ready = 0
    for spec in SCENARIOS:
        for cond in LOCATIONS:
            path = videos_dir / f"training_{spec.key}__{cond['name']}.mp4"
            exists = path.exists() and path.stat().st_size > 1000
            if exists:
                ready += 1
            entries.append({
                "scenario": spec.key,
                "kind": spec.kind,
                "description": spec.description,
                "location": cond["name"],
                "scene": cond["scene"],
                "seed": int(cond["seed"]),
                "scale": float(cond.get("scale", 1.0)),
                "robot_dogs": int(cond.get("robot_dogs", 0)),
                "path": str(path),
                "relative_path": str(path.relative_to(_ROOT)),
                "exists": exists,
                "size_bytes": path.stat().st_size if exists else 0,
                "status": "ready" if exists else "pending",
                "duration_s": 30,
                "fps": 20,
                "resolution": "1600x900",
            })
    return {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(entries),
        "variations": f"{len(SCENARIOS)} scenarios x {len(LOCATIONS)} " "locations",
        "ready": ready,
        "pending": len(entries) - ready,
        "entries": entries,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prepare SWARM training statistics")
    ap.add_argument("--history", default=str(_SIM / "models" / "cycle"
                                             / "cycle_history.csv"))
    ap.add_argument("--state", default=str(_SIM / "models" / "cycle"
                                           / "cycle_state.json"))
    ap.add_argument("--out-dir", default=str(_SIM / "artifacts"))
    ap.add_argument("--videos-dir", default=str(_SIM / "recordings" / "all"))
    ap.add_argument("--skip-manifest", action="store_true")
    args = ap.parse_args(argv)

    history_path = Path(args.history)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = Path(args.videos_dir)
    videos_dir.mkdir(parents=True, exist_ok=True)
    rows = load_history(history_path)
    state = {}
    if Path(args.state).exists():
        try:
            state = json.loads(Path(args.state).read_text(encoding="utf-8"))
        except Exception:
            state = {}
    sessions = split_sessions(rows)
    by_scenario: Dict[str, List[dict]] = defaultdict(list)
    by_location: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        by_scenario[row.get("scenario", "")].append(row)
        by_location[row.get("location", "")].append(row)

    scenario_stats = {}
    for spec in SCENARIOS:
        srows = by_scenario.get(spec.key, [])
        metrics = SCENARIO_METRICS.get(spec.kind or "combat",
                                       SCENARIO_METRICS["combat"])
        scenario_stats[spec.key] = {
            "description": spec.description,
            "kind": spec.kind,
            "regime": spec.regime,
            "policy_profile": spec.policy_profile,
            **_summarize(srows, metrics),
        }

    location_stats = {}
    for cond in LOCATIONS:
        lrows = by_location.get(cond["name"], [])
        location_stats[cond["name"]] = {
            "scene": cond["scene"],
            "seed": int(cond["seed"]),
            "scale": float(cond.get("scale", 1.0)),
            "mannequins": int(cond.get("mannequins", 0)),
            "robot_dogs": int(cond.get("robot_dogs", 0)),
            **_summarize(lrows, SCENARIO_METRICS["combat"]),
        }

    coverage = {}
    for spec in SCENARIOS:
        coverage[spec.key] = {}
        for cond in LOCATIONS:
            matched = [r for r in by_scenario.get(spec.key, [])
                       if r.get("location") == cond["name"]]
            coverage[spec.key][cond["name"]] = {
                "generations": len(matched),
                "accepted": sum(1 for r in matched
                                if str(r.get("accepted", "0")) == "1"),
                "recent_val_reward": _mean(
                    [_f(r, "val_current") for r in matched[-20:]]),
            }

    accepted_total = sum(1 for r in rows
                         if str(r.get("accepted", "0")) == "1")
    last_session = sessions[-1] if sessions else []
    combat_metrics = SCENARIO_METRICS["combat"]
    overall = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": len(rows),
        "scenarios_seen": len([k for k, v in by_scenario.items() if v]),
        "locations_seen": len([k for k, v in by_location.items() if v]),
        "accepted": accepted_total,
        "accept_rate_pct": (100.0 * accepted_total / len(rows)) if rows else 0.0,
        "history_first": rows[0].get("timestamp") if rows else None,
        "history_last": rows[-1].get("timestamp") if rows else None,
        "steps_this_session": len(last_session),
        "sessions": len(sessions),
        "current_state": state,
        "combat_realism_totals": {
            m: sum(_f(r, m) for r in rows) for m in combat_metrics},
        "combat_realism_recent": {
            m: _mean([_f(r, m) for r in rows[-500:]])
            for m in combat_metrics},
        "combat_realism_last_session": _summarize(
            last_session, combat_metrics)["metrics_all"] if last_session else {},
    }

    manifest = None
    if not args.skip_manifest:
        manifest = build_video_manifest(videos_dir)
        (videos_dir / "video_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8")
        with open(videos_dir / "video_manifest.csv", "w", encoding="utf-8",
                  newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=[
                "scenario", "kind", "description", "location", "scene",
                "relative_path", "status", "size_bytes", "duration_s",
                "fps", "resolution"])
            writer.writeheader()
            for entry in manifest["entries"]:
                writer.writerow({k: entry.get(k, "")
                                 for k in writer.fieldnames})

    stats = {
        "overall": overall,
        "scenarios": scenario_stats,
        "locations": location_stats,
        "coverage": coverage,
        "video_manifest": {
            "total": manifest["total"] if manifest else None,
            "ready": manifest["ready"] if manifest else None,
            "pending": manifest["pending"] if manifest else None,
            "variations": manifest["variations"] if manifest else None,
        } if manifest else None,
    }
    (out_dir / "training_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = []
    lines.append("# SWARM Training Statistics")
    lines.append("")
    lines.append(f"Generated: **{overall['generated']}**")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append(f"- History rows (generations): **{overall['rows']}** "
                 f"({overall['history_first']} -> {overall['history_last']})")
    lines.append(f"- Accepted updates: **{overall['accepted']}** "
                 f"({overall['accept_rate_pct']:.1f}%)")
    lines.append(f"- Scenarios logged: **{overall['scenarios_seen']}**, "
                 f"locations logged: **{overall['locations_seen']}**")
    lines.append(f"- Sessions: **{overall['sessions']}**; "
                 f"last session rows: **{overall['steps_this_session']}**")
    if state:
        lines.append(f"- Current cycle: scenario **{state.get('scenario')}**, "
                     f"location **{state.get('location')}**, "
                     f"status **{state.get('status')}**, "
                     f"total steps **{state.get('total_steps')}**")
        if state.get("stop_at_epoch"):
            stop = time.strftime("%Y-%m-%d %H:%M",
                                 time.localtime(float(state["stop_at_epoch"])))
            lines.append(f"- Current run deadline: **{stop}**")
    lines.append("")
    lines.append("### Combat-realism counters")
    lines.append("")
    lines.append("| Metric | Total all runs | Mean per episode (last 500) | Last session mean |")
    lines.append("|---|---:|---:|---:|")
    for key in combat_metrics:
        lines.append(
            f"| {key} | {_fmt(overall['combat_realism_totals'].get(key, 0), 0)} | "
            f"{_fmt(overall['combat_realism_recent'].get(key, 0), 2)} | "
            f"{_fmt(overall['combat_realism_last_session'].get(key, 0), 2)} |")
    lines.append("")
    lines.append("_Combat-realism counters (`drone_losses`, `flashbangs`, "
                 "`smokes`, `staggered`, `shock_zaps`) were introduced on "
                 "2026-12-21; earlier history rows contain zeros._")
    lines.append("")
    lines.append("## By scenario")
    lines.append("")
    lines.append("| Scenario | Kind | Gens | Accepted | Acc % | Best reward | "
                 "Recent reward | Recent key metrics |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for spec in SCENARIOS:
        st = scenario_stats[spec.key]
        metrics = SCENARIO_METRICS.get(spec.kind or "combat",
                                       SCENARIO_METRICS["combat"])
        brief = ", ".join(
            f"{m}={_fmt(st['metrics_recent'].get(m, 0), 2)}"
            for m in metrics[:5])
        lines.append(
            f"| {spec.key} | {spec.kind} | {st['generations']} | "
            f"{st['accepted']} | {st['accept_rate_pct']:.1f} | "
            f"{_fmt(st['best_train_reward'], 1)} | "
            f"{_fmt(st['recent_train_reward'], 1)} | {brief} |")
    lines.append("")
    lines.append("## By location")
    lines.append("")
    lines.append("| Location | Scale | Mannequins | Robot dogs | Gens | Accepted | "
                 "Acc % | Recent reward | Recent losses | Recent flashes | "
                 "Recent staggered |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cond in LOCATIONS:
        st = location_stats[cond["name"]]
        lines.append(
            f"| {cond['name']} | {st['scale']:.1f} | {st['mannequins']} | "
            f"{st['robot_dogs']} | {st['generations']} | {st['accepted']} | "
            f"{st['accept_rate_pct']:.1f} | "
            f"{_fmt(st['recent_train_reward'], 1)} | "
            f"{_fmt(st['metrics_recent'].get('drone_losses', 0), 2)} | "
            f"{_fmt(st['metrics_recent'].get('flashbangs', 0), 2)} | "
            f"{_fmt(st['metrics_recent'].get('staggered', 0), 2)} |")
    lines.append("")
    if manifest:
        lines.append("## Video variations")
        lines.append("")
        lines.append(f"- Total variations: **{manifest['total']}** "
                     f"({manifest['variations']})")
        lines.append(f"- Ready now: **{manifest['ready']}**, "
                     f"pending: **{manifest['pending']}**")
        lines.append(f"- Manifest: `{videos_dir / 'video_manifest.json'}`")
        lines.append("")
        lines.append("| Scenario | Description | Videos ready |")
        lines.append("|---|---|---:|")
        per_scenario_ready = defaultdict(int)
        for entry in manifest["entries"]:
            if entry["exists"]:
                per_scenario_ready[entry["scenario"]] += 1
        for spec in SCENARIOS:
            lines.append(
                f"| {spec.key} | {spec.description} | "
                f"{per_scenario_ready[spec.key]}/{len(LOCATIONS)} |")
        lines.append("")
    lines.append("## Per-scenario x location coverage")
    lines.append("")
    header = "| Scenario | " + " | ".join(c["name"] for c in LOCATIONS) + " |"
    lines.append(header)
    lines.append("|---|" + "---:|" * len(LOCATIONS))
    for spec in SCENARIOS:
        cells = []
        for cond in LOCATIONS:
            c = coverage[spec.key][cond["name"]]
            cells.append(f"{c['generations']}g/{c['accepted']}a")
        lines.append(f"| {spec.key} | " + " | ".join(cells) + " |")
    lines.append("")

    report_path = out_dir / "training_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"[stats] rows={len(rows)} accepted={accepted_total} "
          f"scenarios={len(SCENARIOS)} locations={len(LOCATIONS)}")
    if manifest:
        print(f"[stats] videos ready={manifest['ready']}/"
              f"{manifest['total']} -> {videos_dir / 'video_manifest.json'}")
    print(f"[stats] report -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
