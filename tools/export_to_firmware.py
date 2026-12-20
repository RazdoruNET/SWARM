#!/usr/bin/env python3
"""Export the simulator's trained policies to the real flight controller.

The continuous training cycle (``train_all_cycle.py``) leaves the CEM-trained
linear policies in ``models/cycle/policy_<scenario>.npz`` (and mirrors the
canonical ones into ``models/policy_guided.npz`` / ``policy_autonomous.npz``).
This tool turns those artifacts into firmware sources:

* ``firmware/fc/src/trained_policy_data.h``  — weight tables + metadata
  (scenario, regime, CEM generation, validation reward, FNV-1a checksum);
* ``firmware/cam/include/swarm_tuned_params.h`` — swarm-coordination
  parameters from ``models/swarm_mind.npz``;
* ``models/export/deploy_manifest.json`` — provenance record of the export.

With ``--verify`` (default) it also compiles ``trained_policy.cpp`` for the
host, evaluates every exported policy on a deterministic sweep of inputs and
compares the result with the simulator's own ``policy_runtime.py`` — so the
weights, the feature normalisation and the output clamps are proven identical
before anything is flashed onto hardware.

Usage:
    python3 export_to_firmware.py                 # export + verify
    python3 export_to_firmware.py --list          # show candidates only
    python3 export_to_firmware.py --only assault_autonomous,hunt_autonomous
    python3 export_to_firmware.py --no-verify
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_SIM = _ROOT / "sim"
if str(_SIM) not in sys.path:
    sys.path.insert(0, str(_SIM))

from policy_runtime import (  # noqa: E402
    POLICY_FEATURE_COUNT,
    POLICY_OUTPUT_COUNT,
    policy_apply,
    policy_features,
)

DEFAULT_SCENARIO = "assault_autonomous"


def fnv1a_weights(weights: np.ndarray) -> int:
    """FNV-1a over the 3x10 float32 little-endian matrix (matches C)."""
    data = np.asarray(weights, dtype="<f4").reshape(
        POLICY_OUTPUT_COUNT, POLICY_FEATURE_COUNT).tobytes()
    h = 2166136261
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _load_candidate(path: Path) -> Optional[Dict]:
    try:
        data = np.load(str(path), allow_pickle=True)
    except Exception:
        return None
    if "weights" not in data.files:
        return None
    w = np.asarray(data["weights"], dtype=np.float64)
    if w.shape != (POLICY_OUTPUT_COUNT, POLICY_FEATURE_COUNT):
        return None
    meta = {k: data[k] for k in data.files if k != "weights"}

    def _s(key: str, default: str = "") -> str:
        if key not in meta:
            return default
        try:
            return str(meta[key].item() if hasattr(meta[key], "item") else meta[key])
        except Exception:
            return default

    def _f(key: str, default: float = float("nan")) -> float:
        try:
            return float(np.asarray(meta[key]).reshape(-1)[0])
        except Exception:
            return default

    name = _s("scenario")
    if not name:
        stem = path.stem
        name = stem[len("policy_"):] if stem.startswith("policy_") else stem
    regime = _s("mode")
    if not regime:
        regime = "autonomous" if "autonomous" in name else "guided"
    return {
        "name": name,
        "regime": regime,
        "location": _s("location"),
        "generation": int(_f("generation", 0.0)) if "generation" in meta else 0,
        "val_reward": _f("val_reward"),
        "weights": w,
        "source": str(path),
        "mtime": path.stat().st_mtime,
    }


def collect_policies(models_dir: Path) -> List[Dict]:
    candidates: List[Dict] = []
    for p in sorted(models_dir.glob("policy_*.npz")):
        if p.name == "policy_training_history.npz":
            continue
        c = _load_candidate(p)
        if c is not None:
            candidates.append(c)
    for p in sorted((models_dir / "cycle").glob("policy_*.npz")):
        c = _load_candidate(p)
        if c is not None:
            candidates.append(c)
    for p in [models_dir / "defense_policy.npz"]:
        c = _load_candidate(p)
        if c is not None:
            c["name"] = "defense"
            candidates.append(c)

    # De-duplicate by scenario name: keep the highest generation, then newest.
    best: Dict[str, Dict] = {}
    for c in candidates:
        key = c["name"]
        prev = best.get(key)
        if prev is None or (c["generation"], c["mtime"]) >= (
                prev["generation"], prev["mtime"]):
            best[key] = c
    return sorted(best.values(), key=lambda c: c["name"])


def _float_literal(v: float) -> str:
    v = float(v)
    if not math.isfinite(v):
        return "NAN"
    # Round-trip through binary32 first so the C literal compiles to the exact
    # same float as the FNV-1a checksum table (9 digits of float32 suffice).
    s = f"{float(np.float32(v)):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def render_policy_header(entries: List[Dict], default_idx: int) -> str:
    lines: List[str] = []
    lines.append("/* AUTO-GENERATED by tools/export_to_firmware.py.")
    lines.append(" * Source: CEM training cycles in sim/models/.")
    lines.append(" * Do not edit by hand — re-run the exporter after training. */")
    lines.append("#ifndef SWARM_TRAINED_POLICY_DATA_H")
    lines.append("#define SWARM_TRAINED_POLICY_DATA_H")
    lines.append("")
    lines.append("#include <math.h>")
    lines.append("#include <stdint.h>")
    lines.append("")
    lines.append(f"#define TRAINED_POLICY_FEATURE_COUNT {POLICY_FEATURE_COUNT}")
    lines.append(f"#define TRAINED_POLICY_OUTPUT_COUNT  {POLICY_OUTPUT_COUNT}")
    lines.append(f"#define TRAINED_POLICY_COUNT         {len(entries)}")
    lines.append(f"#define TRAINED_POLICY_DEFAULT_INDEX {default_idx}")
    dname = entries[default_idx]["name"] if 0 <= default_idx < len(entries) else ""
    lines.append(f'#define TRAINED_POLICY_DEFAULT_NAME  "{dname}"')
    lines.append("")
    lines.append("typedef struct {")
    lines.append("    const char *name;      /* scenario key */")
    lines.append("    const char *regime;    /* guided / autonomous */")
    lines.append("    const char *location;  /* last training location */")
    lines.append("    int32_t generation;    /* CEM generation of the weights */")
    lines.append("    float val_reward;      /* held-out validation reward */")
    lines.append("    uint32_t checksum;     /* FNV-1a over the 3x10 float matrix */")
    lines.append("    float w[3][10];        /* rows: v_fwd, v_right, yaw_rate */")
    lines.append("} TrainedPolicyEntry;")
    lines.append("")
    lines.append("static const TrainedPolicyEntry kTrainedPolicies"
                 "[TRAINED_POLICY_COUNT] = {")
    for e in entries:
        w = e["weights"]
        lines.append("    {")
        lines.append(f'        "{e["name"]}", "{e["regime"]}", '
                     f'"{e["location"]}", {int(e["generation"])}, '
                     f'{_float_literal(e["val_reward"])}, '
                     f'0x{fnv1a_weights(w):08X}u,')
        lines.append("        {")
        for r in range(POLICY_OUTPUT_COUNT):
            row = ", ".join(_float_literal(v) for v in w[r])
            lines.append(f"            {{{row}}},")
        lines.append("        },")
        lines.append("    },")
    lines.append("};")
    lines.append("")
    lines.append("#endif /* SWARM_TRAINED_POLICY_DATA_H */")
    lines.append("")
    return "\n".join(lines)


def render_swarm_header(models_dir: Path) -> Optional[str]:
    path = models_dir / "swarm_mind.npz"
    if not path.exists():
        return None
    try:
        data = np.load(str(path), allow_pickle=True)
    except Exception:
        return None
    vals = {k: float(np.asarray(data[k]).reshape(-1)[0]) for k in data.files}
    lines = [
        "/* AUTO-GENERATED by tools/export_to_firmware.py",
        " * from sim/models/swarm_mind.npz (swarm coordination tuning). */",
        "#ifndef SWARM_TUNED_PARAMS_H",
        "#define SWARM_TUNED_PARAMS_H",
        "",
    ]
    if "sensor_range_m" in vals:
        lines.append("#define SWARM_TUNED_SENSOR_RANGE_MM  "
                     f"{int(round(vals['sensor_range_m'] * 1000.0))}u")
    if "msg_period_s" in vals:
        lines.append("#define SWARM_TUNED_MSG_PERIOD_MS    "
                     f"{int(round(vals['msg_period_s'] * 1000.0))}u")
    if "contact_ttl_s" in vals:
        lines.append("#define SWARM_TUNED_CONTACT_TTL_MS   "
                     f"{int(round(vals['contact_ttl_s'] * 1000.0))}u")
    if "cost_w" in vals:
        lines.append(f"#define SWARM_TUNED_COST_W           {_float_literal(vals['cost_w'])}")
    if "urgency_w" in vals:
        lines.append(f"#define SWARM_TUNED_URGENCY_W        {_float_literal(vals['urgency_w'])}")
    if "hysteresis" in vals:
        lines.append(f"#define SWARM_TUNED_HYSTERESIS       {_float_literal(vals['hysteresis'])}")
    if "rtb_battery_mv" in vals:
        mv = int(round(vals["rtb_battery_mv"]))
        lines.append("#define SWARM_TUNED_RTB_BATTERY_MV   "
                     f"{mv}u  /* 2S simulator pack */")
        # The simulator models a 2S pack; the real airframe is 4S LiPo
        # (14.8 V nominal, 16.8 V max, 13.2 V min — HARDWARE_AND_SCHEMATICS.md).
        lines.append("#define SWARM_TUNED_RTB_BATTERY_MV_4S "
                     f"{mv * 2}u  /* same threshold on the real 4S board */")
        lines.append("#define SWARM_TUNED_BATT_WARN_MV_4S   14000u")
        lines.append("#define SWARM_TUNED_BATT_CRIT_MV_4S   13200u")
    lines += ["", "#endif /* SWARM_TUNED_PARAMS_H */", ""]
    return "\n".join(lines)


_HOST_TEST_SRC = r"""
#include <stdio.h>
#include <stdint.h>
#include "protocol.h"
#include "trained_policy.h"

int main(void) {
    for (int i = 0; i < TrainedPolicy::count(); ++i) {
        const uint32_t stored = TrainedPolicy::entryChecksum(i);
        const uint32_t computed =
            TrainedPolicy::checksum(kTrainedPolicies[i].w);
        printf("CHECKSUM %d %u %u\n", i, (unsigned)stored,
               (unsigned)computed);
    }
    int idx = -1;
    float t_fwd, t_right, v_fwd, v_right, yaw_err;
    unsigned front, left, right, down;
    int chase = 0;
    while (scanf("%d %f %f %f %f %u %u %u %u %f %d",
                 &idx, &t_fwd, &t_right, &v_fwd, &v_right,
                 &front, &left, &right, &down, &yaw_err, &chase) == 11) {
        TrainedPolicyInputs in{};
        in.t_fwd_m = t_fwd;
        in.t_right_m = t_right;
        in.v_fwd_mps = v_fwd;
        in.v_right_mps = v_right;
        in.yaw_err_deg = yaw_err;
        in.chase = chase != 0;
        uint16_t dist[SWARM_TOF_COUNT] = {(uint16_t)down, (uint16_t)front,
                                          (uint16_t)left, (uint16_t)right,
                                          SWARM_TOF_NONE};
        float feats[TRAINED_POLICY_FEATURE_COUNT];
        trainedPolicyFeatures(in, dist, feats);
        TrainedPolicy pol;
        if (!pol.select(idx)) {
            printf("SELECT_FAIL %d\n", idx);
            continue;
        }
        TrainedPolicyOut o = pol.apply(feats);
        printf("CASE %d", idx);
        for (int i = 0; i < TRAINED_POLICY_FEATURE_COUNT; ++i) {
            printf(" %.9g", feats[i]);
        }
        printf(" %.9g %.9g %.9g %.9g %.9g\n", o.v_fwd, o.v_right,
               o.yaw_rate_dps, o.pitch_deg, o.roll_deg);
    }
    return 0;
}
"""


def _find_compiler() -> Optional[str]:
    for name in ("c++", "clang++", "g++"):
        path = shutil.which(name)
        if path:
            return path
    return None


def verify_export(entries: List[Dict], fc_dir: Path, shared_dir: Path,
                  seed: int = 1234, cases: int = 240) -> bool:
    """Compile trained_policy.cpp for the host and cross-check the sim."""
    compiler = _find_compiler()
    if compiler is None:
        print("[verify] no host C++ compiler found — skipping C cross-check")
        return False

    rng = random.Random(seed)
    tof_choices = [None, 0, 30, 149, 150, 449, 450, 700, 1200, 2500, 4000]
    test_cases = []
    for _ in range(cases):
        idx = rng.randrange(len(entries))
        case = {
            "idx": idx,
            "t_fwd": rng.uniform(-6.0, 6.0),
            "t_right": rng.uniform(-6.0, 6.0),
            "v_fwd": rng.uniform(-3.0, 3.0),
            "v_right": rng.uniform(-3.0, 3.0),
            "front": rng.choice(tof_choices),
            "left": rng.choice(tof_choices),
            "right": rng.choice(tof_choices),
            "down": rng.choice(tof_choices),
            "yaw_err": rng.uniform(-180.0, 180.0),
            "chase": rng.choice([0, 1]),
        }
        test_cases.append(case)

    tmp = tempfile.mkdtemp(prefix="swarm_export_")
    try:
        test_cpp = Path(tmp) / "test_main.cpp"
        test_cpp.write_text(_HOST_TEST_SRC, encoding="utf-8")
        exe = Path(tmp) / "policy_test"
        cmd = [compiler, "-std=c++11", "-O2", "-Wall", "-Wextra",
               "-I", str(fc_dir), "-I", str(shared_dir),
               str(test_cpp), str(fc_dir / "trained_policy.cpp"),
               "-o", str(exe)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("[verify] FAILED to compile trained_policy.cpp:")
            print(res.stdout)
            print(res.stderr)
            return False

        stdin_lines = []
        for c in test_cases:
            def _mm(v):
                return 65535 if v is None else int(v)
            stdin_lines.append(
                f"{c['idx']} {c['t_fwd']:.9g} {c['t_right']:.9g} "
                f"{c['v_fwd']:.9g} {c['v_right']:.9g} "
                f"{_mm(c['front'])} {_mm(c['left'])} {_mm(c['right'])} "
                f"{_mm(c['down'])} {c['yaw_err']:.9g} {c['chase']}")
        run = subprocess.run([str(exe)], input="\n".join(stdin_lines) + "\n",
                             capture_output=True, text=True)
        if run.returncode != 0:
            print("[verify] host test crashed:", run.stderr)
            return False

        ok = True
        c_checksums: Dict[int, int] = {}
        c_computed: Dict[int, int] = {}
        c_cases: List[List[str]] = []
        for line in run.stdout.splitlines():
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "CHECKSUM":
                c_checksums[int(parts[1])] = int(parts[2])
                c_computed[int(parts[1])] = int(parts[3])
            elif parts[0] == "CASE":
                c_cases.append(parts[1:])
            elif parts[0] == "SELECT_FAIL":
                print(f"[verify] C select() failed for index {parts[1]}")
                ok = False

        for i, e in enumerate(entries):
            expect = fnv1a_weights(e["weights"])
            got = c_checksums.get(i)
            compiled = c_computed.get(i)
            if got != expect or compiled != expect:
                print(f"[verify] checksum mismatch for {e['name']}: "
                      f"stored=0x{got or 0:08X} "
                      f"compiled=0x{compiled or 0:08X} py=0x{expect:08X}")
                ok = False

        if len(c_cases) != len(test_cases):
            print(f"[verify] expected {len(test_cases)} C cases, "
                  f"got {len(c_cases)}")
            return False

        worst_feat = 0.0
        worst_out = 0.0
        for c, got in zip(test_cases, c_cases):
            idx = int(got[0])
            c_feats = [float(x) for x in got[1:1 + POLICY_FEATURE_COUNT]]
            c_out = [float(x) for x in got[1 + POLICY_FEATURE_COUNT:]]
            py_feats = policy_features(
                t_fwd_m=c["t_fwd"], t_right_m=c["t_right"],
                v_fwd_mps=c["v_fwd"], v_right_mps=c["v_right"],
                front_mm=c["front"], left_mm=c["left"],
                right_mm=c["right"], down_mm=c["down"],
                yaw_err_deg=c["yaw_err"], chase=bool(c["chase"]))
            py_out = policy_apply(entries[idx]["weights"], py_feats)
            for a, b in zip(c_feats, py_feats):
                worst_feat = max(worst_feat, abs(a - b))
                if abs(a - b) > 1e-4:
                    ok = False
            for a, b in zip(c_out, py_out):
                worst_out = max(worst_out, abs(a - b))
                if abs(a - b) > 1e-3 * max(1.0, abs(b)):
                    ok = False
        print(f"[verify] {len(test_cases)} cases across {len(entries)} "
              f"policies: max feature diff {worst_feat:.2e}, "
              f"max output diff {worst_out:.2e}")
        if not ok:
            print("[verify] FAILED: C runtime diverges from policy_runtime.py")
        return ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_NAV_TEST_SRC = r"""
#include <stdio.h>
#include "autonomous_nav.h"

int main(void) {
    AutonomousNav nav;
    nav.reset();
    int default_idx = TrainedPolicy::defaultIndex();
    const char *name = TrainedPolicy::entryName(default_idx);
    if (name == nullptr) { printf("NO_DEFAULT\n"); return 1; }
    if (!nav.setTrainedPolicy(name) || !nav.enableTrainedPolicy(true)) {
        printf("SELECT_FAIL\n");
        return 1;
    }
    uint16_t dist[SWARM_TOF_COUNT] = {480, 900, 600, 1400, SWARM_TOF_NONE};
    TrainedPolicyInputs pin{};
    pin.t_fwd_m = 2.0f;
    pin.chase = true;
    NavOutput o = nav.update(0.01f, 1000u, dist, true, 0.0f, 0u, &pin);
    printf("POLICY %s %.9g %.9g %.9g %u\n", nav.trainedPolicyName(),
           o.roll_deg, o.pitch_deg, o.yaw_rate_dps, (unsigned)o.throttle);
    nav.enableTrainedPolicy(false);
    NavOutput l = nav.update(0.01f, 1010u, dist, true, 0.0f, 0u, &pin);
    printf("LEGACY %.9g %.9g %.9g %u\n",
           l.roll_deg, l.pitch_deg, l.yaw_rate_dps, (unsigned)l.throttle);
    return 0;
}
"""


def verify_nav_integration(fc_dir: Path, shared_dir: Path) -> bool:
    """Host-compile autonomous_nav.cpp with a stub Arduino.h and check that
    the learned policy path and the legacy fallback both produce outputs."""
    compiler = _find_compiler()
    if compiler is None:
        return False
    nav_cpp = fc_dir / "autonomous_nav.cpp"
    if not nav_cpp.exists():
        print("[verify] autonomous_nav.cpp not found — nav check skipped")
        return True
    tmp = tempfile.mkdtemp(prefix="swarm_nav_")
    try:
        (Path(tmp) / "Arduino.h").write_text(
            "#pragma once\n#include <stdint.h>\n#include <math.h>\n"
            "#include <stdio.h>\n", encoding="utf-8")
        test_cpp = Path(tmp) / "nav_test.cpp"
        test_cpp.write_text(_NAV_TEST_SRC, encoding="utf-8")
        exe = Path(tmp) / "nav_test"
        cmd = [compiler, "-std=c++11", "-O2", "-Wall", "-Wextra",
               "-I", tmp, "-I", str(fc_dir), "-I", str(shared_dir),
               str(test_cpp), str(nav_cpp),
               str(fc_dir / "trained_policy.cpp"), "-o", str(exe)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("[verify] FAILED to compile autonomous_nav.cpp:")
            print(res.stdout)
            print(res.stderr)
            return False
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        if run.returncode != 0:
            print("[verify] autonomous_nav host test failed:", run.stdout,
                  run.stderr)
            return False
        lines = run.stdout.splitlines()
        if len(lines) != 2 or not lines[0].startswith("POLICY ") or \
                not lines[1].startswith("LEGACY "):
            print("[verify] unexpected nav test output:", run.stdout)
            return False
        print(f"[verify] AutonomousNav host test: {lines[0].strip()} | "
              f"{lines[1].strip()}")
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default=str(_SIM / "models"))
    ap.add_argument("--fc-dir", default=str(_ROOT / "firmware/fc" / "src"))
    ap.add_argument("--cam-include",
                    default=str(_ROOT / "firmware/cam" / "include"))
    ap.add_argument("--manifest", default=None,
                    help="default: <models-dir>/export/deploy_manifest.json")
    ap.add_argument("--only", default="",
                    help="comma separated scenario keys to export")
    ap.add_argument("--list", action="store_true",
                    help="list available trained policies and exit")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    models_dir = Path(args.models_dir).resolve()
    fc_dir = Path(args.fc_dir).resolve()
    cam_include = Path(args.cam_include).resolve()
    shared_dir = (_ROOT / "shared").resolve()
    manifest_path = (Path(args.manifest).resolve() if args.manifest
                     else models_dir / "export" / "deploy_manifest.json")

    entries = collect_policies(models_dir)
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        entries = [e for e in entries if e["name"] in wanted]
    if not entries:
        print("[export] no trained policy .npz found — run training first")
        return 1

    if args.list:
        print(f"{'scenario':<24} {'regime':<11} {'gen':>4} {'val_reward':>10} "
              f"{'checksum':>10}  source")
        for e in entries:
            print(f"{e['name']:<24} {e['regime']:<11} "
                  f"{e['generation']:>4} {e['val_reward']:>10.1f} "
                  f"0x{fnv1a_weights(e['weights']):08X}  "
                  f"{os.path.relpath(e['source'], _ROOT)}")
        return 0

    # Default policy for the FC: the autonomous-swarm attack policy if present,
    # otherwise the best validation reward among autonomous policies.
    default_idx = 0
    for i, e in enumerate(entries):
        if e["name"] == DEFAULT_SCENARIO:
            default_idx = i
            break
    else:
        best = max(entries, key=lambda e: (e["regime"] == "autonomous",
                                           e["val_reward"]
                                           if np.isfinite(e["val_reward"])
                                           else -1e18))
        default_idx = entries.index(best)

    fc_dir.mkdir(parents=True, exist_ok=True)
    header = render_policy_header(entries, default_idx)
    header_path = fc_dir / "trained_policy_data.h"
    header_path.write_text(header, encoding="utf-8")
    print(f"[export] wrote {os.path.relpath(header_path, _ROOT)} "
          f"({len(entries)} policies, default={entries[default_idx]['name']})")

    swarm_header = render_swarm_header(models_dir)
    if swarm_header is not None:
        cam_include.mkdir(parents=True, exist_ok=True)
        swarm_path = cam_include / "swarm_tuned_params.h"
        swarm_path.write_text(swarm_header, encoding="utf-8")
        print(f"[export] wrote {os.path.relpath(swarm_path, _ROOT)}")
    else:
        print("[export] swarm_mind.npz not found — swarm params skipped")

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "generator": "tools/export_to_firmware.py",
        "feature_count": POLICY_FEATURE_COUNT,
        "output_count": POLICY_OUTPUT_COUNT,
        "default": entries[default_idx]["name"],
        "fc_header": os.path.relpath(header_path, _ROOT),
        "policies": [
            {
                "name": e["name"],
                "regime": e["regime"],
                "location": e["location"],
                "generation": e["generation"],
                "val_reward": (None if not np.isfinite(e["val_reward"])
                               else round(e["val_reward"], 4)),
                "checksum": f"0x{fnv1a_weights(e['weights']):08X}",
                "source": os.path.relpath(e["source"], _ROOT),
                "source_mtime": time.strftime("%Y-%m-%d %H:%M:%S",
                                              time.localtime(e["mtime"])),
                "weights": [[float(v) for v in row] for row in e["weights"]],
            }
            for e in entries
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n",
                             encoding="utf-8")
    print(f"[export] wrote {os.path.relpath(manifest_path, _ROOT)}")

    if not args.no_verify:
        if not verify_export(entries, fc_dir, shared_dir):
            print("[export] verification FAILED")
            return 2
        if not verify_nav_integration(fc_dir, shared_dir):
            print("[export] nav integration check FAILED")
            return 2
        print("[export] verification OK: firmware runtime == simulator policy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
