"""Parity tests between trained/sim models and firmware implementations."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
_FC = _ROOT / "firmware" / "fc" / "src"
_CAM = _ROOT / "firmware" / "cam"
for _p in (str(_SIM), str(_SHARED), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import virtual_drone  # noqa: E402
import policy_runtime  # noqa: E402


def _compiler() -> str | None:
    for name in ("c++", "clang++", "g++"):
        path = shutil.which(name)
        if path:
            return path
    return None


_ARDUINO_STUB = """\
#pragma once
#include <stdint.h>
#include <math.h>
#include <stdio.h>
inline void ledcAttach(int, int, int) {}
inline void ledcWrite(int, int) {}
inline void ledcSetup(int, int, int) {}
inline void ledcAttachPin(int, int) {}
"""

_MIXER_HARNESS = """\
#include "pid_mixer.h"
#include <stdio.h>
int main() {
    PidMixer m;
    m.begin();
    m.reset();
    uint16_t out[4];
    float dt, throttle, roll, pitch, yaw;
    int active, angle;
    float rd, pd, rr, pr, yr;
    while (scanf("%f %d %d %f %f %f %f %f %f %f %f %f",
                 &dt, &active, &angle, &throttle, &roll, &pitch, &yaw,
                 &rd, &pd, &rr, &pr, &yr) == 12) {
        AttitudeInput att{};
        att.roll_deg = rd;
        att.pitch_deg = pd;
        att.roll_rate_dps = rr;
        att.pitch_rate_dps = pr;
        att.yaw_rate_dps = yr;
        m.update(dt, active != 0, angle != 0, (uint16_t)throttle,
                 roll, pitch, yaw, att, out);
        printf("%u %u %u %u\\n", out[0], out[1], out[2], out[3]);
    }
    return 0;
}
"""

_POLICY_HARNESS = """\
#include "trained_policy.h"
#include <stdio.h>
int main() {
    int valid, chase;
    float fwd, right, vf, vr, yaw_err;
    unsigned front, left, right_mm, down;
    while (scanf("%d %f %f %f %f %u %u %u %u %f %d",
                 &valid, &fwd, &right, &vf, &vr,
                 &front, &left, &right_mm, &down, &yaw_err,
                 &chase) == 11) {
        TrainedPolicyInputs hin =
            trainedPolicyInputsFromBodyTarget(valid != 0, fwd, right);
        printf("%.9g %.9g %.9g %d",
               hin.t_fwd_m, hin.t_right_m, hin.yaw_err_deg,
               hin.chase ? 1 : 0);
        TrainedPolicyInputs in{};
        in.t_fwd_m = valid ? fwd : 0.0f;
        in.t_right_m = valid ? right : 0.0f;
        in.v_fwd_mps = vf;
        in.v_right_mps = vr;
        in.yaw_err_deg = yaw_err;
        in.chase = chase != 0;
        uint16_t dist[SWARM_TOF_COUNT] = {
            (uint16_t)down, (uint16_t)front, (uint16_t)left,
            (uint16_t)right_mm, SWARM_TOF_NONE};
        float feats[TRAINED_POLICY_FEATURE_COUNT];
        trainedPolicyFeatures(in, dist, feats);
        for (int i = 0; i < TRAINED_POLICY_FEATURE_COUNT; ++i) {
            printf(" %.9g", feats[i]);
        }
        printf("\\n");
    }
    return 0;
}
"""


class FirmwareModelParityTests(unittest.TestCase):
    def test_pid_mixer_matches_simulator(self):
        compiler = _compiler()
        if compiler is None:
            self.skipTest("no host C++ compiler")
        cases = []
        for pitch in (-8.0, 8.0, 0.0):
            for roll in (-8.0, 8.0):
                for yaw in (-10.0, 10.0):
                    cases.append((0.001, 1, 1, 500.0, roll, pitch, yaw,
                                  0.0, 0.0, 0.0, 0.0, 0.0))
        cases.append((0.001, 1, 1, 500.0, 0.0, -8.0, 0.0,
                      5.0, -3.0, 10.0, -20.0, 30.0))
        cases.append((0.001, 1, 0, 600.0, 12.0, -15.0, 20.0,
                      0.0, 0.0, 0.0, 0.0, 0.0))
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "Arduino.h").write_text(_ARDUINO_STUB, encoding="utf-8")
            harness = tmp / "mixer_harness.cpp"
            harness.write_text(_MIXER_HARNESS, encoding="utf-8")
            exe = tmp / "mixer_harness"
            subprocess.run(
                [compiler, "-std=c++11", "-O2", "-I", str(tmp), "-I", str(_FC),
                 str(harness), str(_FC / "pid_mixer.cpp"), "-o", str(exe)],
                check=True, capture_output=True, text=True)
            payload = "".join(" ".join(str(v) for v in c) + "\n"
                              for c in cases)
            proc = subprocess.run([str(exe)], input=payload, check=True,
                                  capture_output=True, text=True)
            fw_out = [[int(v) for v in line.split()]
                      for line in proc.stdout.strip().splitlines()]
        sim = virtual_drone.PidMixer()
        sim.reset()
        sim_out = []
        for dt, active, angle, thr, roll, pitch, yaw, rd, pd, rr, pr, yr in cases:
            sim_out.append(sim.update(
                dt, bool(active), bool(angle), thr, roll, pitch, yaw,
                rd, pd, rr, pr, yr))
        self.assertEqual(len(fw_out), len(sim_out))
        for i, (fw, sp) in enumerate(zip(fw_out, sim_out)):
            for a, b in zip(fw, sp):
                self.assertLessEqual(
                    abs(a - b), 1,
                    f"case {i}: firmware mixer {fw} != simulator {sp}")

    def test_trained_policy_inputs_and_features_match_simulator(self):
        compiler = _compiler()
        if compiler is None:
            self.skipTest("no host C++ compiler")
        cases = [
            (1, 1.0, 1.0, 0.5, -0.2, 400, 900, 300, 500, 30.0, 1),
            (1, -2.0, 0.5, -0.4, 0.3, None, None, None, None, -45.0, 0),
            (0, 0.0, 0.0, 0.0, 0.0, 0, 1200, 2000, 100, 0.0, 0),
            (1, 0.0, 0.0, 0.0, 0.0, 65535, 450, 65535, 450, 90.0, 1),
        ]
        lines = []
        for valid, fwd, right, vf, vr, front, left, rmm, down, yerr, chase in cases:
            lines.append(
                f"{valid} {fwd} {right} {vf} {vr} "
                f"{65535 if front is None else front} "
                f"{65535 if left is None else left} "
                f"{65535 if rmm is None else rmm} "
                f"{65535 if down is None else down} {yerr} {chase}")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            harness = tmp / "policy_harness.cpp"
            harness.write_text(_POLICY_HARNESS, encoding="utf-8")
            exe = tmp / "policy_harness"
            subprocess.run(
                [compiler, "-std=c++11", "-O2", "-I", str(tmp), "-I", str(_FC),
                 "-I", str(_SHARED), str(harness),
                 str(_FC / "trained_policy.cpp"), "-o", str(exe)],
                check=True, capture_output=True, text=True)
            proc = subprocess.run([str(exe)], input="\n".join(lines) + "\n",
                                  check=True, capture_output=True, text=True)
            rows = [[float(x) for x in line.split()]
                    for line in proc.stdout.strip().splitlines()]
        self.assertEqual(len(rows), len(cases))
        for case, row in zip(cases, rows):
            valid, fwd, right, vf, vr, front, left, rmm, down, yerr, chase = case
            if valid:
                self.assertAlmostEqual(row[0], fwd, places=5)
                self.assertAlmostEqual(row[1], right, places=5)
                import math
                self.assertAlmostEqual(
                    row[2], math.degrees(math.atan2(right, fwd)), places=3)
                self.assertEqual(int(row[3]), 1)
            else:
                self.assertEqual(row[:4], [0.0, 0.0, 0.0, 0.0])
            py_feats = policy_runtime.policy_features(
                t_fwd_m=fwd if valid else 0.0,
                t_right_m=right if valid else 0.0,
                v_fwd_mps=vf, v_right_mps=vr,
                front_mm=front, left_mm=left, right_mm=rmm, down_mm=down,
                yaw_err_deg=yerr, chase=bool(valid and chase))
            for got, want in zip(row[4:], py_feats):
                self.assertAlmostEqual(got, want, places=5)

    def test_policy_runtime_constants_mirror_firmware_header(self):
        hdr = (_FC / "trained_policy.h").read_text(encoding="utf-8")
        macros = {
            "TRAINED_POLICY_V_MAX": policy_runtime.V_MAX_MPS,
            "TRAINED_POLICY_YAW_MAX": policy_runtime.YAW_MAX_DPS,
            "TRAINED_POLICY_TILT_GAIN": policy_runtime.TILT_GAIN_DEG_PER_MPS,
            "TRAINED_POLICY_TILT_MAX": policy_runtime.TILT_MAX_DEG,
            "TRAINED_POLICY_TARGET_SCALE": policy_runtime.TARGET_SCALE_M,
            "TRAINED_POLICY_VEL_SCALE": policy_runtime.VELOCITY_SCALE_MPS,
            "TRAINED_POLICY_FRONT_BLOCK_MM": policy_runtime.FRONT_BLOCK_MM,
            "TRAINED_POLICY_SIDE_DEFAULT_M": policy_runtime.SIDE_DEFAULT_M,
            "TRAINED_POLICY_ALT_HOLD_MM": policy_runtime.ALT_HOLD_MM,
            "TRAINED_POLICY_YAW_SCALE_DEG": policy_runtime.YAW_ERR_SCALE_DEG,
        }
        for name, value in macros.items():
            m = re.search(rf"#define\s+{name}\s+([0-9.]+)f?", hdr)
            self.assertIsNotNone(m, f"missing {name} in trained_policy.h")
            self.assertAlmostEqual(float(m.group(1)), float(value), places=6)

    def test_exported_policy_header_checksums_are_valid(self):
        import export_to_firmware as exporter
        hdr = (_FC / "trained_policy_data.h").read_text(encoding="utf-8")
        pat = re.compile(
            r'"([a-z_]+)",\s*"(guided|autonomous)",\s*"([^"]*)",\s*'
            r'(-?\d+),\s*([^,]+),\s*0x([0-9A-Fa-f]{8})u,\s*\{\s*'
            r'\{([^}]*)\},\s*\{([^}]*)\},\s*\{([^}]*)\}',
            re.S)
        entries = pat.findall(hdr)
        count = int(re.search(r"#define\s+TRAINED_POLICY_COUNT\s+(\d+)",
                              hdr).group(1))
        self.assertEqual(len(entries), count)
        for name, _regime, _loc, _gen, _val, checksum, *rows in entries:
            w = np.array([[float(x.strip().rstrip("f")) for x in row.split(",")
                           if x.strip()] for row in rows], dtype=np.float64)
            self.assertEqual(w.shape, (3, 10))
            self.assertEqual(f"{exporter.fnv1a_weights(w):08X}",
                             checksum.upper(), f"bad checksum for {name}")

    def test_swarm_tuned_params_match_model_and_cam_uses_them(self):
        import export_to_firmware as exporter
        rendered = exporter.render_swarm_header(_SIM / "models")
        self.assertIsNotNone(rendered)
        header = _CAM / "include" / "swarm_tuned_params.h"
        self.assertEqual(header.read_text(encoding="utf-8"), rendered)
        cfg = (_CAM / "src" / "cam_config.h").read_text(encoding="utf-8")
        self.assertIn("swarm_tuned_params.h", cfg)
        self.assertIn("SWARM_TUNED_MSG_PERIOD_MS", cfg)

    def test_fc_main_feeds_policy_inputs(self):
        main = (_FC / "main.cpp").read_text(encoding="utf-8")
        self.assertIn("trainedPolicyInputsFromBodyTarget", main)
        self.assertIn("&policy_in", main)


if __name__ == "__main__":
    unittest.main()
