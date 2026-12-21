"""Parity and behaviour tests for the detailed magnetic detector simulation."""

from __future__ import annotations

import math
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
for _p in (str(_SIM), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mag_detector  # noqa: E402


def _compiler():
    for name in ("c++", "clang++", "g++"):
        path = shutil.which(name)
        if path:
            return path
    return None


_ONBOARD_HARNESS = r'''
#include "onboard_dsp.h"
#include "onboard_tracker.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    int count = atoi(argv[1]);
    onboardDspInit(16000.0f);
    onboardTrackerInit();
    int16_t w[512];
    for (int k = 0; k < count; ++k) {
        if (fread(w, 2, 512, stdin) != 512) return 2;
        OnboardRpmSnapshot rpm{};
        rpm.valid = true;
        rpm.rpm[0] = rpm.rpm[1] = rpm.rpm[2] = rpm.rpm[3] = 10000;
        rpm.pole_pairs = 7;
        rpm.max_electrical_hz_x10 = 11660;
        OnboardDetection d = onboardAnalyze(w, 512, rpm);
        OnboardTrackOutput o = onboardTrackerUpdate(d, 12.0f, (uint32_t)(k * 8));
        printf("%d %.4f %.3f %.3f %.3f %u %d %d %d | %d %d %d %d %u %.3f %.3f %.3f %d %d\n",
               d.valid, d.freq_hz, d.snr_db, d.amp_db, d.noise_floor_db,
               (unsigned)d.peak_raw, d.harmonic, d.saturated, d.rpm_cancelled,
               o.alert, o.track_valid, (int)o.trend, (int)o.confidence,
               (unsigned)o.freq_hz, o.snr_db, o.amp_db, o.noise_floor_db,
               o.trend, o.matched);
    }
    return 0;
}
'''

_PERIMETER_HARNESS = r'''
#include "perimeter_dsp.h"
#include "perimeter_tracker.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    int count = atoi(argv[1]);
    perimeterDspInit(16000.0f, 8388608.0f);
    perimeterTrackerInit();
    int32_t w[4096];
    for (int k = 0; k < count; ++k) {
        if (fread(w, 4, 4096, stdin) != 4096) return 2;
        PerimeterDetection d = perimeterAnalyze(w, 4096);
        PerimeterTrackOutput o = perimeterTrackerUpdate(d, 12.0f, (uint32_t)(k * 64));
        printf("%d %.4f %.3f %.3f %.3f %u %d %d | %d %d %d %d %u %.3f %.3f %.3f %d %d\n",
               d.valid, d.freq_hz, d.snr_db, d.amp_db, d.noise_floor_db,
               (unsigned)d.peak_raw, d.harmonic, d.saturated,
               o.alert, o.track_valid, (int)o.trend, (int)o.confidence,
               (unsigned)o.freq_hz, o.snr_db, o.amp_db, o.noise_floor_db,
               o.trend, o.matched);
    }
    return 0;
}
'''

_MAG_HARNESS = r'''
#include "mag_dsp.h"
#include "mag_tracker.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    int count = atoi(argv[1]);
    magDspInit(16000.0f);
    magTrackerInit();
    int16_t w[2048];
    for (int k = 0; k < count; ++k) {
        if (fread(w, 2, 2048, stdin) != 2048) return 2;
        MagDetection d = magAnalyzeWindow(w, 2048);
        MagTrackOutput o = magTrackerUpdate(d, 12.0f, (uint32_t)(k * 128));
        printf("%d %.4f %.3f %.3f %.3f %u %d %d | %d %d %d %d %u %.3f %.3f %.3f %d %d\n",
               d.valid, d.freq_hz, d.snr_db, d.amp_db, d.noise_floor_db,
               (unsigned)d.peak_raw, d.harmonic, d.saturated,
               o.alert, o.track_valid, (int)o.trend, (int)o.confidence,
               (unsigned)o.freq_hz, o.snr_db, o.amp_db, o.noise_floor_db,
               o.trend, o.matched);
    }
    return 0;
}
'''


class MagDetectorFirmwareParityTests(unittest.TestCase):
    def _run_parity(self, variant: str):
        compiler = _compiler()
        if compiler is None:
            self.skipTest("no host C++ compiler")
        rng = np.random.default_rng(17)
        if variant == "onboard":
            n, count, dtype = 512, 28, np.int16
            harness, extra_src = _ONBOARD_HARNESS, ("onboard_dsp.cpp", "onboard_tracker.cpp")
            inc = _ROOT / "firmware" / "onboard" / "src"
            fs = 16000.0
            t = np.arange(n) / fs
            windows = []
            for k in range(count):
                amp = 70.0 if k < 18 else 0.0
                x = 2048 + amp * np.sin(2 * math.pi * 1830.0 * t + 0.3) \
                    + rng.normal(0, 11.0, n)
                windows.append(np.clip(np.round(x), 0, 4095).astype(np.int16))
        elif variant == "perimeter":
            n, count, dtype = 4096, 16, np.int32
            harness, extra_src = _PERIMETER_HARNESS, ("perimeter_dsp.cpp", "perimeter_tracker.cpp")
            inc = _ROOT / "firmware" / "perimeter" / "src"
            fs = 16000.0
            t = np.arange(n) / fs
            windows = []
            for k in range(count):
                amp = 220000.0 if k < 11 else 0.0
                x = 12.0 * np.sin(2 * math.pi * 1830.0 * t + 0.2) \
                    + amp * np.sin(2 * math.pi * 2150.0 * t + 0.5) \
                    + rng.normal(0, 18000.0, n)
                windows.append(np.clip(np.round(x), -8388607, 8388607).astype(np.int32))
        else:
            n, count, dtype = 2048, 14, np.int16
            harness, extra_src = _MAG_HARNESS, ("mag_dsp.cpp", "mag_tracker.cpp")
            inc = _ROOT / "firmware" / "mag" / "src"
            fs = 16000.0
            t = np.arange(n) / fs
            windows = []
            for k in range(count):
                amp = 90.0 if k < 10 else 0.0
                x = 2048 + amp * np.sin(2 * math.pi * 1470.0 * t + 0.1) \
                    + rng.normal(0, 12.0, n)
                windows.append(np.clip(np.round(x), 0, 4095).astype(np.int16))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "harness.cpp"
            src.write_text(harness, encoding="utf-8")
            exe = tmp / "harness"
            cmd = [compiler, "-std=c++11", "-O2", "-I", str(inc), "-I", str(_SHARED),
                   str(src)] + [str(inc / f) for f in extra_src] + ["-o", str(exe)]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            payload = b"".join(w.tobytes() for w in windows)
            proc = subprocess.run([str(exe), str(count)], input=payload,
                                  check=True, capture_output=True)
        lines = [ln.strip() for ln in proc.stdout.decode().splitlines() if ln.strip()]
        self.assertEqual(len(lines), count)

        dsp = mag_detector.MagDetectorDsp(variant)
        trk = mag_detector.MagTracker(variant)
        if variant == "onboard":
            rpm = mag_detector.RpmState(
                valid=True, motors=(10000, 10000, 10000, 10000),
                pole_pairs=7, max_electrical_hz_x10=11660)
            period_ms = 8
        elif variant == "perimeter":
            rpm = None
            period_ms = 64
        else:
            rpm = None
            period_ms = 128
        for k, (win, line) in enumerate(zip(windows, lines)):
            parts = [p.strip() for p in line.split("|")]
            cdet = [float(x) for x in parts[0].split()]
            ctrk = [float(x) for x in parts[1].split()]
            det = dsp.analyze(win, rpm)
            tr = trk.update(det, 12.0, k * period_ms)
            self.assertEqual(int(det.valid), int(cdet[0]), f"{variant} win {k} valid")
            if det.valid:
                self.assertAlmostEqual(det.freq_hz, cdet[1], delta=0.02,
                                       msg=f"{variant} win {k} freq")
                self.assertAlmostEqual(det.snr_db, cdet[2], delta=0.08)
                self.assertAlmostEqual(det.amp_db, cdet[3], delta=0.08)
                self.assertAlmostEqual(det.noise_floor_db, cdet[4], delta=0.08)
                self.assertLessEqual(abs(det.peak_raw - int(cdet[5])), 1)
                self.assertEqual(int(det.harmonic), int(cdet[6]))
                self.assertEqual(int(det.saturated), int(cdet[7]))
            self.assertEqual(int(tr.alert), int(ctrk[0]), f"{variant} win {k} alert")
            self.assertEqual(int(tr.track_valid), int(ctrk[1]))
            self.assertEqual(int(tr.trend), int(ctrk[2]))
            self.assertEqual(int(tr.confidence), int(ctrk[3]))
            if tr.track_valid:
                self.assertEqual(int(round(tr.freq_hz)), int(ctrk[4]),
                                 f"{variant} win {k} track freq")
                self.assertAlmostEqual(tr.snr_db, ctrk[5], delta=0.08)
                self.assertAlmostEqual(tr.amp_db, ctrk[6], delta=0.08)
            self.assertEqual(int(tr.matched), int(ctrk[9]))

    def test_onboard_dsp_tracker_parity(self):
        self._run_parity("onboard")

    def test_perimeter_dsp_tracker_parity(self):
        self._run_parity("perimeter")

    def test_mag_dsp_tracker_parity(self):
        self._run_parity("mag")


class MagSensorBehaviourTests(unittest.TestCase):
    def test_onboard_detects_foreign_drone_with_rpm_masking(self):
        sim = mag_detector.MagSensorSim("onboard", seed=3)
        rpm = mag_detector.make_rpm_state([500, 500, 500, 500])
        src = [mag_detector.MagneticSource("e", 3.0, 0.0, 0.0, 2140.0,
                                           moment=1.0)]
        tr = None
        for k in range(30):
            tr = sim.update(0.04, (k + 1) * 0.04, src, rpm)
        self.assertTrue(tr.alert)
        self.assertGreaterEqual(tr.confidence, 35)
        self.assertAlmostEqual(tr.freq_hz, 2140.0, delta=8.0)
        self.assertTrue(sim.last_detection.rpm_cancelled)
        # No target: the same sensor must stay quiet.
        sim2 = mag_detector.MagSensorSim("onboard", seed=3)
        alerts = 0
        for k in range(60):
            tr2 = sim2.update(0.04, (k + 1) * 0.04, [], rpm)
            alerts += 1 if tr2.alert else 0
        self.assertEqual(alerts, 0)

    def test_onboard_range_falls_with_distance(self):
        rpm = mag_detector.make_rpm_state([500, 500, 500, 500])
        amps = []
        for dist in (2.0, 6.0):
            sim = mag_detector.MagSensorSim("onboard", seed=5)
            src = [mag_detector.MagneticSource("e", dist, 0.0, 0.0, 1830.0)]
            for k in range(20):
                tr = sim.update(0.04, (k + 1) * 0.04, src, rpm)
            amps.append(tr.amp_db)
        self.assertGreater(amps[0], amps[1] + 14.0)

    def test_perimeter_localization_is_moment_invariant(self):
        nodes = [(-4.0, 0.0, 1.2), (4.4, 0.5, 1.2),
                 (0.3, 4.6, 1.2), (-0.4, -3.8, 1.2)]
        for moment in (0.55, 1.0):
            net = mag_detector.PerimeterMagNetwork(nodes, seed=5)
            src = [mag_detector.MagneticSource("e", 1.5, 2.2, 1.2,
                                               2140.0, moment=moment)]
            fix = mag_detector.PerimeterFix()
            for k in range(80):
                fix = net.update(0.08, (k + 1) * 0.08, src)
            self.assertTrue(fix.valid, f"moment {moment}")
            err = math.hypot(fix.x - 1.5, fix.y - 2.2)
            self.assertLess(err, 0.6, f"moment {moment} err={err:.2f}")

    def test_perimeter_tracks_moving_target(self):
        angles = (0.15, 1.05, 1.95, 2.75, 3.65, 4.85)
        radii = (1.02, 0.78, 1.18, 0.86, 1.12, 0.94)
        heights = (1.1, 1.3, 1.2, 1.05, 1.28, 1.16)
        nodes = [(math.cos(a) * 6.0 * r, math.sin(a) * 6.0 * r, h)
                 for a, r, h in zip(angles, radii, heights)]
        net = mag_detector.PerimeterMagNetwork(nodes, seed=9)
        errs = []
        for k in range(60):
            t = (k + 1) * 0.08
            x, y = 1.5, 2.2 + 1.2 * t
            fx = net.update(0.08, t, [mag_detector.MagneticSource(
                "e", x, y, 1.2, 2140.0, moment=0.55)])
            if fx.valid and k > 35:
                errs.append(math.hypot(fx.x - x, fx.y - y))
        self.assertGreater(len(errs), 5)
        self.assertLess(sum(errs) / len(errs), 1.2)

    def test_mag_tracker_confirm_and_release(self):
        cfg = mag_detector.CONFIGS["onboard"]
        trk = mag_detector.MagTracker("onboard")
        det = mag_detector.MagDetection(
            valid=True, freq_hz=1830.0, snr_db=25.0, amp_db=-20.0,
            noise_floor_db=-60.0, peak_raw=1200)
        outs = [trk.update(det, 12.0, i * 8) for i in range(cfg.confirm_windows)]
        self.assertTrue(outs[-1].track_valid)
        self.assertTrue(outs[-1].alert)
        empty = mag_detector.MagDetection()
        # Release after >release_windows misses.
        for i in range(cfg.release_windows + 2):
            out = trk.update(empty, 12.0, 100 + i * 8)
        self.assertFalse(out.track_valid)
        self.assertFalse(out.alert)


if __name__ == "__main__":
    unittest.main()
