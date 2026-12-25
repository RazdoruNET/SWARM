"""Host tests for SWARM fiber-payload profiles and tracking."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SIM = _ROOT / "sim"
if str(_SIM) not in sys.path:
    sys.path.insert(0, str(_SIM))

from fiber_payload import (  # noqa: E402
    BUDGET_PROFILE,
    HIGH_END_PROFILE,
    FiberObservation,
    FiberPayloadTracker,
)


class FiberPayloadTests(unittest.TestCase):
    def test_profiles_are_distinct(self):
        self.assertEqual(BUDGET_PROFILE.name, "budget")
        self.assertEqual(HIGH_END_PROFILE.name, "high_end")
        self.assertGreater(HIGH_END_PROFILE.mass_g,
                           BUDGET_PROFILE.mass_g)

    def test_budget_tracker_rejects_no_ir(self):
        tracker = FiberPayloadTracker(BUDGET_PROFILE)
        tracker.pair()
        track = tracker.update([
            FiberObservation(line_px=80, ir_power_db=-90,
                             tension_n=1.0, timestamp_s=1.0),
        ])
        self.assertFalse(track.valid)
        self.assertFalse(track.clamp_allowed)

    def test_budget_tracker_can_lock_and_clamp(self):
        tracker = FiberPayloadTracker(BUDGET_PROFILE)
        tracker.pair()
        track = tracker.update([
            FiberObservation(line_px=82, ir_power_db=-45,
                             tension_n=1.0, timestamp_s=1.0),
            FiberObservation(line_px=81, ir_power_db=-44,
                             tension_n=1.2, timestamp_s=1.1),
            FiberObservation(line_px=80, ir_power_db=-43,
                             tension_n=1.1, timestamp_s=1.2),
        ])
        self.assertTrue(track.valid)
        self.assertTrue(track.tension_ok)
        self.assertTrue(track.clamp_allowed)

    def test_over_tension_never_allows_clamp(self):
        tracker = FiberPayloadTracker(HIGH_END_PROFILE)
        tracker.pair()
        track = tracker.update([
            FiberObservation(line_px=320, ir_power_db=-42,
                             tension_n=9.0, timestamp_s=2.0),
        ])
        self.assertFalse(track.tension_ok)
        self.assertFalse(track.clamp_allowed)


if __name__ == "__main__":
    unittest.main()
