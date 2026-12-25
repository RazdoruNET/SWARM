"""Safety tests for acoustic status and echo-ranging."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SIM = _ROOT / "sim"
if str(_SIM) not in sys.path:
    sys.path.insert(0, str(_SIM))

from acoustic_swarm import (  # noqa: E402
    AcousticEchoLocator,
    pattern_for,
    safe_motor_limit,
)


class AcousticSwarmTests(unittest.TestCase):
    def test_status_patterns_are_never_thrust_pulses(self):
        for name in (
            "ACK", "TARGET_FOUND", "LINK_LOST",
            "MOTHERSHIP_OFFLINE", "LOW_BATTERY",
        ):
            pattern = pattern_for(name)
            self.assertEqual(pattern.throttle_delta_limit, 0.0)

    def test_motor_limit_is_bounded(self):
        self.assertEqual(safe_motor_limit(500.0, 40.0, 450.0), 460.0)
        self.assertEqual(safe_motor_limit(500.0, 40.0, 800.0), 540.0)
        self.assertEqual(safe_motor_limit(500.0, 40.0, 100.0), 460.0)

    def test_echo_distance_uses_round_trip(self):
        locator = AcousticEchoLocator()
        self.assertAlmostEqual(
            locator.distance_from_delay_ms(100.0),
            17.15,
            places=2,
        )

    def test_echo_rejects_low_snr(self):
        locator = AcousticEchoLocator(
            background_noise_db=35.0,
            snr_required_db=12.0,
        )
        result = locator.localize([40.0], [40.0])
        self.assertIsNone(result.distance_m)
        self.assertLess(result.confidence, 0.1)


if __name__ == "__main__":
    unittest.main()
