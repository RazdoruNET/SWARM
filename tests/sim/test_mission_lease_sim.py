"""SITL: MissionLease epoch ordering and battery/altitude application."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _p in (str(_SIM), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import pybullet as p
except Exception:  # pragma: no cover
    p = None

from protocol import (  # noqa: E402
    MissionLeasePacket,
    SWARM_BATTERY_POLICY_LAST_PASS,
    SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
)


@unittest.skipUnless(p is not None, "pybullet is not installed")
class MissionLeaseSimTests(unittest.TestCase):
    def setUp(self):
        self.client = p.connect(p.DIRECT)

    def tearDown(self):
        p.disconnect(physicsClientId=self.client)

    def test_newer_epoch_wins_and_older_is_ignored(self):
        from virtual_drone import VirtualDrone
        drone = VirtualDrone(2, self.client, (0.0, 0.0, 0.35))
        lease1 = MissionLeasePacket(
            drone_id=2, sector_id=2, backup_sector_id=3, epoch=1, seq=0,
            altitude_layer_mm=350, battery_policy=SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)
        drone.handle_packet("mission_lease", lease1, 1.0, 1.0)
        self.assertEqual(drone.lease_epoch, 1)
        self.assertEqual(drone.altitude_layer_mm, 350)
        self.assertEqual(drone.battery_policy, SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)

        renewal = MissionLeasePacket(
            drone_id=2, sector_id=2, epoch=1, seq=1,
            altitude_layer_mm=500, battery_policy=SWARM_BATTERY_POLICY_LAST_PASS)
        drone.handle_packet("mission_lease", renewal, 2.0, 2.0)
        self.assertEqual(drone.altitude_layer_mm, 500)
        self.assertEqual(drone.battery_policy, SWARM_BATTERY_POLICY_LAST_PASS)

        stale = MissionLeasePacket(
            drone_id=2, sector_id=2, epoch=1, seq=0,
            altitude_layer_mm=650, battery_policy=SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)
        drone.handle_packet("mission_lease", stale, 3.0, 3.0)
        self.assertEqual(drone.altitude_layer_mm, 500)
        self.assertEqual(drone.battery_policy, SWARM_BATTERY_POLICY_LAST_PASS)

        newer = MissionLeasePacket(
            drone_id=2, sector_id=2, epoch=2, seq=0,
            altitude_layer_mm=650, battery_policy=SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)
        drone.handle_packet("mission_lease", newer, 4.0, 4.0)
        self.assertEqual(drone.lease_epoch, 2)
        self.assertEqual(drone.altitude_layer_mm, 650)
        self.assertEqual(drone.battery_policy, SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)


if __name__ == "__main__":
    unittest.main()
