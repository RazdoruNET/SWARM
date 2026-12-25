"""Protocol tests for low-battery policy and 3-hop relay default."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SHARED = _ROOT / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from protocol import (  # noqa: E402
    ControlPacket,
    MissionTargetPacket,
    SWARM_BATTERY_POLICY_LAST_PASS,
    SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
    SWARM_RELAY_DEFAULT_TTL,
    RadarTrackPacket,
    SWARM_RADAR_CLASS_UAV,
    SWARM_RADAR_SOURCE_IWR6843,
    SwarmBeaconPacket,
    SwarmMissionPacket,
)


class BatteryPolicyProtocolTests(unittest.TestCase):
    def test_relay_default_is_sixteen_hops(self):
        self.assertEqual(SWARM_RELAY_DEFAULT_TTL, 16)
        self.assertEqual(SwarmBeaconPacket().ttl, 16)
        self.assertEqual(SwarmMissionPacket().ttl, 16)

    def test_control_packet_battery_policy_roundtrip(self):
        pkt = ControlPacket(drone_id=2, seq=7)
        pkt.battery_policy = SWARM_BATTERY_POLICY_LAST_PASS
        self.assertEqual(pkt.reserved, SWARM_BATTERY_POLICY_LAST_PASS)
        raw = pkt.pack()
        parsed = ControlPacket.unpack(raw)
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.battery_policy, SWARM_BATTERY_POLICY_LAST_PASS)
        self.assertEqual(parsed.seq, 7)

    def test_radar_track_physical_bounds(self):
        pkt = RadarTrackPacket(
            source=SWARM_RADAR_SOURCE_IWR6843,
            target_class=SWARM_RADAR_CLASS_UAV,
            confidence=90,
            range_mm=20000,
            azimuth_mdeg=45000,
            elevation_mdeg=-5000,
        )
        pkt = RadarTrackPacket.unpack(pkt.pack())
        self.assertTrue(pkt.valid())

        pkt.range_mm = 100001
        pkt = RadarTrackPacket.unpack(pkt.pack())
        self.assertFalse(pkt.valid())
        pkt.range_mm = 20000
        pkt.confidence = 101
        pkt = RadarTrackPacket.unpack(pkt.pack())
        self.assertFalse(pkt.valid())

    def test_mission_target_battery_policy_roundtrip(self):
        pkt = MissionTargetPacket(
            drone_id=3,
            reserved=SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
        )
        parsed = MissionTargetPacket.unpack(pkt.pack())
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.battery_policy,
                         SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)
        parsed.battery_policy = SWARM_BATTERY_POLICY_LAST_PASS
        self.assertEqual(parsed.reserved, SWARM_BATTERY_POLICY_LAST_PASS)


if __name__ == "__main__":
    unittest.main()
