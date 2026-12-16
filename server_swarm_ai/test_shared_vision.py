"""Unit tests for server-side fused swarm vision (shared contact)."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_SHARED = _ROOT.parent / "shared"
for _p in (str(_ROOT), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as config_module  # noqa: E402
from protocol import (  # noqa: E402
    CTRL_FLAG_TARGET_FOUND,
    SWARM_MAGIC_CTRL,
    SWARM_STATE_ARMED,
    ControlPacket,
)
from swarm_coordinator import SwarmCoordinator  # noqa: E402
from vision_engine import TargetDetection  # noqa: E402


class SharedContactTests(unittest.TestCase):
    def _armed_coordinator(self, now):
        cfg = config_module.Config()
        coord = SwarmCoordinator(cfg)
        sent = []
        coord.send_datagram = lambda ip, data: sent.append((ip, data))
        for did, ip in ((1, "10.0.0.11"), (2, "10.0.0.12")):
            d = coord._ensure_drone(did, ip)
            d.ip = ip
            d.last_packet_time = now
            d.last_telemetry_time = now
            d.last_mission_time = now
            d.last_cam_config_time = now
            d.phase = "ARMED"
            d.state = SWARM_STATE_ARMED
        return coord, sent

    def test_contact_fused_and_propagated_to_all_drones(self):
        now = time.monotonic()
        coord, sent = self._armed_coordinator(now)
        coord.update_detection(
            1, TargetDetection(found=True, confidence=0.8, distance_mm=1200), now)
        self.assertTrue(coord.shared_contact_active(now))
        self.assertEqual(coord.shared_contact_source, 1)

        # A weaker second sighting does not displace the primary witness.
        coord.update_detection(
            2, TargetDetection(found=True, confidence=0.4, distance_mm=1500), now)
        self.assertEqual(coord.shared_contact_source, 1)

        sent.clear()
        coord.tick(now + 0.01)
        flags_by_drone = {}
        for _ip, data in sent:
            if len(data) < 24:
                continue
            pkt = ControlPacket.unpack(data[:24])
            if pkt.magic == SWARM_MAGIC_CTRL:
                flags_by_drone[pkt.drone_id] = pkt.flags
        self.assertEqual(set(flags_by_drone), {1, 2})
        for did, flags in flags_by_drone.items():
            self.assertTrue(flags & CTRL_FLAG_TARGET_FOUND,
                            f"drone {did} did not receive shared TARGET_FOUND")

    def test_shared_contact_expires(self):
        now = time.monotonic()
        coord, _sent = self._armed_coordinator(now)
        coord.update_detection(
            1, TargetDetection(found=True, confidence=0.9), now)
        self.assertTrue(coord.shared_contact_active(now))
        coord.expire_detections(now + 1.5)
        self.assertFalse(coord.shared_contact_active(now + 1.5))
        self.assertIsNone(coord.shared_contact_source)


if __name__ == "__main__":
    unittest.main()
