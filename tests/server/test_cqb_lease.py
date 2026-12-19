"""MissionLease carries SWARM_LEASE_FLAG_CQB when SWARM_CQB=1."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SERVER = _ROOT / "server"
_SHARED = _ROOT / "shared"
for _p in (str(_SERVER), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as config_module  # noqa: E402
from protocol import (  # noqa: E402
    MissionLeasePacket,
    SWARM_AUTH_TAG_LEN,
    SWARM_LEASE_FLAG_CQB,
    SWARM_MAGIC_MISSION_LEASE,
    SWARM_STATE_ARMED,
    verify_auth_tag,
)
from swarm_coordinator import SwarmCoordinator  # noqa: E402


class CqbLeaseTests(unittest.TestCase):
    AUTH_KEY = b"cqb-lease-test-key"

    def _sent_lease_flags(self, enabled: bool) -> int:
        cfg = config_module.Config()
        cfg.auth_key = self.AUTH_KEY
        cfg.cqb_enabled = enabled
        cfg.dock_nav_enabled = False
        sent = []
        coord = SwarmCoordinator(
            cfg, send_datagram=lambda ip, raw: sent.append((ip, raw)))
        d = coord._ensure_drone(1, "10.0.0.11")
        d.ip = "10.0.0.11"
        d.last_packet_time = 100.0
        d.last_telemetry_time = 100.0
        d.last_mission_time = 100.0
        d.last_cam_config_time = 100.0
        d.state = SWARM_STATE_ARMED
        d.phase = "ARMED"
        coord.tick(100.0)
        for ip, raw in sent:
            if len(raw) == 32 + SWARM_AUTH_TAG_LEN and \
                    int.from_bytes(raw[:4], "little") == SWARM_MAGIC_MISSION_LEASE:
                self.assertTrue(verify_auth_tag(self.AUTH_KEY, raw[:32],
                                                raw[32:]))
                return MissionLeasePacket.unpack(raw[:32]).flags
        self.fail("no MissionLeasePacket sent")

    def test_flag_enabled_and_disabled(self):
        self.assertTrue(self._sent_lease_flags(True) & SWARM_LEASE_FLAG_CQB)
        self.assertFalse(self._sent_lease_flags(False) & SWARM_LEASE_FLAG_CQB)


if __name__ == "__main__":
    unittest.main()
