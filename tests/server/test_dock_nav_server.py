"""Server -> CAM DockNavPacket broadcast, charging status and labels."""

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
    DockNavPacket,
    SWARM_AUTH_TAG_LEN,
    SWARM_DOCK_NAV_FLAG_BEACON_VALID,
    SWARM_DOCK_NAV_FLAG_CHARGING,
    SWARM_DOCK_NAV_FLAG_COORDS_VALID,
    SWARM_DOCK_NAV_FLAG_FULL,
    SWARM_DOCK_NAV_FLAG_VALID,
    SWARM_MAGIC_DOCK_NAV,
    SWARM_STATE_ARMED,
    SWARM_STATE_CHARGING,
    SWARM_STATE_RETURN_TO_CHARGE,
    verify_auth_tag,
)
from swarm_coordinator import SwarmCoordinator  # noqa: E402


class DockNavServerTests(unittest.TestCase):
    AUTH_KEY = b"dock-server-test-key"

    def setUp(self):
        self.now = 100.0
        self.cfg = config_module.Config()
        self.cfg.auth_key = self.AUTH_KEY
        self.cfg.dock_nav_enabled = True
        self.cfg.dock_nav_period_s = 0.5
        self.cfg.dock_id = 7
        self.cfg.dock_x_cm = 250
        self.cfg.dock_y_cm = -125
        self.cfg.dock_z_cm = 10
        self.cfg.dock_pad_radius_cm = 40
        self.cfg.mission_lease_period_s = 10.0
        self.cfg.mission_lease_enabled = False
        self.sent = []
        self.coord = SwarmCoordinator(
            self.cfg, send_datagram=lambda ip, d: self.sent.append((ip, d)))
        d = self.coord._ensure_drone(1, "10.0.0.11")
        d.ip = "10.0.0.11"
        d.last_packet_time = self.now
        d.last_telemetry_time = self.now
        d.last_mission_time = self.now
        d.last_cam_config_time = self.now
        d.last_lease_time = self.now
        d.phase = "ARMED"
        d.state = SWARM_STATE_ARMED
        self.drone = d

    def _dock_packets(self):
        out = []
        for ip, raw in self.sent:
            if len(raw) != 34 + SWARM_AUTH_TAG_LEN:
                continue
            if int.from_bytes(raw[:4], "little") != SWARM_MAGIC_DOCK_NAV:
                continue
            self.assertEqual(ip, "10.0.0.11")
            self.assertTrue(verify_auth_tag(self.AUTH_KEY, raw[:34],
                                            raw[34:]))
            pkt = DockNavPacket.unpack(raw[:34])
            self.assertTrue(pkt.valid())
            out.append(pkt)
        return out

    def test_broadcast_fields_crc_hmac_and_period(self):
        self.coord.tick(self.now)
        pkts = self._dock_packets()
        self.assertEqual(len(pkts), 1)
        pkt = pkts[0]
        self.assertEqual(pkt.drone_id, 1)
        self.assertEqual(pkt.dock_id, 7)
        self.assertEqual((pkt.x_cm, pkt.y_cm, pkt.z_cm), (250, -125, 10))
        self.assertEqual(pkt.pad_radius_cm, 40)
        self.assertEqual(pkt.flags,
                         SWARM_DOCK_NAV_FLAG_VALID |
                         SWARM_DOCK_NAV_FLAG_COORDS_VALID)
        self.assertEqual(pkt.seq, 0)

        self.sent.clear()
        self.coord.tick(self.now + 0.2)
        self.assertEqual(self._dock_packets(), [])
        self.coord.tick(self.now + 0.55)
        pkts = self._dock_packets()
        self.assertEqual(len(pkts), 1)
        self.assertEqual(pkts[0].seq, 1)

    def test_beacon_charge_flags_and_status_labels(self):
        self.cfg.dock_beacon_enabled = True
        self.cfg.dock_beacon_bearing_cdeg = 1234
        self.cfg.dock_beacon_range_cm = 512
        self.cfg.dock_charge_current_ma = 1200
        self.cfg.dock_charge_voltage_mv = 16800
        self.cfg.dock_full = True
        self.coord.tick(self.now)
        pkt = self._dock_packets()[0]
        want = (SWARM_DOCK_NAV_FLAG_VALID |
                SWARM_DOCK_NAV_FLAG_COORDS_VALID |
                SWARM_DOCK_NAV_FLAG_BEACON_VALID |
                SWARM_DOCK_NAV_FLAG_CHARGING |
                SWARM_DOCK_NAV_FLAG_FULL)
        self.assertEqual(pkt.flags, want)
        self.assertEqual(pkt.beacon_bearing_cdeg, 1234)
        self.assertEqual(pkt.beacon_range_cm, 512)
        self.assertEqual(pkt.charge_current_ma, 1200)
        self.assertEqual(pkt.charge_voltage_mv, 16800)

        self.drone.state = SWARM_STATE_CHARGING
        self.assertEqual(self.drone.status_label(), "CHARGING")
        self.drone.state = SWARM_STATE_RETURN_TO_CHARGE
        self.assertEqual(self.drone.status_label(), "RETURN")

    def test_disable_suppresses_broadcast(self):
        self.cfg.dock_nav_enabled = False
        self.coord.tick(self.now)
        self.assertEqual(self._dock_packets(), [])


if __name__ == "__main__":
    unittest.main()
