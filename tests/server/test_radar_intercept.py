"""Radar dome -> interceptor commands (server coordinator + SITL bridge)."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SERVER = _ROOT / "server"
_SHARED = _ROOT / "shared"
_SIM = _ROOT / "sim"
for _p in (str(_SERVER), str(_SHARED), str(_SIM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as config_module  # noqa: E402
from protocol import (  # noqa: E402
    ControlPacket,
    RadarInterceptPacket,
    RadarTrackPacket,
    SWARM_AUTH_TAG_LEN,
    SWARM_MAGIC_CTRL,
    SWARM_MAGIC_RADAR_INTERCEPT,
    SWARM_RADAR_CLASS_UAV,
    SWARM_RADAR_INTERCEPT_FLAG_ENGAGE,
    SWARM_RADAR_INTERCEPT_FLAG_UAV,
    SWARM_RADAR_INTERCEPT_FLAG_VALID,
    SWARM_RADAR_SOURCE_IWR6843,
    SWARM_RADAR_TRACK_FLAG_UAV,
    SWARM_RADAR_TRACK_FLAG_VALID,
    CTRL_FLAG_RADAR_INTERCEPT,
    compute_auth_tag,
    verify_auth_tag,
)
from radar_tracking import RadarTracker  # noqa: E402
from swarm_coordinator import SwarmCoordinator  # noqa: E402


def _track(target_id, range_mm, az_mdeg=0):
    pkt = RadarTrackPacket(
        source=SWARM_RADAR_SOURCE_IWR6843, node_id=1,
        flags=SWARM_RADAR_TRACK_FLAG_VALID | SWARM_RADAR_TRACK_FLAG_UAV,
        target_class=SWARM_RADAR_CLASS_UAV, target_id=target_id,
        confidence=90, range_mm=range_mm, azimuth_mdeg=az_mdeg,
        elevation_mdeg=0, velocity_mm_s=-1500)
    return RadarTrackPacket.unpack(pkt.pack())


class RadarInterceptCommandTests(unittest.TestCase):
    AUTH_KEY = b"test-auth-key"

    def setUp(self):
        self.cfg = config_module.Config()
        self.cfg.radar_enabled = True
        self.cfg.radar_intercept_enabled = True
        self.cfg.radar_intercept_period_s = 0.0
        self.cfg.radar_track_ttl_s = 2.0
        self.cfg.auth_key = self.AUTH_KEY
        self.sent = []
        self.coordinator = SwarmCoordinator(
            self.cfg,
            send_datagram=lambda ip, data: self.sent.append((ip, data)))
        self.now = 100.0
        for did in range(1, 6):
            d = self.coordinator._ensure_drone(did, f"10.0.0.{did}")
            d.last_packet_time = self.now
        self.tracker = RadarTracker(self.cfg)

    def _dispatch(self):
        assign = self.tracker.assign_interceptors(
            self.coordinator.drone_ids(), self.now)
        self.coordinator.apply_radar_assignments(assign, self.now)
        self.coordinator.tick(self.now + 0.01)

    def _decoded(self, magic):
        out = []
        for ip, data in self.sent:
            if int.from_bytes(data[:4], "little") != magic:
                continue
            body, tag = data[:-SWARM_AUTH_TAG_LEN], data[-SWARM_AUTH_TAG_LEN:]
            self.assertTrue(verify_auth_tag(self.AUTH_KEY, body, tag))
            out.append((ip, body))
        return out

    def test_five_uav_tracks_order_all_five_interceptors(self):
        for i in range(5):
            self.tracker.ingest_track(
                _track(10 + i, range_mm=10000 * (i + 1)), self.now)
        self._dispatch()

        radar_pkts = self._decoded(SWARM_MAGIC_RADAR_INTERCEPT)
        self.assertEqual(len(radar_pkts), 5)
        by_ip = {ip: RadarInterceptPacket.unpack(body)
                 for ip, body in radar_pkts}
        for did in range(1, 6):
            pkt = by_ip[f"10.0.0.{did}"]
            self.assertTrue(pkt.valid())
            self.assertEqual(pkt.drone_id, did)
            self.assertEqual(pkt.target_id, 9 + did)  # nearest track first
            self.assertEqual(pkt.flags,
                             SWARM_RADAR_INTERCEPT_FLAG_VALID |
                             SWARM_RADAR_INTERCEPT_FLAG_ENGAGE |
                             SWARM_RADAR_INTERCEPT_FLAG_UAV)
            self.assertEqual(pkt.x_cm, 1000 * did)
            self.assertEqual(pkt.range_cm, 1000 * did)

        controls = self._decoded(SWARM_MAGIC_CTRL)
        self.assertEqual(len(controls), 5)
        for _ip, body in controls:
            ctrl = ControlPacket.unpack(body)
            self.assertTrue(ctrl.valid())
            self.assertNotEqual(ctrl.flags & CTRL_FLAG_RADAR_INTERCEPT, 0)

    def test_contact_expiry_clears_intercept_flag(self):
        self.tracker.ingest_track(_track(7, range_mm=20000), self.now)
        self._dispatch()
        self.sent.clear()

        self.now += 3.0
        self.tracker.expire(self.now)
        for d in self.coordinator.drones.values():
            d.last_packet_time = self.now
        self._dispatch()
        self.assertEqual(self._decoded(SWARM_MAGIC_RADAR_INTERCEPT), [])
        for _ip, body in self._decoded(SWARM_MAGIC_CTRL):
            ctrl = ControlPacket.unpack(body)
            self.assertEqual(ctrl.flags & CTRL_FLAG_RADAR_INTERCEPT, 0)

    def test_udp_signed_packet_parsed_by_sitl_bridge(self):
        import sim_net_bridge
        pkt = RadarInterceptPacket(
            drone_id=2, node_id=1, target_id=7,
            flags=SWARM_RADAR_INTERCEPT_FLAG_VALID |
                  SWARM_RADAR_INTERCEPT_FLAG_ENGAGE |
                  SWARM_RADAR_INTERCEPT_FLAG_UAV,
            target_class=SWARM_RADAR_CLASS_UAV,
            x_cm=2500, y_cm=-500, z_cm=300, range_cm=2550,
            confidence=88)
        raw = pkt.pack()
        raw += compute_auth_tag(self.AUTH_KEY, raw)
        orig = sim_net_bridge._AUTH_KEY
        try:
            sim_net_bridge._AUTH_KEY = self.AUTH_KEY
            parsed = sim_net_bridge._parse_server_packet(raw)
        finally:
            sim_net_bridge._AUTH_KEY = orig
        self.assertIsNotNone(parsed)
        kind, decoded = parsed
        self.assertEqual(kind, "radar_intercept")
        self.assertTrue(decoded.valid())
        self.assertEqual(decoded.x_cm, 2500)


if __name__ == "__main__":
    unittest.main()
