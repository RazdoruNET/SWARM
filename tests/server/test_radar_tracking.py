"""Server radar-dome ingestion: coordinates, TTL, assignment, UDP decode."""

from __future__ import annotations

import math
import sys
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SERVER = _ROOT / "server"
_SHARED = _ROOT / "shared"
for _p in (str(_SERVER), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as config_module  # noqa: E402
from net_udp import NetworkEngine  # noqa: E402
from protocol import (  # noqa: E402
    RadarStatusPacket,
    RadarTrackPacket,
    SWARM_RADAR_CLASS_HUMAN,
    SWARM_RADAR_CLASS_UAV,
    SWARM_RADAR_SOURCE_IWR6843,
    SWARM_RADAR_STATUS_FLAG_RADAR_OK,
    SWARM_RADAR_TRACK_FLAG_HUMAN,
    SWARM_RADAR_TRACK_FLAG_UAV,
    SWARM_RADAR_TRACK_FLAG_VALID,
)
from radar_tracking import RadarTracker  # noqa: E402


def _track(node_id=1, target_id=7, uav=True, range_mm=50000,
           az_mdeg=0, el_mdeg=0, **kw):
    cls = SWARM_RADAR_CLASS_UAV if uav else SWARM_RADAR_CLASS_HUMAN
    flags = SWARM_RADAR_TRACK_FLAG_VALID | (
        SWARM_RADAR_TRACK_FLAG_UAV if uav else SWARM_RADAR_TRACK_FLAG_HUMAN)
    pkt = RadarTrackPacket(
        source=SWARM_RADAR_SOURCE_IWR6843, node_id=node_id, flags=flags,
        target_class=cls, target_id=target_id, confidence=90,
        range_mm=range_mm, azimuth_mdeg=az_mdeg, elevation_mdeg=el_mdeg,
        velocity_mm_s=-5000, snr_db_x10=180, extra_x10=120, **kw)
    return RadarTrackPacket.unpack(pkt.pack())


class RadarTrackerTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config_module.Config()
        self.cfg.radar_enabled = True
        self.cfg.radar_track_ttl_s = 2.0
        self.cfg.radar_node_timeout_s = 5.0
        self.tracker = RadarTracker(self.cfg)

    def test_track_coordinates_and_summary(self):
        c = self.tracker.ingest_track(
            _track(range_mm=50000, az_mdeg=90000, el_mdeg=0), 10.0)
        self.assertIsNotNone(c)
        self.assertAlmostEqual(c.range_m, 50.0)
        self.assertAlmostEqual(c.x_m, 0.0, places=6)
        self.assertAlmostEqual(c.y_m, 50.0, places=6)
        self.assertAlmostEqual(c.z_m, 0.0, places=6)
        self.assertTrue(c.is_uav)
        s = self.tracker.summary(10.1)
        self.assertEqual(s["tracks"], 1)
        self.assertEqual(s["uav_tracks"], 1)
        self.assertTrue(s["uav_alert"])
        human = self.tracker.ingest_track(
            _track(target_id=9, uav=False, range_mm=12000), 10.0)
        self.assertTrue(human.is_human)
        self.assertEqual(self.tracker.summary(10.2)["human_tracks"], 1)

    def test_expiry_and_node_status(self):
        pkt = RadarStatusPacket(
            source=SWARM_RADAR_SOURCE_IWR6843, node_id=1,
            state=2, flags=SWARM_RADAR_STATUS_FLAG_RADAR_OK,
            target_count=1, pan_mdeg=45000, tilt_mdeg=-5000,
            breath_bpm_x10=160, heart_bpm_x10=720, vital_confidence=80)
        packed = RadarStatusPacket.unpack(pkt.pack())
        self.tracker.ingest_status(packed, 10.0)
        self.tracker.ingest_track(_track(), 10.0)
        self.assertEqual(self.tracker.summary(10.5)["nodes"], 1)
        self.assertEqual(self.tracker.nodes[1]["pan_deg"], 45.0)
        self.tracker.expire(12.5)
        self.assertEqual(self.tracker.summary(12.5)["tracks"], 0)
        self.assertEqual(self.tracker.summary(12.5)["nodes"], 1)
        self.tracker.expire(16.0)
        self.assertEqual(self.tracker.summary(16.0)["nodes"], 0)

    def test_deterministic_interceptor_assignment(self):
        self.tracker.ingest_track(_track(target_id=1, range_mm=40000), 10.0)
        self.tracker.ingest_track(_track(target_id=2, range_mm=15000), 10.0)
        self.tracker.ingest_track(_track(target_id=3, range_mm=25000), 10.0)
        assign = self.tracker.assign_interceptors([1, 2, 3, 4, 5], 10.1)
        self.assertEqual(len(assign), 3)
        self.assertEqual(assign[1].target_id, 2)  # nearest first
        self.assertEqual(assign[2].target_id, 3)
        self.assertEqual(assign[3].target_id, 1)
        again = self.tracker.assign_interceptors([5, 4, 3, 2, 1], 10.2)
        self.assertEqual({d: c.target_id for d, c in again.items()},
                         {d: c.target_id for d, c in assign.items()})

    def test_bad_crc_is_ignored(self):
        raw = bytearray(_track().pack())
        raw[10] ^= 0x01
        pkt = RadarTrackPacket.unpack(bytes(raw))
        self.assertIsNone(self.tracker.ingest_track(pkt, 10.0))
        self.assertEqual(self.tracker.packets, 0)
        self.assertGreaterEqual(self.tracker.bad_packets, 1)

    def test_udp_radar_dispatch(self):
        received = []
        cfg = config_module.Config()
        cfg.radar_allowed_ips = ()
        engine = NetworkEngine(
            cfg, on_video=lambda d, a: None, on_telemetry=lambda p, a, r: None,
            on_cam_status=lambda p, a, r: None,
            on_radar=lambda pkt, addr: received.append((pkt, addr)))
        raw = _track().pack()
        engine._handle_radar(raw, ("127.0.0.1", 50000))
        self.assertEqual(len(received), 1)
        self.assertIsInstance(received[0][0], RadarTrackPacket)
        bad = bytearray(raw)
        bad[5] ^= 0xFF
        engine._handle_radar(bytes(bad), ("127.0.0.1", 50000))
        self.assertEqual(len(received), 1)
        status = RadarStatusPacket(
            source=SWARM_RADAR_SOURCE_IWR6843, node_id=1).pack()
        engine._handle_radar(status, ("127.0.0.1", 50000))
        self.assertEqual(len(received), 2)


if __name__ == "__main__":
    unittest.main()
