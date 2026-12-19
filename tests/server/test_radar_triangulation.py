"""Multi-post "Периметр" radar triangulation/fusion on the server."""

from __future__ import annotations

import math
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
    RadarInterceptPacket,
    RadarTrackPacket,
    SWARM_AUTH_TAG_LEN,
    SWARM_MAGIC_RADAR_INTERCEPT,
    SWARM_RADAR_CLASS_UAV,
    SWARM_RADAR_INTERCEPT_FLAG_ENGAGE,
    SWARM_RADAR_INTERCEPT_FLAG_UAV,
    SWARM_RADAR_INTERCEPT_FLAG_VALID,
    SWARM_RADAR_SOURCE_IWR6843,
    SWARM_RADAR_TRACK_FLAG_UAV,
    SWARM_RADAR_TRACK_FLAG_VALID,
)
from radar_tracking import (  # noqa: E402
    RadarContact,
    RadarGlobalTrack,
    RadarTracker,
    parse_radar_posts,
)
from swarm_coordinator import SwarmCoordinator  # noqa: E402


def _track(node_id, target_id=7, range_mm=10000, az_mdeg=0,
           el_mdeg=0, uav=True):
    flags = SWARM_RADAR_TRACK_FLAG_VALID | (
        SWARM_RADAR_TRACK_FLAG_UAV if uav else 0)
    pkt = RadarTrackPacket(
        source=SWARM_RADAR_SOURCE_IWR6843, node_id=node_id, flags=flags,
        target_class=SWARM_RADAR_CLASS_UAV, target_id=target_id,
        confidence=90, range_mm=range_mm, azimuth_mdeg=az_mdeg,
        elevation_mdeg=el_mdeg, velocity_mm_s=-3000, snr_db_x10=150)
    return RadarTrackPacket.unpack(pkt.pack())


def _obs_at(node_id, gx, gy, post, target_id=7):
    """Build a packet for a target at global (gx, gy) as seen by a post."""
    px, py, yaw_deg = post
    dx, dy = gx - px, gy - py
    psi = math.radians(yaw_deg)
    lx = dx * math.cos(psi) + dy * math.sin(psi)
    ly = -dx * math.sin(psi) + dy * math.cos(psi)
    rng = math.hypot(lx, ly)
    az = math.degrees(math.atan2(ly, lx))
    return _track(node_id, target_id=target_id,
                  range_mm=int(round(rng * 1000.0)),
                  az_mdeg=int(round(az * 1000.0)))


class RadarPostConfigTests(unittest.TestCase):
    def test_parse_env_string_and_json(self):
        posts = parse_radar_posts("1:0,0;2:20,0,0,90")
        self.assertEqual(set(posts), {1, 2})
        self.assertAlmostEqual(posts[1].x_m, 0.0)
        self.assertAlmostEqual(posts[2].x_m, 20.0)
        self.assertAlmostEqual(posts[2].yaw_deg, 90.0)

        json_posts = parse_radar_posts(
            '[{"node_id": 1, "x": 1.5, "y": -2}, {"node_id": 2, "x": 10}]')
        self.assertEqual(set(json_posts), {1, 2})
        self.assertAlmostEqual(json_posts[1].x_m, 1.5)
        self.assertAlmostEqual(json_posts[1].y_m, -2.0)
        self.assertAlmostEqual(json_posts[2].x_m, 10.0)

    def test_tracker_configures_posts_and_fusion_mode(self):
        cfg = config_module.Config()
        cfg.radar_posts = "1:0,0;2:20,0"
        tracker = RadarTracker(cfg)
        self.assertTrue(tracker.fusion_ready)
        self.assertTrue(tracker.fusion_active)

        cfg_one = config_module.Config()
        cfg_one.radar_posts = "1:0,0"
        one = RadarTracker(cfg_one)
        self.assertTrue(one.fusion_ready)
        self.assertFalse(one.fusion_active)

        cfg_none = config_module.Config()
        cfg_none.radar_posts = ""
        none = RadarTracker(cfg_none)
        self.assertFalse(none.fusion_ready)
        self.assertFalse(none.fusion_active)

    def test_post_yaw_rotation_to_global(self):
        cfg = config_module.Config()
        cfg.radar_posts = "1:10,5,0,90"
        tracker = RadarTracker(cfg)
        # Local target (5, 0) from a post at (10, 5) yaw 90 -> (10, 10).
        tracker.ingest_track(
            _track(1, range_mm=5000, az_mdeg=0, el_mdeg=0), 10.0)
        tracks = tracker.global_tracks(10.1)
        self.assertEqual(len(tracks), 1)
        self.assertAlmostEqual(tracks[0].x_m, 10.0, places=2)
        self.assertAlmostEqual(tracks[0].y_m, 10.0, places=2)
        self.assertAlmostEqual(tracks[0].z_m, 0.0, places=2)


class RadarTriangulationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config_module.Config()
        self.cfg.radar_enabled = True
        self.cfg.radar_track_ttl_s = 2.0
        self.cfg.radar_node_timeout_s = 5.0
        self.cfg.radar_posts = "1:0,0;2:20,0"
        self.cfg.radar_fusion_gate_m = 4.0
        self.tracker = RadarTracker(self.cfg)
        self.posts = {1: (0.0, 0.0, 0.0), 2: (20.0, 0.0, 0.0)}

    def test_two_posts_fuse_into_single_global_track(self):
        self.tracker.ingest_track(
            _obs_at(1, 10.0, 10.0, self.posts[1]), 10.0)
        self.tracker.ingest_track(
            _obs_at(2, 10.0, 10.0, self.posts[2]), 10.0)
        tracks = self.tracker.global_tracks(10.1)
        self.assertEqual(len(tracks), 1)
        track = tracks[0]
        self.assertIsInstance(track, RadarGlobalTrack)
        self.assertAlmostEqual(track.x_m, 10.0, places=2)
        self.assertAlmostEqual(track.y_m, 10.0, places=2)
        self.assertEqual(track.posts_used, 2)
        self.assertEqual(track.posts, [1, 2])
        self.assertTrue(track.multi_post)
        self.assertTrue(track.is_uav)
        self.assertLess(track.residual_m, 0.05)
        self.assertGreater(track.confidence, 0.9)

        summary = self.tracker.global_tracks_summary(10.1)
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["posts_used"], 2)
        self.assertEqual(summary[0]["posts"], [1, 2])
        self.assertIn("residual_m", summary[0])
        self.assertIn("confidence", summary[0])
        self.assertEqual(len(summary[0]["members"]), 2)
        self.assertEqual({m["node_id"] for m in summary[0]["members"]},
                         {1, 2})

        agg = self.tracker.summary(10.1)
        self.assertEqual(agg["posts"], 2)
        self.assertTrue(agg["fusion_active"])
        self.assertEqual(agg["global_tracks"], 1)
        self.assertEqual(agg["multi_post_tracks"], 1)
        self.assertEqual(agg["global_uav_tracks"], 1)

    def test_three_posts_and_node_association(self):
        self.cfg.radar_posts = "1:0,0;2:20,0;3:0,20,0,90"
        tracker = RadarTracker(self.cfg)
        tracker.ingest_track(_obs_at(1, 10.0, 10.0, (0.0, 0.0, 0.0)), 10.0)
        tracker.ingest_track(_obs_at(2, 10.0, 10.0, (20.0, 0.0, 0.0)), 10.0)
        tracker.ingest_track(_obs_at(3, 10.0, 10.0, (0.0, 20.0, 90.0)), 10.0)
        tracks = tracker.global_tracks(10.1)
        self.assertEqual(len(tracks), 1)
        track = tracks[0]
        self.assertAlmostEqual(track.x_m, 10.0, places=2)
        self.assertAlmostEqual(track.y_m, 10.0, places=2)
        self.assertEqual(track.posts_used, 3)
        self.assertEqual(track.posts, [1, 2, 3])
        members = tracker.global_tracks_summary(10.1)[0]["members"]
        self.assertEqual({m["node_id"] for m in members}, {1, 2, 3})
        self.assertEqual(track.fused_id, 1)
        self.assertEqual(track.target_id, 1)

    def test_global_track_id_stable_and_expires(self):
        self.tracker.ingest_track(_obs_at(1, 10.0, 10.0, self.posts[1]), 10.0)
        self.tracker.ingest_track(_obs_at(2, 10.0, 10.0, self.posts[2]), 10.0)
        first = self.tracker.global_tracks(10.1)[0]
        fid = first.fused_id

        self.tracker.ingest_track(_obs_at(1, 10.2, 10.0, self.posts[1]), 10.5)
        self.tracker.ingest_track(_obs_at(2, 10.2, 10.0, self.posts[2]), 10.5)
        second = self.tracker.global_tracks(10.6)[0]
        self.assertEqual(second.fused_id, fid)
        self.assertEqual(second.posts_used, 2)

        # TTL expiry drops the fused track and its global summary.
        self.tracker.expire(13.0)
        self.assertEqual(self.tracker.global_tracks(13.0), [])
        self.assertEqual(self.tracker.summary(13.0)["global_tracks"], 0)

    def test_single_post_stale_member_degrades_to_single_post_cluster(self):
        self.tracker.ingest_track(_obs_at(1, 10.0, 10.0, self.posts[1]), 10.0)
        self.tracker.ingest_track(_obs_at(2, 10.0, 10.0, self.posts[2]), 10.0)
        fid = self.tracker.global_tracks(10.1)[0].fused_id
        # Post 2 goes stale (>2 s) while post 1 keeps tracking.
        self.tracker.ingest_track(_obs_at(1, 10.0, 10.0, self.posts[1]), 12.5)
        tracks = self.tracker.global_tracks(12.6)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].fused_id, fid)
        self.assertEqual(tracks[0].posts_used, 1)
        self.assertFalse(tracks[0].multi_post)

    def test_legacy_single_node_assignment_preserved_without_posts(self):
        cfg = config_module.Config()
        cfg.radar_posts = ""
        tracker = RadarTracker(cfg)
        tracker.ingest_track(_track(1, target_id=4, range_mm=20000), 10.0)
        self.assertEqual(tracker.global_tracks(10.1), [])
        assign = tracker.assign_interceptors([1, 2], 10.1)
        self.assertEqual(list(assign), [1])
        self.assertIsInstance(assign[1], RadarContact)
        self.assertEqual(assign[1].target_id, 4)
        self.assertEqual(assign[1].node_id, 1)

    def test_single_configured_post_keeps_legacy_intercept_assignment(self):
        cfg = config_module.Config()
        cfg.radar_posts = "1:0,0"
        tracker = RadarTracker(cfg)
        tracker.ingest_track(_track(1, target_id=4, range_mm=20000), 10.0)
        self.assertEqual(len(tracker.global_tracks(10.1)), 1)
        assign = tracker.assign_interceptors([1], 10.1)
        self.assertIsInstance(assign[1], RadarContact)

    def test_multipost_assignment_uses_fused_global_track(self):
        self.tracker.ingest_track(_obs_at(1, 30.0, 10.0, self.posts[1], 11), 10.0)
        self.tracker.ingest_track(_obs_at(2, 30.0, 10.0, self.posts[2], 12), 10.0)
        self.tracker.ingest_track(_obs_at(1, 10.0, 10.0, self.posts[1], 7), 10.0)
        self.tracker.ingest_track(_obs_at(2, 10.0, 10.0, self.posts[2], 8), 10.0)
        assign = self.tracker.assign_interceptors([2, 1], 10.1)
        self.assertEqual(len(assign), 2)
        self.assertIsInstance(assign[1], RadarGlobalTrack)
        self.assertIsInstance(assign[2], RadarGlobalTrack)
        # Nearest global target (~14.14 m) gets drone 1.
        self.assertAlmostEqual(assign[1].x_m, 10.0, places=1)
        self.assertAlmostEqual(assign[1].y_m, 10.0, places=1)
        self.assertEqual(assign[1].posts_used, 2)
        self.assertEqual(assign[2].posts_used, 2)
        self.assertAlmostEqual(assign[2].x_m, 30.0, places=1)

    def test_fused_assignment_reaches_coordinator_intercept_packet(self):
        self.cfg.radar_intercept_enabled = True
        self.cfg.radar_intercept_period_s = 0.0
        self.cfg.auth_key = b"radar-fusion-key"
        sent = []
        coord = SwarmCoordinator(
            self.cfg, send_datagram=lambda ip, data: sent.append((ip, data)))
        now = 100.0
        for did in (1, 2):
            d = coord._ensure_drone(did, f"10.0.0.{did}")
            d.ip = f"10.0.0.{did}"
            d.last_packet_time = now
        tracker = RadarTracker(self.cfg)
        tracker.ingest_track(_obs_at(1, 10.0, 10.0, self.posts[1]), now)
        tracker.ingest_track(_obs_at(2, 10.0, 10.0, self.posts[2]), now)
        assign = tracker.assign_interceptors(coord.drone_ids(), now + 0.1)
        coord.apply_radar_assignments(assign, now + 0.1)
        coord.tick(now + 0.2)
        packets = []
        for _ip, data in sent:
            if int.from_bytes(data[:4], "little") != SWARM_MAGIC_RADAR_INTERCEPT:
                continue
            body = data[:-SWARM_AUTH_TAG_LEN]
            pkt = RadarInterceptPacket.unpack(body)
            if pkt.valid():
                packets.append(pkt)
        self.assertEqual(len(packets), 1)
        pkt = packets[0]
        self.assertEqual(pkt.drone_id, 1)
        self.assertEqual(pkt.x_cm, 1000)
        self.assertEqual(pkt.y_cm, 1000)
        self.assertEqual(pkt.flags,
                         SWARM_RADAR_INTERCEPT_FLAG_VALID |
                         SWARM_RADAR_INTERCEPT_FLAG_ENGAGE |
                         SWARM_RADAR_INTERCEPT_FLAG_UAV)


if __name__ == "__main__":
    unittest.main()
