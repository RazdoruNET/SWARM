"""Unit tests for server-side fused swarm vision (shared contact)."""

from __future__ import annotations

import sys
import tempfile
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
from protocol import (  # noqa: E402
    CTRL_FLAG_TARGET_FOUND,
    SWARM_MAGIC_CTRL,
    SWARM_MAGIC_MISSION_TARGET,
    SWARM_STATE_ARMED,
    TARGET_CFG_FLAG_TARGET_ALERT,
    ControlPacket,
    MissionTargetPacket,
)
from swarm_coordinator import SwarmCoordinator  # noqa: E402
from occupancy_map import OccupancyMap  # noqa: E402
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

    def test_disarmed_drone_is_told_about_the_contact(self):
        """The CAM LED alarm must blink on the bench too (DISARMED phase)."""
        now = time.monotonic()
        cfg = config_module.Config()
        coord = SwarmCoordinator(cfg)
        sent = []
        coord.send_datagram = lambda ip, data: sent.append((ip, data))
        d = coord._ensure_drone(1, "10.0.0.11")
        d.ip = "10.0.0.11"
        d.last_packet_time = now
        d.last_telemetry_time = now
        d.last_mission_time = now
        d.last_cam_config_time = now
        d.phase = "DISARMED"
        coord.update_detection(
            1, TargetDetection(found=True, confidence=0.8), now)

        sent.clear()
        coord.tick(now + 0.01)
        control_flags = []
        mission_flags = []
        for _ip, data in sent:
            if len(data) < 24:
                continue
            magic = int.from_bytes(data[:4], "little")
            if magic == SWARM_MAGIC_CTRL:
                control_flags.append(ControlPacket.unpack(data[:24]).flags)
            elif magic == SWARM_MAGIC_MISSION_TARGET:
                mission_flags.append(MissionTargetPacket.unpack(data[:32]).flags)
        self.assertTrue(control_flags, "no control packet while disarmed")
        self.assertTrue(any(f & CTRL_FLAG_TARGET_FOUND for f in control_flags))
        self.assertTrue(mission_flags, "mission target not resent on alert change")
        self.assertTrue(any(f & TARGET_CFG_FLAG_TARGET_ALERT
                            for f in mission_flags))

    def test_shared_contact_expires(self):
        now = time.monotonic()
        coord, _sent = self._armed_coordinator(now)
        coord.update_detection(
            1, TargetDetection(found=True, confidence=0.9), now)
        self.assertTrue(coord.shared_contact_active(now))
        coord.expire_detections(now + 1.5)
        self.assertFalse(coord.shared_contact_active(now + 1.5))
        self.assertIsNone(coord.shared_contact_source)


class OccupancyMapTests(unittest.TestCase):
    def test_tof_rays_mark_free_space_and_wall(self):
        omap = OccupancyMap(cell_m=0.5, max_range_m=4.0)
        tof = [0xFFFF, 1500, 0xFFFF, 0xFFFF, 0xFFFF]  # front 1.5 m
        omap.update(1, 0.0, 0.0, 0.0, 0.0, tof)
        # Grid cells are (x_cell, y_cell); yaw 0 points along +X.
        self.assertIn((0, 0), omap.free_cells)
        self.assertIn((1, 0), omap.free_cells)
        self.assertIn((2, 0), omap.free_cells)
        self.assertIn((3, 0), omap.wall_cells)
        self.assertNotIn((3, 0), omap.free_cells)
        summary = omap.summary()
        self.assertGreaterEqual(summary["free_cells"], 3)
        self.assertEqual(summary["wall_cells"], 1)

    def test_dead_reckoning_integrates_body_velocity(self):
        omap = OccupancyMap(cell_m=0.5)
        empty = [0xFFFF] * 5
        for i, t in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
            omap.update(1, t, 0.0, 1.0, 0.0, empty if i >= 0 else empty)
        x, y = omap.pose(1)
        self.assertAlmostEqual(x, 1.0, places=6)
        self.assertAlmostEqual(y, 0.0, places=6)


class LinkWatchdogTests(unittest.TestCase):
    def test_lost_witness_raises_recon_request(self):
        now = time.monotonic()
        cfg = config_module.Config()
        coord = SwarmCoordinator(cfg)
        coord.send_datagram = lambda ip, data: None
        for did, ip in ((1, "10.0.0.11"), (2, "10.0.0.12")):
            d = coord._ensure_drone(did, ip)
            d.ip = ip
            d.last_packet_time = now
        coord.update_detection(
            1, TargetDetection(found=True, confidence=0.8), now)
        self.assertEqual(coord.shared_contact_source, 1)

        coord.drones[1].last_packet_time = now - 60.0
        coord.expire_links(now)
        self.assertIn(1, coord.lost_drones)
        self.assertEqual(len(coord.recon_requests), 1)
        self.assertEqual(coord.recon_requests[0]["drone_id"], 1)
        self.assertEqual(coord.recon_requests[0]["reason"],
                         "lost_contact_witness")
        self.assertTrue(coord.status_summary(now)[1]["link_lost"])

        coord.drones[1].last_packet_time = now
        coord.expire_links(now + 0.1)
        self.assertNotIn(1, coord.lost_drones)


class MapPersistenceTests(unittest.TestCase):
    def test_occupancy_map_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "map.json"
            omap = OccupancyMap(cell_m=0.5)
            tof = [0xFFFF, 1500, 0xFFFF, 0xFFFF, 0xFFFF]
            omap.update(1, 0.0, 0.0, 0.0, 0.0, tof)
            omap.save(path)
            loaded = OccupancyMap.load(path)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.free_cells, omap.free_cells)
            self.assertEqual(loaded.wall_cells, omap.wall_cells)

    def test_coordinator_reuses_saved_map_on_next_start(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "swarm_map.json"
            cfg = config_module.Config()
            cfg.map_file = str(path)
            coord = SwarmCoordinator(cfg)
            self.assertIsNotNone(coord.map)
            tof = [0xFFFF, 1500, 0xFFFF, 0xFFFF, 0xFFFF]
            coord.map.update(1, 0.0, 0.0, 0.0, 0.0, tof)
            coord._map_dirty = True
            self.assertTrue(coord.save_map())

            coord2 = SwarmCoordinator(cfg)
            self.assertIsNotNone(coord2.map)
            self.assertEqual(coord2.map.free_cells, coord.map.free_cells)
            self.assertEqual(coord2.map.wall_cells, coord.map.wall_cells)


if __name__ == "__main__":
    unittest.main()
