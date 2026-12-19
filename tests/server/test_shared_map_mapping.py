"""Server shared visibility map and MAPPING role/navigation support."""

from __future__ import annotations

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
from occupancy_map import OccupancyMap  # noqa: E402
from protocol import (  # noqa: E402
    MissionLeasePacket,
    MissionTargetPacket,
    SWARM_AUTH_TAG_LEN,
    SWARM_LEASE_FLAG_ACTIVE,
    SWARM_LEASE_FLAG_ATTACK_ONLY,
    SWARM_LEASE_TASK_PATROL,
    SWARM_MAGIC_MISSION_LEASE,
    SWARM_MAGIC_MISSION_TARGET,
    TARGET_CFG_FLAG_MAPPING,
    TelemetryPacket,
)
from swarm_coordinator import SwarmCoordinator  # noqa: E402
from web_console import WebConsole  # noqa: E402


class _FakeSensing:
    def summary(self, now=None):
        return {"enabled": False, "links": 0, "active_links": 0,
                "motion": False, "presence": False, "max_score": 0.0}

    def links_summary(self, now=None):
        return []


def _telemetry(drone_id=1, yaw_deg=0.0,
               dist_mm=(0xFFFF, 1500, 0xFFFF, 0xFFFF, 0xFFFF)):
    return TelemetryPacket(
        drone_id=drone_id, yaw_deg=yaw_deg, flow_vx_mps=0.0,
        flow_vy_mps=0.0, dist_mm=dist_mm)


class SharedVisibilityMapTests(unittest.TestCase):
    def test_cells_observed_by_any_drone_are_shared_and_percented(self):
        omap = OccupancyMap(cell_m=0.5, visibility_ttl_s=2.0)
        omap.update(1, 0.0, 0.0, 0.0, 0.0,
                    (0xFFFF, 1500, 0xFFFF, 0xFFFF, 0xFFFF))
        omap.update(2, 0.0, 0.0, 0.0, 0.0,
                    (0xFFFF, 0xFFFF, 1500, 0xFFFF, 0xFFFF))
        # Shared cell witnessed by both drones.
        self.assertEqual(set(omap.cell_observers((0, 0), 0.5)), {1, 2})
        # Drone 1's front ray cell is visible to drone 2 (shared visibility).
        self.assertTrue(omap.is_visible((1, 0), 0.5))
        self.assertTrue(omap.is_visible((1, 0), 0.5, drone_id=2))
        self.assertTrue(omap.observed_by((1, 0), 1, 0.5))
        self.assertFalse(omap.observed_by((1, 0), 2, 0.5))
        # Drone 2's left ray cell is also in the shared set.
        self.assertIn((0, 1), omap.shared_visible_cells(0.5))

        summary = omap.summary(0.5)
        self.assertGreater(summary["visible_cells"], 0)
        self.assertGreater(summary["visible_percent"], 0.0)
        self.assertEqual(summary["map_percent"], summary["visible_percent"])
        self.assertEqual(summary["drones_observing"], 2)

        # Visibility expires with the TTL while mapped cells persist.
        expired = omap.visibility_summary(5.0)
        self.assertEqual(expired["visible_cells"], 0)
        self.assertEqual(expired["visible_percent"], 0.0)
        self.assertGreater(len(omap.free_cells), 0)

    def test_frontier_and_waypoint_generation(self):
        omap = OccupancyMap(cell_m=0.5)
        omap.update(1, 0.0, 0.0, 0.0, 0.0,
                    (0xFFFF, 1500, 0xFFFF, 0xFFFF, 0xFFFF))
        frontier = omap.frontier_cells()
        self.assertTrue(frontier)
        for cell in frontier:
            self.assertNotIn(cell, omap.free_cells)
            self.assertNotIn(cell, omap.wall_cells)
        waypoints = omap.mapping_waypoints(0.0, 0.0, max_points=4)
        self.assertEqual(len(waypoints), 4)
        for x, y in waypoints:
            cell = omap._cell(x, y)
            self.assertNotIn(cell, omap.wall_cells)

        # Empty map falls back to a deterministic local sweep.
        empty = OccupancyMap(cell_m=0.5)
        sweep = empty.mapping_waypoints(1.0, 2.0, max_points=5)
        self.assertEqual(len(sweep), 5)
        self.assertEqual(len(set(sweep)), 5)


class MappingRoleTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.cfg = config_module.Config()
        self.cfg.map_file = ""
        self.cfg.mapping_mode = False
        self.cfg.map_mapping_waypoints = 5
        self.cfg.map_mapping_arrive_m = 0.3
        self.sent = []
        self.coord = SwarmCoordinator(
            self.cfg,
            send_datagram=lambda ip, data: self.sent.append((ip, data)))
        self.droned = self.coord._ensure_drone(1, "10.0.0.11")
        self.drone = self.droned
        self.drone.ip = "10.0.0.11"
        self.drone.last_packet_time = self.now
        self.drone.last_telemetry_time = self.now
        self.coord.on_telemetry(
            _telemetry(1), "10.0.0.11", self.now)

    def test_assign_mapping_role_goal_and_waypoints(self):
        assigned = self.coord.assign_mapping([1], self.now)
        self.assertEqual(assigned, [1])
        self.assertTrue(self.drone.mapping_active)
        self.assertEqual(self.drone.role, "MAPPING")
        self.assertIsNotNone(self.drone.mapping_goal)
        self.assertGreater(len(self.drone.mapping_waypoints), 0)
        self.assertEqual(self.drone.mapping_wp_index, 0)

        status = self.coord.status_summary(self.now + 0.1)[1]
        self.assertEqual(status["role"], "MAPPING")
        self.assertEqual(status["status"], "MAPPING")
        self.assertTrue(status["mapping"]["active"])
        self.assertEqual(status["mapping"]["goal"],
                         [round(self.drone.mapping_goal[0], 2),
                          round(self.drone.mapping_goal[1], 2)])
        self.assertGreater(len(status["mapping"]["waypoints"]), 0)

        events = self.coord.pop_events()
        self.assertTrue(any(kind == "mapping" for kind, _ in events))

    def test_mapping_sends_mapping_flag_and_patrol_lease(self):
        self.coord.assign_mapping([1], self.now)
        self.sent.clear()
        self.coord.tick(self.now + 0.01)
        missions = []
        leases = []
        for _ip, data in self.sent:
            body = data[:-SWARM_AUTH_TAG_LEN]
            magic = int.from_bytes(body[:4], "little")
            if magic == SWARM_MAGIC_MISSION_TARGET:
                pkt = MissionTargetPacket.unpack(body)
                if pkt.valid():
                    missions.append(pkt)
            elif magic == SWARM_MAGIC_MISSION_LEASE:
                pkt = MissionLeasePacket.unpack(body)
                if pkt.valid():
                    leases.append(pkt)
        self.assertTrue(missions)
        self.assertTrue(missions[0].flags & TARGET_CFG_FLAG_MAPPING)
        self.assertTrue(leases)
        self.assertEqual(leases[0].task_type, SWARM_LEASE_TASK_PATROL)
        self.assertTrue(leases[0].flags & SWARM_LEASE_FLAG_ACTIVE)
        self.assertFalse(leases[0].flags & SWARM_LEASE_FLAG_ATTACK_ONLY)

    def test_waypoint_advances_on_arrival_and_replans(self):
        self.coord.assign_mapping([1], self.now)
        original = list(self.drone.mapping_waypoints)
        self.assertGreaterEqual(len(original), 2)
        self.coord.map._pose[1] = original[0]
        self.drone.last_packet_time = self.now + 0.5
        self.coord.update_mapping(self.now + 0.5)
        self.assertEqual(self.drone.mapping_wp_index, 1)
        self.assertEqual(self.drone.mapping_goal, original[1])

    def test_release_and_link_loss_clear_mapping_role(self):
        self.coord.assign_mapping([1], self.now)
        released = self.coord.release_mapping([1], self.now + 0.1)
        self.assertEqual(released, [1])
        self.assertFalse(self.drone.mapping_active)
        self.assertEqual(self.drone.role, "SEARCHING")
        self.assertIsNone(self.drone.mapping_goal)
        self.assertEqual(self.drone.mapping_waypoints, [])

        self.coord.assign_mapping([1], self.now + 0.2)
        self.drone.last_packet_time = self.now - 60.0
        self.coord.update_mapping(self.now + 0.3)
        self.assertFalse(self.drone.mapping_active)
        self.assertEqual(self.drone.role, "SEARCHING")

    def test_mapping_mode_auto_assigns_available_drones(self):
        self.cfg.mapping_mode = True
        self.coord.update_mapping(self.now)
        self.assertTrue(self.drone.mapping_active)
        self.assertEqual(self.drone.role, "MAPPING")
        events = self.coord.pop_events()
        self.assertTrue(any(kind == "mapping" for kind, _ in events))

    def test_web_state_exposes_map_visibility_and_mapping_status(self):
        self.coord.assign_mapping([1], self.now)
        console = WebConsole(self.cfg, self.coord, _FakeSensing())
        state = console.build_state(self.now + 0.05)
        self.assertTrue(state["map"]["enabled"])
        self.assertGreater(state["map"]["summary"]["visible_cells"], 0)
        self.assertGreater(state["map"]["summary"]["map_percent"], 0.0)
        self.assertGreater(state["map"]["visibility"]["visible_cells"], 0)
        self.assertTrue(state["map"]["visible_cells"])
        self.assertTrue(state["map"]["mapping"]["active"])
        self.assertEqual(state["map"]["mapping"]["assigned_drones"], [1])
        self.assertTrue(state["mapping"]["active"])
        drone = state["drones"][0]
        self.assertEqual(drone["role"], "MAPPING")
        self.assertTrue(drone["mapping"]["active"])
        self.assertEqual(len(drone["mapping"]["waypoints"]), 5)


if __name__ == "__main__":
    unittest.main()
