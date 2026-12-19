"""Server-side RECON request lifecycle: dispatch, timeout, release, events."""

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
from protocol import (  # noqa: E402
    MissionLeasePacket,
    SWARM_AUTH_TAG_LEN,
    SWARM_LEASE_FLAG_ACTIVE,
    SWARM_LEASE_FLAG_ATTACK_ONLY,
    SWARM_LEASE_TASK_RECON,
    SWARM_MAGIC_MISSION_LEASE,
)
from swarm_coordinator import SwarmCoordinator  # noqa: E402
from vision_engine import TargetDetection  # noqa: E402
from web_console import WebConsole  # noqa: E402


class _FakeSensing:
    def summary(self, now=None):
        return {"enabled": False, "links": 0, "active_links": 0,
                "motion": False, "presence": False, "max_score": 0.0}

    def links_summary(self, now=None):
        return []


class ReconLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.cfg = config_module.Config()
        self.cfg.map_file = ""
        self.cfg.recon_timeout_s = 10.0
        self.cfg.recon_dispatch_enabled = True
        self.cfg.recon_request = False
        self.sent = []
        self.coord = SwarmCoordinator(
            self.cfg,
            send_datagram=lambda ip, data: self.sent.append((ip, data)))
        for did, ip in ((1, "10.0.0.11"), (2, "10.0.0.12"),
                        (3, "10.0.0.13")):
            d = self.coord._ensure_drone(did, ip)
            d.ip = ip
            d.last_packet_time = self.now

    def _lose_witness(self):
        self.coord.update_detection(
            1, TargetDetection(found=True, confidence=0.8), self.now)
        self.coord.map._pose[1] = (0.0, 0.0)
        self.coord.map._pose[2] = (5.0, 0.0)
        self.coord.map._pose[3] = (50.0, 0.0)
        self.coord.drones[1].last_packet_time = self.now - 60.0
        self.coord.expire_links(self.now)
        self.assertEqual(len(self.coord.recon_requests), 1)
        return self.coord.recon_requests[0]

    def test_lost_witness_auto_dispatches_nearest_available_drone(self):
        task = self._lose_witness()
        self.assertIn(1, self.coord.lost_drones)
        self.assertTrue(self.coord.lost_drones[1]["recon_request"])
        self.assertEqual(task["drone_id"], 1)
        self.assertEqual(task["reason"], "lost_contact_witness")
        self.assertEqual(task["status"], "dispatched")
        self.assertEqual(task["assigned_drone_id"], 2)  # nearest pose (5 m)

        d2 = self.coord.drones[2]
        self.assertEqual(d2.role, "RECON")
        self.assertEqual(d2.recon_task_id, task["id"])
        self.assertEqual(d2.recon_target, (0.0, 0.0))

        status = self.coord.status_summary(self.now + 0.1)[2]
        self.assertEqual(status["role"], "RECON")
        self.assertEqual(status["status"], "RECON")
        self.assertIsNotNone(status["recon"])
        self.assertEqual(status["recon"]["task_id"], task["id"])
        self.assertEqual(status["recon"]["target"], [0.0, 0.0])
        self.assertEqual(
            self.coord.status_summary(self.now + 0.1)[1]["role"], "TRACKING")
        events = self.coord.pop_events()
        kinds = [k for k, _ in events]
        self.assertGreaterEqual(kinds.count("recon"), 2)

    def test_recon_timeout_expires_and_releases_drone(self):
        task = self._lose_witness()
        d2 = self.coord.drones[2]
        later = self.now + self.cfg.recon_timeout_s + 1.0
        d2.last_packet_time = later  # still active while source stays lost
        self.coord.update_recon(later)

        self.assertEqual(self.coord.recon_requests, [])
        self.assertIsNone(d2.recon_task_id)
        self.assertIsNone(d2.recon_target)
        self.assertEqual(d2.role, "SEARCHING")
        stats = self.coord.recon_stats()
        self.assertEqual(stats["active"], 0)
        self.assertEqual(stats["expired"], 1)
        self.assertEqual(stats["history"][-1]["id"], task["id"])
        self.assertEqual(stats["history"][-1]["status"], "expired")
        self.assertEqual(stats["history"][-1]["resolution"], "timeout")
        self.assertIsNone(self.coord.status_summary(later)[2]["recon"])
        self.assertTrue(any("expired" in text
                            for kind, text in self.coord.pop_events()
                            if kind == "recon"))

    def test_reconnect_completes_task_and_releases_drone(self):
        task = self._lose_witness()
        d2 = self.coord.drones[2]
        self.coord.drones[1].last_packet_time = self.now + 0.5
        self.coord.expire_links(self.now + 0.5)

        self.assertNotIn(1, self.coord.lost_drones)
        self.assertEqual(self.coord.recon_requests, [])
        self.assertIsNone(d2.recon_task_id)
        self.assertEqual(d2.role, "SEARCHING")
        stats = self.coord.recon_stats()
        self.assertEqual(stats["completed"], 1)
        self.assertEqual(stats["history"][-1]["id"], task["id"])
        self.assertEqual(stats["history"][-1]["resolution"], "reconnected")
        events = self.coord.pop_events()
        self.assertTrue(any(kind == "recon" and "completed" in text
                            for kind, text in events))

    def test_arrival_at_target_completes_recon(self):
        self.coord.map._pose[1] = (10.0, 0.0)
        self.coord.update_detection(
            1, TargetDetection(found=True, confidence=0.8), self.now)
        self.coord.drones[1].last_packet_time = self.now - 60.0
        self.coord.expire_links(self.now)
        task = self.coord.recon_requests[0]
        assigned = task["assigned_drone_id"]
        self.assertIsNotNone(assigned)
        d = self.coord.drones[assigned]
        d.last_packet_time = self.now + 0.2
        self.coord.map._pose[assigned] = (10.0, 0.0)
        self.coord.update_recon(self.now + 0.2)

        self.assertEqual(self.coord.recon_requests, [])
        self.assertIsNone(d.recon_task_id)
        self.assertEqual(d.role, "SEARCHING")
        self.assertEqual(self.coord.recon_stats()["completed"], 1)
        self.assertEqual(
            self.coord.recon_stats()["history"][-1]["resolution"], "arrived")

    def test_recon_request_flag_controls_plain_loss_request(self):
        self.coord.drones[1].last_packet_time = self.now - 60.0
        self.coord.expire_links(self.now)
        self.assertIn(1, self.coord.lost_drones)
        self.assertFalse(self.coord.lost_drones[1]["recon_request"])
        self.assertEqual(self.coord.recon_requests, [])

        cfg = config_module.Config()
        cfg.map_file = ""
        cfg.recon_request = True
        coord = SwarmCoordinator(cfg)
        for did, ip in ((1, "10.0.0.11"), (2, "10.0.0.12")):
            d = coord._ensure_drone(did, ip)
            d.ip = ip
            d.last_packet_time = self.now
        coord.drones[1].last_packet_time = self.now - 60.0
        coord.expire_links(self.now)
        self.assertTrue(coord.lost_drones[1]["recon_request"])
        self.assertEqual(len(coord.recon_requests), 1)
        self.assertEqual(coord.recon_requests[0]["reason"], "lost_drone")
        self.assertEqual(coord.recon_requests[0]["assigned_drone_id"], 2)

    def test_no_available_drone_keeps_task_pending_until_released(self):
        self.cfg.recon_dispatch_enabled = False
        task = self._lose_witness()
        self.assertIsNone(task["assigned_drone_id"])
        self.assertEqual(task["status"], "pending")
        self.assertIsNone(self.coord.drones[2].recon_task_id)

        self.cfg.recon_dispatch_enabled = True
        # Busy/autonomous drones are not available.
        for d in self.coord.drones.values():
            if d.drone_id != 1:
                d.force_autonomous = True
        self.coord.update_recon(self.now + 0.1)
        self.assertIsNone(task["assigned_drone_id"])
        self.assertEqual(task["status"], "pending")

        self.coord.drones[3].force_autonomous = False
        self.coord.update_recon(self.now + 0.2)
        self.assertEqual(task["assigned_drone_id"], 3)
        self.assertEqual(task["status"], "dispatched")
        self.assertEqual(self.coord.drones[3].role, "RECON")

    def test_recon_lease_task_type_and_web_state(self):
        task = self._lose_witness()
        self.sent.clear()
        self.coord.tick(self.now + 0.01)
        leases = []
        for _ip, data in self.sent:
            if int.from_bytes(data[:4], "little") != SWARM_MAGIC_MISSION_LEASE:
                continue
            body = data[:-SWARM_AUTH_TAG_LEN]
            pkt = MissionLeasePacket.unpack(body)
            if pkt.valid():
                leases.append(pkt)
        by_drone = {p.drone_id: p for p in leases}
        self.assertIn(2, by_drone)
        self.assertEqual(by_drone[2].task_type, SWARM_LEASE_TASK_RECON)
        self.assertTrue(by_drone[2].flags & SWARM_LEASE_FLAG_ACTIVE)
        self.assertFalse(by_drone[2].flags & SWARM_LEASE_FLAG_ATTACK_ONLY)

        console = WebConsole(self.cfg, self.coord, _FakeSensing())
        state = console.build_state(self.now + 0.02)
        self.assertEqual(len(state["recon"]), 1)
        self.assertEqual(state["recon"][0]["assigned_drone_id"], 2)
        self.assertEqual(state["recon_stats"]["active"], 1)
        drone = next(d for d in state["drones"] if d["drone_id"] == 2)
        self.assertEqual(drone["role"], "RECON")
        self.assertEqual(drone["recon"]["task_id"], task["id"])
        self.assertTrue(state["config"]["recon_dispatch_enabled"])


if __name__ == "__main__":
    unittest.main()
