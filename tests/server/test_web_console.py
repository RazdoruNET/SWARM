"""Tests for the LAN web operator console (HTTP API + control dispatch)."""

from __future__ import annotations

import asyncio
import json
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
from swarm_coordinator import SwarmCoordinator  # noqa: E402
from vision_engine import TargetDetection  # noqa: E402
from web_console import WebConsole  # noqa: E402


class _FakeSensing:
    def summary(self, now=None):
        return {"enabled": True, "links": 1, "active_links": 1,
                "motion": True, "presence": True, "max_score": 0.12,
                "threshold": 0.03, "last_motion_age_s": 0.0}

    def links_summary(self, now=None):
        return [{"rx_id": 1, "tx_mac": "aabbccddeeff", "score": 0.12,
                 "motion": True, "peak_hz": 3.0, "frames": 50,
                 "n_subcarriers": 52, "rssi_dbm": -48, "channel": 6,
                 "sample_hz": 99.5, "last_seen_age_s": 0.01}]


def make_cfg(**overrides):
    cfg = config_module.Config()
    cfg.web_enabled = True
    cfg.web_host = "127.0.0.1"
    cfg.web_port = 0
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


class WebConsoleStateTests(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()
        self.coord = SwarmCoordinator(self.cfg)
        d = self.coord._ensure_drone(1, "10.0.0.11")
        d.phase = "ARMED"
        d.battery_mv = 15200
        d.altitude_m = 0.45
        d.yaw_deg = 90.0
        d.video_fps = 12.5
        d.last_packet_time = time.monotonic()
        d.last_video_time = d.last_packet_time
        self.frames = {1: object()}
        self.console = WebConsole(self.cfg, self.coord, _FakeSensing(),
                                  frames_getter=lambda: self.frames)

    def test_build_state_contains_fleet_map_csi(self):
        state = self.console.build_state(time.monotonic())
        self.assertEqual(len(state["drones"]), 1)
        drone = state["drones"][0]
        self.assertEqual(drone["drone_id"], 1)
        self.assertEqual(drone["status"], "SERVER_GUIDED")
        self.assertEqual(drone["battery_mv"], 15200)
        self.assertTrue(drone["has_frame"])
        self.assertEqual(state["csi"]["summary"]["motion"], True)
        self.assertEqual(state["csi"]["links"][0]["tx_mac"], "aabbccddeeff")
        self.assertIn("map", state)
        self.assertIn("events", state)
        json.dumps(state)

    def test_map_shows_approximate_target_point(self):
        d = self.coord.drones[1]
        now = time.monotonic()
        d.yaw_deg = 0.0
        self.coord.map._pose[1] = (0.0, 0.0)
        d.target_found = True
        d.detection_time = now
        d.detection = TargetDetection(found=True, confidence=0.9,
                                      bbox=(10, 20, 60, 60),
                                      label="weapon", distance_mm=1000,
                                      err_x=0.0)
        state = self.console.build_state(now)
        points = state["map"]["points"]
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0]["x"], 1.0, places=2)
        self.assertAlmostEqual(points[0]["y"], 0.0, places=2)
        self.assertEqual(points[0]["label"], "weapon")
        self.assertAlmostEqual(points[0]["range_m"], 1.0, places=2)

        d.detection.err_x = 0.5
        state = self.console.build_state(now)
        point = state["map"]["points"][0]
        self.assertAlmostEqual(point["x"], 0.97, places=2)
        self.assertAlmostEqual(point["y"], -0.26, places=2)

    def test_state_exposes_threat_and_bbox(self):
        d = self.coord.drones[1]
        d.target_found = True
        d.detection = TargetDetection(found=True, confidence=0.9,
                                      bbox=(10, 20, 30, 40),
                                      label="weapon", distance_mm=750)
        state = self.console.build_state(time.monotonic())
        self.assertEqual(state["threat_level"], "high")
        self.assertEqual(len(state["threats"]), 1)
        self.assertEqual(state["threats"][0]["bbox"], [10, 20, 30, 40])
        drone = state["drones"][0]
        self.assertTrue(drone["threat"])
        self.assertEqual(drone["detection_label"], "weapon")
        self.assertEqual(drone["detection_bbox"], [10, 20, 30, 40])

    def test_target_alert_follows_shared_contact(self):
        now = time.monotonic()
        state = self.console.build_state(now)
        self.assertFalse(state["drones"][0]["target_alert"])

        self.coord.update_detection(
            1, TargetDetection(found=True, confidence=0.9), now)
        state = self.console.build_state(now)
        self.assertTrue(state["drones"][0]["target_alert"])

        state = self.console.build_state(now + 5.0)
        self.assertFalse(state["drones"][0]["target_alert"])

    def test_danger_markers_drawn_on_frame_copy(self):
        import numpy as np
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        d = self.coord.drones[1]
        d.target_found = True
        d.detection = TargetDetection(found=True, confidence=0.9,
                                      bbox=(20, 30, 50, 40),
                                      label="weapon", distance_mm=800)
        out = WebConsole._draw_danger_overlay(frame, d)
        self.assertIsNot(out, frame)
        self.assertEqual(int(frame.sum()), 0)  # original frame untouched
        red = (out[..., 2].astype(int) > 150) & (out[..., 1] < 100)
        self.assertGreater(int(red.sum()), 40)
        # Bounding box edges must be marked.
        self.assertGreater(int(red[30, 20:71].sum()), 10)
        self.assertGreater(int(red[30:71, 20].sum()), 10)

    def test_stale_video_reports_zero_fps_and_no_frame(self):
        d = self.coord.drones[1]
        d.video_fps = 85.5
        d.last_video_time = time.monotonic() - 10.0
        state = self.console.build_state(time.monotonic())
        drone = state["drones"][0]
        self.assertEqual(drone["video_fps"], 0.0)
        self.assertFalse(drone["has_frame"])

    def test_control_dispatch_and_validation(self):
        result = self.console.handle_control({"action": "select", "drone_id": 1})
        self.assertTrue(result["ok"])
        self.assertEqual(self.coord.selected_drone_id, 1)

        self.coord.drones[1].phase = "DISARMED"
        self.console.handle_control({"action": "arm_drone", "drone_id": 1})
        self.assertIn(self.coord.drones[1].phase, ("RELEASE", "ARMING"))

        result = self.console.handle_control({"action": "cycle_selected"})
        self.assertEqual(result["drone_id"], 1)

        self.console.handle_control({"action": "estop_all"})
        self.assertTrue(self.coord.estop_all_latch)

        with self.assertRaises(ValueError):
            self.console.handle_control({"action": "nope"})
        with self.assertRaises(ValueError):
            self.console.handle_control({"action": "arm_drone", "drone_id": 99})

    def test_events_recorded(self):
        self.console.handle_control({"action": "select", "drone_id": 1},
                                    client="10.0.0.50")
        state = self.console.build_state(time.monotonic())
        self.assertTrue(any("select" in e["text"] for e in state["events"]))


class WebConsoleHttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.cfg = make_cfg()
        self.coord = SwarmCoordinator(self.cfg)
        d = self.coord._ensure_drone(1, "10.0.0.11")
        d.phase = "DISARMED"
        d.last_packet_time = time.monotonic()
        self.frames = {}
        self.console = WebConsole(self.cfg, self.coord, _FakeSensing(),
                                  frames_getter=lambda: self.frames)
        ok = await self.console.start()
        self.assertTrue(ok)
        self.port = self.console.bound_port

    async def asyncTearDown(self):
        await self.console.stop()

    async def _request(self, method: str, path: str, body: bytes = b""):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        headers = [f"{method} {path} HTTP/1.1", "Host: localhost",
                   "Connection: close"]
        if body:
            headers.append("Content-Type: application/json")
            headers.append(f"Content-Length: {len(body)}")
        writer.write(("\r\n".join(headers) + "\r\n\r\n").encode() + body)
        await writer.drain()
        raw = await reader.read()
        writer.close()
        await writer.wait_closed()
        head, _, payload = raw.partition(b"\r\n\r\n")
        status_line = head.split(b"\r\n", 1)[0].decode()
        status = int(status_line.split(" ")[1])
        return status, head.decode("iso-8859-1"), payload

    async def test_get_state_root_and_static(self):
        status, _head, body = await self._request("GET", "/api/state")
        self.assertEqual(status, 200)
        state = json.loads(body)
        self.assertEqual(state["drones"][0]["drone_id"], 1)
        self.assertEqual(state["csi"]["summary"]["links"], 1)

        status, head, body = await self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", head)
        self.assertIn("SWARM".encode(), body)

        status, _head, body = await self._request("GET", "/app.js")
        self.assertEqual(status, 200)
        self.assertGreater(len(body), 100)

    async def test_post_control_and_frame_404(self):
        payload = json.dumps({"action": "select", "drone_id": 1}).encode()
        status, _head, body = await self._request("POST", "/api/control", payload)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertEqual(self.coord.selected_drone_id, 1)

        payload = json.dumps({"action": "bogus"}).encode()
        status, _head, body = await self._request("POST", "/api/control", payload)
        self.assertEqual(status, 400)
        self.assertFalse(json.loads(body)["ok"])

        status, _head, _body = await self._request("GET", "/api/frame/1.jpg")
        self.assertEqual(status, 404)

        status, _head, _body = await self._request("GET", "/nope")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
