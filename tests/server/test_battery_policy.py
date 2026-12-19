"""Server-side low-battery policy propagation and operator override."""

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
    ControlPacket,
    SWARM_AUTH_TAG_LEN,
    SWARM_BATTERY_POLICY_LAST_PASS,
    SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
)
from swarm_coordinator import SwarmCoordinator  # noqa: E402
from web_console import WebConsole  # noqa: E402


class _FakeSensing:
    def summary(self, now=None):
        return {"enabled": False, "links": 0, "active_links": 0,
                "motion": False, "presence": False, "max_score": 0.0}

    def links_summary(self, now=None):
        return []


class BatteryPolicyServerTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config_module.Config()
        self.cfg.battery_policy = SWARM_BATTERY_POLICY_RETURN_TO_CHARGE
        self.coord = SwarmCoordinator(self.cfg)
        self.sent = []
        self.coord.send_datagram = lambda ip, data: self.sent.append(data)
        self.drone = self.coord._ensure_drone(1, "10.0.0.11")

    def _last_control(self) -> ControlPacket:
        raw = self.sent[-1]
        body = raw[:len(raw) - SWARM_AUTH_TAG_LEN]
        pkt = ControlPacket.unpack(body)
        self.assertTrue(pkt.valid())
        return pkt

    def test_default_is_return_to_charge(self):
        self.assertEqual(self.coord.battery_policy(),
                         SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)
        self.coord._send_control(self.drone, time.monotonic(), 0, 0, 0, 0, 500)
        self.assertEqual(self._last_control().battery_policy,
                         SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)
        mission = self.cfg.build_mission_target(1)
        self.assertEqual(mission.battery_policy,
                         SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)

    def test_operator_can_select_last_pass(self):
        self.coord.set_battery_policy(SWARM_BATTERY_POLICY_LAST_PASS)
        self.coord._send_control(self.drone, time.monotonic(), 0, 0, 0, 0, 500)
        self.assertEqual(self._last_control().battery_policy,
                         SWARM_BATTERY_POLICY_LAST_PASS)
        mission = self.cfg.build_mission_target(1)
        self.assertEqual(mission.battery_policy,
                         SWARM_BATTERY_POLICY_LAST_PASS)

    def test_invalid_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            self.coord.set_battery_policy(2)

    def test_web_console_actions_toggle_policy(self):
        cfg = config_module.Config()
        coord = SwarmCoordinator(cfg)
        console = WebConsole(cfg, coord, _FakeSensing())
        console.handle_control({"action": "battery_policy_last_pass"})
        self.assertEqual(coord.battery_policy(),
                         SWARM_BATTERY_POLICY_LAST_PASS)
        state = console.build_state(time.monotonic())
        self.assertEqual(state["config"]["battery_policy"],
                         SWARM_BATTERY_POLICY_LAST_PASS)
        console.handle_control({"action": "battery_policy_return"})
        self.assertEqual(coord.battery_policy(),
                         SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)


if __name__ == "__main__":
    unittest.main()
