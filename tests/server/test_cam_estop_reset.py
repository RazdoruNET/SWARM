"""Web/coordinator pulse for CAM red-button E-STOP reset bit."""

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
    ControlPacket,
    SWARM_AUTH_TAG_LEN,
    SWARM_BATTERY_POLICY_MASK,
    SWARM_CTRL_RESERVED_CAM_ESTOP_RESET,
    SWARM_MAGIC_CTRL,
    SWARM_STATE_ARMED,
    verify_auth_tag,
)
from swarm_coordinator import SwarmCoordinator  # noqa: E402


class CamResetTests(unittest.TestCase):
    AUTH_KEY = b"cam-reset-test-key"

    def setUp(self):
        self.now = 100.0
        self.cfg = config_module.Config()
        self.cfg.auth_key = self.AUTH_KEY
        self.cfg.dock_nav_enabled = False
        self.cfg.mission_lease_enabled = False
        self.sent = []
        self.coord = SwarmCoordinator(
            self.cfg, send_datagram=lambda ip, raw: self.sent.append((ip, raw)))
        d = self.coord._ensure_drone(1, "10.0.0.11")
        d.ip = "10.0.0.11"
        d.last_packet_time = self.now
        d.last_telemetry_time = self.now
        d.last_mission_time = self.now
        d.last_cam_config_time = self.now
        d.last_control_time = self.now
        d.phase = "ARMED"
        d.state = SWARM_STATE_ARMED
        self.drone = d

    def _controls(self):
        out = []
        for ip, raw in self.sent:
            if len(raw) != 24 + SWARM_AUTH_TAG_LEN:
                continue
            if int.from_bytes(raw[:4], "little") != SWARM_MAGIC_CTRL:
                continue
            self.assertTrue(verify_auth_tag(self.AUTH_KEY, raw[:24], raw[24:]))
            out.append(ControlPacket.unpack(raw[:24]))
        return out

    def test_reset_bit_is_pulsed_once_and_cleared(self):
        self.coord.reset_cam_estop([1])
        self.coord.tick(self.now)
        ctrls = self._controls()
        self.assertTrue(ctrls)
        self.assertTrue(ctrls[0].reserved & SWARM_CTRL_RESERVED_CAM_ESTOP_RESET)
        self.assertFalse(self.drone.cam_estop_reset_pending)
        self.sent.clear()
        self.coord.tick(self.now + 0.05)
        ctrls = self._controls()
        self.assertTrue(ctrls)
        self.assertFalse(ctrls[0].reserved & SWARM_CTRL_RESERVED_CAM_ESTOP_RESET)
        # Battery policy bits are preserved alongside the pulse.
        self.assertEqual(ctrls[0].reserved & SWARM_BATTERY_POLICY_MASK,
                         self.coord.battery_policy() & SWARM_BATTERY_POLICY_MASK)


if __name__ == "__main__":
    unittest.main()
