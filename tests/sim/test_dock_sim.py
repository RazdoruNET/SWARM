"""SITL: return-to-charge dock homing, landing, charging and LAST_PASS."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _p in (str(_SIM), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import pybullet as p
except Exception:  # pragma: no cover
    p = None

from protocol import (  # noqa: E402
    CTRL_FLAG_ALT_HOLD,
    CTRL_FLAG_ANGLE_MODE,
    CTRL_FLAG_ARM,
    ControlPacket,
    SWARM_BATTERY_POLICY_LAST_PASS,
    SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
    SWARM_STATE_ARMED,
    SWARM_STATE_CHARGING,
    SWARM_STATE_DISARMED,
    SWARM_STATE_FS_DISARM,
    SWARM_STATE_RETURN_TO_CHARGE,
)


@unittest.skipUnless(p is not None, "pybullet is not installed")
class DockSimTests(unittest.TestCase):
    def setUp(self):
        self.client = p.connect(p.DIRECT)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client)
        col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[6.0, 6.0, 0.05],
            physicsClientId=self.client)
        floor = p.createMultiBody(
            0, col, basePosition=[0.0, 0.0, -0.05],
            physicsClientId=self.client)
        p.setCollisionFilterGroupMask(
            floor, -1, 1, 5, physicsClientId=self.client)

    def tearDown(self):
        p.disconnect(physicsClientId=self.client)

    def _make_drone(self, pos=(1.5, 0.0, 0.35), used_mah=660.0):
        from virtual_drone import VirtualDrone
        drone = VirtualDrone(1, self.client, pos)
        drone.dock_pos = (0.0, 0.0, 0.35)
        drone.home_pos = drone.dock_pos
        drone.state = SWARM_STATE_ARMED
        drone.have_server = True
        drone.last_server_time = 0.0
        drone.battery_used_mah = used_mah
        drone.battery_mv = 7000
        return drone

    @staticmethod
    def _control(*, arm=True, throttle=500, policy=0):
        pkt = ControlPacket(
            drone_id=1,
            flags=((CTRL_FLAG_ARM if arm else 0) |
                   CTRL_FLAG_ANGLE_MODE | CTRL_FLAG_ALT_HOLD),
            throttle=throttle,
        )
        pkt.battery_policy = policy
        return pkt

    def _step(self, drone, now, dt, ctrl):
        drone.handle_packet("control", ctrl, now, now)
        drone.step_control(now, dt, radio=None)
        p.stepSimulation(physicsClientId=self.client)
        return now + dt

    def test_return_dock_charge_undock_takeoff(self):
        drone = self._make_drone()
        drone.dock_charge_current_ma = 200000.0
        now = 1.0
        dt = 0.01
        ctrl = self._control()
        for step in range(900):
            now = self._step(drone, now, dt, ctrl)
            if drone.state == SWARM_STATE_CHARGING:
                break
        self.assertEqual(drone.state, SWARM_STATE_CHARGING)
        self.assertTrue(drone.charging)
        self.assertTrue(drone.dock_landed)
        self.assertTrue(drone.dock_on_pad)
        self.assertEqual(drone.dock_phase, "CHARGING")
        dist = (drone.position[0] - drone.dock_pos[0]) ** 2 + \
               (drone.position[1] - drone.dock_pos[1]) ** 2
        self.assertLessEqual(dist ** 0.5, drone.dock_pad_radius_m + 0.05)
        start_mv = drone.battery_mv
        for _ in range(40):
            now = self._step(drone, now, dt, ctrl)
        self.assertTrue(drone.charging)
        self.assertGreater(drone.battery_mv, start_mv)
        self.assertGreater(drone.snapshot()["charge_current_ma"], 0.0)
        # Continue charging until the pack recovers enough to undock.
        for _ in range(1200):
            if drone.state == SWARM_STATE_DISARMED:
                break
            now = self._step(drone, now, dt, ctrl)
        self.assertEqual(drone.state, SWARM_STATE_DISARMED)
        self.assertEqual(drone.dock_phase, "UNDOCK_READY")
        self.assertFalse(drone.charging)
        snap = drone.snapshot()
        self.assertEqual(snap["dock_phase"], "UNDOCK_READY")
        self.assertTrue(snap["dock_landed"] or snap["dock_on_pad"] or
                        snap["dock_available"])

        # Undock/takeoff: release the arm latch, re-arm, climb.
        release = self._control(arm=False, throttle=0)
        drone.handle_packet("control", release, now, now)
        arm_ctrl = self._control(arm=True, throttle=0)
        for _ in range(12):
            drone.handle_packet("control", arm_ctrl, now, now)
        now = self._step(drone, now, dt, arm_ctrl)
        self.assertEqual(drone.state, SWARM_STATE_ARMED)
        z_before = drone.position[2]
        for _ in range(150):
            now = self._step(drone, now, dt, self._control(arm=True, throttle=650))
        drone._read_pose()
        self.assertEqual(drone.state, SWARM_STATE_ARMED)
        self.assertGreater(drone.position[2], z_before + 0.08)

    def test_last_pass_override_keeps_mission_and_cancels_return(self):
        drone = self._make_drone()
        now = 1.0
        dt = 0.01
        last_pass = self._control(
            policy=SWARM_BATTERY_POLICY_LAST_PASS)
        for _ in range(20):
            now = self._step(drone, now, dt, last_pass)
        self.assertNotEqual(drone.state, SWARM_STATE_RETURN_TO_CHARGE)
        self.assertEqual(drone.state, SWARM_STATE_ARMED)
        # Default policy triggers return to charge.
        ret = self._control(
            policy=SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)
        for _ in range(20):
            now = self._step(drone, now, dt, ret)
            if drone.state == SWARM_STATE_RETURN_TO_CHARGE:
                break
        self.assertEqual(drone.state, SWARM_STATE_RETURN_TO_CHARGE)
        # Operator flips to LAST_PASS while server is guiding: resume mission.
        for _ in range(5):
            now = self._step(drone, now, dt, last_pass)
        self.assertEqual(drone.state, SWARM_STATE_ARMED)
        self.assertEqual(drone.dock_phase, "IDLE")

    def test_dock_unavailable_falls_back_to_safe_descent(self):
        drone = self._make_drone()
        drone.dock_available = False
        drone.dock_land_timeout_s = 0.2
        now = 1.0
        dt = 0.01
        ctrl = self._control()
        for _ in range(80):
            now = self._step(drone, now, dt, ctrl)
            if drone.state == SWARM_STATE_FS_DISARM:
                break
        self.assertEqual(drone.state, SWARM_STATE_FS_DISARM)
        self.assertFalse(drone.charging)
        self.assertIn(drone.dock_phase, ("FALLBACK_LANDED", "TIMEOUT"))

    def test_homing_timeout_triggers_fallback(self):
        drone = self._make_drone(pos=(3.0, 0.0, 0.35))
        drone.dock_homing_timeout_s = 0.2
        drone.dock_land_timeout_s = 0.1
        now = 1.0
        dt = 0.01
        ctrl = self._control()
        saw_fallback = False
        for _ in range(120):
            now = self._step(drone, now, dt, ctrl)
            if drone.dock_phase == "FALLBACK_DESCEND":
                saw_fallback = True
            if drone.state == SWARM_STATE_FS_DISARM:
                break
        self.assertTrue(saw_fallback)
        self.assertEqual(drone.state, SWARM_STATE_FS_DISARM)
        self.assertFalse(drone.charging)

    def test_landing_timeout_disarms_without_charging(self):
        drone = self._make_drone(pos=(0.1, 0.0, 0.35))
        drone.battery_used_mah = 660.0
        drone.battery_mv = 7000
        drone.dock_land_timeout_s = 0.0
        now = 1.0
        dt = 0.01
        ctrl = self._control()
        for _ in range(40):
            now = self._step(drone, now, dt, ctrl)
            if drone.state == SWARM_STATE_FS_DISARM:
                break
        self.assertEqual(drone.state, SWARM_STATE_FS_DISARM)
        self.assertEqual(drone.dock_phase, "TIMEOUT")
        self.assertFalse(drone.charging)


if __name__ == "__main__":
    unittest.main()
