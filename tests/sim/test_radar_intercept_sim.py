"""SITL: radar intercept order steers all five virtual interceptors."""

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
except Exception:  # pragma: no cover - optional SITL dependency
    p = None

from protocol import (  # noqa: E402
    CTRL_FLAG_ALT_HOLD,
    CTRL_FLAG_ANGLE_MODE,
    CTRL_FLAG_ARM,
    CTRL_FLAG_RADAR_INTERCEPT,
    ControlPacket,
    RadarInterceptPacket,
    SWARM_RADAR_CLASS_UAV,
    SWARM_RADAR_INTERCEPT_FLAG_ENGAGE,
    SWARM_RADAR_INTERCEPT_FLAG_UAV,
    SWARM_RADAR_INTERCEPT_FLAG_VALID,
    SWARM_STATE_ARMED,
)


@unittest.skipUnless(p is not None, "pybullet is not installed")
class RadarInterceptSimTests(unittest.TestCase):
    def setUp(self):
        self.client = p.connect(p.DIRECT)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client)
        plane = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=self.client)
        p.createMultiBody(0, plane, physicsClientId=self.client)

    def tearDown(self):
        p.disconnect(physicsClientId=self.client)

    def test_radar_intercept_moves_all_five_drones_toward_target(self):
        from virtual_drone import VirtualDrone
        drones = []
        for idx in range(5):
            did = idx + 1
            y = idx * 0.9
            drone = VirtualDrone(did, self.client, (0.0, y, 0.35))
            drone.state = SWARM_STATE_ARMED
            drone.home_pos = (0.0, y, 0.35)
            ctrl = ControlPacket(
                drone_id=did,
                flags=(CTRL_FLAG_ARM | CTRL_FLAG_ALT_HOLD |
                       CTRL_FLAG_ANGLE_MODE | CTRL_FLAG_RADAR_INTERCEPT),
                throttle=500)
            ri = RadarInterceptPacket(
                drone_id=did, node_id=1, target_id=20 + did,
                flags=(SWARM_RADAR_INTERCEPT_FLAG_VALID |
                       SWARM_RADAR_INTERCEPT_FLAG_ENGAGE |
                       SWARM_RADAR_INTERCEPT_FLAG_UAV),
                target_class=SWARM_RADAR_CLASS_UAV,
                x_cm=300, y_cm=0, z_cm=50, range_cm=305, confidence=90)
            drones.append((drone, ctrl, ri))

        now = 1.0
        dt = 0.01
        for step in range(120):
            for drone, control, radar in drones:
                drone.handle_packet("control", control, now, now)
                if step % 20 == 0:
                    drone.handle_packet("radar_intercept", radar, now, now)
                drone.step_control(now, dt, radio=None)
            p.stepSimulation(physicsClientId=self.client)
            now += dt

        for drone, _control, _radar in drones:
            drone._read_pose()
            self.assertTrue(drone.radar_guidance_active)
            self.assertGreater(drone.position[0], 0.03)
            self.assertTrue(drone.snapshot()["radar_guidance"])


if __name__ == "__main__":
    unittest.main()
