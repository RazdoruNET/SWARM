"""Tests for damaged-flight motor-failure fallback."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SIM = _ROOT / "sim"
if str(_SIM) not in sys.path:
    sys.path.insert(0, str(_SIM))

from fiber_payload import BUDGET_PROFILE
from virtual_drone import VirtualDrone


class DamagedFlightTests(unittest.TestCase):
    def setUp(self):
        pass

    def test_one_motor_damage_keeps_damaged_flight(self):
        # Host model without a PyBullet client is sufficient for pure state logic.
        drone = object.__new__(VirtualDrone)
        drone.failed_motors = set()
        drone.com_offset_x_m = 0.0
        drone.com_offset_y_m = 0.0
        drone.damage_events = 0
        drone.last_damage_time = -1.0
        drone.damaged_flight = False
        drone.shot_down = False
        drone.state = 1
        drone.apply_motor_damage(0, 1.0)
        self.assertTrue(drone.damaged_flight)
        self.assertFalse(drone.shot_down)

    def test_two_motor_damage_keeps_damaged_flight(self):
        drone = object.__new__(VirtualDrone)
        drone.failed_motors = set()
        drone.com_offset_x_m = 0.0
        drone.com_offset_y_m = 0.0
        drone.damage_events = 0
        drone.last_damage_time = -1.0
        drone.damaged_flight = False
        drone.shot_down = False
        drone.state = 1
        drone.apply_motor_damage(0, 1.0)
        drone.apply_motor_damage(2, 1.2)
        self.assertEqual(len(drone.failed_motors), 2)
        self.assertTrue(drone.damaged_flight)
        self.assertFalse(drone.shot_down)

    def test_three_motor_damage_disarms(self):
        drone = object.__new__(VirtualDrone)
        drone.failed_motors = set()
        drone.com_offset_x_m = 0.0
        drone.com_offset_y_m = 0.0
        drone.damage_events = 0
        drone.last_damage_time = -1.0
        drone.damaged_flight = False
        drone.shot_down = False
        drone.state = 1
        drone.apply_motor_damage(0, 1.0)
        drone.apply_motor_damage(1, 1.1)
        grounded = drone.apply_motor_damage(2, 1.2)
        self.assertTrue(grounded)
        self.assertTrue(drone.shot_down)
        self.assertFalse(drone.damaged_flight)


if __name__ == "__main__":
    unittest.main()
