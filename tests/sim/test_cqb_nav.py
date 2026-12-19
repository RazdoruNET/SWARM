"""Alignment tests between SITL cqb_tactics.py and FC cqb_nav.{h,cpp}."""

from __future__ import annotations

import math
import re
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _p in (str(_SIM), str(_SHARED)):
    if _p not in __import__("sys").path:
        __import__("sys").path.insert(0, _p)

from cqb_tactics import CqbPlanner  # noqa: E402
from tests.sim.test_cqb_tactics import (  # noqa: E402
    FakeDrone,
    FakeMaze,
    maze_with_single_door_room,
)

_HDR = (_ROOT / "firmware" / "fc" / "src" / "cqb_nav.h").read_text()
_CPP = (_ROOT / "firmware" / "fc" / "src" / "cqb_nav.cpp").read_text()
_MAIN = (_ROOT / "firmware" / "fc" / "src" / "main.cpp").read_text()


def _define(name: str) -> float:
    m = re.search(rf"#define\s+{re.escape(name)}\s+([0-9]+(?:\.[0-9]+)?)",
                  _HDR)
    if not m:
        raise AssertionError(f"missing {name} in cqb_nav.h")
    return float(m.group(1))


def _project(point, origin, axis):
    return ((point[0] - origin[0]) * axis[0] +
            (point[1] - origin[1]) * axis[1])


def _unit(dx, dy):
    n = math.hypot(dx, dy)
    return (dx / n, dy / n)


class CqbRoleMappingTests(unittest.TestCase):
    def test_pair_role_ids_match_fc_mapping(self):
        self.assertEqual(_define("CQB_ROLE_LEAD"), 0.0)
        self.assertEqual(_define("CQB_ROLE_WING"), 1.0)
        maze = FakeMaze(5, 7)
        planner = CqbPlanner(maze, {(r, c) for r in range(5)
                                    for c in range(7)})
        for did in (1, 2, 3, 4):
            planner.register_drone(did)
        self.assertEqual(planner.role_for(1), (0, 0, 2))
        self.assertEqual(planner.role_for(2), (0, 1, 2))
        self.assertEqual(planner.role_for(3), (1, 0, 2))
        self.assertEqual(planner.role_for(4), (1, 1, 2))
        # FC derives role from drone id parity: odd = lead, even = wing.
        self.assertIn("CQB_ROLE_WING", _MAIN)
        self.assertIn("% 2u", _MAIN)


class CqbGeometryMappingTests(unittest.TestCase):
    def _route(self, drone_id):
        maze = maze_with_single_door_room()
        cells = {(r, c) for r in range(maze.rows) for c in range(maze.cols)}
        planner = CqbPlanner(maze, cells)
        planner.register_drone(1)
        planner.register_drone(2)
        drone = FakeDrone(drone_id, maze.cell_center(0, 0))
        order = planner.route_order(drone_id, drone, (3, 4), 1.0, contacts=[])
        outside = maze.cell_center(0, 3)
        inside = maze.cell_center(1, 3)
        in_dir = _unit(inside[0] - outside[0], inside[1] - outside[1])
        left = (-in_dir[1], in_dir[0])
        return order, outside, in_dir, left

    def test_slice_and_stack_constants_match_fc_header(self):
        lead_order, outside, in_dir, left = self._route(1)
        wing_order, w_outside, w_in_dir, w_left = self._route(2)

        slices = [w for w in lead_order.waypoints if w.tactic == "slice"]
        self.assertEqual(len(slices), 2)
        lat = [_project((w.x, w.y), outside, left) for w in slices]
        back = [_project((w.x, w.y), outside, in_dir) for w in slices]
        self.assertAlmostEqual(lat[0], _define("CQB_SLICE_FAR_LAT_M"), places=2)
        self.assertAlmostEqual(lat[1], _define("CQB_SLICE_NEAR_LAT_M"), places=2)
        self.assertAlmostEqual(back[0], -_define("CQB_SLICE_BACK_M"), places=2)

        w_slices = [w for w in wing_order.waypoints if w.tactic == "slice"]
        self.assertEqual(len(w_slices), 2)
        w_lat = [_project((w.x, w.y), w_outside, w_left) for w in w_slices]
        self.assertAlmostEqual(w_lat[0],
                               -_define("CQB_SLICE_FAR_LAT_M"), places=2)
        self.assertAlmostEqual(w_lat[1],
                               -_define("CQB_SLICE_NEAR_LAT_M"), places=2)

        stack = next(w for w in lead_order.waypoints if w.tactic == "stack")
        self.assertAlmostEqual(_project((stack.x, stack.y), outside, left),
                               _define("CQB_STACK_LAT_M"), places=2)

        w_stack = next(w for w in wing_order.waypoints if w.tactic == "stack")
        w_back = _project((w_stack.x, w_stack.y), w_outside, w_in_dir)
        w_lat = _project((w_stack.x, w_stack.y), w_outside, w_left)
        self.assertAlmostEqual(w_back, -_define("CQB_WING_STACK_BACK_M"),
                               places=2)
        self.assertAlmostEqual(w_lat, _define("CQB_WING_STACK_LAT_M"), places=2)

    def test_breach_hold_matches_fc_header(self):
        maze = maze_with_single_door_room()
        cells = {(r, c) for r in range(maze.rows) for c in range(maze.cols)}
        planner = CqbPlanner(maze, cells)
        planner.register_drone(1)
        drone = FakeDrone(1, maze.cell_center(0, 0))
        tx, ty = maze.cell_center(3, 4)
        order = planner.route_order(1, drone, (3, 4), 1.0,
                                    contacts=[(tx, ty)])
        breach = next(w for w in order.waypoints if w.tactic == "breach")
        self.assertAlmostEqual(breach.hold_s,
                               _define("CQB_BREACH_HOLD_MS") / 1000.0,
                               places=2)

    def test_snake_and_carousel_names_and_amps(self):
        # Canvas constants use the canonical 1.7 m SITL cell size.
        cell = 1.7
        self.assertLessEqual(
            abs(_define("CQB_SNAKE_AMP_M") - min(0.24, 0.12 * cell)), 0.02)
        self.assertLessEqual(
            abs(_define("CQB_FORMATION_AMP_M") - min(0.18, 0.08 * cell)),
            0.02)
        self.assertAlmostEqual(_define("CQB_CAROUSEL_HOLD_MS"), 300.0)
        for token in ('"slice"', '"stack"', '"breach"', '"entry"',
                      '"carousel"', '"snake"'):
            self.assertIn(token, _CPP)
        sim_src = (_SIM / "cqb_tactics.py").read_text()
        for token in ('"slice"', '"stack"', '"breach"', 'snake',
                      'carousel'):
            self.assertIn(token, sim_src)
        # Sim pair entry counts a carousel; single drone does not.
        maze = maze_with_single_door_room()
        cells = {(r, c) for r in range(maze.rows) for c in range(maze.cols)}
        planner = CqbPlanner(maze, cells)
        planner.register_drone(1)
        planner.register_drone(2)
        drone = FakeDrone(1, maze.cell_center(0, 0))
        planner.route_order(1, drone, (3, 4), 1.0, contacts=[])
        self.assertGreater(planner.stats["carousel"], 0)

    def test_fc_main_activation_is_opt_in(self):
        self.assertIn("FC_LEASE_FLAG_CQB", _MAIN)
        self.assertIn("FC_USE_CQB_NAV", _MAIN)
        self.assertIn("cqb_nav.update", _MAIN)
        # Default compile-time force switch must stay off for compatibility.
        m = re.search(r"#define\s+FC_CQB_NAV_FORCE\s+(\d+)", _MAIN)
        self.assertIsNotNone(m)
        self.assertEqual(int(m.group(1)), 0)


if __name__ == "__main__":
    unittest.main()
