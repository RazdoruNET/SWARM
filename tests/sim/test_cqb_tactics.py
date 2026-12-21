"""Tests for the CQB tactics layer (rooms, doors, sweep, paired entry)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _p in (str(_SIM), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cqb_tactics import (  # noqa: E402
    CqbPlanner,
    CqbWaypoint,
    TacticalMap,
    advance_waypoints,
)


class FakeMaze:
    def __init__(self, rows=5, cols=7, cell_size=2.0):
        self.rows = rows
        self.cols = cols
        self.cell_size = cell_size
        self.x0 = -cols * cell_size * 0.5
        self.y0 = -rows * cell_size * 0.5
        self.start_center = self.cell_center(0, 0)
        self.open_east = [[c + 1 < cols for c in range(cols)]
                          for _ in range(rows)]
        self.open_north = [[r + 1 < rows for c in range(cols)]
                           for r in range(rows)]
        self.room_cells = set()
        self.sections = []
        self.scene_type = "labyrinth"

    def cell_center(self, row, col):
        return (self.x0 + (col + 0.5) * self.cell_size,
                self.y0 + (row + 0.5) * self.cell_size)

    def point_to_cell(self, x, y):
        col = int(math.floor((x - self.x0) / self.cell_size))
        row = int(math.floor((y - self.y0) / self.cell_size))
        return (row, col)


class FakeDrone:
    def __init__(self, drone_id, pos):
        self.drone_id = drone_id
        self.position = (pos[0], pos[1], 0.5)
        self.training_target = None
        self.training_chase = False
        self.training_sprint = False
        self.training_assess = False
        self.payload_run = False


def maze_with_single_door_room():
    """5x7 grid: 4x4 room (rows 1..4, cols 2..5) with one door at (0,3)."""
    maze = FakeMaze(5, 7)
    room = {(r, c) for r in range(1, 5) for c in range(2, 6)}
    maze.room_cells = room
    # Close all room boundary edges except the door (0,3)->(1,3).
    for (r, c) in room:
        if c + 1 < maze.cols and (r, c + 1) not in room:
            maze.open_east[r][c] = False
        if c - 1 >= 0 and (r, c - 1) not in room:
            maze.open_east[r][c - 1] = False
        if r + 1 < maze.rows and (r + 1, c) not in room:
            maze.open_north[r][c] = False
        if r - 1 >= 0 and (r - 1, c) not in room:
            maze.open_north[r - 1][c] = False
    maze.open_north[0][3] = True  # the door
    # Corridor around the room stays open.
    return maze


class TacticalMapTests(unittest.TestCase):
    def test_zone_partition_and_sweep_lane_union(self):
        maze = maze_with_single_door_room()
        cells = {(r, c) for r in range(maze.rows) for c in range(maze.cols)}
        tm = TacticalMap(maze, cells)
        kinds = {z["kind"] for z in tm.zones}
        self.assertIn("room", kinds)
        self.assertIn("lane", kinds)
        self.assertEqual(set().union(*(z["cells"] for z in tm.zones)), cells)

        seen = []
        for did in (1, 2, 3):
            lane = tm.sweep_cells_for(did, [1, 2, 3], 0)
            self.assertTrue(lane)
            seen.extend(lane)
        self.assertEqual(sorted(seen), sorted(cells))
        self.assertEqual(len(seen), len(set(seen)))

    def test_danger_weighted_path_detours(self):
        maze = FakeMaze(3, 3, cell_size=1.7)
        tm = TacticalMap(maze, {(r, c) for r in range(3) for c in range(3)})
        shortest = tm.bfs_path((1, 0), (1, 2))
        self.assertEqual(shortest, [(1, 0), (1, 1), (1, 2)])
        danger = {(1, 1): 100.0}
        detour = tm.weighted_path((1, 0), (1, 2), danger)
        self.assertNotIn((1, 1), detour)
        self.assertEqual(detour[0], (1, 0))
        self.assertEqual(detour[-1], (1, 2))


class EntryTacticTests(unittest.TestCase):
    def test_entry_tactic_selection_matrix(self):
        planner = CqbPlanner(FakeMaze(5, 7), {(r, c) for r in range(5)
                                             for c in range(7)})
        small = {"kind": "room", "cells": {(0, i) for i in range(4)}}
        large = {"kind": "room", "cells": {(i, j) for i in range(4)
                                          for j in range(5)}}
        self.assertEqual(planner._select_entry_tactic(small, 1, 0, 0),
                         "diagonal")
        self.assertEqual(planner._select_entry_tactic(large, 2, 0, 0),
                         "cross")
        self.assertEqual(planner._select_entry_tactic(large, 1, 2, 0),
                         "limited_penetration")
        self.assertEqual(planner._select_entry_tactic(large, 1, 0, 0),
                         "buttonhook")
        self.assertEqual(planner._select_entry_tactic(large, 1, 0, 1),
                         "corner")
        self.assertEqual(planner._select_entry_tactic(
            {"kind": "lane", "cells": set()}, 1, 0, 0), "open")

    def test_route_to_room_includes_stack_slice_and_entry(self):
        maze = maze_with_single_door_room()
        cells = {(r, c) for r in range(maze.rows) for c in range(maze.cols)}
        planner = CqbPlanner(maze, cells)
        planner.register_drone(1)
        planner.register_drone(2)
        drone = FakeDrone(1, maze.cell_center(0, 0))
        goal = (3, 4)
        order = planner.route_order(1, drone, goal, 1.0, contacts=[])
        tactics = [w.tactic for w in order.waypoints]
        self.assertIn("slice", tactics)
        self.assertIn("stack", tactics)
        self.assertIn("buttonhook", tactics)
        self.assertTrue(any(w.speed_mps and w.speed_mps > 1.0
                            for w in order.waypoints))
        # Slicing waypoints aim into the room, room entry has a room centre aim.
        slice_wps = [w for w in order.waypoints if w.tactic == "slice"]
        self.assertTrue(all(w.face_xy is not None for w in slice_wps))
        self.assertGreater(planner.stats["slices"], 0)
        self.assertGreater(planner.stats["carousel"], 0)

    def test_wing_gets_own_sector_and_corner_tactic(self):
        maze = maze_with_single_door_room()
        cells = {(r, c) for r in range(maze.rows) for c in range(maze.cols)}
        planner = CqbPlanner(maze, cells)
        planner.register_drone(1)
        planner.register_drone(2)
        wing = FakeDrone(2, maze.cell_center(0, 0))
        order = planner.route_order(2, wing, (3, 4), 1.0, contacts=[])
        tactics = [w.tactic for w in order.waypoints]
        self.assertIn("corner", tactics)
        self.assertNotIn("buttonhook", tactics)

    def test_route_does_not_revisit_start_cell_centre(self):
        maze = FakeMaze(4, 4, cell_size=1.7)
        cells = {(r, c) for r in range(4) for c in range(4)}
        planner = CqbPlanner(maze, cells)
        planner.register_drone(1)
        start = maze.cell_center(1, 1)
        drone = FakeDrone(1, start)
        order = planner.route_order(1, drone, (3, 3), 1.0, contacts=[])
        self.assertTrue(order.waypoints)
        first = order.waypoints[0]
        self.assertGreater(
            math.hypot(first.x - start[0], first.y - start[1]), 0.3)

    def test_breach_hold_on_hot_room(self):
        maze = maze_with_single_door_room()
        cells = {(r, c) for r in range(maze.rows) for c in range(maze.cols)}
        planner = CqbPlanner(maze, cells)
        planner.register_drone(1)
        drone = FakeDrone(1, maze.cell_center(0, 0))
        # A contact inside the room triggers the breach hold at the stack.
        tx, ty = maze.cell_center(3, 4)
        planner.route_order(1, drone, (3, 4), 1.0, contacts=[(tx, ty)])
        self.assertGreater(planner.stats["breaches"], 0)


class WaypointRuntimeTests(unittest.TestCase):
    def test_advance_with_hold(self):
        wps = [CqbWaypoint(1.0, 0.0, hold_s=0.5, radius=0.2),
               CqbWaypoint(2.0, 0.0)]
        idx, hold, wp = advance_waypoints(wps, 0, (1.0, 0.0), 10.0, 0.0)
        self.assertEqual(idx, 0)
        self.assertAlmostEqual(hold, 10.5)
        self.assertIs(wp, wps[0])
        idx, hold, wp = advance_waypoints(wps, idx, (1.0, 0.0), 10.2, hold)
        self.assertEqual(idx, 0)
        self.assertIs(wp, wps[0])
        idx, hold, wp = advance_waypoints(wps, idx, (1.0, 0.0), 10.6, hold)
        self.assertEqual(idx, 1)
        self.assertIs(wp, wps[1])

    def test_sweep_order_returns_tactical_route(self):
        maze = FakeMaze(4, 4, cell_size=1.7)
        cells = {(r, c) for r in range(4) for c in range(4)}
        planner = CqbPlanner(maze, cells)
        planner.register_drone(1)
        drone = FakeDrone(1, maze.cell_center(0, 0))
        order = planner.next_sweep_order(1, drone, 1.0)
        self.assertIsNotNone(order)
        self.assertTrue(order.waypoints)
        self.assertGreater(planner.stats["sweep_targets"], 0)
        # next call should advance through the sweep queue
        order2 = planner.next_sweep_order(1, drone, 1.1)
        self.assertIsNotNone(order2)


if __name__ == "__main__":
    unittest.main()
