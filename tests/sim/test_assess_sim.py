"""SITL/dead-hand test: white-flag assessment releases claims, re-armed engages."""

from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _p in (str(_SIM), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protocol import (  # noqa: E402
    SWARM_ASSESS_STATE_ARMED,
    SWARM_ASSESS_STATE_CIVILIAN,
    SWARM_ASSESS_STATE_DROPPED_WEAPON,
    SWARM_ASSESS_STATE_WHITE_FLAG,
)
from swarm_intellect import SwarmConfig, SwarmMind  # noqa: E402


class FakeMaze:
    def __init__(self, rows=3, cols=3, cell_size=1.7):
        self.rows = rows
        self.cols = cols
        self.cell_size = cell_size
        self.x0 = -cols * cell_size * 0.5
        self.y0 = -rows * cell_size * 0.5
        self.open_east = [[c + 1 < cols for c in range(cols)]
                          for _ in range(rows)]
        self.open_north = [[r + 1 < rows for _ in range(cols)]
                           for r in range(rows)]
        self.start_center = self.cell_center(rows // 2, cols // 2)

    def cell_center(self, row, col):
        return (self.x0 + (col + 0.5) * self.cell_size,
                self.y0 + (row + 0.5) * self.cell_size)

    def point_to_cell(self, x, y):
        col = int((x - self.x0) // self.cell_size)
        row = int((y - self.y0) // self.cell_size)
        return (row, col)


@dataclass
class FakeMannequin:
    mannequin_id: int
    x: float
    y: float
    body_id: int = -1
    surrendered: bool = False
    recognized: bool = False


class FakeScenario:
    def __init__(self, maze, mannequins):
        self.maze = maze
        self.mannequins = list(mannequins)
        self.objective_xy = maze.start_center
        self.reachable_cells = {
            (r, c) for r in range(maze.rows) for c in range(maze.cols)}

    def is_threat(self, mq):
        return not mq.surrendered

    def bfs_path(self, a, b):
        if a == b:
            return [a]
        from collections import deque
        queue = deque([a])
        parent = {a: None}
        while queue:
            cell = queue.popleft()
            if cell == b:
                break
            r, c = cell
            nbrs = []
            if c + 1 < self.maze.cols and self.maze.open_east[r][c]:
                nbrs.append((r, c + 1))
            if c - 1 >= 0 and self.maze.open_east[r][c - 1]:
                nbrs.append((r, c - 1))
            if r + 1 < self.maze.rows and self.maze.open_north[r][c]:
                nbrs.append((r + 1, c))
            if r - 1 >= 0 and self.maze.open_north[r - 1][c]:
                nbrs.append((r - 1, c))
            for nb in nbrs:
                if nb not in parent:
                    parent[nb] = cell
                    queue.append(nb)
        if b not in parent:
            return []
        path = []
        cur = b
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def update_payload_attack(self, drone, mq, now):
        pass

    def update_attack_sprint(self, drone, mq):
        pass


class FakeDrone:
    def __init__(self, drone_id, x, y, yaw_cw_deg=0.0):
        self.drone_id = drone_id
        self.position = (x, y, 0.5)
        self.yaw_cw_deg = yaw_cw_deg
        self.battery_mv = 8000
        self.dead_hand = True
        self.autonomous_role = 0
        self.training_assess = False
        self.training_chase = False
        self.training_sprint = False
        self.payload_run = False


def _mind(maze, mannequins):
    scenario = FakeScenario(maze, mannequins)
    return SwarmMind(maze, scenario, [1],
                     launch_xy=maze.cell_center(1, 1),
                     config=SwarmConfig())


class AssessSimTests(unittest.TestCase):
    def _engaged(self):
        maze = FakeMaze()
        mq = FakeMannequin(1, *maze.cell_center(1, 2))
        mind = _mind(maze, [mq])
        drone = FakeDrone(1, *maze.cell_center(1, 1)[:2], yaw_cw_deg=0.0)
        mind.update(1.0, 0.1, {1: drone}, None)
        self.assertIn(1, mind.contacts)
        self.assertEqual(mind.claims[1], 1)
        self.assertEqual(mind.mode[1], "ENGAGE")
        self.assertFalse(drone.training_assess)
        return maze, mq, mind, drone

    def test_white_flag_releases_claim_and_rearm_reengages(self):
        maze, mq, mind, drone = self._engaged()

        self.assertTrue(mind.apply_assessment(
            1, SWARM_ASSESS_STATE_WHITE_FLAG, 1.1, drone_id=1, confidence=95))
        self.assertIsNone(mind.claims[1])
        self.assertEqual(mind.stats["surrenders"], 1)
        mind.update(1.15, 0.1, {1: drone}, None)
        self.assertIsNone(mind.claims[1])
        self.assertNotIn(mind.mode[1], ("ENGAGE", "ASSESS"))
        self.assertFalse(drone.training_assess)

        # Repeat aggression: a later ARMED verdict re-opens the contact.
        self.assertTrue(mind.apply_assessment(
            1, SWARM_ASSESS_STATE_ARMED, 1.3, drone_id=1, confidence=90))
        self.assertEqual(mind.stats["rearms"], 1)
        self.assertEqual(mind.stats["assessments"], 2)
        mind.update(1.35, 0.1, {1: drone}, None)
        self.assertEqual(mind.claims[1], 1)
        self.assertEqual(mind.mode[1], "ENGAGE")
        self.assertFalse(drone.training_assess)
        self.assertFalse(mq.surrendered)

    def test_civilian_and_dropped_weapon_states_also_release(self):
        for state in (SWARM_ASSESS_STATE_CIVILIAN,
                      SWARM_ASSESS_STATE_DROPPED_WEAPON):
            _maze, _mq, mind, drone = self._engaged()
            self.assertTrue(mind.apply_assessment(1, state, 1.1, drone_id=1))
            self.assertIsNone(mind.claims[1])
            mind.update(1.15, 0.1, {1: drone}, None)
            self.assertIsNone(mind.claims[1])
            self.assertNotIn(mind.mode[1], ("ENGAGE", "ASSESS"))


if __name__ == "__main__":
    unittest.main()
