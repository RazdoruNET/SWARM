"""Unit tests for the shared swarm vision model (FOV + LOS + fused coverage)."""

from __future__ import annotations

import math
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_SHARED = _ROOT.parent / "shared"
for _p in (str(_ROOT), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from swarm_intellect import SwarmConfig, SwarmMind  # noqa: E402
from swarm_vision import (  # noqa: E402
    SharedVisibility,
    grid_line_of_sight,
    in_camera_cone,
)


class FakeMaze:
    def __init__(self, rows=3, cols=3, cell_size=1.7,
                 open_east=None, open_north=None):
        self.rows = rows
        self.cols = cols
        self.cell_size = cell_size
        self.x0 = -cols * cell_size * 0.5
        self.y0 = -rows * cell_size * 0.5
        self.x1 = self.x0 + cols * cell_size
        self.y1 = self.y0 + rows * cell_size
        self.start_center = self.cell_center(rows // 2, cols // 2)
        self.open_east = open_east or [
            [c + 1 < cols for c in range(cols)] for _ in range(rows)]
        self.open_north = open_north or [
            [r + 1 < rows for c in range(cols)] for r in range(rows)]

    def cell_center(self, row, col):
        return (self.x0 + (col + 0.5) * self.cell_size,
                self.y0 + (row + 0.5) * self.cell_size)

    def point_to_cell(self, x, y):
        col = int(math.floor((x - self.x0) / self.cell_size))
        row = int(math.floor((y - self.y0) / self.cell_size))
        return (row, col)


@dataclass
class FakeMannequin:
    mannequin_id: int
    x: float
    y: float
    body_id: int = -1
    surrendered: bool = False


class FakeScenario:
    def __init__(self, maze, mannequins):
        self.maze = maze
        self.mannequins = list(mannequins)
        self.reachable_cells = {
            (r, c) for r in range(maze.rows) for c in range(maze.cols)}

    def is_threat(self, mq):
        return not mq.surrendered

    def bfs_path(self, a, b):
        return [a] if a == b else [a, b]


class FakeDrone:
    def __init__(self, drone_id, x, y, yaw_cw_deg=0.0):
        self.drone_id = drone_id
        self.position = (x, y, 0.5)
        self.yaw_cw_deg = yaw_cw_deg
        self.battery_mv = 8000
        self.dead_hand = True


def _mind(maze, mannequins, drone_ids=(1, 2), **cfg):
    scenario = FakeScenario(maze, mannequins)
    config = SwarmConfig(**cfg) if cfg else SwarmConfig()
    return SwarmMind(maze, scenario, list(drone_ids),
                     launch_xy=maze.cell_center(1, 1), config=config)


class CameraConeTests(unittest.TestCase):
    def test_cone_points_forward_only(self):
        self.assertTrue(in_camera_cone(0.0, (0.0, 0.0), (2.0, 0.0)))
        self.assertFalse(in_camera_cone(0.0, (0.0, 0.0), (-2.0, 0.0)))
        self.assertFalse(in_camera_cone(0.0, (0.0, 0.0), (0.0, 2.0)))
        # yaw=+90 turns the nose clockwise towards -Y.
        self.assertTrue(in_camera_cone(90.0, (0.0, 0.0), (0.0, -2.0)))
        self.assertFalse(in_camera_cone(90.0, (0.0, 0.0), (0.0, 2.0)))

    def test_range_limit(self):
        self.assertTrue(in_camera_cone(0.0, (0.0, 0.0), (3.7, 0.0)))
        self.assertFalse(in_camera_cone(0.0, (0.0, 0.0), (4.0, 0.0)))


class GridLineOfSightTests(unittest.TestCase):
    def test_open_edge_is_clear(self):
        maze = FakeMaze()
        self.assertTrue(grid_line_of_sight(maze, maze.cell_center(1, 1),
                                           maze.cell_center(1, 2)))

    def test_closed_edge_blocks(self):
        open_east = [[c + 1 < 3 for c in range(3)] for _ in range(3)]
        open_east[1][1] = False
        maze = FakeMaze(open_east=open_east)
        self.assertFalse(grid_line_of_sight(maze, maze.cell_center(1, 1),
                                            maze.cell_center(1, 2)))
        self.assertTrue(grid_line_of_sight(maze, maze.cell_center(1, 1),
                                           maze.cell_center(0, 1)))

    def test_closed_north_edge_blocks(self):
        open_north = [[r + 1 < 3 for _ in range(3)] for r in range(3)]
        open_north[1][1] = False
        maze = FakeMaze(open_north=open_north)
        self.assertFalse(grid_line_of_sight(maze, maze.cell_center(1, 1),
                                            maze.cell_center(2, 1)))


class SharedVisionTests(unittest.TestCase):
    def test_behind_drone_hidden_from_it_but_seen_by_peer(self):
        maze = FakeMaze()
        mq = FakeMannequin(1, *maze.cell_center(1, 0))
        mind = _mind(maze, [mq])
        # Drone 1 sits next to the mannequin and faces away (+X east).
        behind = FakeDrone(1, *maze.cell_center(1, 1)[:2], yaw_cw_deg=0.0)
        # Drone 2 is one cell north and faces the mannequin (-Y = yaw -90).
        watcher = FakeDrone(2, *maze.cell_center(0, 0)[:2], yaw_cw_deg=-90.0)
        mind._local_detect({1: behind, 2: watcher}, now=1.0)

        self.assertNotIn(1, mind._local_seen[1])
        self.assertIn(1, mind._local_seen[2])
        contact = mind.contacts[1]
        self.assertEqual(set(contact["witnesses"]), {2})
        self.assertNotIn(1, contact["witnesses"])

    def test_wall_occludes_target_in_front(self):
        open_east = [[c + 1 < 3 for c in range(3)] for _ in range(3)]
        open_east[0][1] = False
        maze = FakeMaze(open_east=open_east)
        mq = FakeMannequin(1, *maze.cell_center(0, 2))
        mind = _mind(maze, [mq])
        drone = FakeDrone(1, *maze.cell_center(0, 1)[:2], yaw_cw_deg=0.0)
        mind._local_detect({1: drone}, now=1.0)
        self.assertEqual(mind.contacts, {})

    def test_fused_coverage_surrounds_single_drone_blind_zone(self):
        maze = FakeMaze()
        mind = _mind(maze, [])
        pos = maze.cell_center(0, 1)
        front = FakeDrone(1, pos[0], pos[1], yaw_cw_deg=0.0)
        back = FakeDrone(2, pos[0], pos[1], yaw_cw_deg=180.0)
        mind._update_visibility({1: front, 2: back}, now=1.0)

        self.assertEqual(mind.visibility.observers((0, 2), 1.0), [1])
        self.assertEqual(mind.visibility.observers((0, 0), 1.0), [2])
        self.assertTrue(mind.visibility.is_visible((0, 0), 1.0))
        self.assertTrue(mind.visibility.is_visible((0, 2), 1.0))
        # The shared map expires when no one keeps observing.
        self.assertEqual(mind.visibility.coverage(5.0), 0)

    def test_shared_visibility_merges_observers(self):
        vis = SharedVisibility(ttl_s=1.0)
        vis.update(1, [(0, 0), (0, 1)], now=0.0)
        vis.update(2, [(0, 1), (0, 2)], now=0.0)
        self.assertEqual(vis.coverage(0.5), 3)
        self.assertEqual(vis.observers((0, 1), 0.5), [1, 2])
        vis.update(1, [], now=0.5)
        self.assertEqual(vis.observers((0, 0), 0.6), [])
        self.assertEqual(vis.observers((0, 1), 0.6), [2])
        self.assertEqual(vis.coverage(2.0), 0)


if __name__ == "__main__":
    unittest.main()
