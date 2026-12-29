"""Unit tests for the shared swarm vision model (FOV + LOS + fused coverage)."""

from __future__ import annotations

import math
import sys
import tempfile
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
    SWARM_ROLE_AUTONOMOUS_MAPPING,
    SWARM_ROLE_AUTONOMOUS_RECON,
)
from map_store import load_map, save_map  # noqa: E402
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


class MapSetupTests(unittest.TestCase):
    def test_map_setup_is_separate_from_combat(self):
        maze = FakeMaze()
        mind = _mind(maze, [], drone_ids=(1,),
                     map_setup_timeout_s=2.0,
                     map_setup_target_coverage=0.99)
        drone = FakeDrone(1, *maze.cell_center(1, 1)[:2], yaw_cw_deg=0.0)
        # Normal combat tick never enters MAP.
        mind.update(1.0, 0.1, {1: drone}, None)
        self.assertTrue(mind.mapping_done)
        self.assertNotEqual(mind.mode[1], "MAP")

        mind.start_map_setup()
        mind.update_mapping(1.0, 0.1, {1: drone}, None)
        self.assertFalse(mind.mapping_done)
        self.assertEqual(mind.mode[1], "MAP")
        self.assertEqual(drone.autonomous_role, SWARM_ROLE_AUTONOMOUS_MAPPING)
        mind.update_mapping(4.0, 0.1, {1: drone}, None)
        self.assertTrue(mind.mapping_done)

    def test_combat_reacts_immediately_without_map_phase(self):
        maze = FakeMaze()
        mq = FakeMannequin(1, *maze.cell_center(1, 2))
        mind = _mind(maze, [mq], drone_ids=(1,))
        drone = FakeDrone(1, *maze.cell_center(1, 1)[:2], yaw_cw_deg=0.0)
        mind.update(1.0, 0.1, {1: drone}, None)
        self.assertIn(1, mind.contacts)
        self.assertEqual(mind.mode[1], "ENGAGE")

    def test_map_exports_and_reloads_for_later_sorties(self):
        maze = FakeMaze()
        mind = _mind(maze, [], drone_ids=(1, 2))
        mind.start_map_setup()
        pos = maze.cell_center(0, 1)
        d1 = FakeDrone(1, pos[0], pos[1], yaw_cw_deg=0.0)
        d2 = FakeDrone(2, pos[0], pos[1], yaw_cw_deg=180.0)
        mind.update_mapping(1.0, 0.1, {1: d1, 2: d2}, None)
        exported = mind.export_map()
        self.assertTrue(exported["cells"])
        self.assertTrue(exported["sectors"])

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "map.json"
            save_map(path, maze_name="test", seed=1, rows=maze.rows,
                     cols=maze.cols, cell_size=maze.cell_size,
                     cells=exported["cells"], sectors=exported["sectors"])
            data = load_map(path)
        self.assertIsNotNone(data)

        mind2 = _mind(maze, [], drone_ids=(1, 2))
        mind2.load_prebuilt_map(data)
        self.assertTrue(mind2.map_loaded)
        self.assertTrue(mind2.mapping_done)
        self.assertEqual(mind2._map_seen,
                         {tuple(c) for c in exported["cells"]})
        self.assertEqual(sorted(mind2._sector_cells(1)),
                         sorted(exported["sectors"][1]))
        drone = FakeDrone(1, *maze.cell_center(1, 1)[:2], yaw_cw_deg=0.0)
        mind2.update(1.0, 0.1, {1: drone}, None)
        self.assertEqual(mind2.mode[1], "PATROL")


class ReconTests(unittest.TestCase):
    def test_lost_drone_dispatches_recon_to_last_position(self):
        maze = FakeMaze()
        mind = _mind(maze, [], drone_ids=(1, 2), drone_timeout_s=1.0)
        d1 = FakeDrone(1, *maze.cell_center(1, 0)[:2], yaw_cw_deg=0.0)
        d2 = FakeDrone(2, *maze.cell_center(1, 2)[:2], yaw_cw_deg=0.0)
        mind.update(1.0, 0.1, {1: d1, 2: d2}, None)
        mind.update(2.5, 0.1, {2: d2}, None)

        self.assertIn(1, mind._lost)
        self.assertEqual(mind.stats["lost_drones"], 1)
        self.assertEqual(len(mind.recon_tasks), 1)
        task = mind.recon_tasks[0]
        self.assertEqual(task["assigned"], 2)
        self.assertEqual(mind.mode[2], "RECON")
        self.assertEqual(d2.autonomous_role, SWARM_ROLE_AUTONOMOUS_RECON)

        mind.update(3.0, 0.1, {1: d1, 2: d2}, None)
        self.assertNotIn(1, mind._lost)
        self.assertTrue(task["done"])

    def test_lost_witness_recon_targets_last_contact(self):
        maze = FakeMaze()
        mq = FakeMannequin(7, *maze.cell_center(1, 2))
        mind = _mind(maze, [mq], drone_ids=(1, 2), drone_timeout_s=1.0)
        watcher = FakeDrone(1, *maze.cell_center(1, 1)[:2], yaw_cw_deg=0.0)
        away = FakeDrone(2, *maze.cell_center(0, 0)[:2], yaw_cw_deg=0.0)
        mind.update(1.0, 0.1, {1: watcher, 2: away}, None)
        self.assertIn(7, mind.contacts)

        mind.update(2.5, 0.1, {2: away}, None)
        task = mind.recon_tasks[0]
        self.assertEqual(task["contact_id"], 7)
        self.assertAlmostEqual(task["x"], mq.x)
        self.assertAlmostEqual(task["y"], mq.y)
        self.assertEqual(task["assigned"], 2)
        self.assertEqual(mind.mode[2], "RECON")


class TrainingViewerVisionTests(unittest.TestCase):
    def _hud(self, maze):
        import train_all_cycle
        hud = train_all_cycle.ShowHud(-1)
        hud.maze = maze
        return hud

    def test_viewer_fuses_fov_of_opposite_drones(self):
        maze = FakeMaze()
        hud = self._hud(maze)
        cx, cy = maze.cell_center(0, 1)
        front = FakeDrone(1, cx, cy, yaw_cw_deg=0.0)
        back = FakeDrone(2, cx, cy, yaw_cw_deg=180.0)
        hud._update_vision([front, back], 1.0)
        self.assertEqual(hud._vision_observed, {1: 2, 2: 1})
        self.assertIn("cov 3/9", hud._vision_line)

    def test_viewer_shared_vision_respects_wall_occlusion(self):
        open_east = [[c + 1 < 3 for c in range(3)] for _ in range(3)]
        open_east[0][1] = False
        maze = FakeMaze(open_east=open_east)
        hud = self._hud(maze)
        cx, cy = maze.cell_center(0, 1)
        front = FakeDrone(1, cx, cy, yaw_cw_deg=0.0)
        back = FakeDrone(2, cx, cy, yaw_cw_deg=180.0)
        hud._update_vision([front, back], 1.0)
        self.assertEqual(hud._vision_observed, {1: 1, 2: 1})
        self.assertIn("cov 2/9", hud._vision_line)


if __name__ == "__main__":
    unittest.main()
