"""Procedural 3D indoor maze generator for the PyBullet swarm simulator.

The maze is built on a square cell grid.  Corridor width equals
``cell_size - wall_thickness`` (1.54 m by default, inside the 1.2-2.0 m
requirement).  The generator produces closed outer walls, T-junctions,
dead ends and 2x2 open rooms containing columns and crates of different
heights.  A bright red/orange target cube is spawned in one of the rooms
and can be relocated at runtime.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pybullet as p

DEFAULT_CELL_SIZE = 1.7
DEFAULT_WALL_THICKNESS = 0.16
DEFAULT_WALL_HEIGHT = 2.4
DEFAULT_TARGET_Z = 0.55
DEFAULT_TARGET_SIZE = 0.10
SPAWN_Z = 0.06

# Room coordinates are (row, col) of the top-left cell of a 2x2 block.
LAYOUT_PRESETS: Dict[str, dict] = {
    "labyrinth_1": {
        "seed": 7,
        "cols": 7,
        "rows": 7,
        "rooms": [(4, 4), (4, 0)],
        "braid": 0.0,
    },
    "labyrinth_2": {
        "seed": 23,
        "cols": 9,
        "rows": 7,
        "rooms": [(5, 5), (1, 6), (0, 4)],
        "braid": 0.08,
    },
    "labyrinth_3": {
        "seed": 41,
        "cols": 7,
        "rows": 9,
        "rooms": [(4, 5), (1, 4)],
        "braid": 0.05,
    },
    "testing_arena": {
        "seed": 3,
        "cols": 5,
        "rows": 5,
        "rooms": [(3, 3)],
        "braid": 0.18,
    },
}

WALL_RGBA = (0.24, 0.31, 0.43, 1.0)
FLOOR_RGBA = (0.16, 0.17, 0.20, 1.0)
CEILING_RGBA = (0.12, 0.13, 0.16, 1.0)
COLUMN_RGBA = (0.55, 0.55, 0.62, 1.0)
CRATE_RGBA = (0.34, 0.36, 0.42, 1.0)
TARGET_RGBA = (1.0, 0.07, 0.03, 1.0)


def _wrap_deg(a: float) -> float:
    while a > 180.0:
        a -= 360.0
    while a <= -180.0:
        a += 360.0
    return a


class Maze:
    """Result of :meth:`MazeBuilder.build` with world geometry metadata."""

    def __init__(self, client: int, name: str, seed: int, cols: int, rows: int,
                 cell_size: float, wall_thickness: float, wall_height: float) -> None:
        self.client = client
        self.name = name
        self.seed = seed
        self.cols = cols
        self.rows = rows
        self.cell_size = cell_size
        self.wall_thickness = wall_thickness
        self.wall_height = wall_height
        self.width = cols * cell_size
        self.height = rows * cell_size
        self.x0 = -self.width * 0.5
        self.y0 = -self.height * 0.5
        self.x1 = self.x0 + self.width
        self.y1 = self.y0 + self.height

        self.open_east: List[List[bool]] = [[False] * cols for _ in range(rows)]
        self.open_north: List[List[bool]] = [[False] * cols for _ in range(rows)]
        self.room_cells: Set[Tuple[int, int]] = set()
        self.room_centers: List[Tuple[float, float]] = []
        self.start_center: Tuple[float, float] = (0.0, 0.0)

        self.wall_ids: Set[int] = set()
        self.obstacle_ids: Set[int] = set()
        self.floor_ids: Set[int] = set()
        self.target_id: Optional[int] = None
        self.target_z = DEFAULT_TARGET_Z
        self._target_pos: Tuple[float, float, float] = (0.0, 0.0, DEFAULT_TARGET_Z)
        self.candidate_target_positions: List[Tuple[float, float, float]] = []

    # -------------------------------------------------------------- geometry
    def cell_center(self, row: int, col: int) -> Tuple[float, float]:
        return (
            self.x0 + (col + 0.5) * self.cell_size,
            self.y0 + (row + 0.5) * self.cell_size,
        )

    def room_center(self, row: int, col: int) -> Tuple[float, float]:
        """Center of a 2x2 room whose top-left cell is (row, col)."""
        cx = self.x0 + (col + 1.0) * self.cell_size
        cy = self.y0 + (row + 1.0) * self.cell_size
        return (cx, cy)

    def spawn_positions(self, count: int) -> List[Tuple[float, float, float]]:
        cx, cy = self.start_center
        # Spread the swarm inside the 2x2 launch room; keep ~0.52 m spacing
        # so the 0.27 m ducts do not interpenetrate at spawn.
        offsets = [
            (0.0, 0.0),
            (-0.52, 0.0),
            (0.52, 0.0),
            (0.0, -0.52),
            (0.0, 0.52),
            (-0.52, -0.52),
            (0.52, 0.52),
        ]
        out: List[Tuple[float, float, float]] = []
        for i in range(count):
            dx, dy = offsets[i % len(offsets)]
            out.append((cx + dx, cy + dy, SPAWN_Z))
        return out

    def target_position(self) -> Tuple[float, float, float]:
        return self._target_pos

    def set_target_position(self, pos: Tuple[float, float, float]) -> None:
        self._target_pos = (float(pos[0]), float(pos[1]), float(pos[2]))
        if self.target_id is not None:
            p.resetBasePositionAndOrientation(
                self.target_id, self._target_pos, (0.0, 0.0, 0.0, 1.0),
                physicsClientId=self.client,
            )

    def move_target_random(self, rng: Optional[random.Random] = None) -> Tuple[float, float, float]:
        rng = rng or random
        candidates = [c for c in self.candidate_target_positions
                      if (c[0] - self._target_pos[0]) ** 2 +
                         (c[1] - self._target_pos[1]) ** 2 > 0.25]
        if not candidates:
            candidates = self.candidate_target_positions
        choice = rng.choice(candidates)
        self.set_target_position(choice)
        return self._target_pos

    def point_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        col = int(math.floor((x - self.x0) / self.cell_size))
        row = int(math.floor((y - self.y0) / self.cell_size))
        return (row, col)

    def is_wall(self, body_id: int) -> bool:
        return body_id in self.wall_ids or body_id in self.obstacle_ids


class MazeBuilder:
    def __init__(self, client: int = 0) -> None:
        self.client = client

    # ------------------------------------------------------------ generation
    def _carve_maze(self, rng: random.Random, cols: int, rows: int,
                    open_east: List[List[bool]],
                    open_north: List[List[bool]]) -> None:
        visited = [[False] * cols for _ in range(rows)]
        stack = [(0, 0)]
        visited[0][0] = True
        while stack:
            r, c = stack[-1]
            nbrs = []
            if c + 1 < cols and not visited[r][c + 1]:
                nbrs.append(("E", r, c + 1))
            if c - 1 >= 0 and not visited[r][c - 1]:
                nbrs.append(("W", r, c - 1))
            if r + 1 < rows and not visited[r + 1][c]:
                nbrs.append(("N", r + 1, c))
            if r - 1 >= 0 and not visited[r - 1][c]:
                nbrs.append(("S", r - 1, c))
            if not nbrs:
                stack.pop()
                continue
            direction, nr, nc = rng.choice(nbrs)
            if direction == "E":
                open_east[r][c] = True
            elif direction == "W":
                open_east[r][nc] = True
            elif direction == "N":
                open_north[r][c] = True
            else:  # "S"
                open_north[nr][c] = True
            visited[nr][nc] = True
            stack.append((nr, nc))

    @staticmethod
    def _open_room(room_row: int, room_col: int, cols: int, rows: int,
                   open_east: List[List[bool]],
                   open_north: List[List[bool]]) -> List[Tuple[int, int]]:
        cells = [
            (room_row, room_col),
            (room_row, room_col + 1),
            (room_row + 1, room_col),
            (room_row + 1, room_col + 1),
        ]
        cell_set = set(cells)
        for r, c in cells:
            if c - 1 >= 0 and (r, c - 1) in cell_set:
                open_east[r][c - 1] = True
            if c + 1 < cols and (r, c + 1) in cell_set:
                open_east[r][c] = True
            if r - 1 >= 0 and (r - 1, c) in cell_set:
                open_north[r - 1][c] = True
            if r + 1 < rows and (r + 1, c) in cell_set:
                open_north[r][c] = True
        return cells

    # ----------------------------------------------------------------- build
    def build(self, name: str = "labyrinth_1", *,
              seed: Optional[int] = None,
              cols: Optional[int] = None,
              rows: Optional[int] = None,
              cell_size: float = DEFAULT_CELL_SIZE,
              wall_thickness: float = DEFAULT_WALL_THICKNESS,
              wall_height: float = DEFAULT_WALL_HEIGHT,
              target_z: float = DEFAULT_TARGET_Z,
              target_size: float = DEFAULT_TARGET_SIZE) -> Maze:
        preset = dict(LAYOUT_PRESETS.get(name, LAYOUT_PRESETS["labyrinth_1"]))
        if name.startswith("seed:"):
            try:
                seed = int(name.split(":", 1)[1])
            except ValueError:
                seed = 1
            preset["seed"] = seed
            preset["cols"] = 7
            preset["rows"] = 7
            preset["rooms"] = [(4, 4)]
            preset["braid"] = 0.05
        if seed is not None:
            preset["seed"] = int(seed)
        if cols is not None:
            preset["cols"] = int(cols)
        if rows is not None:
            preset["rows"] = int(rows)

        cols = preset["cols"]
        rows = preset["rows"]
        seed = preset["seed"]
        rng = random.Random(seed)

        maze = Maze(self.client, name, seed, cols, rows, cell_size,
                    wall_thickness, wall_height)
        maze.target_z = target_z

        # 1. Perfect maze via randomized depth-first backtracking.
        self._carve_maze(rng, cols, rows, maze.open_east, maze.open_north)

        # 2. Align the 2x2 launch room in the top-left corner.
        start_row, start_col = 0, 0
        start_cells = self._open_room(start_row, start_col, cols, rows,
                                      maze.open_east, maze.open_north)
        maze.room_cells.update(start_cells)
        maze.start_center = maze.room_center(start_row, start_col)

        # 3. Carve additional 2x2 rooms (validated against bounds/overlap).
        rooms_spec: List[Tuple[int, int]] = []
        occupied = set(start_cells)
        for rr, cc in preset.get("rooms", []):
            if rr < 0 or cc < 0 or rr + 1 >= rows or cc + 1 >= cols:
                continue
            cells = {(rr, cc), (rr, cc + 1), (rr + 1, cc), (rr + 1, cc + 1)}
            if cells & occupied:
                continue
            occupied |= cells
            self._open_room(rr, cc, cols, rows, maze.open_east, maze.open_north)
            maze.room_cells |= cells
            rooms_spec.append((rr, cc))
            maze.room_centers.append(maze.room_center(rr, cc))

        if not rooms_spec:
            # Guarantee at least one target room even for tiny/custom grids.
            fallback = (max(0, rows - 2), max(0, cols - 2))
            self._open_room(fallback[0], fallback[1], cols, rows,
                            maze.open_east, maze.open_north)
            maze.room_centers.append(maze.room_center(*fallback))
            rooms_spec.append(fallback)

        # 4. Braiding: remove a few extra walls to create loops/T-junctions.
        braid = float(preset.get("braid", 0.0))
        if braid > 0.0:
            for r in range(rows):
                for c in range(cols - 1):
                    if not maze.open_east[r][c] and rng.random() < braid:
                        maze.open_east[r][c] = True
            for r in range(rows - 1):
                for c in range(cols):
                    if not maze.open_north[r][c] and rng.random() < braid:
                        maze.open_north[r][c] = True

        self._build_static_geometry(maze)
        self._build_obstacles(maze, rooms_spec)
        self._build_target(maze, target_size)
        return maze

    # ------------------------------------------------------------ pybullet io
    def _add_box(self, pos: Sequence[float], half_extents: Sequence[float],
                 rgba: Sequence[float], kind: str, maze: Maze) -> int:
        cs = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=list(half_extents),
            physicsClientId=self.client,
        )
        vs = p.createVisualShape(
            p.GEOM_BOX, halfExtents=list(half_extents), rgbaColor=list(rgba),
            physicsClientId=self.client,
        )
        body = p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=cs,
            baseVisualShapeIndex=vs, basePosition=list(pos),
            physicsClientId=self.client,
        )
        if kind == "obstacle":
            maze.obstacle_ids.add(body)
        elif kind == "wall":
            maze.wall_ids.add(body)
        elif kind == "floor":
            maze.floor_ids.add(body)
        return body

    def _add_cylinder(self, pos: Sequence[float], radius: float, height: float,
                      rgba: Sequence[float], maze: Maze) -> int:
        cs = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=radius, height=height,
            physicsClientId=self.client,
        )
        vs = p.createVisualShape(
            p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=list(rgba),
            physicsClientId=self.client,
        )
        body = p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=cs,
            baseVisualShapeIndex=vs, basePosition=list(pos),
            physicsClientId=self.client,
        )
        maze.obstacle_ids.add(body)
        return body

    def _build_static_geometry(self, maze: Maze) -> None:
        wt = maze.wall_thickness
        wh = maze.wall_height
        wt_half = wt * 0.5
        half_len = maze.cell_size * 0.5 + wt_half

        # Floor and ceiling slabs (slightly larger than the maze footprint).
        self._add_box(
            (0.0, 0.0, -0.05),
            (maze.width * 0.5 + 1.0, maze.height * 0.5 + 1.0, 0.05),
            FLOOR_RGBA, "floor", maze,
        )
        self._add_box(
            (0.0, 0.0, wh + 0.05),
            (maze.width * 0.5 + 1.0, maze.height * 0.5 + 1.0, 0.05),
            CEILING_RGBA, "wall", maze,
        )

        # Vertical walls (boundaries x = x0 + b * cell_size).
        for b in range(maze.cols + 1):
            x = maze.x0 + b * maze.cell_size
            for r in range(maze.rows):
                blocked = (b == 0 or b == maze.cols or
                           not maze.open_east[r][b - 1])
                if not blocked:
                    continue
                y = maze.y0 + (r + 0.5) * maze.cell_size
                self._add_box((x, y, wh * 0.5), (wt_half, half_len, wh * 0.5),
                              WALL_RGBA, "wall", maze)

        # Horizontal walls (boundaries y = y0 + b * cell_size).
        for b in range(maze.rows + 1):
            y = maze.y0 + b * maze.cell_size
            for c in range(maze.cols):
                blocked = (b == 0 or b == maze.rows or
                           not maze.open_north[b - 1][c])
                if not blocked:
                    continue
                x = maze.x0 + (c + 0.5) * maze.cell_size
                self._add_box((x, y, wh * 0.5), (half_len, wt_half, wh * 0.5),
                              WALL_RGBA, "wall", maze)

    def _build_obstacles(self, maze: Maze, rooms_spec: Sequence[Tuple[int, int]]) -> None:
        # Columns + crates of different heights inside rooms.
        for idx, (rr, cc) in enumerate(rooms_spec):
            cx, cy = maze.room_center(rr, cc)
            d = maze.cell_size * 0.58
            # Two columns on one diagonal.
            self._add_cylinder((cx - d, cy - d, maze.wall_height * 0.5),
                               0.15, maze.wall_height, COLUMN_RGBA, maze)
            self._add_cylinder((cx + d, cy + d, maze.wall_height * 0.5),
                               0.15, maze.wall_height, COLUMN_RGBA, maze)
            # Low and medium crates on the other diagonal.
            crate_h1 = 0.42 + 0.12 * (idx % 2)
            crate_h2 = 0.85 + 0.1 * (idx % 3)
            self._add_box((cx + d, cy - d, crate_h1 * 0.5),
                          (0.20, 0.20, crate_h1 * 0.5),
                          CRATE_RGBA, "obstacle", maze)
            self._add_box((cx - d, cy + d, crate_h2 * 0.5),
                          (0.16, 0.16, crate_h2 * 0.5),
                          CRATE_RGBA, "obstacle", maze)

        # A few corridor crates (offset toward a wall so the path stays open).
        rng = random.Random(maze.seed ^ 0x5A5A)
        corridor_cells = [
            (r, c) for r in range(maze.rows) for c in range(maze.cols)
            if (r, c) not in maze.room_cells
        ]
        rng.shuffle(corridor_cells)
        for r, c in corridor_cells[:3]:
            cx, cy = maze.cell_center(r, c)
            side = rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])
            off = 0.48
            h = 0.35 + 0.35 * rng.random()
            self._add_box((cx + side[0] * off, cy + side[1] * off, h * 0.5),
                          (0.16, 0.16, h * 0.5),
                          CRATE_RGBA, "obstacle", maze)

    def _build_target(self, maze: Maze, target_size: float) -> None:
        # Prefer the room farthest from the launch room.
        sx, sy = maze.start_center
        best_center = maze.room_centers[0]
        best_d = -1.0
        for rc in maze.room_centers:
            d = (rc[0] - sx) ** 2 + (rc[1] - sy) ** 2
            if d > best_d:
                best_d = d
                best_center = rc

        half = target_size * 0.5
        cs = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=(half, half, half),
            physicsClientId=self.client,
        )
        vs = p.createVisualShape(
            p.GEOM_BOX, halfExtents=(half, half, half), rgbaColor=list(TARGET_RGBA),
            physicsClientId=self.client,
        )
        maze.target_id = p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=cs,
            baseVisualShapeIndex=vs,
            basePosition=[best_center[0], best_center[1], maze.target_z],
            physicsClientId=self.client,
        )
        maze._target_pos = (best_center[0], best_center[1], maze.target_z)

        # Candidate positions for the T hotkey: every room center plus a
        # handful of dead-end / corridor cells.
        candidates: List[Tuple[float, float, float]] = []
        for rc in maze.room_centers:
            candidates.append((rc[0], rc[1], maze.target_z))
        cells = [(r, c) for r in range(maze.rows) for c in range(maze.cols)
                 if (r, c) not in maze.room_cells]
        rng = random.Random(maze.seed ^ 0x1234)
        rng.shuffle(cells)
        for r, c in cells[:max(6, len(cells) // 3)]:
            cx, cy = maze.cell_center(r, c)
            candidates.append((cx, cy, maze.target_z))
        maze.candidate_target_positions = candidates


def build_maze(client: int = 0, name: str = "labyrinth_1", **kwargs) -> Maze:
    return MazeBuilder(client).build(name, **kwargs)
