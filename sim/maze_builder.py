"""Procedural 3D scene generator for the PyBullet swarm simulator.

All scenes share a square cell grid (``cell_size - wall_thickness`` is the
corridor width, ~1.54-2.0 m) plus an ``open_east``/``open_north`` graph used
by the swarm navigation and training scenario BFS.

Scene types (``--maze``):

* ``labyrinth_1/2/3``, ``testing_arena``, ``seed:N`` - indoor maze;
* ``apartment``  - flat with several rooms, hallway and furniture;
* ``stairwell``  - stair flights, landings, tall shaft;
* ``entrance``   - apartment-building entrance hall with mailboxes/elevator;
* ``outdoor``    - fenced yard with trees and benches (no ceiling);
* ``parking``    - open-air parking lot with cars, lamps and trees;
* ``underground_parking`` - 200x200 m underground parking: two car halls
  separated by columns, parking sections and north utility rooms;
* ``random``     - pick a random scene type and random seed every run.

Indoor scenes have a ceiling.  The ceiling is split into a collision body
(always solid) and a visual body that the runner hides in the top-down
observer camera, so the ceiling is "transparent" from above.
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

APARTMENT_WALL_RGBA = (0.72, 0.69, 0.63, 1.0)
APARTMENT_FLOOR_RGBA = (0.36, 0.28, 0.21, 1.0)
APARTMENT_CEILING_RGBA = (0.80, 0.80, 0.78, 1.0)
STAIR_WALL_RGBA = (0.52, 0.55, 0.58, 1.0)
STAIR_FLOOR_RGBA = (0.30, 0.31, 0.33, 1.0)
ENTRANCE_WALL_RGBA = (0.46, 0.42, 0.36, 1.0)
ENTRANCE_FLOOR_RGBA = (0.32, 0.32, 0.34, 1.0)
GRASS_FLOOR_RGBA = (0.18, 0.34, 0.16, 1.0)
ASPHALT_FLOOR_RGBA = (0.16, 0.17, 0.19, 1.0)
FENCE_RGBA = (0.38, 0.40, 0.42, 1.0)
TRUNK_RGBA = (0.28, 0.19, 0.11, 1.0)
FOLIAGE_RGBA = (0.10, 0.36, 0.12, 1.0)
CAR_COLORS = [
    (0.62, 0.10, 0.10, 1.0), (0.12, 0.22, 0.55, 1.0),
    (0.78, 0.78, 0.80, 1.0), (0.15, 0.15, 0.17, 1.0),
    (0.55, 0.55, 0.58, 1.0), (0.10, 0.38, 0.30, 1.0),
    (0.72, 0.55, 0.12, 1.0),
]
UNDERGROUND_WALL_RGBA = (0.36, 0.37, 0.39, 1.0)
UNDERGROUND_FLOOR_RGBA = (0.15, 0.16, 0.17, 1.0)
UNDERGROUND_CEILING_RGBA = (0.10, 0.11, 0.12, 1.0)
UNDERGROUND_COLUMN_RGBA = (0.58, 0.58, 0.60, 1.0)

INDOOR_SCENES = ("labyrinth", "apartment", "stairwell", "entrance",
                 "underground_parking")
OUTDOOR_SCENES = ("outdoor", "parking")
SCENE_NAMES = ("labyrinth_1", "labyrinth_2", "labyrinth_3", "testing_arena",
               "apartment", "stairwell", "entrance", "outdoor", "parking",
               "underground_parking")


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
        # Optional attack entry groups (one list per direction / gate).
        self.entry_groups: List[List[Tuple[int, int]]] = []
        # Optional named parking sectors for scene diagnostics.
        self.sections: List[dict] = []
        self.start_center: Tuple[float, float] = (0.0, 0.0)

        self.wall_ids: Set[int] = set()
        self.obstacle_ids: Set[int] = set()
        self.floor_ids: Set[int] = set()
        self.scene_type: str = "labyrinth"
        self.ceiling_collision_id: Optional[int] = None
        self.ceiling_rgba: Tuple[float, float, float, float] = (0.12, 0.13, 0.16, 1.0)
        self.ceiling_z: float = wall_height + 0.05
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
        if count > len(offsets):
            # Larger swarms (e.g. 25 drones) need a denser grid that still
            # stays inside the 3.4 m launch room.
            n = max(1, int(math.ceil(math.sqrt(count))))
            step = min(0.52, 2.8 / float(max(1, n)))
            half = (n - 1) * 0.5
            offsets = [((i % n - half) * step, (i // n - half) * step)
                       for i in range(count)]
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

    def set_ceiling_visible(self, visible: bool) -> None:
        """Make the ceiling transparent for the top-down observer camera.

        The ceiling body keeps its collision at all times; only its visual
        alpha is toggled (alpha 0 hides it in both TinyRenderer and OpenGL).
        """
        if self.ceiling_collision_id is None:
            return
        rgba = list(self.ceiling_rgba)
        rgba[3] = 1.0 if visible else 0.0
        try:
            p.changeVisualShape(
                self.ceiling_collision_id, -1, rgbaColor=rgba,
                physicsClientId=self.client)
        except Exception:
            pass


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
              target_size: float = DEFAULT_TARGET_SIZE,
              scale: float = 1.0) -> Maze:
        is_random = name in ("random", "auto", "any")
        if is_random:
            name = random.choice(list(SCENE_NAMES))
            if seed is None:
                seed = random.SystemRandom().randrange(1, 1_000_000)
        base = name.split(":", 1)[0]
        if base in ("apartment", "stairwell", "entrance", "outdoor", "parking",
                    "underground_parking"):
            if ":" in name:
                try:
                    seed = int(name.split(":", 1)[1])
                except ValueError:
                    pass
            if seed is None:
                seed = random.SystemRandom().randrange(1, 1_000_000)
            return self._build_scene(
                base, name, seed, cols, rows, cell_size, wall_thickness,
                wall_height, target_z, target_size, scale=scale)
        return self._build_labyrinth(
            name, seed, cols, rows, cell_size, wall_thickness, wall_height,
            target_z, target_size, scale=scale)

    def _build_labyrinth(self, name: str, seed: Optional[int],
                         cols: Optional[int], rows: Optional[int],
                         cell_size: float, wall_thickness: float,
                         wall_height: float, target_z: float,
                         target_size: float, scale: float = 1.0) -> Maze:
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
        if scale != 1.0:
            preset["cols"] = max(3, int(round(preset["cols"] * scale)))
            preset["rows"] = max(3, int(round(preset["rows"] * scale)))
            preset["rooms"] = [(r, c) for r, c in preset.get("rooms", [])
                               if r + 1 < preset["rows"] and c + 1 < preset["cols"]]

        cols = preset["cols"]
        rows = preset["rows"]
        seed = preset["seed"]
        rng = random.Random(seed)

        maze = Maze(self.client, name, seed, cols, rows, cell_size,
                    wall_thickness, wall_height)
        maze.target_z = target_z
        maze.scene_type = "labyrinth"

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

        self._build_static_geometry(maze, WALL_RGBA, FLOOR_RGBA, CEILING_RGBA)
        self._build_obstacles(maze, rooms_spec)
        self._build_target(maze, target_size)
        return maze

    # -------------------------------------------------------- grid edge utils
    @staticmethod
    def _open_rect(maze: Maze, cells: Sequence[Tuple[int, int]]) -> None:
        cell_set = set(cells)
        for r, c in cell_set:
            if (r, c + 1) in cell_set:
                maze.open_east[r][c] = True
            if (r + 1, c) in cell_set:
                maze.open_north[r][c] = True

    @staticmethod
    def _open_edge(maze: Maze, a: Tuple[int, int], b: Tuple[int, int]) -> None:
        (r1, c1), (r2, c2) = a, b
        if r1 == r2 and abs(c1 - c2) == 1:
            maze.open_east[r1][min(c1, c2)] = True
        elif c1 == c2 and abs(r1 - r2) == 1:
            maze.open_north[min(r1, r2)][c1] = True

    @staticmethod
    def _block_cell(maze: Maze, r: int, c: int) -> None:
        """Close all grid edges around a cell (navigation only)."""
        if c > 0:
            maze.open_east[r][c - 1] = False
        if c + 1 < maze.cols:
            maze.open_east[r][c] = False
        if r > 0:
            maze.open_north[r - 1][c] = False
        if r + 1 < maze.rows:
            maze.open_north[r][c] = False

    @staticmethod
    def _open_all(maze: Maze) -> None:
        for r in range(maze.rows):
            for c in range(maze.cols - 1):
                maze.open_east[r][c] = True
        for r in range(maze.rows - 1):
            for c in range(maze.cols):
                maze.open_north[r][c] = True

    @staticmethod
    def _cells_center(maze: Maze, cells: Sequence[Tuple[int, int]]) -> Tuple[float, float]:
        xs = [maze.cell_center(r, c)[0] for r, c in cells]
        ys = [maze.cell_center(r, c)[1] for r, c in cells]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    # ----------------------------------------------------------- scene builds
    def _build_scene(self, base: str, name: str, seed: int,
                     cols: Optional[int], rows: Optional[int],
                     cell_size: float, wall_thickness: float,
                     wall_height: float, target_z: float,
                     target_size: float, scale: float = 1.0) -> Maze:
        out = base in OUTDOOR_SCENES
        def_cols = {"apartment": 9, "stairwell": 7, "entrance": 9,
                    "outdoor": 11, "parking": 11,
                    "underground_parking": 50}[base]
        def_rows = {"apartment": 7, "stairwell": 10, "entrance": 9,
                    "outdoor": 9, "parking": 8,
                    "underground_parking": 50}[base]
        if cols is None:
            cols = max(3, int(round(def_cols * scale)))
        else:
            cols = int(cols)
        if rows is None:
            rows = max(3, int(round(def_rows * scale)))
        else:
            rows = int(rows)
        if cell_size == DEFAULT_CELL_SIZE:
            if base == "underground_parking":
                cell_size = 4.0  # 50 x 50 cells = 200 x 200 m
            else:
                cell_size = 2.1 if out else 1.7
        if wall_height == DEFAULT_WALL_HEIGHT:
            wall_height = {"apartment": 2.6, "stairwell": 4.6,
                           "entrance": 3.0, "outdoor": 1.4,
                           "parking": 1.15, "underground_parking": 3.0}[base]
        maze = Maze(self.client, name, seed, cols, rows, cell_size,
                    wall_thickness, wall_height)
        maze.target_z = target_z
        maze.scene_type = base
        rng = random.Random(seed)

        if base == "apartment":
            self._build_apartment(maze, rng)
        elif base == "stairwell":
            self._build_stairwell(maze, rng)
        elif base == "entrance":
            self._build_entrance(maze, rng)
        elif base == "outdoor":
            self._build_outdoor(maze, rng)
        elif base == "parking":
            self._build_parking(maze, rng)
        elif base == "underground_parking":
            self._build_underground_parking(maze, rng)

        self._build_target(maze, target_size)
        override = getattr(maze, "_candidate_override", None)
        if override:
            maze.candidate_target_positions = list(override)
        return maze

    # -------------------------------------------------------------- apartment
    def _build_apartment(self, maze: Maze, rng: random.Random) -> None:
        cols, rows = maze.cols, maze.rows
        hr = rows // 2
        hc = cols // 2
        hallway = [(hr, c) for c in range(cols)]
        corridor = [(r, hc) for r in range(rows)]
        self._open_rect(maze, hallway)
        self._open_rect(maze, corridor)
        rooms = [
            [(r, c) for r in range(0, hr) for c in range(0, hc)],
            [(r, c) for r in range(0, hr) for c in range(hc + 1, cols)],
            [(r, c) for r in range(hr + 1, rows) for c in range(0, hc)],
            [(r, c) for r in range(hr + 1, rows) for c in range(hc + 1, cols)],
        ]
        for cells in rooms:
            self._open_rect(maze, cells)
            maze.room_cells.update(cells)
            maze.room_centers.append(self._cells_center(maze, cells))
        # Random doors from each room into the hallway/corridor cross.
        hallway_set = set(hallway) | set(corridor)
        for cells in rooms:
            doors = []
            for r, c in cells:
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) in hallway_set:
                        doors.append(((r, c), (nr, nc)))
            rng.shuffle(doors)
            n_doors = 1 if rng.random() < 0.6 else 2
            for a, b in doors[:n_doors]:
                self._open_edge(maze, a, b)
        # Central 2x2 start junction: hallway/corridor crossing.
        start_cells = [(hr - 1, hc - 1), (hr - 1, hc),
                       (hr, hc - 1), (hr, hc)]
        self._open_rect(maze, start_cells)
        maze.start_center = maze.room_center(hr - 1, hc - 1)
        self._build_static_geometry(
            maze, APARTMENT_WALL_RGBA, APARTMENT_FLOOR_RGBA,
            APARTMENT_CEILING_RGBA)
        furniture_kinds = ["sofa", "table", "wardrobe", "bed", "counter", "fridge"]
        for cells in rooms:
            used_cells: set = set()
            for _ in range(rng.randint(2, 4)):
                cell = rng.choice([c for c in cells if c not in used_cells])
                used_cells.add(cell)
                self._add_furniture(maze, rng, cell,
                                    rng.choice(furniture_kinds))
        # A couple of corridor items (offset to the side).
        for r, c in rng.sample(hallway, k=min(2, len(hallway))):
            cx, cy = maze.cell_center(r, c)
            if abs(cx - maze.start_center[0]) < 1.0 and abs(cy - maze.start_center[1]) < 1.0:
                continue
            self._add_box((cx + rng.choice((-0.45, 0.45)), cy, 0.20),
                          (0.16, 0.20, 0.20), CRATE_RGBA, "obstacle", maze)

    def _add_furniture(self, maze: Maze, rng: random.Random,
                       cell: Tuple[int, int], kind: str) -> None:
        specs = {
            "sofa": ((0.34, 0.30, 0.28), (0.30, 0.32, 0.45, 1.0)),
            "table": ((0.30, 0.30, 0.36), (0.42, 0.27, 0.15, 1.0)),
            "wardrobe": ((0.22, 0.34, 0.85), (0.36, 0.24, 0.15, 1.0)),
            "bed": ((0.34, 0.38, 0.18), (0.45, 0.36, 0.30, 1.0)),
            "counter": ((0.30, 0.34, 0.45), (0.55, 0.55, 0.58, 1.0)),
            "fridge": ((0.24, 0.24, 0.80), (0.72, 0.74, 0.76, 1.0)),
        }
        half, color = specs[kind]
        cx, cy = maze.cell_center(*cell)
        ox, oy = rng.choice([(0.42, 0.42), (-0.42, 0.42),
                             (0.42, -0.42), (-0.42, -0.42)])
        self._add_box((cx + ox, cy + oy, half[2]), half, color,
                      "obstacle", maze)

    # -------------------------------------------------------------- stairwell
    def _build_stairwell(self, maze: Maze, rng: random.Random) -> None:
        rows = maze.rows
        corridor = [(r, 3) for r in range(rows)]
        landings = [
            [(r, c) for r in (0, 1) for c in (2, 3, 4)],
            [(r, c) for r in (4, 5) for c in (2, 3, 4)],
            [(r, c) for r in (rows - 2, rows - 1) for c in (2, 3, 4)],
        ]
        self._open_rect(maze, corridor)
        for cells in landings:
            self._open_rect(maze, cells)
            maze.room_cells.update(cells)
            maze.room_centers.append(self._cells_center(maze, cells))
        maze.start_center = self._cells_center(maze, landings[0])
        self._build_static_geometry(maze, STAIR_WALL_RGBA, STAIR_FLOOR_RGBA,
                                    CEILING_RGBA)
        # Stair flights between the landings: steps along one side of the
        # corridor so the centre line stays flyable.
        flights = [((2, 3), (3, 3)), ((6, 3), (7, 3))]
        n_steps = 10
        for (r0, c0), (r1, c1) in flights:
            if r1 >= rows:
                continue
            x0, y0 = maze.cell_center(r0, c0)
            x1, y1 = maze.cell_center(r1, c1)
            run = (y1 - y0) / n_steps
            rise = 1.55 / n_steps
            for i in range(n_steps):
                z = (i + 1) * rise
                self._add_box(
                    (x0 + 0.52, y0 + (i + 0.5) * run, z * 0.5),
                    (0.21, run * 0.5, z * 0.5),
                    (0.42, 0.44, 0.47, 1.0), "obstacle", maze)
        # Elevator doors (visual) on the left wall of every landing.
        for cells in landings:
            cx, cy = self._cells_center(maze, cells)
            self._add_visual_box((maze.x0 + 2 * maze.cell_size, cy, 1.05),
                                 (0.03, 0.42, 0.95), (0.18, 0.20, 0.24, 1.0))
            # Landing crates offset in a corner.
            ox, oy = rng.choice([(0.45, 0.45), (-0.45, -0.45)])
            self._add_box((cx + ox + maze.cell_size, cy + oy, 0.22),
                          (0.18, 0.18, 0.22), CRATE_RGBA, "obstacle", maze)

    # --------------------------------------------------------------- entrance
    def _build_entrance(self, maze: Maze, rng: random.Random) -> None:
        cols, rows = maze.cols, maze.rows
        hall = [(r, c) for r in range(3, 6) for c in range(2, 7)]
        ring = []
        for c in range(1, cols - 1):
            ring += [(1, c), (rows - 2, c)]
        for r in range(1, rows - 1):
            ring += [(r, 1), (r, cols - 2)]
        ring = list(dict.fromkeys(ring))
        self._open_rect(maze, hall)
        self._open_rect(maze, ring)
        maze.room_cells.update(hall)
        maze.room_centers.append(self._cells_center(maze, hall))
        # Connectors between hall and ring (rows 2 and rows-3).
        top_conn = [(2, c) for c in range(2, 7)]
        bot_conn = [(rows - 3, c) for c in range(2, 7)]
        self._open_rect(maze, top_conn)
        self._open_rect(maze, bot_conn)
        for c in range(2, 7):
            if rng.random() < 0.45:
                self._open_edge(maze, (2, c), (3, c))
            if rng.random() < 0.45:
                self._open_edge(maze, (rows - 3, c), (rows - 4, c))
        for c in range(2, 7):
            self._open_edge(maze, (2, c), (1, c))
            self._open_edge(maze, (rows - 3, c), (rows - 2, c))
        # Guarantee a route: open a full top connector.
        door_c = 4
        self._open_edge(maze, (2, door_c), (3, door_c))
        self._open_edge(maze, (2, door_c), (1, door_c))
        maze.start_center = self._cells_center(maze, hall)
        self._build_static_geometry(maze, ENTRANCE_WALL_RGBA,
                                    ENTRANCE_FLOOR_RGBA, CEILING_RGBA)
        # Columns in the hall corners.
        hx, hy = maze.start_center
        d = maze.cell_size * 0.9
        for sx in (-1, 1):
            for sy in (-1, 1):
                self._add_cylinder((hx + sx * d, hy + sy * d, maze.wall_height * 0.5),
                                   0.14, maze.wall_height, COLUMN_RGBA, maze)
        # Mailbox bank along the top wall of the hall.
        mx = hx - maze.cell_size
        for i in range(6):
            self._add_box((mx + i * 0.26, hy - maze.cell_size * 0.92, 0.62),
                          (0.11, 0.09, 0.16), (0.30, 0.34, 0.40, 1.0),
                          "obstacle", maze)
        # Bench.
        self._add_box((hx + maze.cell_size * 0.8, hy + maze.cell_size * 0.9, 0.22),
                      (0.60, 0.18, 0.22), (0.40, 0.28, 0.16, 1.0),
                      "obstacle", maze)
        # Elevator doors (visual) on the left/right hall walls.
        for side in (-1, 1):
            self._add_visual_box(
                (hx + side * (maze.cell_size * 2.0), hy, 1.05),
                (0.03, 0.45, 0.95), (0.16, 0.18, 0.22, 1.0))
        # A few crates in the ring corridor corners.
        for _ in range(3):
            r = rng.choice((1, rows - 2))
            c = rng.choice((1, cols - 2))
            cx, cy = maze.cell_center(r, c)
            self._add_box((cx + rng.choice((-0.35, 0.35)),
                           cy + rng.choice((-0.35, 0.35)), 0.22),
                          (0.16, 0.16, 0.22), CRATE_RGBA, "obstacle", maze)

    # ---------------------------------------------------------------- outdoor
    def _build_outdoor(self, maze: Maze, rng: random.Random) -> None:
        cols, rows = maze.cols, maze.rows
        self._open_all(maze)
        self._build_static_geometry(maze, FENCE_RGBA, GRASS_FLOOR_RGBA, None)
        maze.room_centers = [
            maze.cell_center(1, 1),
            maze.cell_center(1, cols - 2),
            maze.cell_center(rows - 2, 1),
            maze.cell_center(rows - 2, cols - 2),
        ]
        start_cell = (rows // 2, cols // 2)
        maze.start_center = maze.cell_center(*start_cell)
        self._add_marker_pad(maze, maze.start_center)
        # Trees in the corners of random cells; cells stay navigable.
        tree_cells = []
        candidates = [(r, c) for r in range(rows) for c in range(cols)
                      if (r, c) != start_cell]
        rng.shuffle(candidates)
        for r, c in candidates[:max(6, (rows * cols) // 9)]:
            tree_cells.append((r, c))
            cx, cy = maze.cell_center(r, c)
            ox, oy = rng.choice([(0.48, 0.48), (-0.48, 0.48),
                                 (0.48, -0.48), (-0.48, -0.48)])
            self._add_tree(maze, cx + ox, cy + oy, rng)
        # Benches and bushes.
        for _ in range(3):
            r, c = rng.choice(candidates)
            cx, cy = maze.cell_center(r, c)
            self._add_box((cx, cy + 0.45, 0.22), (0.55, 0.16, 0.22),
                          (0.42, 0.30, 0.16, 1.0), "obstacle", maze)
        for _ in range(5):
            r, c = rng.choice(candidates)
            cx, cy = maze.cell_center(r, c)
            self._add_box((cx + rng.choice((-0.42, 0.42)),
                           cy + rng.choice((-0.42, 0.42)), 0.25),
                          (0.28, 0.28, 0.25), (0.12, 0.32, 0.14, 1.0),
                          "obstacle", maze)
        maze._candidate_override = [
            (maze.cell_center(r, c)[0], maze.cell_center(r, c)[1], maze.target_z)
            for r, c in candidates
            if (r, c) not in tree_cells
        ]

    # ---------------------------------------------------------------- parking
    def _build_parking(self, maze: Maze, rng: random.Random) -> None:
        cols, rows = maze.cols, maze.rows
        self._open_all(maze)
        self._build_static_geometry(maze, FENCE_RGBA, ASPHALT_FLOOR_RGBA, None)
        lane_rows = [0, 3, 4, rows - 1]
        parking_rows = [1, 2, 5, 6]
        start_cell = (3, cols // 2)
        maze.start_center = maze.cell_center(*start_cell)
        maze.room_centers = [maze.cell_center(r, c)
                             for r in lane_rows for c in (2, cols // 2, cols - 2)]
        self._add_marker_pad(maze, maze.start_center)
        # Cars parked in bays; their cells are closed for BFS.
        for r in parking_rows:
            y = maze.cell_center(r, 0)[1]
            for c in range(1, cols - 1):
                x = maze.cell_center(r, c)[0]
                # Bay separator lines (visual only).
                self._add_visual_box((x - maze.cell_size * 0.5, y, 0.012),
                                     (0.015, maze.cell_size * 0.42, 0.006),
                                     (0.85, 0.85, 0.82, 1.0))
                if rng.random() < 0.62:
                    self._add_car(maze, rng, x, y)
                    self._block_cell(maze, r, c)
        # Lane centre dashes (visual only).
        for r in lane_rows:
            y = maze.cell_center(r, 0)[1]
            for c in range(0, cols, 2):
                x = maze.cell_center(r, c)[0]
                self._add_visual_box((x, y, 0.012), (0.45, 0.03, 0.006),
                                     (0.85, 0.80, 0.30, 1.0))
        # Street lamps and trees along the edges.
        for c in range(1, cols, 3):
            for r in (0, rows - 1):
                cx, cy = maze.cell_center(r, c)
                self._add_street_lamp(maze, cx + maze.cell_size * 0.4, cy)
        for r in range(1, rows - 1, 3):
            cx, cy = maze.cell_center(r, cols - 1)
            self._add_tree(maze, cx + 0.5, cy + 0.4, rng)
        maze._candidate_override = [
            (maze.cell_center(r, c)[0], maze.cell_center(r, c)[1], maze.target_z)
            for r in lane_rows for c in range(cols)
        ]

    # ------------------------------------------------------ underground parking
    def _build_underground_parking(self, maze: Maze, rng: random.Random) -> None:
        """200 x 200 m underground parking (50 x 50 cells of 4 m).

        Layout:
          * north strip rows 0..4 - five utility rooms with doors to the
            service corridor (row 5);
          * rows 7..45, cols 2..23 - west car hall (sections A north / B south);
          * rows 7..45, cols 26..47 - east car hall (sections C north / D south);
          * cols 24..25 - central lane with a structural column line dividing
            the two halls;
          * rows 46..49 - south service lane; the launch/objective pad is at
            the map centre cell (25, 25);
          * three attack entry groups: WEST (col 1), EAST (col 48) and SOUTH
            (row 47..48) so enemies can come from three directions.
        """
        cols, rows = maze.cols, maze.rows
        self._open_all(maze)

        # 1. North utility rooms (rows 0..4), one door each to the corridor.
        room_row_count = 5
        rooms = [
            ("Электрощитовая", 1, 9),
            ("Венткамера", 10, 19),
            ("Склад", 20, 29),
            ("Мастерская", 30, 39),
            ("Диспетчерская", 40, 48),
        ]
        for _name, c0, c1 in rooms:
            cells = [(r, c) for r in range(room_row_count)
                     for c in range(c0, c1 + 1)]
            maze.room_cells.update(cells)
            maze.room_centers.append(self._cells_center(maze, cells))
            if c0 > 0:
                for r in range(room_row_count):
                    maze.open_east[r][c0 - 1] = False
            if c1 < cols - 1:
                for r in range(room_row_count):
                    maze.open_east[r][c1] = False
            door_col = (c0 + c1) // 2
            for c in range(c0, c1 + 1):
                maze.open_north[room_row_count - 1][c] = (c == door_col)

        # 2. Concrete shell: floor, ceiling and all partition walls.
        self._build_static_geometry(
            maze, UNDERGROUND_WALL_RGBA, UNDERGROUND_FLOOR_RGBA,
            UNDERGROUND_CEILING_RGBA)

        start_cell = (rows // 2, cols // 2)
        maze.start_center = maze.cell_center(*start_cell)
        self._add_marker_pad(maze, maze.start_center)

        # 3. Two car halls split into four named sections.
        hall_specs = [
            ("A", 7, 25, 2, 23),
            ("B", 26, 45, 2, 23),
            ("C", 7, 25, 26, 47),
            ("D", 26, 45, 26, 47),
        ]
        for name, r0, r1, c0, c1 in hall_specs:
            cells = [(r, c) for r in range(r0, r1 + 1)
                     for c in range(c0, c1 + 1)]
            maze.sections.append({"name": name, "cells": cells})
            maze.room_centers.append(self._cells_center(maze, cells))

        # Central column line separating the west and east halls (x = 0).
        for r in range(9, 45, 3):
            _cx, cy = maze.cell_center(r, cols // 2)
            self._add_cylinder((0.0, cy, maze.wall_height * 0.5), 0.45,
                               maze.wall_height, UNDERGROUND_COLUMN_RGBA, maze)
        # Hazard floor stripe along the hall divider.
        self._add_visual_box((0.0, 0.0, 0.012),
                             (0.10, maze.height * 0.37, 0.006),
                             (0.95, 0.80, 0.15, 1.0))

        # Structural columns on the hall grid intersections (cheap collision
        # cylinders; they sit on cell corners so BFS cell-centre paths clear).
        for _name, r0, r1, c0, c1 in hall_specs:
            for r in range(r0 + 2, r1, 4):
                for c in range(c0 + 3, c1, 5):
                    x = maze.x0 + c * maze.cell_size
                    y = maze.y0 + r * maze.cell_size
                    self._add_cylinder((x, y, maze.wall_height * 0.5), 0.28,
                                       maze.wall_height,
                                       UNDERGROUND_COLUMN_RGBA, maze)

        # Parked cars in bay rows; occupied cells are closed for BFS.
        bay_rows = list(range(10, 46, 4))
        for _name, r0, r1, c0, c1 in hall_specs:
            for r in bay_rows:
                if r < r0 or r > r1:
                    continue
                for c in range(c0 + 1, c1):
                    if rng.random() >= 0.24:
                        continue
                    cx, cy = maze.cell_center(r, c)
                    self._add_parking_car(maze, rng, cx, cy)
                    self._block_cell(maze, r, c)

        # 4. Utility room clutter (off the door axis, cells stay navigable).
        for _name, c0, c1 in rooms:
            for c, r, ox in ((c0 + 1, 1, 1.1), (c1 - 1, 1, -1.1),
                             (c0 + 1, 3, 1.1), (c1 - 1, 3, -1.1)):
                if r >= room_row_count:
                    continue
                cx, cy = maze.cell_center(r, c)
                self._add_box((cx + ox, cy, 0.35), (0.30, 0.30, 0.35),
                              CRATE_RGBA, "obstacle", maze)

        # 5. Three attack directions: WEST, EAST and SOUTH perimeter lanes.
        reachable = self._reachable_cells(maze, start_cell)
        west = sorted(c for c in reachable
                      if c[1] <= 1 and 12 <= c[0] <= 38)
        east = sorted(c for c in reachable
                      if c[1] >= cols - 2 and 12 <= c[0] <= 38)
        south = sorted(c for c in reachable
                       if c[0] >= rows - 3 and 12 <= c[1] <= 38)
        maze.entry_groups = [west, east, south]

        lane_candidates = []
        for r in range(6, rows - 1):
            for c in range(0, cols):
                if (r, c) in reachable and (r % 4 in (0, 1, 2)):
                    lane_candidates.append(
                        (maze.cell_center(r, c)[0],
                         maze.cell_center(r, c)[1], maze.target_z))
        if lane_candidates:
            maze._candidate_override = lane_candidates

    def _add_parking_car(self, maze: Maze, rng: random.Random,
                         x: float, y: float) -> None:
        """Car parked perpendicular to the driving lane (long axis along Y)."""
        color = rng.choice(CAR_COLORS)
        body_half = (0.86, 1.78, 0.48)
        self._add_box((x, y, 0.08 + body_half[2]), body_half, color,
                      "obstacle", maze)
        cabin_half = (0.72, 1.02, 0.30)
        self._add_box((x, y + 0.1,
                       0.08 + 2 * body_half[2] + cabin_half[2] - 0.05),
                      cabin_half, (0.10, 0.12, 0.15, 1.0), "obstacle", maze)

    # ---------------------------------------------------------- scene props
    def _add_marker_pad(self, maze: Maze, center: Tuple[float, float]) -> None:
        self._add_visual_box((center[0], center[1], 0.015),
                             (0.65, 0.65, 0.010), (0.20, 0.42, 0.75, 1.0))

    def _add_visual_box(self, pos: Sequence[float], half_extents: Sequence[float],
                        rgba: Sequence[float]) -> int:
        vs = p.createVisualShape(
            p.GEOM_BOX, halfExtents=list(half_extents), rgbaColor=list(rgba),
            physicsClientId=self.client)
        return p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vs, basePosition=list(pos),
            physicsClientId=self.client)

    def _add_visual_sphere(self, pos: Sequence[float], radius: float,
                           rgba: Sequence[float]) -> int:
        vs = p.createVisualShape(
            p.GEOM_SPHERE, radius=radius, rgbaColor=list(rgba),
            physicsClientId=self.client)
        return p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vs, basePosition=list(pos),
            physicsClientId=self.client)

    def _add_tree(self, maze: Maze, x: float, y: float,
                  rng: random.Random) -> None:
        h = 2.2 + 1.2 * rng.random()
        r = 0.12 + 0.04 * rng.random()
        self._add_cylinder((x, y, h * 0.5), r, h, TRUNK_RGBA, maze)
        rad = 0.75 + 0.55 * rng.random()
        self._add_visual_sphere((x, y, h + rad * 0.5), rad, FOLIAGE_RGBA)

    def _add_street_lamp(self, maze: Maze, x: float, y: float) -> None:
        self._add_cylinder((x, y, 1.6), 0.05, 3.2, (0.22, 0.23, 0.25, 1.0), maze)
        self._add_visual_box((x + 0.28, y, 3.2), (0.30, 0.10, 0.06),
                             (0.92, 0.90, 0.70, 1.0))

    def _add_car(self, maze: Maze, rng: random.Random, x: float, y: float) -> None:
        color = rng.choice(CAR_COLORS)
        body_half = (0.85, 0.36, 0.26)
        self._add_box((x, y, 0.12 + body_half[2]), body_half, color,
                      "obstacle", maze)
        cabin_half = (0.42, 0.32, 0.20)
        self._add_box((x + 0.04, y, 0.12 + 2 * body_half[2] + cabin_half[2] - 0.04),
                      cabin_half, (0.10, 0.12, 0.15, 1.0), "obstacle", maze)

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

    def _add_collision_box(self, pos: Sequence[float],
                           half_extents: Sequence[float],
                           kind: str, maze: Maze) -> int:
        cs = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=list(half_extents),
            physicsClientId=self.client)
        body = p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=cs,
            baseVisualShapeIndex=-1, basePosition=list(pos),
            physicsClientId=self.client)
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

    def _build_static_geometry(self, maze: Maze, wall_rgba: Sequence[float],
                               floor_rgba: Sequence[float],
                               ceiling_rgba: Optional[Sequence[float]]) -> None:
        wt = maze.wall_thickness
        wh = maze.wall_height
        wt_half = wt * 0.5
        half_len = maze.cell_size * 0.5 + wt_half

        # Floor slab (slightly larger than the scene footprint).
        self._add_box(
            (0.0, 0.0, -0.05),
            (maze.width * 0.5 + 1.0, maze.height * 0.5 + 1.0, 0.05),
            floor_rgba, "floor", maze,
        )
        if ceiling_rgba is not None:
            # One ceiling body: solid collision, visual alpha toggled by
            # Maze.set_ceiling_visible() for the top-down observer camera.
            maze.ceiling_rgba = (float(ceiling_rgba[0]), float(ceiling_rgba[1]),
                                 float(ceiling_rgba[2]), 1.0)
            maze.ceiling_collision_id = self._add_box(
                (0.0, 0.0, wh + 0.05),
                (maze.width * 0.5 + 1.0, maze.height * 0.5 + 1.0, 0.05),
                ceiling_rgba, "wall", maze,
            )
            maze.ceiling_z = wh + 0.05

        if not maze.open_east or not maze.open_north:
            return
        any_open = any(any(row) for row in maze.open_east) or \
            any(any(row) for row in maze.open_north)
        if any_open:
            # Vertical walls (boundaries x = x0 + b * cell_size).
            for b in range(maze.cols + 1):
                x = maze.x0 + b * maze.cell_size
                for r in range(maze.rows):
                    blocked = (b == 0 or b == maze.cols or
                               not maze.open_east[r][b - 1])
                    if not blocked:
                        continue
                    y = maze.y0 + (r + 0.5) * maze.cell_size
                    self._add_box((x, y, wh * 0.5),
                                  (wt_half, half_len, wh * 0.5),
                                  wall_rgba, "wall", maze)
            # Horizontal walls (boundaries y = y0 + b * cell_size).
            for b in range(maze.rows + 1):
                y = maze.y0 + b * maze.cell_size
                for c in range(maze.cols):
                    blocked = (b == 0 or b == maze.rows or
                               not maze.open_north[b - 1][c])
                    if not blocked:
                        continue
                    x = maze.x0 + (c + 0.5) * maze.cell_size
                    self._add_box((x, y, wh * 0.5),
                                  (half_len, wt_half, wh * 0.5),
                                  wall_rgba, "wall", maze)
        else:
            # Fully open scene: perimeter fence only.
            x0, y0, x1, y1 = maze.x0, maze.y0, maze.x1, maze.y1
            cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            for x in (x0 - wt * 0.5, x1 + wt * 0.5):
                self._add_box((x, cy, wh * 0.5),
                              (wt_half, (y1 - y0) * 0.5 + wt, wh * 0.5),
                              wall_rgba, "wall", maze)
            for y in (y0 - wt * 0.5, y1 + wt * 0.5):
                self._add_box((cx, y, wh * 0.5),
                              ((x1 - x0) * 0.5 + wt, wt_half, wh * 0.5),
                              wall_rgba, "wall", maze)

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

    @staticmethod
    def _reachable_cells(maze: Maze, start: Tuple[int, int]) -> Set[Tuple[int, int]]:
        seen = {start}
        queue = [start]
        while queue:
            r, c = queue.pop()
            nbrs = []
            if c + 1 < maze.cols and maze.open_east[r][c]:
                nbrs.append((r, c + 1))
            if c - 1 >= 0 and maze.open_east[r][c - 1]:
                nbrs.append((r, c - 1))
            if r + 1 < maze.rows and maze.open_north[r][c]:
                nbrs.append((r + 1, c))
            if r - 1 >= 0 and maze.open_north[r - 1][c]:
                nbrs.append((r - 1, c))
            for nb in nbrs:
                if nb not in seen:
                    seen.add(nb)
                    queue.append(nb)
        return seen

    def _build_target(self, maze: Maze, target_size: float) -> None:
        start_cell = maze.point_to_cell(*maze.start_center)
        reached = self._reachable_cells(maze, start_cell)
        centers = [rc for rc in maze.room_centers
                   if maze.point_to_cell(rc[0], rc[1]) in reached]
        if not centers:
            centers = [maze.start_center]
        # Prefer the room farthest from the launch room.
        sx, sy = maze.start_center
        best_center = centers[0]
        best_d = -1.0
        for rc in centers:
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
        for rc in centers:
            candidates.append((rc[0], rc[1], maze.target_z))
        cells = [(r, c) for r in range(maze.rows) for c in range(maze.cols)
                 if (r, c) not in maze.room_cells and (r, c) in reached]
        rng = random.Random(maze.seed ^ 0x1234)
        rng.shuffle(cells)
        for r, c in cells[:max(6, len(cells) // 3)]:
            cx, cy = maze.cell_center(r, c)
            candidates.append((cx, cy, maze.target_z))
        maze.candidate_target_positions = candidates


def build_maze(client: int = 0, name: str = "labyrinth_1", **kwargs) -> Maze:
    return MazeBuilder(client).build(name, **kwargs)
