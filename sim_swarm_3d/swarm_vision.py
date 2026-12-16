"""Shared swarm vision model: camera cone, line of sight and fused coverage.

A contact is visible to a drone only when it lies inside that drone's forward
camera cone, within sensor range, and the straight line to it is not blocked
by maze walls.  This replaces the omniscient radius check in the simulated
swarm: standing behind a drone (or behind a wall) hides you from that drone,
while a neighbour whose camera covers the spot still reports the contact.

``SharedVisibility`` fuses the cell-level views of every drone into one common
picture.  A cell is *covered* while at least one member observes it, so a
single forward-facing camera is enough as long as the swarm as a whole keeps
the blind zones of its members overlapped.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

# OV2640 VGA (4:3) vertical FOV is ~52 deg, i.e. ~66 deg horizontal.
DEFAULT_HALF_FOV_DEG = 33.0
DEFAULT_RANGE_M = 3.8

Cell = Tuple[int, int]
Point2D = Tuple[float, float]


def wrap_angle_deg(angle: float) -> float:
    while angle > 180.0:
        angle -= 360.0
    while angle <= -180.0:
        angle += 360.0
    return angle


def camera_offsets_deg(yaw_cw_deg: float, from_xy: Point2D,
                       to_xy: Point2D) -> Tuple[float, float]:
    """Return (signed angle left of the nose, horizontal distance).

    World convention matches ``VirtualDrone``: yaw is clockwise-positive,
    yaw=0 points the nose along +X and +Y is to the left.
    """
    psi = math.radians(float(yaw_cw_deg))
    dx = float(to_xy[0]) - float(from_xy[0])
    dy = float(to_xy[1]) - float(from_xy[1])
    forward = dx * math.cos(psi) - dy * math.sin(psi)
    left = dx * math.sin(psi) + dy * math.cos(psi)
    return math.degrees(math.atan2(left, forward)), math.hypot(dx, dy)


def in_camera_cone(yaw_cw_deg: float, from_xy: Point2D, to_xy: Point2D,
                   half_fov_deg: float = DEFAULT_HALF_FOV_DEG,
                   max_range_m: float = DEFAULT_RANGE_M) -> bool:
    angle, dist = camera_offsets_deg(yaw_cw_deg, from_xy, to_xy)
    return dist <= max_range_m and abs(angle) <= half_fov_deg


def _cell_of(maze, x: float, y: float) -> Cell:
    col = int(math.floor((x - maze.x0) / maze.cell_size))
    row = int(math.floor((y - maze.y0) / maze.cell_size))
    return row, col


def _in_bounds(maze, row: int, col: int) -> bool:
    return 0 <= row < maze.rows and 0 <= col < maze.cols


def grid_line_of_sight(maze, p0: Point2D, p1: Point2D) -> bool:
    """True if the 2D segment between ``p0`` and ``p1`` crosses no closed wall.

    Uses grid traversal over ``maze.open_east`` / ``maze.open_north`` so the
    result is exact for the maze topology and needs no physics engine.
    """
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    start = _cell_of(maze, x0, y0)
    goal = _cell_of(maze, x1, y1)
    if not (_in_bounds(maze, *start) and _in_bounds(maze, *goal)):
        return False
    if start == goal:
        return True

    dx = x1 - x0
    dy = y1 - y0
    row, col = start
    step_c = 1 if dx > 0 else (-1 if dx < 0 else 0)
    step_r = 1 if dy > 0 else (-1 if dy < 0 else 0)
    inf = float("inf")
    if step_c != 0:
        next_x = maze.x0 + (col + (1 if step_c > 0 else 0)) * maze.cell_size
        t_max_c = (next_x - x0) / dx
        t_delta_c = maze.cell_size / abs(dx)
    else:
        t_max_c, t_delta_c = inf, inf
    if step_r != 0:
        next_y = maze.y0 + (row + (1 if step_r > 0 else 0)) * maze.cell_size
        t_max_r = (next_y - y0) / dy
        t_delta_r = maze.cell_size / abs(dy)
    else:
        t_max_r, t_delta_r = inf, inf

    max_steps = 4 * (maze.rows + maze.cols + 1)
    for _ in range(max_steps):
        if (row, col) == goal:
            return True
        if t_max_c < t_max_r:
            if step_c > 0:
                if not maze.open_east[row][col]:
                    return False
                col += 1
            else:
                if col - 1 < 0 or not maze.open_east[row][col - 1]:
                    return False
                col -= 1
            t_max_c += t_delta_c
        else:
            if step_r > 0:
                if not maze.open_north[row][col]:
                    return False
                row += 1
            else:
                if row - 1 < 0 or not maze.open_north[row - 1][col]:
                    return False
                row -= 1
            t_max_r += t_delta_r
        if not _in_bounds(maze, row, col):
            return False
    return (row, col) == goal


class SharedVisibility:
    """Fused cell visibility map shared by the whole swarm.

    Each observer replaces its own view on every update; a cell stays covered
    while at least one observer's entry is fresher than ``ttl_s``.
    """

    def __init__(self, ttl_s: float = 1.0) -> None:
        self.ttl_s = float(ttl_s)
        self._cells: Dict[Cell, Dict[int, float]] = {}
        self._observer: Dict[int, Set[Cell]] = {}

    def reset(self) -> None:
        self._cells.clear()
        self._observer.clear()

    def update(self, observer_id: int, cells: Iterable[Cell], now: float) -> None:
        old = self._observer.get(observer_id, set())
        for cell in old:
            witnesses = self._cells.get(cell)
            if witnesses is None:
                continue
            witnesses.pop(observer_id, None)
            if not witnesses:
                self._cells.pop(cell, None)
        new = set(cells)
        self._observer[observer_id] = new
        for cell in new:
            self._cells.setdefault(cell, {})[observer_id] = float(now)

    def prune(self, now: float) -> None:
        for cell in list(self._cells):
            witnesses = self._cells[cell]
            for observer_id, ts in list(witnesses.items()):
                if now - ts > self.ttl_s:
                    witnesses.pop(observer_id, None)
            if not witnesses:
                self._cells.pop(cell, None)

    def observers(self, cell: Cell, now: float) -> List[int]:
        self.prune(now)
        return sorted(self._cells.get(cell, {}))

    def is_visible(self, cell: Cell, now: float) -> bool:
        return bool(self.observers(cell, now))

    def coverage(self, now: float) -> int:
        self.prune(now)
        return len(self._cells)

    def covered_cells(self, now: float) -> Set[Cell]:
        self.prune(now)
        return set(self._cells)
