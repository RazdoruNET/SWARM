"""CQB (close-quarters battle) room-clearing tactics for the swarm simulator.

The regular grid maze is turned into a tactical map (rooms, sections, doors,
chokepoints, cover cells) and used to generate structured clearing routes
instead of random wandering:

* systematic full-speed sweep lanes over every zone (serpentine / lawnmower);
* paired movement (point #1 / wing #2), formation offsets and snake/weave on
  long corridors;
* door work: stack, slice-the-pie arc, breach hold, then a chosen entry
  tactic — ``corner``, ``buttonhook``, ``diagonal``, ``cross`` or
  ``limited_penetration`` — with the room partitioned into per-role sectors;
* cover-to-cover bounds and carousel alternation at chokepoints;
* stairwell landing checks and danger-aware routing around covered corridors
  ("external bypass" when a secondary route avoids known contacts).

The module is pure geometry and has no PyBullet dependency, so it works both
for the guided scenario (mothership) and the autonomous SwarmMind path.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Sequence, Tuple

try:
    from swarm_vision import grid_line_of_sight
except ImportError:  # pragma: no cover
    grid_line_of_sight = None

Cell = Tuple[int, int]
Point2D = Tuple[float, float]


@dataclass
class CqbWaypoint:
    x: float
    y: float
    tactic: str = ""
    speed_mps: Optional[float] = None
    face_xy: Optional[Point2D] = None
    hold_s: float = 0.0
    radius: float = 0.30


@dataclass
class CqbOrder:
    waypoints: List[CqbWaypoint] = field(default_factory=list)
    tactic: str = ""
    speed_mps: float = 1.5


def advance_waypoints(waypoints: Sequence[CqbWaypoint], idx: int,
                      pos: Sequence[float], now: float,
                      hold_until: float
                      ) -> Tuple[int, float, Optional[CqbWaypoint]]:
    """Advance through a waypoint list with optional timed holds.

    Returns ``(new_index, new_hold_until, current_waypoint_or_None)``.
    """
    n = len(waypoints)
    while idx < n:
        wp = waypoints[idx]
        if math.hypot(pos[0] - wp.x, pos[1] - wp.y) <= max(0.05, wp.radius):
            if wp.hold_s > 0.0:
                if hold_until <= 0.0:
                    return idx, now + wp.hold_s, wp
                if now < hold_until:
                    return idx, hold_until, wp
                hold_until = 0.0
            idx += 1
            continue
        return idx, hold_until, wp
    return idx, 0.0, None


def apply_waypoint(drone, wp: CqbWaypoint, tactic: str = "") -> None:
    """Apply a CQB waypoint's target, aim point, speed and tactic to a drone."""
    drone.training_target = (wp.x, wp.y, 0.55)
    drone.training_chase = False
    try:
        drone.training_face = wp.face_xy
        drone.cqb_speed_mps = wp.speed_mps
        drone.cqb_tactic = wp.tactic or tactic
    except Exception:
        pass


class TacticalMap:
    """Zone/room/door/chokepoint analysis of a grid maze."""

    def __init__(self, maze, reachable: Optional[Iterable[Cell]] = None) -> None:
        self.maze = maze
        self.rows = int(getattr(maze, "rows", 0))
        self.cols = int(getattr(maze, "cols", 0))
        self.cell_size = float(getattr(maze, "cell_size", 1.7))
        self.scene_type = str(getattr(maze, "scene_type", "") or "")
        if reachable:
            self.cells: Set[Cell] = {tuple(int(v) for v in c) for c in reachable}
        else:
            self.cells = {(r, c) for r in range(self.rows)
                          for c in range(self.cols)}
        self.zones: List[dict] = []
        self._zone_of: Dict[Cell, int] = {}
        self._nbr_cache: Dict[Cell, Tuple[Cell, ...]] = {}
        self._build_zones()
        self._choke_cells: Optional[Set[Cell]] = None
        self._cover_cells: Optional[Set[Cell]] = None

    # ------------------------------------------------------------ geometry
    def _oe(self, r: int, c: int) -> bool:
        if r < 0 or r >= self.rows or c < 0 or c >= self.cols - 1:
            return False
        arr = getattr(self.maze, "open_east", None)
        return True if arr is None else bool(arr[r][c])

    def _on(self, r: int, c: int) -> bool:
        if r < 0 or r >= self.rows - 1 or c < 0 or c >= self.cols:
            return False
        arr = getattr(self.maze, "open_north", None)
        return True if arr is None else bool(arr[r][c])

    def neighbors(self, cell: Cell) -> Tuple[Cell, ...]:
        cached = self._nbr_cache.get(cell)
        if cached is not None:
            return cached
        r, c = cell
        out: List[Cell] = []
        if c + 1 < self.cols and self._oe(r, c):
            out.append((r, c + 1))
        if c - 1 >= 0 and self._oe(r, c - 1):
            out.append((r, c - 1))
        if r + 1 < self.rows and self._on(r, c):
            out.append((r + 1, c))
        if r - 1 >= 0 and self._on(r - 1, c):
            out.append((r - 1, c))
        res = tuple(out)
        self._nbr_cache[cell] = res
        return res

    def center(self, cell: Cell) -> Point2D:
        return self.maze.cell_center(int(cell[0]), int(cell[1]))

    def point_to_cell(self, x: float, y: float) -> Cell:
        return self.maze.point_to_cell(x, y)

    def snap_cell(self, cell: Cell) -> Cell:
        if cell in self.cells:
            return cell
        if not self.cells:
            return cell
        return min(self.cells, key=lambda c: (abs(c[0] - cell[0]) +
                                              abs(c[1] - cell[1]),
                                              c[0], c[1]))

    def _components(self, cells: Set[Cell]) -> List[Set[Cell]]:
        comps: List[Set[Cell]] = []
        seen: Set[Cell] = set()
        for start in sorted(cells):
            if start in seen:
                continue
            comp = {start}
            stack = [start]
            while stack:
                cur = stack.pop()
                for nb in self.neighbors(cur):
                    if nb in cells and nb not in seen:
                        seen.add(nb)
                        comp.add(nb)
                        stack.append(nb)
            comps.append(comp)
            seen.add(start)
        return comps

    def _build_zones(self) -> None:
        remaining = set(self.cells)

        def add(kind: str, name: str, cells: Iterable[Cell]) -> None:
            room_cells = {tuple(int(v) for v in c) for c in cells}
            room_cells &= remaining
            if not room_cells:
                return
            zid = len(self.zones)
            self.zones.append({
                "id": zid, "kind": kind, "name": name,
                "cells": room_cells,
                "center": self._center_of(room_cells),
                "bounds": self._bounds_of(room_cells),
            })
            for cell in room_cells:
                self._zone_of[cell] = zid
            remaining.difference_update(room_cells)

        for i, sec in enumerate(getattr(self.maze, "sections", None) or []):
            if isinstance(sec, dict):
                name = str(sec.get("name", f"section_{i + 1}"))
                cells = sec.get("cells", [])
            else:
                name = f"section_{i + 1}"
                cells = sec
            add("section", name, cells)

        room_cells = {tuple(int(v) for v in c)
                      for c in (getattr(self.maze, "room_cells", None) or set())}
        room_pool = room_cells & remaining
        if room_pool:
            comps = self._components(room_pool)
            comps.sort(key=lambda cs: (-len(cs), min(cs)))
            for i, comp in enumerate(comps):
                add("room", f"room_{i + 1}", comp)

        if remaining:
            comps = self._components(remaining)
            comps.sort(key=lambda cs: (-len(cs), min(cs)))
            for i, comp in enumerate(comps):
                # Very large open components are split into row bands so lanes
                # and sectors stay manageable on parking/hall maps.
                if len(comp) > 220:
                    rows = sorted({r for r, _ in comp})
                    band = max(4, len(rows) // 4)
                    for bi in range(0, len(rows), band):
                        r0 = rows[bi]
                        r1 = rows[min(len(rows) - 1, bi + band - 1)]
                        band_cells = {c for c in comp
                                      if r0 <= c[0] <= r1}
                        if band_cells:
                            add("lane", f"lane_{i + 1}_{bi // band + 1}",
                                band_cells)
                else:
                    add("lane", f"lane_{i + 1}", comp)

    def _center_of(self, cells: Iterable[Cell]) -> Point2D:
        pts = [self.center(c) for c in cells]
        if not pts:
            return (0.0, 0.0)
        return (sum(p[0] for p in pts) / len(pts),
                sum(p[1] for p in pts) / len(pts))

    @staticmethod
    def _bounds_of(cells: Iterable[Cell]) -> Tuple[int, int, int, int]:
        cs = list(cells)
        rows = [c[0] for c in cs]
        cols = [c[1] for c in cs]
        return (min(rows), max(rows), min(cols), max(cols))

    def zone_id(self, cell: Cell) -> int:
        return self._zone_of.get(cell, -1)

    def zone_of_cell(self, cell: Cell) -> Optional[dict]:
        zid = self.zone_id(cell)
        return self.zones[zid] if 0 <= zid < len(self.zones) else None

    def zone_cells(self, zone_id: int) -> Set[Cell]:
        if 0 <= zone_id < len(self.zones):
            return set(self.zones[zone_id]["cells"])
        return set()

    def door_edges(self, zone_id: int) -> List[Tuple[Cell, Cell]]:
        """Open edges (outside_cell, inside_cell) crossing into the zone."""
        cells = self.zone_cells(zone_id)
        out: List[Tuple[Cell, Cell]] = []
        for inside in sorted(cells):
            for nb in self.neighbors(inside):
                if nb not in cells:
                    out.append((nb, inside))
        return out

    def zone_door_count(self, zone_id: int) -> int:
        edges = self.door_edges(zone_id)
        if not edges:
            return 0
        groups: List[Set[Cell]] = []
        for outside, _inside in edges:
            placed = False
            for g in groups:
                if any(abs(outside[0] - q[0]) + abs(outside[1] - q[1]) <= 1
                       for q in g):
                    g.add(outside)
                    placed = True
                    break
            if not placed:
                groups.append({outside})
        return max(1, len(groups))

    def chokepoints(self) -> Set[Cell]:
        if self._choke_cells is None:
            out: Set[Cell] = set()
            for cell in self.cells:
                if len(self.neighbors(cell)) <= 2:
                    out.add(cell)
            for z in self.zones:
                if z["kind"] == "room":
                    for outside, inside in self.door_edges(z["id"]):
                        out.add(outside)
                        out.add(inside)
            self._choke_cells = out
        return self._choke_cells

    def cover_cells(self) -> Set[Cell]:
        if self._cover_cells is None:
            out: Set[Cell] = set()
            for cell in self.cells:
                r, c = cell
                wall = ((c + 1 >= self.cols or not self._oe(r, c)) or
                        (c - 1 < 0 or not self._oe(r, c - 1)) or
                        (r + 1 >= self.rows or not self._on(r, c)) or
                        (r - 1 < 0 or not self._on(r - 1, c)))
                if wall:
                    out.add(cell)
            self._cover_cells = out
        return self._cover_cells

    # --------------------------------------------------------------- paths
    def bfs_path(self, start: Cell, goal: Cell) -> List[Cell]:
        start = self.snap_cell(start)
        goal = self.snap_cell(goal)
        if start == goal:
            return [start]
        parent: Dict[Cell, Optional[Cell]] = {start: None}
        queue = [start]
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            if cur == goal:
                break
            for nb in self.neighbors(cur):
                if nb in self.cells and nb not in parent:
                    parent[nb] = cur
                    queue.append(nb)
        if goal not in parent:
            return []
        path: List[Cell] = []
        cur: Optional[Cell] = goal
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def weighted_path(self, start: Cell, goal: Cell,
                      danger: Optional[Dict[Cell, float]] = None) -> List[Cell]:
        start = self.snap_cell(start)
        goal = self.snap_cell(goal)
        if start == goal:
            return [start]
        if not danger:
            return self.bfs_path(start, goal)
        dist: Dict[Cell, float] = {start: 0.0}
        parent: Dict[Cell, Optional[Cell]] = {start: None}
        heap: List[Tuple[float, Cell]] = [(0.0, start)]
        while heap:
            d, cur = heapq.heappop(heap)
            if cur == goal:
                break
            if d > dist.get(cur, 1e18) + 1e-9:
                continue
            for nb in self.neighbors(cur):
                if nb not in self.cells:
                    continue
                nd = d + 1.0 + float(danger.get(nb, 0.0))
                if nd < dist.get(nb, 1e18) - 1e-9:
                    dist[nb] = nd
                    parent[nb] = cur
                    heapq.heappush(heap, (nd, nb))
        if goal not in parent:
            return []
        path: List[Cell] = []
        cur2: Optional[Cell] = goal
        while cur2 is not None:
            path.append(cur2)
            cur2 = parent[cur2]
        path.reverse()
        return path

    def line_of_sight(self, a: Point2D, b: Point2D) -> bool:
        if grid_line_of_sight is not None:
            try:
                return bool(grid_line_of_sight(self.maze, a, b))
            except Exception:
                pass
        return True

    def danger_map(self, contacts: Sequence[Point2D],
                   radius_m: float = 7.0) -> Dict[Cell, float]:
        out: Dict[Cell, float] = {}
        if not contacts:
            return out
        for cell in self.cells:
            cx, cy = self.center(cell)
            pen = 0.0
            for x, y in contacts:
                d = math.hypot(cx - x, cy - y)
                if d > radius_m:
                    continue
                if not self.line_of_sight((x, y), (cx, cy)):
                    continue
                if d < 2.5:
                    pen += 45.0
                else:
                    pen += 8.0 * (1.0 - d / radius_m)
            if pen > 0.0:
                out[cell] = pen
        return out

    # --------------------------------------------------------------- sweep
    def serpentine(self, cells: Iterable[Cell]) -> List[Cell]:
        cs = list(cells)
        if not cs:
            return []
        rows = [c[0] for c in cs]
        cols = [c[1] for c in cs]
        if (max(cols) - min(cols)) >= (max(rows) - min(rows)):
            return sorted(
                cs, key=lambda rc: (rc[0],
                                    rc[1] if (rc[0] - min(rows)) % 2 == 0
                                    else -rc[1]))
        return sorted(
            cs, key=lambda rc: (rc[1],
                                rc[0] if (rc[1] - min(cols)) % 2 == 0
                                else -rc[0]))

    def lane_cells(self, cells: Iterable[Cell], lane_idx: int,
                   lane_count: int) -> List[Cell]:
        seq = self.serpentine(cells)
        if not seq:
            return []
        n = max(1, int(lane_count))
        idx = max(0, int(lane_idx))
        if n <= 1:
            return seq
        start = (idx * len(seq)) // n
        end = ((idx + 1) * len(seq)) // n
        return seq[start:end]

    def sweep_cells_for(self, drone_id: int, drone_ids: Sequence[int],
                        pass_index: int = 0) -> List[Cell]:
        ids = sorted(set(int(d) for d in drone_ids))
        if not ids:
            return []
        idx = ids.index(int(drone_id)) if int(drone_id) in ids else 0
        n = len(ids)
        route: List[Cell] = []
        zones = list(self.zones)
        if zones:
            off = (idx + pass_index) % len(zones)
            zones = zones[off:] + zones[:off]
        for zone in zones:
            lane = self.lane_cells(zone["cells"], idx, n)
            route.extend(lane)
        return route


def _unit(dx: float, dy: float) -> Point2D:
    n = math.hypot(dx, dy)
    if n < 1e-9:
        return (1.0, 0.0)
    return (dx / n, dy / n)


class CqbPlanner:
    """Generates tactical clearing/approach orders for a swarm."""

    def __init__(self, maze, reachable: Optional[Iterable[Cell]] = None,
                 launch_xy: Optional[Point2D] = None,
                 full_speed_mps: float = 1.52,
                 room_speed_mps: float = 1.25,
                 slow_speed_mps: float = 0.86) -> None:
        self.map = TacticalMap(maze, reachable)
        self.launch_xy = launch_xy or getattr(maze, "start_center", (0.0, 0.0))
        self.full_speed_mps = float(full_speed_mps)
        self.room_speed_mps = float(room_speed_mps)
        self.slow_speed_mps = float(slow_speed_mps)
        self._drones: Set[int] = set()
        self._sweep_queues: Dict[int, List[Cell]] = {}
        self._sweep_pass: Dict[int, int] = {}
        self._visited_zones: Set[Tuple[int, int]] = set()
        self._zone_entries: Dict[Tuple[int, int], int] = {}
        self._breached: Set[Tuple[int, int]] = set()
        self._danger_key: Optional[tuple] = None
        self._danger_time = -1e9
        self._danger: Dict[Cell, float] = {}
        self.stats: Dict[str, int] = {
            "zones_entered": 0,
            "rooms_cleared": 0,
            "breaches": 0,
            "slices": 0,
            "bounded": 0,
            "snake_legs": 0,
            "carousel": 0,
            "bypasses": 0,
            "limited_penetrations": 0,
            "stair_checks": 0,
            "sweep_targets": 0,
        }
        self._tactic_counts: Dict[str, int] = {}

    # ------------------------------------------------------------ registry
    def register_drone(self, drone_id: int) -> None:
        did = int(drone_id)
        if did not in self._drones:
            self._drones.add(did)

    def set_drones(self, drone_ids: Iterable[int]) -> None:
        self._drones = {int(d) for d in drone_ids}

    def role_for(self, drone_id: int) -> Tuple[int, int, int]:
        """Return (pair_id, role, pair_size): role 0 = point, 1 = wing."""
        ids = sorted(self._drones)
        did = int(drone_id)
        if did not in ids:
            ids.append(did)
            ids.sort()
        i = ids.index(did)
        pair_id = i // 2
        role = i % 2
        pair_size = 2 if (pair_id * 2 + 1) < len(ids) else 1
        return pair_id, role, pair_size

    def reset(self) -> None:
        self._sweep_queues.clear()
        self._sweep_pass.clear()
        self._visited_zones.clear()
        self._zone_entries.clear()
        self._breached.clear()
        self._danger_key = None
        self._danger_time = -1e9
        self._danger.clear()

    def reset_drone(self, drone_id: int) -> None:
        did = int(drone_id)
        self._sweep_queues.pop(did, None)
        self._sweep_pass.pop(did, None)

    # -------------------------------------------------------------- danger
    def _contacts_key(self, contacts: Sequence[Point2D]) -> tuple:
        return tuple(sorted((round(float(x), 1), round(float(y), 1))
                            for x, y in contacts))

    def _get_danger(self, now: float,
                    contacts: Sequence[Point2D]) -> Dict[Cell, float]:
        key = self._contacts_key(contacts)
        if key != self._danger_key or (now - self._danger_time) > 0.6:
            self._danger_key = key
            self._danger_time = now
            self._danger = self.map.danger_map(contacts)
        return self._danger

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _add_wp(out: List[CqbWaypoint], wp: CqbWaypoint) -> None:
        for prev in reversed(out[-2:]):
            if math.hypot(prev.x - wp.x, prev.y - wp.y) < 0.12:
                return
        out.append(wp)

    def _tactic_count(self, name: str) -> None:
        if not name:
            return
        for part in name.split("+"):
            if part:
                self._tactic_counts[part] = self._tactic_counts.get(part, 0) + 1

    def _local_axes(self, outside: Cell, inside: Cell):
        ox, oy = self.map.center(outside)
        ix, iy = self.map.center(inside)
        in_dir = _unit(ix - ox, iy - oy)
        left = (-in_dir[1], in_dir[0])
        return (ox, oy), (ix, iy), (in_dir, left)

    def _room_sector(self, zone: dict, side: int, role: int,
                     pair_size: int, inside_xy: Point2D,
                     in_dir: Point2D, left: Point2D) -> List[Cell]:
        cells = list(zone["cells"])
        if pair_size <= 1:
            return self.map.serpentine(cells)
        left_cells: List[Cell] = []
        right_cells: List[Cell] = []
        center_cells: List[Cell] = []
        for cell in cells:
            cx, cy = self.map.center(cell)
            vx, vy = cx - inside_xy[0], cy - inside_xy[1]
            lat = vx * left[0] + vy * left[1]
            if lat > 0.20 * self.map.cell_size:
                left_cells.append(cell)
            elif lat < -0.20 * self.map.cell_size:
                right_cells.append(cell)
            else:
                center_cells.append(cell)
        center_cells = sorted(center_cells)
        half = len(center_cells) // 2
        if role == 0:
            own = left_cells + center_cells[:half]
        else:
            own = right_cells + center_cells[half:]
        if not own:
            own = cells if role == 0 else []
        return own

    def _select_entry_tactic(self, zone: dict, door_count: int,
                             contacts_in_zone: int, role: int) -> str:
        cells = zone["cells"]
        n = len(cells)
        kind = zone["kind"]
        if kind == "lane":
            return "open"
        if kind == "room" and n <= 6:
            return "diagonal"
        if door_count >= 2:
            return "cross"
        if contacts_in_zone >= 2 and n >= 16:
            return "limited_penetration"
        if role == 0:
            return "buttonhook"
        return "corner"

    def _append_room_entry(self, out: List[CqbWaypoint], zone: dict,
                           outside: Cell, inside: Cell, did: int,
                           pair_id: int, role: int, pair_size: int,
                           now: float, contacts_in_zone: int,
                           urgent: bool, full_clear: bool = True) -> str:
        outside_xy, inside_xy, axes = self._local_axes(outside, inside)
        in_dir, left = axes
        side = 1.0 if role == 0 else -1.0
        zone_id = int(zone["id"])
        key = (pair_id, zone_id)
        first_entry = key not in self._visited_zones
        door_count = max(1, self.map.zone_door_count(zone_id))
        tactic = self._select_entry_tactic(zone, door_count,
                                           contacts_in_zone, role)
        room_center = zone["center"]

        stack_x = outside_xy[0] + left[0] * side * 0.32
        stack_y = outside_xy[1] + left[1] * side * 0.32
        if role == 1:
            stack_x = outside_xy[0] - in_dir[0] * 0.22 - left[0] * side * 0.28
            stack_y = outside_xy[1] - in_dir[1] * 0.22 - left[1] * side * 0.28

        if first_entry and zone["kind"] == "room" and (not urgent or contacts_in_zone == 0):
            for _k, lat_mul in ((0, 0.56), (1, 0.20)):
                sx = outside_xy[0] + left[0] * side * lat_mul - in_dir[0] * 0.10
                sy = outside_xy[1] + left[1] * side * lat_mul - in_dir[1] * 0.10
                self._add_wp(out, CqbWaypoint(
                    sx, sy, tactic="slice",
                    speed_mps=self.slow_speed_mps,
                    face_xy=(inside_xy[0] + in_dir[0] * 0.5,
                             inside_xy[1] + in_dir[1] * 0.5),
                    radius=0.24))
            self.stats["slices"] += 1

        self._add_wp(out, CqbWaypoint(
            stack_x, stack_y, tactic="stack",
            speed_mps=self.room_speed_mps,
            face_xy=(inside_xy[0], inside_xy[1]),
            radius=0.26))

        if first_entry and contacts_in_zone > 0 and key not in self._breached:
            self._breached.add(key)
            self.stats["breaches"] += 1
            stack = out[-1]
            stack.tactic = "breach"
            stack.hold_s = 0.55

        zone_sector = self._room_sector(zone, side, role, pair_size,
                                        inside_xy, in_dir, left)
        sector_seq = self.map.serpentine(zone_sector)

        def along(cell: Cell) -> float:
            cx, cy = self.map.center(cell)
            return (cx - inside_xy[0]) * in_dir[0] + (cy - inside_xy[1]) * in_dir[1]

        def lat(cell: Cell) -> float:
            cx, cy = self.map.center(cell)
            return (cx - inside_xy[0]) * left[0] + (cy - inside_xy[1]) * left[1]

        def own_corner(near: bool) -> Optional[Cell]:
            pool = zone_sector or list(zone["cells"])
            if not pool:
                return None
            if near:
                return min(pool, key=lambda c: (along(c) - 0.1 * side * lat(c),
                                                -side * lat(c), c))
            return max(pool, key=lambda c: (along(c) + 0.15 * side * lat(c),
                                            side * lat(c), c))

        if tactic == "limited_penetration":
            self.stats["limited_penetrations"] += 1
            self._add_wp(out, CqbWaypoint(
                inside_xy[0] + left[0] * side * 0.28,
                inside_xy[1] + left[1] * side * 0.28,
                tactic="limited_penetration",
                speed_mps=self.slow_speed_mps, face_xy=room_center,
                radius=0.26))
            near_cells = [c for c in sector_seq if along(c) <=
                          self.map.cell_size * 0.9]
            for cell in near_cells[:1]:
                cx, cy = self.map.center(cell)
                self._add_wp(out, CqbWaypoint(
                    cx, cy, tactic="limited_penetration",
                    speed_mps=self.slow_speed_mps, face_xy=room_center,
                    radius=0.28))
            return tactic

        entry_no = self._zone_entries.get(key, 0)
        self._zone_entries[key] = entry_no + 1
        carousel = (pair_size >= 2 and zone["kind"] in ("room", "section"))
        if carousel:
            self.stats["carousel"] += 1

        if not full_clear:
            # Passing through a large open section: perform the door entry
            # but leave the systematic room sweep to the lane/corridor route.
            self._add_wp(out, CqbWaypoint(
                inside_xy[0] + left[0] * side * 0.22,
                inside_xy[1] + left[1] * side * 0.22,
                tactic="pass", speed_mps=self.room_speed_mps,
                face_xy=room_center, radius=0.26))
            return "pass"

        if tactic == "cross":
            self._add_wp(out, CqbWaypoint(
                inside_xy[0], inside_xy[1], tactic="cross",
                speed_mps=self.room_speed_mps, face_xy=room_center,
                radius=0.20))
            for cell in sector_seq:
                cx, cy = self.map.center(cell)
                edge_off = side * (0.28 if abs(lat(cell)) < 0.25 * self.map.cell_size else 0.0)
                self._add_wp(out, CqbWaypoint(
                    cx + left[0] * edge_off, cy + left[1] * edge_off,
                    tactic="cross", speed_mps=self.room_speed_mps,
                    face_xy=room_center, radius=0.28))
            return tactic

        if tactic == "diagonal":
            corner = own_corner(False)
            self._add_wp(out, CqbWaypoint(
                inside_xy[0], inside_xy[1], tactic="diagonal",
                speed_mps=self.room_speed_mps, face_xy=room_center,
                radius=0.20))
            if corner is not None:
                cx, cy = self.map.center(corner)
                self._add_wp(out, CqbWaypoint(
                    cx, cy, tactic="diagonal",
                    speed_mps=self.room_speed_mps,
                    face_xy=(room_center[0] - (cx - room_center[0]) * 0.4,
                             room_center[1] - (cy - room_center[1]) * 0.4),
                    radius=0.28))
            for cell in sector_seq:
                if cell == corner:
                    continue
                cx, cy = self.map.center(cell)
                self._add_wp(out, CqbWaypoint(
                    cx, cy, tactic="diagonal",
                    speed_mps=self.room_speed_mps, face_xy=room_center,
                    radius=0.28))
            return tactic

        self._add_wp(out, CqbWaypoint(
            inside_xy[0], inside_xy[1], tactic=tactic,
            speed_mps=self.room_speed_mps, face_xy=room_center,
            radius=0.20))
        near = own_corner(True) if tactic == "buttonhook" and role == 0 else None
        far = own_corner(False)
        ordered: List[Cell] = []
        for c in (near, far):
            if c is not None and c not in ordered:
                ordered.append(c)
        for c in sector_seq:
            if c not in ordered:
                ordered.append(c)
        for cell in ordered:
            cx, cy = self.map.center(cell)
            self._add_wp(out, CqbWaypoint(
                cx, cy, tactic=tactic, speed_mps=self.room_speed_mps,
                face_xy=room_center, radius=0.28))
        return tactic

    def _decorate_corridor(self, out: List[CqbWaypoint], path: List[Cell],
                           start_idx: int, end_idx: int, role: int,
                           pair_size: int, contacts_present: bool,
                           bypass: bool, stair: bool) -> str:
        tactic = "bypass" if bypass else "move"
        if end_idx - start_idx < 2:
            return tactic
        run = 1
        prev_dir: Optional[Tuple[int, int]] = None
        snake_amp = min(0.24, 0.12 * self.map.cell_size)
        form_amp = min(0.18, 0.08 * self.map.cell_size)
        side_sign = 1.0 if role == 0 else -1.0
        for i in range(start_idx, end_idx):
            if i == 0:
                # Never route back to the centre of the cell the drone is
                # already leaving: a replan would otherwise U-turn it.
                continue
            cell = path[i]
            if cell not in self.map.cells:
                continue
            cx, cy = self.map.center(cell)
            if i + 1 < len(path):
                nx, ny = self.map.center(path[i + 1])
                vx, vy = nx - cx, ny - cy
            else:
                px, py = self.map.center(path[i - 1])
                vx, vy = cx - px, cy - py
            dx, dy = _unit(vx, vy)
            lat = (-dy, dx)
            cell_dir = (int(round(dx)), int(round(dy)))
            if prev_dir == cell_dir:
                run += 1
            else:
                run = 1
                prev_dir = cell_dir
            ox = 0.0
            oy = 0.0
            if run >= 2:
                # Formation lane offset and snake/ёлочка only on straights;
                # turns and door cells stay centred to avoid wall scrapes.
                ox = lat[0] * form_amp * side_sign
                oy = lat[1] * form_amp * side_sign
                if (i - start_idx) % 2 == 1:
                    ox += lat[0] * snake_amp
                    oy += lat[1] * snake_amp
                    if (i - start_idx) == 2:
                        self.stats["snake_legs"] += 1
                    tactic = "move+snake"
            if stair and i > start_idx and (i - start_idx) % 4 == 0:
                self.stats["stair_checks"] += 1
                nxt = path[min(len(path) - 1, i + 1)]
                self._add_wp(out, CqbWaypoint(
                    cx, cy, tactic="stairwell",
                    speed_mps=self.room_speed_mps,
                    face_xy=self.map.center(nxt),
                    hold_s=0.18, radius=0.28))
                tactic = "stairwell"
                continue
            hold = 0.0
            if (contacts_present and not stair and
                    (i - start_idx) > 0 and (i - start_idx) % 3 == 0 and
                    cell in self.map.cover_cells()):
                hold = 0.16
                self.stats["bounded"] += 1
                if tactic == "move":
                    tactic = "bound"
            self._add_wp(out, CqbWaypoint(
                cx + ox, cy + oy, tactic=tactic,
                speed_mps=self.full_speed_mps, hold_s=hold, radius=0.30))
        return tactic

    # -------------------------------------------------------------- route
    def route_order(self, drone_id: int, drone, goal_cell: Cell, now: float,
                    contacts: Optional[Sequence[Point2D]] = None,
                    goal_xy: Optional[Point2D] = None) -> CqbOrder:
        self.register_drone(drone_id)
        pair_id, role, pair_size = self.role_for(drone_id)
        start = self.map.snap_cell(self.map.point_to_cell(
            drone.position[0], drone.position[1]))
        goal_cell = self.map.snap_cell(goal_cell)
        contact_list = [(float(c[0]), float(c[1])) for c in (contacts or [])]
        danger = self._get_danger(now, contact_list) if contact_list else {}
        shortest = self.map.bfs_path(start, goal_cell)
        path = self.map.weighted_path(start, goal_cell, danger) if danger else shortest
        bypass = False
        if danger and path and shortest and len(path) > len(shortest) + 1:
            danger_cost = sum(danger.get(c, 0.0) for c in path)
            shortest_cost = sum(danger.get(c, 0.0) for c in shortest)
            if danger_cost < shortest_cost:
                bypass = True
                self.stats["bypasses"] += 1
        if not path:
            path = shortest or [start]
        if path and path[0] != start:
            path = [start] + path
        if not path:
            return CqbOrder([], "move", self.full_speed_mps)

        out: List[CqbWaypoint] = []
        tactic_parts: List[str] = []
        stair = self.map.scene_type == "stairwell"
        contacts_present = bool(contact_list)
        i = 0
        n = len(path)
        while i < n:
            cell = path[i]
            c_start = self.map.center(cell)
            zid = self.map.zone_id(cell)
            zone = self.map.zone_of_cell(cell)
            if i > 0:
                prev = path[i - 1]
                prev_zid = self.map.zone_id(prev)
                if zid != prev_zid and zid >= 0 and zone is not None:
                    inside_zone_cells = zone["cells"]
                    c_in_zone = 0
                    for c in contact_list:
                        cc = self.map.snap_cell(self.map.point_to_cell(*c))
                        if cc in inside_zone_cells or \
                                self.map.zone_id(cc) == zone["id"]:
                            c_in_zone += 1
                    urgent = c_in_zone > 0
                    key = (pair_id, int(zone["id"]))
                    if zone["kind"] in ("room", "section") and \
                            key not in self._visited_zones:
                        full_clear = (zone["kind"] == "room")
                        t = self._append_room_entry(
                            out, zone, prev, cell, drone_id, pair_id, role,
                            pair_size, now, c_in_zone, urgent,
                            full_clear=full_clear)
                        self._visited_zones.add(key)
                        self.stats["zones_entered"] += 1
                        if full_clear:
                            self.stats["rooms_cleared"] += 1
                        tactic_parts.append(t)
                        i += 1
                        continue
            seg_end = i
            while seg_end + 1 < n:
                nz = self.map.zone_id(path[seg_end + 1])
                if nz != zid:
                    break
                seg_end += 1
            seg_tactic = self._decorate_corridor(
                out, path, i, seg_end + 1, role, pair_size,
                contacts_present, bypass, stair)
            if seg_tactic and seg_tactic not in ("move",):
                tactic_parts.append(seg_tactic)
            i = seg_end + 1

        if out:
            gx, gy = (goal_xy if goal_xy is not None else self.map.center(goal_cell))
            if math.hypot(out[-1].x - gx, out[-1].y - gy) > 0.15:
                self._add_wp(out, CqbWaypoint(
                    gx, gy, tactic="final",
                    speed_mps=self.room_speed_mps, radius=0.28))
        primary = tactic_parts[-1] if tactic_parts else "move"
        if bypass:
            primary = "bypass+" + primary
        order = CqbOrder(out, primary, self.full_speed_mps)
        self._tactic_count(primary)
        return order

    def next_sweep_order(self, drone_id: int, drone, now: float,
                         contacts: Optional[Sequence[Point2D]] = None
                         ) -> Optional[CqbOrder]:
        self.register_drone(drone_id)
        did = int(drone_id)
        contacts = contacts or []
        if did not in self._sweep_queues:
            self._sweep_pass[did] = self._sweep_pass.get(did, 0)
            self._sweep_queues[did] = self.map.sweep_cells_for(
                did, sorted(self._drones), self._sweep_pass[did])
        for _ in range(8):
            queue = self._sweep_queues.get(did) or []
            if not queue:
                self._sweep_pass[did] = self._sweep_pass.get(did, 0) + 1
                self._sweep_queues[did] = self.map.sweep_cells_for(
                    did, sorted(self._drones), self._sweep_pass[did])
                queue = self._sweep_queues[did]
                if not queue:
                    return None
            target = queue[0]
            tx, ty = self.map.center(target)
            if math.hypot(drone.position[0] - tx,
                          drone.position[1] - ty) <= 0.45:
                queue.pop(0)
                continue
            self.stats["sweep_targets"] += 1
            order = self.route_order(did, drone, target, now, contacts,
                                     goal_xy=(tx, ty))
            if order.waypoints:
                queue.pop(0)
            return order
        return None

    def stats_text(self) -> str:
        bits = [f"{k}={v}" for k, v in sorted(self.stats.items()) if v]
        return " ".join(bits)
