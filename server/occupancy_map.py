"""Global occupancy map fused on the server from telemetry.

Hardware has no absolute localisation, so the map is maintained in a shared
dead-reckoned frame: each drone's horizontal body velocity (``flow_v*_mps``)
is rotated by its yaw and integrated into a relative pose, and the four
horizontal ToF channels (front/left/right/rear) mark free space and wall cells.
Coordinates are relative to the launch area and are only as accurate as the
integrated velocity estimate; the map is a coarse response aid, not a metric
survey.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

Cell = Tuple[int, int]
SWARM_TOF_NONE_VALUE = 0xFFFF

# Horizontal ToF channels: front, left, right, rear (down is index 0).
_TOF_CHANNELS = (1, 2, 3, 4)


class SharedVisibility:
    """Cell visibility observed by the swarm; a cell is visible to all while
    at least one drone's observation is fresher than ``ttl_s``."""

    def __init__(self, ttl_s: float = 2.0) -> None:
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

    def active_observers(self, now: float) -> List[int]:
        self.prune(now)
        seen: Set[int] = set()
        for witnesses in self._cells.values():
            seen.update(witnesses.keys())
        return sorted(seen)


class OccupancyMap:
    def __init__(self, cell_m: float = 0.5, max_range_m: float = 4.0,
                 min_hit_mm: int = 60, max_hit_mm: int = 4000,
                 visibility_ttl_s: float = 2.0) -> None:
        self.cell_m = float(cell_m)
        self.max_range_m = float(max_range_m)
        self.min_hit_mm = int(min_hit_mm)
        self.max_hit_mm = int(max_hit_mm)
        self.free_cells: Set[Cell] = set()
        self.wall_cells: Set[Cell] = set()
        self._pose: Dict[int, Tuple[float, float]] = {}
        self._last_t: Dict[int, float] = {}
        self.visibility = SharedVisibility(ttl_s=visibility_ttl_s)
        self.shared_visibility = self.visibility
        self._last_update_t = 0.0

    def reset(self) -> None:
        self.free_cells.clear()
        self.wall_cells.clear()
        self._pose.clear()
        self._last_t.clear()
        self.visibility.reset()
        self._last_update_t = 0.0

    def pose(self, drone_id: int) -> Tuple[float, float]:
        return self._pose.get(drone_id, (0.0, 0.0))

    def poses(self) -> Dict[int, Tuple[float, float]]:
        return dict(self._pose)

    def _cell(self, x: float, y: float) -> Cell:
        return (int(math.floor(x / self.cell_m)),
                int(math.floor(y / self.cell_m)))

    def update(self, drone_id: int, now: float, yaw_deg: float,
               body_vx_mps: float, body_vy_mps: float,
               dist_mm: Sequence[int]) -> None:
        x, y = self._pose.get(drone_id, (0.0, 0.0))
        last_t = self._last_t.get(drone_id)
        if last_t is not None and now > last_t:
            dt = min(0.5, now - last_t)
            psi = math.radians(yaw_deg)
            wvx = body_vx_mps * math.cos(psi) + body_vy_mps * math.sin(psi)
            wvy = -body_vx_mps * math.sin(psi) + body_vy_mps * math.cos(psi)
            x += wvx * dt
            y += wvy * dt
        self._pose[drone_id] = (x, y)
        self._last_t[drone_id] = now
        observed: Set[Cell] = {self._cell(x, y)}
        self.free_cells.add(self._cell(x, y))

        psi = math.radians(yaw_deg)
        fwd = (math.cos(psi), -math.sin(psi))
        left = (math.sin(psi), math.cos(psi))
        dirs = {
            1: fwd,
            2: left,
            3: (-left[0], -left[1]),
            4: (-fwd[0], -fwd[1]),
        }
        for ch in _TOF_CHANNELS:
            if ch >= len(dist_mm):
                continue
            dmm = int(dist_mm[ch])
            if dmm == SWARM_TOF_NONE_VALUE or dmm < self.min_hit_mm:
                continue
            hit = dmm <= self.max_hit_mm
            dist = min(dmm / 1000.0, self.max_range_m)
            dx, dy = dirs[ch]
            self._mark_ray(x, y, dx, dy, dist, hit, observed=observed)
        self.visibility.update(drone_id, observed, now)
        self._last_update_t = max(self._last_update_t, float(now))

    def _mark_ray(self, x0: float, y0: float, dx: float, dy: float,
                  dist: float, hit: bool,
                  observed: Optional[Set[Cell]] = None) -> None:
        steps = max(1, int(math.ceil(dist / (self.cell_m * 0.5))))
        last_cell = self._cell(x0, y0)
        for i in range(1, steps + 1):
            t = dist * i / steps
            cell = self._cell(x0 + dx * t, y0 + dy * t)
            if cell == last_cell:
                continue
            if observed is not None:
                observed.add(cell)
            if hit and i == steps:
                self.wall_cells.add(cell)
                self.free_cells.discard(cell)
            else:
                # Free evidence along a ray supersedes a stale wall mark.
                self.free_cells.add(cell)
                self.wall_cells.discard(cell)
            last_cell = cell

    # ------------------------------------------------- shared visibility / mapping
    def shared_visible_cells(self, now: Optional[float] = None) -> Set[Cell]:
        if now is None:
            now = self._last_update_t
        return self.visibility.covered_cells(now)

    def cell_observers(self, cell: Cell, now: Optional[float] = None) -> List[int]:
        if now is None:
            now = self._last_update_t
        return self.visibility.observers(cell, now)

    def is_visible(self, cell: Cell, now: Optional[float] = None,
                   drone_id: Optional[int] = None) -> bool:
        """Shared visibility: a cell observed by any drone is visible to all."""
        if now is None:
            now = self._last_update_t
        return bool(self.visibility.observers(cell, now))

    def observed_by(self, cell: Cell, drone_id: int,
                    now: Optional[float] = None) -> bool:
        if now is None:
            now = self._last_update_t
        return int(drone_id) in self.visibility.observers(cell, now)

    def visibility_summary(self, now: Optional[float] = None) -> dict:
        if now is None:
            now = self._last_update_t
        visible = self.visibility.covered_cells(now)
        known = len(self.free_cells) + len(self.wall_cells)
        visible_count = len(visible)
        percent = (round(100.0 * visible_count / known, 1)
                   if known > 0 else 0.0)
        return {
            "visible_cells": visible_count,
            "shared_visible_cells": visible_count,
            "known_cells": known,
            "visible_percent": percent,
            "map_percent": percent,
            "drones_observing": len(self.visibility.active_observers(now)),
            "ttl_s": self.visibility.ttl_s,
        }

    def visibility_snapshot(self, now: Optional[float] = None) -> List[dict]:
        if now is None:
            now = self._last_update_t
        out = []
        for cell in sorted(self.visibility.covered_cells(now)):
            out.append({
                "x": cell[0] * self.cell_m,
                "y": cell[1] * self.cell_m,
                "observers": self.visibility.observers(cell, now),
            })
        return out

    def cell_center(self, cell: Cell) -> Tuple[float, float]:
        return ((cell[0] + 0.5) * self.cell_m,
                (cell[1] + 0.5) * self.cell_m)

    def frontier_cells(self) -> List[Cell]:
        frontier: Set[Cell] = set()
        for cx, cy in self.free_cells:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cell = (cx + dx, cy + dy)
                if cell not in self.free_cells and cell not in self.wall_cells:
                    frontier.add(cell)
        return sorted(frontier)

    def mapping_waypoints(self, start_x: float, start_y: float,
                          max_points: int = 6,
                          now: Optional[float] = None) -> List[Tuple[float, float]]:
        """Generate navigation waypoints for an assigned mapping drone.

        Known-free frontier cells (adjacent to mapped free space) are visited
        nearest-first with a greedy tour.  When no frontier exists yet, a
        deterministic local ring sweep around the start cell is returned.
        """
        max_points = max(1, int(max_points))
        start_cell = self._cell(start_x, start_y)
        frontier = [c for c in self.frontier_cells() if c != start_cell]
        waypoints: List[Tuple[float, float]] = []
        if frontier:
            remaining = set(frontier)
            cur = (float(start_x), float(start_y))
            while remaining and len(waypoints) < max_points:
                best = min(remaining, key=lambda c: (
                    math.hypot(self.cell_center(c)[0] - cur[0],
                               self.cell_center(c)[1] - cur[1]),
                    c))
                remaining.remove(best)
                center = self.cell_center(best)
                waypoints.append((round(center[0], 3), round(center[1], 3)))
                cur = center
            return waypoints
        radius = 1
        seen: Set[Cell] = {start_cell}
        while len(waypoints) < max_points and radius <= max_points * 2 + 2:
            ring: List[Cell] = []
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if max(abs(dx), abs(dy)) != radius:
                        continue
                    cell = (start_cell[0] + dx, start_cell[1] + dy)
                    if cell in self.wall_cells or cell in seen:
                        continue
                    ring.append(cell)
            ring.sort(key=lambda c: (
                math.atan2(c[1] - start_cell[1], c[0] - start_cell[0]),
                c))
            for cell in ring:
                if len(waypoints) >= max_points:
                    break
                seen.add(cell)
                center = self.cell_center(cell)
                waypoints.append((round(center[0], 3), round(center[1], 3)))
            radius += 1
        return waypoints

    def summary(self, now: Optional[float] = None) -> dict:
        known = len(self.free_cells) + len(self.wall_cells)
        out = {
            "known_cells": known,
            "free_cells": len(self.free_cells),
            "wall_cells": len(self.wall_cells),
            "known_area_m2": round(known * self.cell_m * self.cell_m, 2),
            "drones_mapped": len(self._pose),
            "cell_m": self.cell_m,
        }
        out.update(self.visibility_summary(now))
        return out

    def snapshot(self) -> List[dict]:
        """Compact cell list for HUD/API consumers."""
        return ([{"x": c[0] * self.cell_m, "y": c[1] * self.cell_m,
                  "kind": "free"} for c in sorted(self.free_cells)] +
                [{"x": c[0] * self.cell_m, "y": c[1] * self.cell_m,
                  "kind": "wall"} for c in sorted(self.wall_cells)])

    # -------------------------------------------------- CSI presence overlay
    def csi_overlay(self, localization: Optional[dict] = None) -> dict:
        """Coarse CSI presence overlay without inventing target coordinates.

        Zones come from Wi-Fi CSI links; when the receiver drone has a mapped
        pose the anchor is that receiver's pose (not the person's position),
        so the UI can highlight the affected coverage zone while staying
        explicitly non-metric.
        """
        loc = localization if isinstance(localization, dict) else {}
        active = list(loc.get("active_zones", []) or [])
        human = list(loc.get("human_zones", []) or [])
        interference = list(loc.get("interference_zones", []) or [])
        anchors: List[dict] = []
        for entry in loc.get("zones", []) or []:
            if not isinstance(entry, dict):
                continue
            cls = str(entry.get("classification", "none"))
            if not entry.get("motion") and cls not in ("human", "interference"):
                continue
            try:
                rx_id = int(entry.get("rx_id"))
            except (TypeError, ValueError):
                rx_id = None
            item = {
                "zone": str(entry.get("zone", "")),
                "rx_id": rx_id,
                "path": entry.get("path", "direct"),
                "classification": cls,
                "confidence": round(float(entry.get("confidence", 0.0)), 3),
                "score": round(float(entry.get("score", 0.0)), 4),
                "peak_hz": round(float(entry.get("peak_hz", 0.0)), 2),
            }
            pose = self._pose.get(rx_id) if rx_id is not None else None
            if pose is not None:
                item["anchor"] = {
                    "x": round(float(pose[0]), 3),
                    "y": round(float(pose[1]), 3),
                    "source": "receiver_pose",
                }
            anchors.append(item)
        return {
            "metric": False,
            "coordinates": "receiver_pose_anchor_only",
            "active": bool(active),
            "active_zones": active,
            "human_zones": human,
            "interference_zones": interference,
            "hypothesis": loc.get("hypothesis", "none"),
            "confidence": round(float(loc.get("confidence", 0.0)), 3),
            "anchors": anchors,
            "note": ("CSI presence anchored at receiver drones; "
                     "does not claim person coordinates"),
        }

    # -------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return {
            "version": 1,
            "cell_m": self.cell_m,
            "max_range_m": self.max_range_m,
            "visibility_ttl_s": self.visibility.ttl_s,
            "free_cells": [[int(c[0]), int(c[1])] for c in sorted(self.free_cells)],
            "wall_cells": [[int(c[0]), int(c[1])] for c in sorted(self.wall_cells)],
            "poses": {str(int(k)): [round(v[0], 3), round(v[1], 3)]
                      for k, v in self._pose.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "OccupancyMap":
        omap = cls(cell_m=float(data.get("cell_m", 0.5)),
                   max_range_m=float(data.get("max_range_m", 4.0)),
                   visibility_ttl_s=float(data.get("visibility_ttl_s", 2.0)))
        omap.free_cells = {
            (int(c[0]), int(c[1])) for c in data.get("free_cells", [])
        }
        omap.wall_cells = {
            (int(c[0]), int(c[1])) for c in data.get("wall_cells", [])
        }
        for key, val in (data.get("poses") or {}).items():
            try:
                omap._pose[int(key)] = (float(val[0]), float(val[1]))
            except (TypeError, ValueError, IndexError):
                continue
        return omap

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1),
                       encoding="utf-8")
        tmp.replace(p)

    @classmethod
    def load(cls, path) -> Optional["OccupancyMap"]:
        p = Path(path)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict) or data.get("version") != 1:
            return None
        try:
            return cls.from_dict(data)
        except Exception:
            return None
