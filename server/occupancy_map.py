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
from typing import Dict, List, Optional, Sequence, Set, Tuple

Cell = Tuple[int, int]
SWARM_TOF_NONE_VALUE = 0xFFFF

# Horizontal ToF channels: front, left, right, rear (down is index 0).
_TOF_CHANNELS = (1, 2, 3, 4)


class OccupancyMap:
    def __init__(self, cell_m: float = 0.5, max_range_m: float = 4.0,
                 min_hit_mm: int = 60, max_hit_mm: int = 4000) -> None:
        self.cell_m = float(cell_m)
        self.max_range_m = float(max_range_m)
        self.min_hit_mm = int(min_hit_mm)
        self.max_hit_mm = int(max_hit_mm)
        self.free_cells: Set[Cell] = set()
        self.wall_cells: Set[Cell] = set()
        self._pose: Dict[int, Tuple[float, float]] = {}
        self._last_t: Dict[int, float] = {}

    def reset(self) -> None:
        self.free_cells.clear()
        self.wall_cells.clear()
        self._pose.clear()
        self._last_t.clear()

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
            self._mark_ray(x, y, dx, dy, dist, hit)

    def _mark_ray(self, x0: float, y0: float, dx: float, dy: float,
                  dist: float, hit: bool) -> None:
        steps = max(1, int(math.ceil(dist / (self.cell_m * 0.5))))
        last_cell = self._cell(x0, y0)
        for i in range(1, steps + 1):
            t = dist * i / steps
            cell = self._cell(x0 + dx * t, y0 + dy * t)
            if cell == last_cell:
                continue
            if hit and i == steps:
                self.wall_cells.add(cell)
                self.free_cells.discard(cell)
            else:
                # Free evidence along a ray supersedes a stale wall mark.
                self.free_cells.add(cell)
                self.wall_cells.discard(cell)
            last_cell = cell

    def summary(self) -> dict:
        known = len(self.free_cells) + len(self.wall_cells)
        return {
            "known_cells": known,
            "free_cells": len(self.free_cells),
            "wall_cells": len(self.wall_cells),
            "known_area_m2": round(known * self.cell_m * self.cell_m, 2),
            "drones_mapped": len(self._pose),
            "cell_m": self.cell_m,
        }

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
            "free_cells": [[int(c[0]), int(c[1])] for c in sorted(self.free_cells)],
            "wall_cells": [[int(c[0]), int(c[1])] for c in sorted(self.wall_cells)],
            "poses": {str(int(k)): [round(v[0], 3), round(v[1], 3)]
                      for k, v in self._pose.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "OccupancyMap":
        omap = cls(cell_m=float(data.get("cell_m", 0.5)),
                   max_range_m=float(data.get("max_range_m", 4.0)))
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
