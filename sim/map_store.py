"""Persistence for the optional pre-deployment floor map.

The map is built once during installation/setup by the mapping sortie and then
reused by later sorties so the swarm already knows corridors, walls and
sector assignment when a real task starts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

MAP_FORMAT_VERSION = 1
Cell = Tuple[int, int]


def default_map_path(models_dir: Path, maze_name: str, seed: int) -> Path:
    return Path(models_dir) / "maps" / f"{maze_name}_{int(seed)}.json"


def _cell_list(cells: Iterable[Cell]) -> List[List[int]]:
    return [[int(c[0]), int(c[1])] for c in sorted(set(cells))]


def _parse_cells(raw) -> Set[Cell]:
    out: Set[Cell] = set()
    for item in raw or []:
        try:
            out.add((int(item[0]), int(item[1])))
        except (TypeError, ValueError, IndexError):
            continue
    return out


def save_map(path, *, maze_name: str, seed: int, rows: int, cols: int,
             cell_size: float, cells: Iterable[Cell],
             sectors: Optional[Dict[int, Iterable[Cell]]] = None,
             extra: Optional[Dict[str, Any]] = None) -> None:
    payload: Dict[str, Any] = {
        "version": MAP_FORMAT_VERSION,
        "maze": str(maze_name),
        "seed": int(seed),
        "rows": int(rows),
        "cols": int(cols),
        "cell_size": float(cell_size),
        "cells": _cell_list(cells),
        "sectors": {
            str(int(k)): _cell_list(v) for k, v in (sectors or {}).items()
        },
    }
    if extra:
        payload.update(extra)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    tmp.replace(p)


def load_map(path) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("version") != MAP_FORMAT_VERSION:
        return None
    sectors: Dict[int, List[Cell]] = {}
    for key, cells in (data.get("sectors") or {}).items():
        try:
            sectors[int(key)] = sorted(_parse_cells(cells))
        except (TypeError, ValueError):
            continue
    return {
        **data,
        "cells": sorted(_parse_cells(data.get("cells"))),
        "sectors": sectors,
    }
