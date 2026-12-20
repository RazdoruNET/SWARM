"""STL-derived frame model for the ducted 180 mm quadrotor.

The four STL files in ``3d_models/`` are the actual printed frame parts:

* ``1.stl`` - upper ducted frame shell (180 x 180 x 24 mm, four 85 mm ducts);
* ``2.stl`` - duct/guard layer (20 mm tall, same 180 mm footprint);
* ``3.stl`` - lower camera / battery plate (154 x 134 x 9.5 mm);
* ``4.stl`` - upper camera / electronics mount (154 x 134 x 16 mm).

The simulator keeps the same outer dimensions, duct positions/radii, height,
and mass distribution (surface-shell inertia of the printed parts plus the
motors/battery/electronics) so the rigid-body dynamics match the real frame
instead of the old generic 60 mm-arm quad.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

STL_DIR = Path(__file__).resolve().parent.parent / "3d_models"
STL_FILES = ("1.stl", "2.stl", "3.stl", "4.stl")
# Printed parts are stacked along the drone +Z (up) axis.  STL axes are
# X=right/forward, Y=vertical (print bed), Z=second horizontal axis.
_STL_Z_OFFSETS_MM = {"1.stl": 0.0, "2.stl": 0.0, "3.stl": 0.0,
                     "4.stl": -97.0}  # 4.stl print y=121..137 -> 24..40 mm
BASE_MASS_KG = 0.42
PRINTED_MASS_KG = 0.095
MOTOR_MASS_KG = 0.018
BATTERY_MASS_KG = 0.085


@dataclass(frozen=True)
class FrameGeometry:
    outer_size_m: Tuple[float, float]
    height_m: float
    duct_radius_m: float
    duct_height_m: float
    motor_offset_x_m: float
    motor_offset_y_m: float
    central_half_extents_m: Tuple[float, float, float]
    inertia_diag_kg_m2: Tuple[float, float, float]
    stl_areas_cm2: Tuple[float, ...]


def load_stl_triangles(path: Path) -> np.ndarray:
    """Read a binary STL as an (N, 3, 3) array in millimetres."""
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"{path} is not a binary STL")
    count = struct.unpack("<I", data[80:84])[0]
    expected = 84 + 50 * count
    if len(data) < expected:
        raise ValueError(f"{path}: truncated STL")
    rec = np.frombuffer(data[84:84 + 50 * count], dtype=np.dtype(
        [("n", "<3f4"), ("v", "<9f4"), ("attr", "<u2")]))
    return rec["v"].reshape(-1, 3, 3).astype(np.float64)


def _surface_stats(tris_m: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Area, area centroid, and second moment integral of a triangle shell."""
    a, b, c = tris_m[:, 0], tris_m[:, 1], tris_m[:, 2]
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    total_a = float(area.sum())
    if total_a <= 0.0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    centroid = ((a + b + c) / 3.0 * area[:, None]).sum(axis=0) / total_a
    moment = np.zeros((3, 3), dtype=np.float64)
    for tri, ar in zip(tris_m, area):
        s = tri.sum(axis=0)
        moment += (ar / 12.0) * (tri.T @ tri + np.outer(s, s))
    return total_a, centroid, moment


def _mesh_inertia(tris_m: np.ndarray, mass_kg: float
                  ) -> Tuple[np.ndarray, float, np.ndarray]:
    area, centroid, moment = _surface_stats(tris_m)
    if area <= 0.0:
        return np.zeros((3, 3)), 0.0, np.zeros(3)
    c_c = moment - area * np.outer(centroid, centroid)
    inertia = (np.trace(c_c) * np.eye(3) - c_c) * (mass_kg / area)
    return inertia, area, centroid


def _derive_geometry() -> FrameGeometry:
    tri_m: Dict[str, np.ndarray] = {}
    areas: Dict[str, float] = {}
    stats: Dict[str, Tuple[float, np.ndarray, np.ndarray]] = {}
    for name in STL_FILES:
        mm = load_stl_triangles(STL_DIR / name)
        # Map STL (x, y_print, z) -> body (x, y, z_up), convert to metres and
        # apply the vertical stack offset.
        mapped = np.stack([mm[..., 0], mm[..., 2],
                           mm[..., 1] + _STL_Z_OFFSETS_MM[name]],
                          axis=-1) / 1000.0
        tri_m[name] = mapped
        _, area, centroid = _mesh_inertia(mapped, 1.0)
        stats[name] = (area, centroid, mapped)
        areas[name] = area

    frame = tri_m["1.stl"]
    all_pts = frame.reshape(-1, 3)
    width = float(all_pts[:, 0].max() - all_pts[:, 0].min())
    depth = float(all_pts[:, 1].max() - all_pts[:, 1].min())
    height = float(all_pts[:, 2].max() - all_pts[:, 2].min())

    # Duct centres/radius from the four quadrant extents of the duct layer.
    duct = tri_m["2.stl"].reshape(-1, 3)
    x, y = duct[:, 0], duct[:, 1]
    cx_list, cy_list, rad_list = [], [], []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            mask = (x * sx > 0.0) & (y * sy > 0.0)
            if not np.any(mask):
                continue
            xr, yr = x[mask], y[mask]
            cx = 0.5 * (xr.min() + xr.max())
            cy = 0.5 * (yr.min() + yr.max())
            rx = 0.5 * (xr.max() - xr.min())
            ry = 0.5 * (yr.max() - yr.min())
            cx_list.append(abs(cx))
            cy_list.append(abs(cy))
            rad_list.append(0.5 * (rx + ry))
    offset_x = float(np.mean(cx_list))
    offset_y = float(np.mean(cy_list))
    duct_radius = float(np.mean(rad_list))
    duct_height = height

    # Total inertia: printed shell parts + motors at duct centres + battery
    # low in the frame + remaining electronics near the geometric centre.
    total_area = sum(areas.values())
    inertia = np.zeros((3, 3), dtype=np.float64)
    total_mass = 0.0
    for name in STL_FILES:
        area, centroid, mapped = stats[name]
        mass = PRINTED_MASS_KG * area / total_area
        mesh_i, _, _ = _mesh_inertia(mapped, mass)
        inertia += mesh_i
        total_mass += mass
        # Shift from each part centroid to the common frame centroid is tiny
        # for the printed shell (all concentrated around the centre).
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            p = np.array([sx * offset_x, sy * offset_y, 0.0])
            inertia += MOTOR_MASS_KG * ((p @ p) * np.eye(3) - np.outer(p, p))
            total_mass += MOTOR_MASS_KG
    battery_p = np.array([0.0, 0.0, -0.012])
    inertia += BATTERY_MASS_KG * ((battery_p @ battery_p) * np.eye(3)
                                  - np.outer(battery_p, battery_p))
    total_mass += BATTERY_MASS_KG
    rest = max(0.0, BASE_MASS_KG - total_mass)
    electronics_p = np.array([0.0, 0.0, 0.006])
    inertia += rest * ((electronics_p @ electronics_p) * np.eye(3)
                       - np.outer(electronics_p, electronics_p))

    central = 0.5 * (tri_m["4.stl"].reshape(-1, 3))
    cen_abs = np.abs(central)
    # The outer cross arms dominate the bounding box; central bay is the
    # region near the origin of the upper mount plate.
    center_pts = central[(cen_abs[:, 0] < 0.040) & (cen_abs[:, 1] < 0.041)]
    if len(center_pts):
        half_x = float(np.abs(center_pts[:, 0]).max())
        half_y = float(np.abs(center_pts[:, 1]).max())
    else:
        half_x, half_y = 0.037, 0.040
    half_z = 0.020  # 40 mm total stack including the top camera mount
    return FrameGeometry(
        outer_size_m=(width, depth),
        height_m=height,
        duct_radius_m=duct_radius,
        duct_height_m=duct_height,
        motor_offset_x_m=offset_x,
        motor_offset_y_m=offset_y,
        central_half_extents_m=(half_x, half_y, half_z),
        inertia_diag_kg_m2=(float(inertia[0, 0]), float(inertia[1, 1]),
                            float(inertia[2, 2])),
        stl_areas_cm2=tuple(areas[n] * 1e4 for n in STL_FILES),
    )


FRAME = _derive_geometry()


def frame_inertia_diagonal(mass_kg: float) -> Tuple[float, float, float]:
    """Rigid-body inertia for the frame at the requested all-up mass.

    Extra payload mass is assumed mounted near the centre of gravity (battery
    bay) and therefore mostly scales mass/gravity, not rotational inertia.
    """
    extra = max(0.0, float(mass_kg) - BASE_MASS_KG)
    base = FRAME.inertia_diag_kg_m2
    # Small residual inertia of a centred payload stack (35 mm radius).
    add = extra * (0.035 ** 2) * 0.5
    return (base[0] + add, base[1] + add, base[2] + add * 1.8)
