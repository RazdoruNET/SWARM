"""Deterministic outdoor weather for training episodes.

Indoor scenes are always calm; outdoor / open parking scenes get a seeded
weather state (clear, breeze, gusty, rain, storm).  The wind field is a
smooth deterministic function of time so episodes and candidate evaluations
with the same seed are directly comparable, while rotating generation seeds
expose the policy to the full weather range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

from maze_builder import INDOOR_SCENES, OUTDOOR_SCENES


def is_outdoor_scene(scene: str) -> bool:
    name = str(scene or "").lower()
    if name.startswith("labyrinth"):
        return False
    if name in INDOOR_SCENES:
        return False
    return name in OUTDOOR_SCENES or name in ("outdoor", "parking", "random")


@dataclass(frozen=True)
class WeatherState:
    name: str
    mean_wind_mps: Tuple[float, float, float]
    gust_mps: float
    rain_mm_h: float
    fog_visibility_m: float
    seed: int

    def wind_at(self, t: float) -> Tuple[float, float, float]:
        """Smooth base wind + multi-frequency gusts (m/s, world frame)."""
        base = self.mean_wind_mps
        if self.gust_mps <= 0.0 and all(abs(v) < 1e-9 for v in base):
            return (0.0, 0.0, 0.0)
        ph1 = (self.seed * 0.731) % (2.0 * math.pi)
        ph2 = (self.seed * 1.913) % (2.0 * math.pi)
        ph3 = (self.seed * 2.771) % (2.0 * math.pi)
        g = self.gust_mps
        gx = g * (0.55 * math.sin(0.37 * t + ph1)
                  + 0.30 * math.sin(1.13 * t + ph2)
                  + 0.15 * math.sin(2.41 * t + ph3))
        gy = g * (0.50 * math.sin(0.29 * t + ph2)
                  + 0.35 * math.sin(0.97 * t + ph3)
                  + 0.15 * math.sin(2.17 * t + ph1))
        gz = 0.45 * g * (0.60 * math.sin(0.53 * t + ph3)
                         + 0.40 * math.sin(1.71 * t + ph1))
        return (base[0] + gx, base[1] + gy, base[2] + gz)

    def tof_noise_scale(self) -> float:
        return 1.0 + 2.2 * min(1.0, self.rain_mm_h / 12.0) + 0.35 * min(
            1.0, self.gust_mps / 4.0)

    def visual_range_factor(self) -> float:
        rain_pen = max(0.35, 1.0 - 0.025 * min(25.0, self.rain_mm_h))
        fog_pen = min(1.0, max(0.25, self.fog_visibility_m / 300.0))
        return rain_pen * fog_pen

    def acoustic_range_factor(self) -> float:
        rain_pen = max(0.35, 1.0 - 0.03 * min(25.0, self.rain_mm_h))
        wind_pen = max(0.45, 1.0 - 0.06 * min(12.0, self.gust_mps))
        return rain_pen * wind_pen

    def thrust_factor(self) -> float:
        # Wet props/airframe lose a few percent of thrust; storm air density
        # slightly helps, rain droplets dominate.
        return max(0.88, 1.0 - 0.006 * min(25.0, self.rain_mm_h))

    def describe(self) -> str:
        if self.name == "calm":
            return "calm"
        return (f"{self.name} wind={math.hypot(*self.mean_wind_mps[:2]):.1f}m/s "
                f"gust={self.gust_mps:.1f} rain={self.rain_mm_h:.0f}mm/h")


CALM = WeatherState("calm", (0.0, 0.0, 0.0), 0.0, 0.0, 1000.0, 0)
_PRESETS = (
    # name, mean wind (x,y), gust, rain, fog visibility
    ("clear", (0.6, 0.2, 0.0), 0.5, 0.0, 500.0),
    ("breeze", (1.8, 0.7, 0.0), 1.2, 0.0, 450.0),
    ("strong_wind", (3.8, 1.5, 0.0), 2.4, 0.0, 400.0),
    ("gusty", (2.4, -1.0, 0.0), 3.8, 0.0, 350.0),
    ("rain", (2.8, 1.2, 0.0), 1.6, 7.0, 220.0),
    ("storm", (6.2, 2.4, 0.0), 4.8, 18.0, 120.0),
)


def weather_for_scene(scene: str, seed: int) -> WeatherState:
    """Return a deterministic weather state for a scene and episode seed."""
    if not is_outdoor_scene(scene):
        return CALM
    idx = int(seed) % len(_PRESETS)
    name, mean_xy, gust, rain, visibility = _PRESETS[idx]
    return WeatherState(
        name=name,
        mean_wind_mps=(mean_xy[0], mean_xy[1], 0.0),
        gust_mps=float(gust),
        rain_mm_h=float(rain),
        fog_visibility_m=float(visibility),
        seed=int(seed) * 17 + 3,
    )
