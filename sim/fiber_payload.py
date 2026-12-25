"""Fiber-payload tracking model shared by SITL and host-side tools.

The module models two hardware profiles:
* budget: ESP32-S3-CAM + OV9281 mono/global-shutter camera
* high_end: ESP32-S3 relay + K230 AI vision + optional InGaAs photodiode
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional


@dataclass(frozen=True)
class FiberPayloadProfile:
    name: str
    camera: str
    ir_sensor: str
    processor: str
    camera_width: int
    camera_height: int
    camera_fps: int
    ir_range_nm: tuple
    mass_g: int
    estimated_cost_rub: tuple


BUDGET_PROFILE = FiberPayloadProfile(
    name="budget",
    camera="OV9281 mono global shutter",
    ir_sensor="850 nm Si photodiode + TIA",
    processor="ESP32-S3-CAM",
    camera_width=160,
    camera_height=120,
    camera_fps=120,
    ir_range_nm=(850, 940),
    mass_g=90,
    estimated_cost_rub=(5000, 12000),
)

HIGH_END_PROFILE = FiberPayloadProfile(
    name="high_end",
    camera="OV9281/mono line camera",
    ir_sensor="InGaAs photodiode/APD 1300-1550 nm",
    processor="CanMV K230",
    camera_width=640,
    camera_height=480,
    camera_fps=60,
    ir_range_nm=(1300, 1550),
    mass_g=220,
    estimated_cost_rub=(25000, 60000),
)


@dataclass
class FiberObservation:
    line_px: Optional[float] = None
    line_angle_deg: float = 0.0
    ir_power_db: float = -100.0
    tension_n: float = 0.0
    timestamp_s: float = 0.0


@dataclass
class FiberTrack:
    valid: bool = False
    confidence: float = 0.0
    offset_cm: float = 0.0
    angle_deg: float = 0.0
    range_mm: int = 0
    tension_ok: bool = True
    clamp_allowed: bool = False


class FiberPayloadTracker:
    def __init__(self, profile: FiberPayloadProfile,
                 max_tension_n: float = 8.0,
                 confidence_min: float = 0.70) -> None:
        self.profile = profile
        self.max_tension_n = float(max_tension_n)
        self.confidence_min = float(confidence_min)
        self.last_observations: list[FiberObservation] = []
        self.paired = False

    def pair(self) -> bool:
        self.paired = True
        return True

    def update(self, observations: Iterable[FiberObservation]) -> FiberTrack:
        samples = [x for x in observations if x.timestamp_s >= 0.0]
        if not samples:
            return FiberTrack(valid=False, tension_ok=True)
        self.last_observations = samples[-8:]

        line_samples = [x.line_px for x in samples if x.line_px is not None]
        ir_samples = [x.ir_power_db for x in samples]
        tension = max((x.tension_n for x in samples), default=0.0)
        if not line_samples or max(ir_samples) < -70.0:
            return FiberTrack(
                valid=False,
                tension_ok=tension <= self.max_tension_n,
                clamp_allowed=False,
            )

        center = 0.5 * self.profile.camera_width
        mean_line = sum(line_samples) / len(line_samples)
        spread = math.sqrt(
            sum((v - mean_line) ** 2 for v in line_samples) /
            max(1, len(line_samples))
        )
        offset_px = mean_line - center
        offset_cm = 100.0 * offset_px / max(1.0, float(self.profile.camera_width))

        ir_conf = max(0.0, min(1.0, (max(ir_samples) + 80.0) / 30.0))
        line_conf = max(0.0, min(1.0, 1.0 - spread /
                                max(1.0, 0.08 * float(self.profile.camera_width))))
        tension_ok = tension <= self.max_tension_n
        confidence = 0.55 * line_conf + 0.45 * ir_conf
        valid = confidence >= self.confidence_min and line_conf > 0.45

        mean_angle = sum(x.line_angle_deg for x in samples) / len(samples)
        return FiberTrack(
            valid=valid,
            confidence=confidence,
            offset_cm=offset_cm,
            angle_deg=mean_angle,
            range_mm=800 if valid else 0,
            tension_ok=tension_ok,
            clamp_allowed=valid and tension_ok,
        )
