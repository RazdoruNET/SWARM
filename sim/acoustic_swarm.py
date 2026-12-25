"""Safe acoustic communication and echo-ranging model for SWARM drones.

This is a host/SITL safety model. It never controls motor thrust directly.
All hardware implementation must apply a strict ± noise-margin throttle guard.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional


ACOUSTIC_PATTERN_TYPES = {
    "ACK": (120.0, 80.0),
    "TARGET_FOUND": (220.0, 90.0),
    "LINK_LOST": (150.0, 140.0),
    "MOTHERSHIP_OFFLINE": (180.0, 160.0),
    "LOW_BATTERY": (110.0, 240.0),
    "ESTOP": (260.0, 500.0),
    "ECHO_PING": (240.0, 25.0),
}


@dataclass(frozen=True)
class AcousticPattern:
    name: str
    tone_hz: float
    duration_ms: float
    throttle_delta_limit: float = 0.0
    only_armed_safe: bool = True


@dataclass
class EchoPing:
    emitted_s: float
    frequency_hz: float = 240.0
    duration_ms: float = 25.0
    sequence: int = 0


@dataclass
class EchoReturn:
    distance_m: Optional[float]
    confidence: float
    echo_delay_ms: Optional[float]


def pattern_for(name: str) -> AcousticPattern:
    if name not in ACOUSTIC_PATTERN_TYPES:
        raise ValueError(f"unknown acoustic pattern: {name}")
    tone_hz, duration_ms = ACOUSTIC_PATTERN_TYPES[name]
    return AcousticPattern(
        name=name,
        tone_hz=tone_hz,
        duration_ms=duration_ms,
        throttle_delta_limit=0.0,
        only_armed_safe=name != "ESTOP",
    )


def safe_motor_limit(base_throttle: float, delta_limit: float,
                     pulse_throttle: float) -> float:
    """Limit any diagnostic motor pulse to a small signed throttle budget."""
    lo = max(0.0, base_throttle - abs(delta_limit))
    hi = min(1000.0, base_throttle + abs(delta_limit))
    return max(lo, min(hi, pulse_throttle))


class AcousticEchoLocator:
    """Simple time-of-flight acoustic locator.

    Assumes a calibrated emitter/receiver pair and 343 m/s speed of sound.
    The result is advisory and must not drive flight-control commands.
    """
    speed_of_sound_mps = 343.0

    def __init__(self, background_noise_db: float = 35.0,
                 snr_required_db: float = 12.0) -> None:
        self.background_noise_db = float(background_noise_db)
        self.snr_required_db = float(snr_required_db)

    def distance_from_delay_ms(self, delay_ms: float) -> float:
        return self.speed_of_sound_mps * (float(delay_ms) / 1000.0) / 2.0

    def localize(self, echoes_ms: Iterable[float],
                 snr_db: Iterable[float]) -> EchoReturn:
        delays = list(echoes_ms)
        snrs = list(snr_db)
        if not delays or len(delays) != len(snrs):
            return EchoReturn(None, 0.0, None)
        samples = [(d, s) for d, s in zip(delays, snrs)
                   if s >= self.background_noise_db + self.snr_required_db]
        if not samples:
            return EchoReturn(None, 0.0, None)
        d = sum(x[0] for x in samples) / len(samples)
        s = sum(x[1] for x in samples) / len(samples)
        confidence = max(0.0, min(1.0,
                                  (s - self.background_noise_db - 12.0) / 28.0))
        return EchoReturn(
            distance_m=self.distance_from_delay_ms(d),
            confidence=confidence,
            echo_delay_ms=d,
        )
