"""Detailed simulation of the SWARM magnetic-inductive UAV detectors.

The module mirrors the three detector firmwares one-to-one:

* ``onboard``   - firmware/onboard (gradiometer on a drone carrier):
  16 kHz, FFT 512 / hop 128, RPM-informed harmonic excision (1..12 harmonics,
  +/-2 %, >=4 bins) with neighbour interpolation, blind spectral whitening
  when RPM telemetry is absent, 2-window confirmation / 4-window release,
  ``TARGET_LOCK`` flags.
* ``perimeter`` - firmware/perimeter (stationary post, PCM1808 24-bit):
  16 kHz, real FFT 4096 / hop 1024, non-coherent spectrum averaging
  (alpha = 0.25), 3-window confirmation / 6-window release.
* ``mag``       - firmware/mag (standalone legacy detector): FFT 2048 /
  hop 512, 3-window confirmation / 5-window release.

It also implements the analogue/inductive signal model (own motor harmonics,
foreign drone motor tones with their harmonics, 1/r falloff, ADC clipping,
broadband noise) and multi-post Perimeter fusion by frequency association and
amplitude-derived ranges (trilateration).
"""

from __future__ import annotations

import math
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_SHARED = Path(__file__).resolve().parent.parent / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from protocol import (  # noqa: E402
    SWARM_MAG_DETECT_TREND_APPROACHING,
    SWARM_MAG_DETECT_TREND_RECEDING,
    SWARM_MAG_DETECT_TREND_STABLE,
    SWARM_MAG_DETECT_TREND_UNKNOWN,
    SWARM_MAG_FLAG_ALERT,
    SWARM_MAG_FLAG_DIFF_MODE,
    SWARM_MAG_FLAG_HARMONIC,
    SWARM_MAG_FLAG_PPS_SYNC,
    SWARM_MAG_FLAG_RPM_CANCELLED,
    SWARM_MAG_FLAG_SATURATED,
    SWARM_MAG_FLAG_TARGET_LOCK,
    SWARM_MAG_FLAG_TRACK_VALID,
)

MAG_SAMPLE_RATE_HZ = 16000.0
MAG_FREQ_MIN_HZ = 400.0
MAG_FREQ_MAX_HZ = 4000.0


# --------------------------------------------------------------------------
#  Firmware-matching DSP / tracker configuration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class MagDetectorConfig:
    variant: str
    fft_n: int
    hop: int
    quantized_window: bool
    full_scale: float
    confirm_windows: int
    release_windows: int
    track_min_tol_hz: float
    track_tol_frac: float
    alert_min_conf: float
    trend_ema: float
    trend_ref: float
    trend_threshold_db: float
    harmonic_min_snr_db: float
    miss_decay: float
    threshold_db: float = 12.0
    use_baseline: bool = False
    use_rpm_mask: bool = False
    use_avg: bool = False
    avg_alpha: float = 0.25
    sat_low_rail: bool = False
    rpm_mask_tol_frac: float = 0.02
    rpm_mask_min_bins: int = 4
    rpm_max_harmonics: int = 12
    blind_baseline_alpha: float = 0.02
    blind_warmup_windows: int = 40
    trend_mode: str = "ema"


CONFIGS: Dict[str, MagDetectorConfig] = {
    "onboard": MagDetectorConfig(
        variant="onboard", fft_n=512, hop=128, quantized_window=True,
        full_scale=2048.0, confirm_windows=2, release_windows=4,
        track_min_tol_hz=70.0, track_tol_frac=0.03, alert_min_conf=35.0,
        trend_ema=0.35, trend_ref=0.08, trend_threshold_db=1.5,
        harmonic_min_snr_db=9.0, miss_decay=0.15,
        use_baseline=True, use_rpm_mask=True, sat_low_rail=True),
    "perimeter": MagDetectorConfig(
        variant="perimeter", fft_n=4096, hop=1024, quantized_window=True,
        full_scale=8388608.0, confirm_windows=3, release_windows=6,
        track_min_tol_hz=35.0, track_tol_frac=0.03, alert_min_conf=35.0,
        trend_ema=0.25, trend_ref=0.05, trend_threshold_db=1.0,
        harmonic_min_snr_db=6.0, miss_decay=0.12,
        use_avg=True, avg_alpha=0.25),
    "mag": MagDetectorConfig(
        variant="mag", fft_n=2048, hop=512, quantized_window=False,
        full_scale=2048.0, confirm_windows=3, release_windows=5,
        track_min_tol_hz=40.0, track_tol_frac=0.035, alert_min_conf=35.0,
        trend_ema=0.30, trend_ref=0.06, trend_threshold_db=1.0,
        harmonic_min_snr_db=6.0, miss_decay=0.12, sat_low_rail=True),
}


@dataclass
class RpmState:
    valid: bool = False
    motors: Tuple[int, int, int, int] = (0, 0, 0, 0)
    pole_pairs: int = 7
    max_electrical_hz_x10: int = 0


def make_rpm_state(motor_commands: Sequence[float], *,
                   valid: bool = True, pole_pairs: int = 7) -> RpmState:
    """Build an OnboardRpmSnapshot from FC 0..1000 motor outputs.

    Mirrors firmware/fc -> TelemetryRpmPacket (motor = cmd*2, VALUE_IS_THROTTLE)
    and firmware/onboard conversion rpm = throttle * 25000 / 2000.
    """
    motors: List[int] = []
    for i in range(4):
        cmd = float(motor_commands[i]) if i < len(motor_commands) else 0.0
        throttle = int(max(0, min(2000, round(cmd * 2.0))))
        motors.append((throttle * 25000) // 2000)
    max_elec = 0
    if valid:
        for rpm in motors:
            max_elec = max(max_elec, (rpm // 60) * max(1, int(pole_pairs)))
    max_x10 = 0 if max_elec > 6553 else max_elec * 10
    return RpmState(valid=bool(valid), motors=tuple(motors),  # type: ignore
                    pole_pairs=int(pole_pairs),
                    max_electrical_hz_x10=int(max_x10))


@dataclass
class MagDetection:
    valid: bool = False
    freq_hz: float = 0.0
    snr_db: float = 0.0
    amp_db: float = 0.0
    noise_floor_db: float = 0.0
    peak_raw: int = 0
    harmonic: bool = False
    saturated: bool = False
    rpm_cancelled: bool = False
    rpm_hz_x10: int = 0


@dataclass
class MagTrackResult:
    alert: bool = False
    track_valid: bool = False
    trend: int = SWARM_MAG_DETECT_TREND_UNKNOWN
    confidence: int = 0
    freq_hz: float = 0.0
    snr_db: float = 0.0
    amp_db: float = 0.0
    noise_floor_db: float = 0.0
    peak_raw: int = 0
    harmonic: bool = False
    saturated: bool = False
    rpm_cancelled: bool = False
    rpm_hz_x10: int = 0
    matched: bool = False
    timestamp_ms: int = 0

    @property
    def flags(self) -> int:
        flags = SWARM_MAG_FLAG_DIFF_MODE
        if self.alert:
            flags |= SWARM_MAG_FLAG_ALERT | SWARM_MAG_FLAG_TARGET_LOCK
        if self.track_valid:
            flags |= SWARM_MAG_FLAG_TRACK_VALID
        if self.harmonic:
            flags |= SWARM_MAG_FLAG_HARMONIC
        if self.saturated:
            flags |= SWARM_MAG_FLAG_SATURATED
        if self.rpm_cancelled:
            flags |= SWARM_MAG_FLAG_RPM_CANCELLED
        return flags


def _blackman_harris(n: int) -> Tuple[np.ndarray, float]:
    i = np.arange(n, dtype=np.float64)
    p = 2.0 * math.pi * i / float(n - 1)
    w = (0.35875 - 0.48829 * np.cos(p) + 0.14128 * np.cos(2.0 * p)
         - 0.01168 * np.cos(3.0 * p))
    w_sum = float(np.sum(w))
    return w, w_sum


def _quantized_window(w: np.ndarray) -> np.ndarray:
    clamped = np.clip(w, 0.0, 1.0)
    q = np.round(clamped * 32767.0) / 32767.0
    return q


def _round_half_away_positive(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0 else int(math.ceil(x - 0.5))


class MagDetectorDsp:
    """Exact Python mirror of onboardDsp / perimeterDsp / magDsp."""

    def __init__(self, variant: str = "onboard") -> None:
        self.cfg = CONFIGS[variant]
        self.variant = variant
        self.fs = MAG_SAMPLE_RATE_HZ
        self.n = self.cfg.fft_n
        raw_w, w_sum = _blackman_harris(self.n)
        self.window_sum = w_sum
        self.window = (_quantized_window(raw_w) if self.cfg.quantized_window
                       else raw_w)
        self.bin_min = max(1, int(math.ceil(MAG_FREQ_MIN_HZ * self.n / self.fs)))
        self.bin_max = min(self.n // 2, int(math.floor(
            MAG_FREQ_MAX_HZ * self.n / self.fs)))
        self.band_bins = max(0, self.bin_max - self.bin_min + 1)
        self.baseline = np.zeros(self.band_bins, dtype=np.float64)
        self.baseline_init = False
        self.baseline_warmup = 0
        self.avg_power = np.zeros(self.band_bins, dtype=np.float64)
        self.avg_init = False

    def reset(self) -> None:
        self.baseline[:] = 0.0
        self.baseline_init = False
        self.baseline_warmup = 0
        self.avg_power[:] = 0.0
        self.avg_init = False

    # ------------------------------------------------------------- analyze
    def analyze(self, samples: Sequence[float],
                rpm: Optional[RpmState] = None) -> MagDetection:
        out = MagDetection()
        cfg = self.cfg
        n = self.n
        arr = np.asarray(samples, dtype=np.float64)
        if arr.size < n or self.band_bins <= 0:
            return out
        scan = min(int(arr.size), n)
        raw = arr[:scan]

        sat_count = 0
        if cfg.sat_low_rail:
            sat_count = int(np.count_nonzero((raw <= 4.0) | (raw >= 4091.0)))
        else:
            thr = int(cfg.full_scale * 0.98)
            sat_count = int(np.count_nonzero((raw >= thr) | (raw <= -thr)))
        dc = float(np.mean(raw))
        x = (arr[:n] - dc) * self.window[:n]
        spec = np.fft.rfft(x, n=n)
        power = (spec.real * spec.real + spec.imag * spec.imag)
        p = power[self.bin_min:self.bin_max + 1].astype(np.float64, copy=True)
        nb = self.band_bins

        rpm_valid = bool(rpm is not None and rpm.valid)
        rpm_motors = rpm.motors if rpm_valid and rpm is not None else (0, 0, 0, 0)
        pole_pairs = (rpm.pole_pairs if rpm is not None and rpm.pole_pairs > 0
                      else 7)
        rpm_active = any(int(m) > 0 for m in rpm_motors)

        masked = np.zeros(nb, dtype=bool)
        rpm_mask = False
        if cfg.use_rpm_mask and rpm_valid:
            for m in rpm_motors:
                mm = int(m)
                if mm <= 0:
                    continue
                elec_hz = (mm / 60.0) * float(pole_pairs)
                for h in range(1, cfg.rpm_max_harmonics + 1):
                    f = elec_hz * float(h)
                    if f < MAG_FREQ_MIN_HZ or f > MAG_FREQ_MAX_HZ:
                        continue
                    center = (_round_half_away_positive(f * n / self.fs)
                              - self.bin_min)
                    half = int(math.ceil(cfg.rpm_mask_tol_frac * f * n / self.fs))
                    if half < cfg.rpm_mask_min_bins:
                        half = cfg.rpm_mask_min_bins
                    lo = max(0, center - half)
                    hi = min(nb - 1, center + half)
                    if lo > hi:
                        continue
                    masked[lo:hi + 1] = True
                    rpm_mask = True

        if cfg.use_baseline:
            alpha = cfg.blind_baseline_alpha
            if not self.baseline_init:
                self.baseline[:] = p
                orig = p.copy()
                work = p.copy()
                self.baseline_init = True
                self.baseline_warmup = 0
            else:
                orig = p.copy()
                base = self.baseline
                warmup = (not rpm_active) and (
                    self.baseline_warmup < cfg.blind_warmup_windows)
                if rpm_active:
                    work = p.copy()
                    self.baseline = (1.0 - alpha) * base + alpha * p
                elif warmup:
                    work = np.ones(nb, dtype=np.float64)
                    self.baseline = (1.0 - alpha) * base + alpha * p
                else:
                    ratio = p / (base + 1e-12)
                    work = ratio.copy()
                    learn = ratio < 1.5
                    self.baseline = np.where(
                        learn, (1.0 - alpha) * base + alpha * p, base)
                if (not rpm_active) and self.baseline_warmup < 60000:
                    self.baseline_warmup += 1
        elif cfg.use_avg:
            orig = p.copy()
            if not self.avg_init:
                self.avg_power[:] = p
                self.avg_init = True
            else:
                self.avg_power = (cfg.avg_alpha * p
                                  + (1.0 - cfg.avg_alpha) * self.avg_power)
            work = self.avg_power.copy()
        else:
            orig = p.copy()
            work = p.copy()

        if rpm_mask:
            i = 0
            while i < nb:
                if not masked[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < nb and masked[j + 1]:
                    j += 1
                fill = 1.0
                have_l = i > 0
                have_r = j + 1 < nb
                if have_l and have_r:
                    fill = 0.5 * (work[i - 1] + work[j + 1])
                elif have_l:
                    fill = work[i - 1]
                elif have_r:
                    fill = work[j + 1]
                work[i:j + 1] = fill
                i = j + 1

        # Peak and median CFAR.
        peak_idx = int(np.argmax(work))
        peak_ratio = float(work[peak_idx])
        if peak_ratio <= 0.0:
            return out
        noise_sorted = np.sort(work)
        if nb & 1:
            noise_ratio = float(noise_sorted[nb // 2])
        else:
            noise_ratio = 0.5 * float(noise_sorted[nb // 2] +
                                      noise_sorted[nb // 2 - 1])

        if cfg.use_baseline:
            if noise_ratio < 1e-12:
                noise_ratio = 1e-12
            peak_power = float(orig[peak_idx])
            if peak_power < 1e-12:
                peak_power = 1e-12
        elif cfg.use_avg:
            if noise_ratio < 1e-20:
                noise_ratio = 1e-20
            peak_power = float(self.avg_power[peak_idx])
        else:
            if noise_ratio < 1e-12:
                noise_ratio = 1e-12
            peak_power = float(orig[peak_idx])
            if peak_power < 1e-12:
                peak_power = 1e-12

        delta = 0.0
        if 0 < peak_idx < nb - 1:
            eps = 1e-30 if cfg.use_avg else 1e-20
            a = math.log(float(work[peak_idx - 1]) + eps)
            b = math.log(float(work[peak_idx]) + eps)
            c = math.log(float(work[peak_idx + 1]) + eps)
            denom = a - 2.0 * b + c
            if abs(denom) > 1e-9:
                delta = 0.5 * (a - c) / denom
            if delta > 0.5:
                delta = 0.5
            elif delta < -0.5:
                delta = -0.5

        peak_bin = self.bin_min + peak_idx
        freq_hz = (float(peak_bin) + delta) * self.fs / float(n)
        if cfg.use_baseline:
            snr_db = 10.0 * math.log10(peak_ratio / noise_ratio)
            amp_eps = 1e-6
        elif cfg.use_avg:
            snr_db = 10.0 * math.log10(peak_power / noise_ratio)
            amp_eps = 1e-9
        else:
            snr_db = 10.0 * math.log10(peak_power / noise_ratio)
            amp_eps = 1e-6
        amp_linear = 2.0 * math.sqrt(peak_power) / self.window_sum
        amp_db = 20.0 * math.log10(max(amp_linear, amp_eps) / cfg.full_scale)
        if cfg.use_baseline:
            noise_db = amp_db - snr_db
        elif cfg.use_avg:
            noise_db = 10.0 * math.log10(
                noise_ratio / (cfg.full_scale * cfg.full_scale))
        else:
            noise_db = 10.0 * math.log10(
                noise_ratio / (cfg.full_scale * cfg.full_scale))

        harmonic = False
        harm_power = work if cfg.use_baseline else (
            self.avg_power if cfg.use_avg else orig)
        for h in (2, 3):
            hf = freq_hz * float(h)
            if hf < MAG_FREQ_MIN_HZ or hf > MAG_FREQ_MAX_HZ:
                continue
            center = _round_half_away_positive(hf * n / self.fs)
            hp = 0.0
            for d in range(-2, 3):
                bin_k = center + d
                if bin_k < self.bin_min or bin_k > self.bin_max:
                    continue
                val = float(harm_power[bin_k - self.bin_min])
                if val > hp:
                    hp = val
            if hp > 0.0 and 10.0 * math.log10(hp / noise_ratio) >= cfg.harmonic_min_snr_db:
                harmonic = True
                break

        if cfg.variant in ("onboard", "perimeter"):
            norm = (amp_linear / cfg.full_scale) * 65535.0
            if norm <= 0.0:
                peak_raw = 0
            elif norm >= 65535.0:
                peak_raw = 65535
            else:
                peak_raw = _round_half_away_positive(norm)
        else:
            if amp_linear <= 0.0:
                peak_raw = 0
            elif amp_linear >= 65535.0:
                peak_raw = 65535
            else:
                peak_raw = _round_half_away_positive(amp_linear)

        out.valid = True
        out.freq_hz = freq_hz
        out.snr_db = snr_db
        out.amp_db = amp_db
        out.noise_floor_db = noise_db
        out.peak_raw = int(peak_raw)
        out.harmonic = bool(harmonic)
        out.saturated = bool(sat_count * 100 > scan)
        out.rpm_cancelled = bool(rpm_mask)
        out.rpm_hz_x10 = int(rpm.max_electrical_hz_x10
                             if rpm is not None and rpm.valid else 0)
        return out


class MagTracker:
    """Exact mirror of onboardTracker / perimeterTracker / magTracker."""

    def __init__(self, variant: str = "onboard") -> None:
        self.cfg = CONFIGS[variant]
        self.reset()

    def reset(self) -> None:
        self.valid = False
        self.alert = False
        self.freq_hz = 0.0
        self.snr_db = 0.0
        self.amp_ema_db = 0.0
        self.amp_ref_db = 0.0
        self.noise_floor_db = 0.0
        self.peak_raw = 0
        self.hits = 0
        self.misses = 0
        self.harmonic = False
        self.saturated = False
        self.rpm_cancelled = False
        self.rpm_hz_x10 = 0
        self.cand_valid = False
        self.cand_freq_hz = 0.0
        self.cand_hits = 0

    def _tol(self, f: float) -> float:
        return max(self.cfg.track_min_tol_hz, f * self.cfg.track_tol_frac)

    def _near(self, a: float, b: float, ref: float) -> bool:
        return abs(a - b) <= self._tol(ref)

    def _start_track(self, det: MagDetection, hits: int) -> None:
        self.valid = True
        self.alert = False
        self.freq_hz = det.freq_hz
        self.snr_db = det.snr_db
        self.amp_ema_db = det.amp_db
        self.amp_ref_db = det.amp_db
        self.noise_floor_db = det.noise_floor_db
        self.peak_raw = det.peak_raw
        self.hits = hits
        self.misses = 0
        self.harmonic = det.harmonic
        self.saturated = det.saturated
        self.rpm_cancelled = det.rpm_cancelled
        self.rpm_hz_x10 = det.rpm_hz_x10
        self.cand_valid = False
        self.cand_hits = 0

    def _update_track(self, det: MagDetection) -> None:
        if self.hits < 60000:
            self.hits += 1
        self.misses = 0
        self.freq_hz = 0.7 * self.freq_hz + 0.3 * det.freq_hz
        self.snr_db = det.snr_db
        self.amp_ema_db = (self.cfg.trend_ema * det.amp_db
                           + (1.0 - self.cfg.trend_ema) * self.amp_ema_db)
        self.amp_ref_db = ((1.0 - self.cfg.trend_ref) * self.amp_ref_db
                           + self.cfg.trend_ref * det.amp_db)
        self.noise_floor_db = det.noise_floor_db
        self.peak_raw = det.peak_raw
        self.harmonic = det.harmonic
        self.saturated = det.saturated
        self.rpm_cancelled = det.rpm_cancelled
        self.rpm_hz_x10 = det.rpm_hz_x10

    def update(self, det: MagDetection, threshold_db: float,
               timestamp_ms: int) -> MagTrackResult:
        cfg = self.cfg
        out = MagTrackResult(timestamp_ms=int(timestamp_ms))
        det_ok = det.valid and det.snr_db >= threshold_db and det.peak_raw > 0
        matched = False
        cfg = self.cfg
        if not self.valid:
            self.cand_valid = False
            self.cand_hits = 0
            self.alert = False
            if det_ok:
                self._start_track(det, 1)
                matched = True
        elif det_ok and self._near(det.freq_hz, self.freq_hz, self.freq_hz):
            self._update_track(det)
            matched = True
            self.cand_valid = False
            self.cand_hits = 0
        else:
            if det_ok:
                if self.cand_valid and self._near(
                        det.freq_hz, self.cand_freq_hz, self.cand_freq_hz):
                    if self.cand_hits < 60000:
                        self.cand_hits += 1
                    self.cand_freq_hz = (0.7 * self.cand_freq_hz
                                         + 0.3 * det.freq_hz)
                else:
                    self.cand_valid = True
                    self.cand_freq_hz = det.freq_hz
                    self.cand_hits = 1
                if self.cand_hits >= cfg.confirm_windows:
                    hits = self.cand_hits
                    self._start_track(det, hits)
                    matched = True
            else:
                self.cand_valid = False
                self.cand_hits = 0
            if not matched:
                self.misses += 1
                if self.misses > cfg.release_windows:
                    self.reset()
                    self.timestamp_ms = int(timestamp_ms)
                    out.timestamp_ms = int(timestamp_ms)

        confirmed = self.valid and self.hits >= cfg.confirm_windows
        trend_db = self.amp_ema_db - self.amp_ref_db
        trend = SWARM_MAG_DETECT_TREND_UNKNOWN
        confidence = 0.0
        if self.valid:
            if abs(trend_db) < cfg.trend_threshold_db:
                trend = SWARM_MAG_DETECT_TREND_STABLE
            elif trend_db > 0.0:
                trend = SWARM_MAG_DETECT_TREND_APPROACHING
            else:
                trend = SWARM_MAG_DETECT_TREND_RECEDING
            snr_margin = min(1.0, max(0.0, (self.snr_db - threshold_db) / 12.0))
            persist = min(1.0, max(0.0, self.hits / float(cfg.confirm_windows)))
            trend_score = min(1.0, max(0.0, abs(trend_db) / 5.0))
            confidence = (40.0 * snr_margin + 40.0 * persist
                          + 20.0 * trend_score)
            if self.harmonic:
                confidence += 10.0
            if not confirmed:
                confidence = min(confidence, 35.0)
            if self.misses > 0:
                confidence *= max(0.0, 1.0 - cfg.miss_decay * self.misses)
            confidence = min(100.0, max(0.0, confidence))
            if matched and confirmed and confidence >= cfg.alert_min_conf:
                self.alert = True
            if not confirmed:
                self.alert = False
        else:
            self.alert = False

        out.matched = matched
        out.track_valid = confirmed
        out.alert = bool(self.valid and confirmed and self.alert)
        out.trend = trend if self.valid else SWARM_MAG_DETECT_TREND_UNKNOWN
        out.confidence = int(_round_half_away_positive(confidence)) if self.valid else 0
        if self.valid:
            f = self.freq_hz
            # Firmware reports frequency as an integer uint16 (lroundf).
            out.freq_hz = (0.0 if f <= 0.0 else
                           65535.0 if f >= 65535.0 else
                           float(_round_half_away_positive(f)))
            out.snr_db = self.snr_db
            out.amp_db = self.amp_ema_db
            out.noise_floor_db = self.noise_floor_db
            out.peak_raw = self.peak_raw
            out.harmonic = self.harmonic
            out.saturated = self.saturated
            out.rpm_cancelled = self.rpm_cancelled
            out.rpm_hz_x10 = self.rpm_hz_x10
        return out


# --------------------------------------------------------------------------
#  Signal model + streaming sensor
# --------------------------------------------------------------------------
@dataclass
class MagneticSource:
    source_id: object
    x: float
    y: float
    z: float
    freq_hz: float
    moment: float = 1.0
    harmonics: Tuple[float, ...] = (1.0, 0.55, 0.30, 0.18, 0.10)


@dataclass(frozen=True)
class SensorCalibration:
    noise_sigma: float
    ref_dist_m: float
    ref_amp_counts: float
    falloff: float
    own_ref_counts: float = 0.0


SENSOR_CALIBRATION: Dict[str, SensorCalibration] = {
    # Onboard gradiometer pair: short baseline, 12-bit ADC, 24 dB gain.
    "onboard": SensorCalibration(noise_sigma=26.0, ref_dist_m=2.0,
                                 ref_amp_counts=520.0, falloff=2.7,
                                 own_ref_counts=360.0),
    # Perimeter 1.2 m loop / 24-bit PCM1808: long range, good sensitivity.
    "perimeter": SensorCalibration(noise_sigma=18000.0, ref_dist_m=6.0,
                                   ref_amp_counts=520000.0, falloff=2.8),
    # Standalone legacy detector (12-bit ADC, 2048 FFT).
    "mag": SensorCalibration(noise_sigma=24.0, ref_dist_m=2.0,
                             ref_amp_counts=460.0, falloff=2.6),
}


class MagSensorSim:
    """Streaming magnetic detector with a detailed analogue signal model."""

    def __init__(self, variant: str = "onboard", *,
                 position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                 node_id: int = 0, seed: int = 1,
                 threshold_db: Optional[float] = None,
                 alert_min_conf: Optional[float] = None,
                 pps_sync: bool = True) -> None:
        self.variant = variant
        self.cfg = CONFIGS[variant]
        self.cal = SENSOR_CALIBRATION[variant]
        self.detector = MagDetectorDsp(variant)
        self.tracker = MagTracker(variant)
        if alert_min_conf is not None:
            # Runtime tuning is kept on the tracker config copy.
            import dataclasses
            self.tracker.cfg = dataclasses.replace(
                self.tracker.cfg, alert_min_conf=float(alert_min_conf))
        self.threshold_db = (float(threshold_db)
                             if threshold_db is not None
                             else self.cfg.threshold_db)
        self.position = (float(position[0]), float(position[1]),
                         float(position[2]))
        self.node_id = int(node_id)
        self.pps_sync = bool(pps_sync)
        self.rng = np.random.default_rng(seed)

        self._buffer = np.zeros(0, dtype=np.float64)
        self._phases: Dict[Tuple[object, int], float] = {}
        self._own_phases: Dict[Tuple[int, int], float] = {}
        self._sample_count = 0
        self.last_detection = MagDetection()
        self.last_track = MagTrackResult()
        self.window_count = 0
        self.alerts = 0

    def reset(self) -> None:
        self.detector.reset()
        self.tracker.reset()
        self._buffer = np.zeros(0, dtype=np.float64)
        self._phases.clear()
        self._own_phases.clear()
        self._sample_count = 0
        self.last_detection = MagDetection()
        self.last_track = MagTrackResult()
        self.window_count = 0
        self.alerts = 0

    def _distance(self, src: MagneticSource) -> float:
        dx = src.x - self.position[0]
        dy = src.y - self.position[1]
        dz = src.z - self.position[2]
        return max(0.35, math.sqrt(dx * dx + dy * dy + dz * dz))

    def _foreign_amplitude(self, src: MagneticSource) -> float:
        d = self._distance(src)
        ref = self.cal.ref_dist_m
        amp = self.cal.ref_amp_counts * max(0.0, src.moment) * (
            ref / max(d, 0.35)) ** self.cal.falloff
        return float(amp)

    def _generate_block(self, n_samples: int, dt_s: float,
                        sources: Sequence[MagneticSource],
                        rpm: Optional[RpmState],
                        t0_s: float) -> np.ndarray:
        n = max(1, int(n_samples))
        fs = MAG_SAMPLE_RATE_HZ
        t = np.arange(n, dtype=np.float64) / fs
        sig = np.zeros(n, dtype=np.float64)
        for src in sources:
            if src.freq_hz <= 0.0 or src.moment <= 0.0:
                continue
            amp = self._foreign_amplitude(src)
            if amp < 1e-3:
                continue
            for h, hw in enumerate(src.harmonics, start=1):
                f = src.freq_hz * float(h)
                if f >= fs * 0.45 or f <= 0.0 or hw <= 0.0:
                    continue
                key = (src.source_id, h)
                phase = self._phases.get(key)
                if phase is None:
                    phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
                sig += amp * hw * np.sin(2.0 * math.pi * f * t + phase)
                self._phases[key] = (phase + 2.0 * math.pi * f * n / fs) % (
                    2.0 * math.pi)
        # Own-motor self noise (onboard gradiometer).
        if self.cal.own_ref_counts > 0.0 and rpm is not None and rpm.valid:
            pp = rpm.pole_pairs if rpm.pole_pairs > 0 else 7
            own_weights = (1.0, 0.78, 0.55, 0.36, 0.22, 0.14)
            for m_idx, motor_rpm in enumerate(rpm.motors):
                if motor_rpm <= 0:
                    continue
                elec_hz = (float(motor_rpm) / 60.0) * float(pp)
                own_amp = self.cal.own_ref_counts * min(1.6, float(motor_rpm) /
                                                        12000.0)
                for h, hw in enumerate(own_weights, start=1):
                    f = elec_hz * h
                    if f >= fs * 0.45 or f <= 0.0:
                        continue
                    key = (m_idx, h)
                    phase = self._own_phases.get(key)
                    if phase is None:
                        phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
                    sig += own_amp * hw * np.sin(2.0 * math.pi * f * t + phase)
                    self._own_phases[key] = (
                        phase + 2.0 * math.pi * f * n / fs) % (2.0 * math.pi)

        noise = self.rng.normal(0.0, self.cal.noise_sigma, n)
        if self.variant == "perimeter":
            # 50 Hz mains + harmonics leak is out of the 400-4000 Hz band but
            # contributes to the DC/offset; keep analogue offset zero.
            block = sig + noise
            block = np.clip(block, -8388608.0, 8388607.0)
        else:
            # 12-bit ADC: mid-rail 2048, rails 0..4095.
            block = 2048.0 + sig + noise
            block = np.clip(block, 0.0, 4095.0)
        return block

    def update(self, dt_s: float, now_s: float,
               sources: Sequence[MagneticSource] = (),
               rpm: Optional[RpmState] = None) -> MagTrackResult:
        """Generate `dt_s` of samples, run windows, return latest track."""
        n_new = max(1, int(round(float(dt_s) * MAG_SAMPLE_RATE_HZ)))
        block = self._generate_block(n_new, dt_s, sources, rpm, now_s)
        self._buffer = np.concatenate((self._buffer, block))
        now_ms = int(round(now_s * 1000.0))
        cfg = self.cfg
        while self._buffer.size >= cfg.fft_n:
            window = self._buffer[:cfg.fft_n]
            self._buffer = self._buffer[cfg.hop:]
            det = self.detector.analyze(window, rpm)
            self.last_detection = det
            trk = self.tracker.update(det, self.threshold_db, now_ms)
            self.last_track = trk
            self.window_count += 1
            if trk.alert:
                self.alerts += 1
        return self.last_track


def estimate_range_from_amp(variant: str, amp_db: float) -> Optional[float]:
    """Invert detector amplitude (dBFS) to range under the 1/r^falloff model.

    Adds the average Blackman-Harris scalloping bias (~0.5 dB) measured on the
    firmware DSP so steady tones give an unbiased range.
    """
    cal = SENSOR_CALIBRATION[variant]
    cfg = CONFIGS[variant]
    ref_db = 20.0 * math.log10(cal.ref_amp_counts / cfg.full_scale)
    delta_db = ref_db + 0.5 - float(amp_db)
    exp = delta_db / (20.0 * cal.falloff)
    if not math.isfinite(exp) or abs(exp) > 6.0:
        return None
    r = cal.ref_dist_m * (10.0 ** exp)
    if r <= 0.25 or r > 80.0:
        return None
    return float(r)


# --------------------------------------------------------------------------
#  Perimeter multi-post fusion (frequency association + range trilateration)
# --------------------------------------------------------------------------
@dataclass
class PerimeterNode:
    node_id: int
    position: Tuple[float, float, float]
    sensor: MagSensorSim


@dataclass
class PerimeterFix:
    valid: bool = False
    x: float = 0.0
    y: float = 0.0
    freq_hz: float = 0.0
    confidence: int = 0
    nodes_used: int = 0
    residual_m: float = 0.0
    error_m: float = 0.0


class PerimeterMagNetwork:
    """A set of stationary Perimeter posts with multi-post fusion."""

    def __init__(self, node_positions: Sequence[Tuple[float, float, float]], *,
                 seed: int = 21, threshold_db: Optional[float] = None,
                 alert_min_conf: Optional[float] = None) -> None:
        self.nodes: List[PerimeterNode] = []
        for i, pos in enumerate(node_positions):
            self.nodes.append(PerimeterNode(
                node_id=i + 1, position=(float(pos[0]), float(pos[1]),
                                         float(pos[2])),
                sensor=MagSensorSim(
                    "perimeter", position=pos, node_id=i + 1,
                    seed=seed * 31 + i * 7 + 3, threshold_db=threshold_db,
                    alert_min_conf=alert_min_conf)))
        self.last_fix = PerimeterFix()
        self.fixes = 0
        self.false_alerts = 0
        self._last_alert_ids: set = set()
        self._smooth: Dict[int, Tuple[float, float, float, float, float]] = {}

    def reset(self) -> None:
        for node in self.nodes:
            node.sensor.reset()
        self.last_fix = PerimeterFix()
        self.fixes = 0
        self.false_alerts = 0
        self._last_alert_ids = set()
        self._smooth.clear()

    def _range_from_amp(self, amp_db: float) -> Optional[float]:
        return estimate_range_from_amp("perimeter", amp_db)

    @staticmethod
    def _trilaterate(measurements: Sequence[Tuple[float, float, float]]
                     ) -> Optional[Tuple[float, float, float]]:
        """Least-squares intersection of range circles (x, y, range)."""
        if len(measurements) < 2:
            return None
        rows = []
        rhs = []
        # Subtract first equation to linearize: 2(x_i-x_0)x + 2(y_i-y_0)y =
        # r0^2 - ri^2 + xi^2 + yi^2 - x0^2 - y0^2.
        x0, y0, r0 = measurements[0]
        for xi, yi, ri in measurements[1:]:
            a = 2.0 * (xi - x0)
            b = 2.0 * (yi - y0)
            c = (r0 * r0 - ri * ri + xi * xi + yi * yi - x0 * x0 - y0 * y0)
            rows.append((a, b))
            rhs.append(c)
        A = np.asarray(rows, dtype=np.float64)
        bvec = np.asarray(rhs, dtype=np.float64)
        if A.shape[0] >= 2:
            sol, *_ = np.linalg.lstsq(A, bvec, rcond=None)
            x, y = float(sol[0]), float(sol[1])
        else:
            # Only two nodes: circle-circle intersection, pick solution near
            # the defended asset/centroid of the nodes.
            a, b = A[0]
            norm2 = a * a + b * b
            if norm2 < 1e-9:
                return None
            cx = rhs[0] * a / norm2
            cy = rhs[0] * b / norm2
            r0sq = r0 * r0 - (cx * cx + cy * cy)
            if r0sq < 0.0:
                r0sq = 0.0
            dist = math.sqrt(r0sq / norm2) if norm2 > 1e-9 else 0.0
            ox, oy = -b * dist, a * dist
            cxm = sum(m[0] for m in measurements) / len(measurements)
            cym = sum(m[1] for m in measurements) / len(measurements)
            p1 = (cx + ox, cy + oy)
            p2 = (cx - ox, cy - oy)
            d1 = (p1[0] - cxm) ** 2 + (p1[1] - cym) ** 2
            d2 = (p2[0] - cxm) ** 2 + (p2[1] - cym) ** 2
            x, y = p1 if d1 <= d2 else p2
        # Residual of all range circles.
        res = 0.0
        for xi, yi, ri in measurements:
            res += (math.hypot(x - xi, y - yi) - ri) ** 2
        res = math.sqrt(res / len(measurements))
        return x, y, res

    @staticmethod
    def _localize_ratio(meas_db: Sequence[Tuple[float, float, float]],
                        falloff: float, initial: Tuple[float, float]
                        ) -> Optional[Tuple[float, float]]:
        """Locate a source from inter-post amplitude ratios.

        Absolute amplitude depends on the (unknown) target magnetic moment;
        amplitude differences between posts cancel it and give a robust
        least-squares fix.  Requires >=3 posts for a 2-D solution.
        """
        if len(meas_db) < 3:
            return None
        k = 20.0 * falloff / math.log(10.0)
        ref = max(meas_db, key=lambda m: m[2])
        xi = np.asarray([m[0] for m in meas_db], dtype=np.float64)
        yi = np.asarray([m[1] for m in meas_db], dtype=np.float64)
        ai = np.asarray([m[2] for m in meas_db], dtype=np.float64)
        mx, my = float(xi.mean()), float(yi.mean())

        def residual(px: float, py: float) -> np.ndarray:
            r = np.sqrt((px - xi) ** 2 + (py - yi) ** 2) + 1e-6
            r0 = math.hypot(px - ref[0], py - ref[1]) + 1e-6
            return (ai - ref[2]) + k * (np.log(r) - math.log(r0))

        # Coarse grid over the post constellation padded by 2 m finds the
        # correct basin even when the unknown target moment biases absolute
        # range estimates by tens of percent.
        gx0, gx1 = float(xi.min()) - 2.0, float(xi.max()) + 2.0
        gy0, gy1 = float(yi.min()) - 2.0, float(yi.max()) + 2.0
        n_grid = 13
        grid = []
        for iy in range(n_grid):
            gy = gy0 + (gy1 - gy0) * iy / (n_grid - 1)
            for ix in range(n_grid):
                gx = gx0 + (gx1 - gx0) * ix / (n_grid - 1)
                res = residual(gx, gy)
                grid.append((float(np.dot(res, res)), gx, gy))
        grid.sort(key=lambda t: t[0])
        starts = [(g[1], g[2]) for g in grid[:3]]
        starts.extend([(float(initial[0]), float(initial[1])), (mx, my)])

        best_xy: Optional[Tuple[float, float]] = None
        best_cost = 1e30
        for sx0, sy0 in starts:
            x, y = sx0, sy0
            for _ in range(14):
                res = residual(x, y)
                cost = float(np.dot(res, res))
                if cost < 1e-7:
                    break
                eps = 0.02
                rx = (residual(x + eps, y) - residual(x - eps, y)) / (2.0 * eps)
                ry = (residual(x, y + eps) - residual(x, y - eps)) / (2.0 * eps)
                J = np.stack((rx, ry), axis=1)
                try:
                    step, *_ = np.linalg.lstsq(J, -res, rcond=None)
                except Exception:
                    break
                sx = float(np.clip(step[0], -1.5, 1.5))
                sy = float(np.clip(step[1], -1.5, 1.5))
                x += sx
                y += sy
                if abs(sx) + abs(sy) < 1e-3:
                    break
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            cost = float(np.dot(residual(x, y), residual(x, y)))
            if cost < best_cost:
                best_cost = cost
                best_xy = (x, y)
        return best_xy

    def update_all(self, dt_s: float, now_s: float,
                   sources: Sequence[MagneticSource]) -> List[PerimeterFix]:
        """Run all posts and return every frequency-associated fix."""
        active: List[Tuple[PerimeterNode, MagTrackResult]] = []
        for node in self.nodes:
            trk = node.sensor.update(dt_s, now_s, sources, None)
            if trk.alert and trk.track_valid and trk.freq_hz > 0.0:
                active.append((node, trk))
        if active:
            alert_keys = {(n.node_id, round(t.freq_hz)) for n, t in active}
            src_freqs = [s.freq_hz for s in sources if s.moment > 0.0]
            for node, trk in active:
                if not any(abs(trk.freq_hz - f) <= max(60.0, 0.04 * f)
                           for f in src_freqs):
                    if (node.node_id, round(trk.freq_hz)) not in self._last_alert_ids:
                        self.false_alerts += 1
            self._last_alert_ids |= alert_keys
            self._last_alert_ids = {k for k in self._last_alert_ids
                                    if k in alert_keys}
        else:
            self._last_alert_ids = set()
        if len(active) < 2:
            return []

        fixes: List[PerimeterFix] = []
        consumed: set = set()
        for ref_node, ref_trk in active:
            if ref_node.node_id in consumed:
                continue
            cluster = [(n, t) for n, t in active
                       if abs(t.freq_hz - ref_trk.freq_hz)
                       <= max(45.0, 0.035 * ref_trk.freq_hz)]
            cluster_ids = {n.node_id for n, _ in cluster}
            if len(cluster) < 2:
                continue
            # Saturated posts distort amplitude ratios; drop them when
            # enough clean posts remain (firmware flags SATURATED per post).
            clean = [(n, t) for n, t in cluster if not t.saturated]
            used_cluster = clean if len(clean) >= 2 else cluster
            meas = []
            meas_db = []
            conf = 0
            for node, trk in used_cluster:
                r = self._range_from_amp(trk.amp_db)
                if r is not None:
                    meas.append((node.position[0], node.position[1], r))
                meas_db.append((node.position[0], node.position[1],
                                float(trk.amp_db)))
                conf += int(trk.confidence)
            if len(meas) < 2:
                continue
            sol = self._trilaterate(meas)
            if sol is None:
                continue
            x, y, res = sol
            if len(meas_db) >= 3:
                ratio_sol = self._localize_ratio(
                    meas_db, SENSOR_CALIBRATION["perimeter"].falloff,
                    (x, y))
                if ratio_sol is not None:
                    rx, ry = ratio_sol
                    # Compare residual in logarithm space; accept ratio fix
                    # if it stays near the absolute-range solution or is
                    # geometrically plausible.
                    if abs(rx - x) <= 8.0 and abs(ry - y) <= 8.0:
                        x, y = rx, ry
                        res = 0.0
                        for xi, yi, ri in meas:
                            res += (math.hypot(x - xi, y - yi) - ri) ** 2
                        res = math.sqrt(res / len(meas)) * 0.5
            avg_conf = conf / len(cluster)
            fix = PerimeterFix(
                valid=True, x=x, y=y,
                freq_hz=sum(t.freq_hz for _, t in cluster) / len(cluster),
                confidence=int(min(100.0, avg_conf)),
                nodes_used=len(meas), residual_m=res)
            matches = [s for s in sources
                       if abs(s.freq_hz - fix.freq_hz)
                       <= max(60.0, 0.04 * s.freq_hz)]
            if matches:
                nearest = min(matches, key=lambda s: math.hypot(
                    s.x - fix.x, s.y - fix.y))
                fix.error_m = math.hypot(nearest.x - fix.x,
                                         nearest.y - fix.y)
            if fix.residual_m <= 4.0:
                # Alpha-beta tracking filter compensates the 0.5-0.8 s
                # spectral/tracker pipeline latency while the target moves.
                key = int(round(fix.freq_hz / 25.0))
                prev = self._smooth.get(key)
                dt_f = (now_s - prev[2]) if prev is not None else 0.0
                if prev is not None and 0.0 < dt_f <= 0.8:
                    px = prev[0] + prev[3] * dt_f
                    py = prev[1] + prev[4] * dt_f
                    rx = fix.x - px
                    ry = fix.y - py
                    alpha = 0.58
                    beta = 0.22
                    fix.x = px + alpha * rx
                    fix.y = py + alpha * ry
                    vx = prev[3] + beta * rx / dt_f
                    vy = prev[4] + beta * ry / dt_f
                    # Clamp speed to plausible UAV values.
                    spd = math.hypot(vx, vy)
                    if spd > 12.0:
                        vx *= 12.0 / spd
                        vy *= 12.0 / spd
                    self._smooth[key] = (fix.x, fix.y, now_s, vx, vy)
                    # Extrapolate over the spectral/tracker pipeline delay
                    # (hann/hop window + confirmation + amplitude EMA).
                    fix.x += vx * 0.30
                    fix.y += vy * 0.30
                else:
                    self._smooth[key] = (fix.x, fix.y, now_s, 0.0, 0.0)
                if matches:
                    nearest = min(matches, key=lambda s: math.hypot(
                        s.x - fix.x, s.y - fix.y))
                    fix.error_m = math.hypot(nearest.x - fix.x,
                                             nearest.y - fix.y)
                fixes.append(fix)
                consumed |= cluster_ids
        # Could not consume a cluster (e.g. bad residual): let other
        # references retry with the same subset only once.
        dedup: List[PerimeterFix] = []
        for fix in fixes:
            if any(fix.freq_hz and abs(fix.freq_hz - other.freq_hz)
                   <= max(25.0, 0.02 * fix.freq_hz) for other in dedup):
                continue
            dedup.append(fix)
        self.fixes += len(dedup)
        return dedup

    def update(self, dt_s: float, now_s: float,
               sources: Sequence[MagneticSource]) -> PerimeterFix:
        fixes = self.update_all(dt_s, now_s, sources)
        if not fixes:
            self.last_fix = PerimeterFix()
            return self.last_fix
        best = max(fixes, key=lambda f: f.confidence - 4.0 * f.residual_m)
        self.last_fix = best
        return best


__all__ = [
    "CONFIGS", "MagDetectorConfig", "RpmState", "make_rpm_state",
    "MagDetection", "MagTrackResult", "MagDetectorDsp", "MagTracker",
    "MagneticSource", "SensorCalibration", "SENSOR_CALIBRATION",
    "MagSensorSim", "PerimeterNode", "PerimeterFix", "PerimeterMagNetwork",
]
