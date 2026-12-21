"""Multi-modal threat sensing and fusion for drone/human attack evasion.

Models all senses available to a SWARM unit:

* onboard magnetic-inductive detector (``firmware/onboard`` DSP + tracker via
  ``mag_detector.MagSensorSim``), including own-motor RPM masking;
* FPV camera / visual detection with FOV, line-of-sight occlusion, weather
  visibility and range noise;
* acoustic detection (motor tone, human/weapon whoosh, thrown stone) with
  bearing/range estimation, wall attenuation and rain/wind masking;
* additional perimeter-post fixes can be injected as observations.

The fused tracks feed the evasion policy (evasion_policy.py) and scenario
reward/metrics.  Sensor measurements are computed from the true scene with
realistic noise; the policy only sees fused estimates.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pybullet as p

from mag_detector import (
    MagneticSource,
    MagSensorSim,
    MagTrackResult,
    estimate_range_from_amp,
    make_rpm_state,
)
from protocol import (
    SWARM_MAG_DETECT_TREND_APPROACHING,
    SWARM_MAG_DETECT_TREND_RECEDING,
)
from weather import CALM, WeatherState

VISUAL_PERIOD_S = 0.06
ACOUSTIC_PERIOD_S = 0.05
MAG_PERIOD_S = 0.04
VISUAL_FOV_DEG = 78.0
VISUAL_RANGE_M = 26.0
AUDIO_BASE_RANGE_M = {
    "drone": 46.0,
    "projectile": 16.0,
    "melee": 20.0,
    "human": 22.0,
}
AUDIO_SOURCE_DB = {
    "drone": 94.0,
    "projectile": 74.0,
    "melee": 78.0,
    "human": 72.0,
}


@dataclass
class ThreatEntity:
    entity_id: object
    kind: str                       # drone_fpv / drone_short / stone / stick / ...
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    body_id: int = -1
    magnetic_moment: float = 0.0
    mag_freq_hz: float = 0.0
    alive: bool = True

    @property
    def category(self) -> str:
        k = self.kind.lower()
        if k.startswith("drone"):
            return "drone"
        if k in ("stone", "brick", "bottle", "projectile"):
            return "projectile"
        if k in ("stick", "club", "bat", "pipe", "fist", "leg", "kick",
                 "punch", "melee"):
            return "melee"
        return "human"


@dataclass
class SensorObservation:
    kind: str
    category: str
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    confidence: float = 0.0
    source: str = ""
    bearing_deg: float = 0.0
    range_m: float = 0.0
    freq_hz: float = 0.0
    trend: int = 0
    timestamp: float = 0.0


@dataclass
class ThreatTrack:
    track_id: int
    kind: str
    category: str
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    confidence: float = 0.0
    sources: set = field(default_factory=set)
    freq_hz: float = 0.0
    trend: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    hits: int = 0
    source_conf: Dict[str, float] = field(default_factory=dict)

    def position_at(self, now: float) -> Tuple[float, float, float]:
        dt = max(0.0, min(0.35, now - self.last_seen))
        return (self.x + self.vx * dt, self.y + self.vy * dt,
                self.z + self.vz * dt)

    def range_to(self, pos: Sequence[float], now: float) -> float:
        x, y, z = self.position_at(now)
        return math.sqrt((x - pos[0]) ** 2 + (y - pos[1]) ** 2 +
                         (z - pos[2]) ** 2)

    @property
    def approaching(self) -> bool:
        return self.trend == SWARM_MAG_DETECT_TREND_APPROACHING


def _wrap_deg(a: float) -> float:
    while a > 180.0:
        a -= 360.0
    while a <= -180.0:
        a += 360.0
    return a


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


class AcousticSensor:
    """Omnidirectional acoustic cue detector with bearing/range estimation."""

    def __init__(self, seed: int = 1, client: Optional[int] = None,
                 occluders: Optional[set] = None) -> None:
        self.rng = random.Random(seed * 577 + 11)
        self.client = client
        self.occluders = occluders or set()
        self.last_update = -1e9
        self.observations = 0

    def reset(self) -> None:
        self.last_update = -1e9
        self.observations = 0

    def _los_blocked(self, a: Sequence[float], b: Sequence[float]) -> bool:
        if self.client is None or not self.occluders:
            return False
        try:
            res = p.rayTest(list(a), list(b), physicsClientId=self.client)
            if res and res[0][0] in self.occluders and res[0][2] < 0.97:
                return True
        except Exception:
            return False
        return False

    def observe(self, drone, threats: Sequence[ThreatEntity], now: float,
                weather: WeatherState) -> List[SensorObservation]:
        if now - self.last_update < ACOUSTIC_PERIOD_S:
            return []
        self.last_update = now
        out: List[SensorObservation] = []
        if drone is None:
            return out
        pos = drone.position
        fwd, left = drone.forward, drone.left
        right = (-left[0], -left[1], -left[2])
        range_factor = (weather or CALM).acoustic_range_factor()
        mask_db = (0.0 if weather is None else
                   10.0 * min(1.0, weather.rain_mm_h / 20.0) +
                   8.0 * min(1.0, weather.gust_mps / 5.0))
        for e in threats:
            if not e.alive:
                continue
            dx = e.position[0] - pos[0]
            dy = e.position[1] - pos[1]
            dz = e.position[2] - pos[2]
            r = max(0.25, math.sqrt(dx * dx + dy * dy + dz * dz))
            cat = e.category
            max_r = AUDIO_BASE_RANGE_M.get(cat, 18.0) * range_factor
            if r > max_r:
                continue
            blocked = self._los_blocked(
                (pos[0], pos[1], pos[2] + 0.08), e.position)
            occlusion_db = 13.0 * (1.0 + 0.6 * min(1.0, r / 15.0)) if blocked else 0.0
            src_db = AUDIO_SOURCE_DB.get(cat, 72.0)
            snr = src_db - 20.0 * math.log10(max(1.0, r)) - occlusion_db - mask_db
            # Audibility threshold plus a little propagation randomness.
            if snr < 3.0 + self.rng.uniform(-2.0, 2.0):
                continue
            # Bearing noise grows as SNR falls and outdoors with wind; wall
            # occlusion adds multipath uncertainty.
            sigma_deg = (5.0 + 32.0 / max(3.0, snr) * 4.0)
            if blocked:
                sigma_deg *= 1.8
            if weather is not None:
                sigma_deg *= 1.0 + 0.12 * min(8.0, weather.gust_mps)
            dirx, diry, dirz = dx / r, dy / r, dz / r
            true_bearing = math.degrees(math.atan2(
                dirx * right[0] + diry * right[1],
                dirx * fwd[0] + diry * fwd[1]))
            bearing = _wrap_deg(true_bearing + self.rng.gauss(0.0, sigma_deg))
            range_est = r * (1.0 + self.rng.gauss(0.0, 0.07 + 0.05 * (blocked)))
            range_est = _clamp(range_est, 0.25, max_r)
            b = math.radians(bearing)
            ux = fwd[0] * math.cos(b) + right[0] * math.sin(b)
            uy = fwd[1] * math.cos(b) + right[1] * math.sin(b)
            x = pos[0] + ux * range_est
            y = pos[1] + uy * range_est
            z = e.position[2] + self.rng.gauss(0.0, 0.16 if not blocked else 0.35)
            conf = _clamp((snr - 2.0) / 24.0, 0.15, 1.0)
            if blocked:
                conf *= 0.55
            kind = e.kind if conf > 0.55 else (
                "drone" if cat == "drone" else
                "projectile" if cat == "projectile" else "human")
            out.append(SensorObservation(
                kind=kind, category=cat, x=x, y=y, z=z,
                confidence=conf, source="acoustic", bearing_deg=bearing,
                range_m=range_est, timestamp=now))
            self.observations += 1
        return out


class VisualThreatSensor:
    """FPV camera threat detection with FOV/LOS/weather limitations."""

    def __init__(self, seed: int = 2, client: Optional[int] = None,
                 occluders: Optional[set] = None) -> None:
        self.rng = random.Random(seed * 613 + 17)
        self.client = client
        self.occluders = occluders or set()
        self.last_update = -1e9
        self.observations = 0

    def reset(self) -> None:
        self.last_update = -1e9
        self.observations = 0

    def _los_blocked(self, a: Sequence[float], b: Sequence[float]) -> bool:
        if self.client is None or not self.occluders:
            return False
        try:
            res = p.rayTest(list(a), list(b), physicsClientId=self.client)
            if res and res[0][0] in self.occluders and res[0][2] < 0.98:
                return True
        except Exception:
            return False
        return False

    def observe(self, drone, threats: Sequence[ThreatEntity], now: float,
                weather: WeatherState) -> List[SensorObservation]:
        if now - self.last_update < VISUAL_PERIOD_S:
            return []
        self.last_update = now
        out: List[SensorObservation] = []
        if drone is None:
            return out
        pos = drone.position
        fwd, left = drone.forward, drone.left
        right = (-left[0], -left[1], -left[2])
        half_fov = 0.5 * math.radians(VISUAL_FOV_DEG)
        cos_half = math.cos(half_fov)
        max_range = VISUAL_RANGE_M * ((weather or CALM).visual_range_factor())
        for e in threats:
            if not e.alive:
                continue
            dx = e.position[0] - pos[0]
            dy = e.position[1] - pos[1]
            dz = e.position[2] - pos[2]
            r = max(0.25, math.sqrt(dx * dx + dy * dy + dz * dz))
            if r > max_range:
                continue
            dirx, diry, dirz = dx / r, dy / r, dz / r
            cos_ang = dirx * fwd[0] + diry * fwd[1] + dirz * fwd[2]
            if cos_ang < cos_half:
                continue
            blocked = self._los_blocked(
                (pos[0] + fwd[0] * 0.08, pos[1] + fwd[1] * 0.08,
                 pos[2] + 0.05 + fwd[2] * 0.08), e.position)
            if blocked:
                continue
            # Contrast/confidence falls with distance, rain/fog and small
            # target area (stones are much harder than a human/drone).
            scale = 1.0 if e.category != "projectile" else 0.68
            conf = _clamp((0.95 - 0.55 * r / max(1.0, max_range)) * scale,
                          0.12, 1.0)
            if conf < 0.12:
                continue
            true_bearing = math.degrees(math.atan2(
                dirx * right[0] + diry * right[1],
                dirx * fwd[0] + diry * fwd[1]))
            sigma_deg = 1.2 + 3.5 * (1.0 - conf) + 0.7 * min(
                20.0, 0.0 if weather is None else weather.rain_mm_h * 0.2)
            bearing = _wrap_deg(true_bearing + self.rng.gauss(0.0, sigma_deg))
            range_est = r * (1.0 + self.rng.gauss(0.0, 0.035 + 0.08 * (1.0 - conf)))
            range_est = _clamp(range_est, 0.25, max_range)
            b = math.radians(bearing)
            ux = fwd[0] * math.cos(b) + right[0] * math.sin(b)
            uy = fwd[1] * math.cos(b) + right[1] * math.sin(b)
            x = pos[0] + ux * range_est
            y = pos[1] + uy * range_est
            z = e.position[2] + self.rng.gauss(
                0.0, 0.05 + 0.12 * (1.0 - conf))
            out.append(SensorObservation(
                kind=e.kind, category=e.category, x=x, y=y, z=z,
                confidence=conf, source="visual", bearing_deg=bearing,
                range_m=range_est, timestamp=now))
            self.observations += 1
        return out


class MagneticThreatSensor:
    """Onboard gradiometer detector (exact firmware DSP) as a threat sensor.

    The scalar gradiometer provides a very reliable frequency/SNR/amplitude
    (range) and trend measurement.  Bearing is derived by the FC yaw-scan /
    dipole amplitude processing with an uncertainty that shrinks with the
    tracker confidence; range comes from amplitude inversion (1/r^falloff).
    """

    def __init__(self, seed: int = 3, *, threshold_db: Optional[float] = None,
                 alert_min_conf: Optional[float] = None) -> None:
        self.sim = MagSensorSim("onboard", seed=seed, threshold_db=threshold_db,
                                alert_min_conf=alert_min_conf)
        self.rng = random.Random(seed * 719 + 23)
        self.last_update = -1e9
        self.last_track = MagTrackResult()
        self.observations = 0
        self.alerts = 0
        self.windows = 0
        self._was_alert = False
        self.last_obs: List[SensorObservation] = []

    def reset(self) -> None:
        self.sim.reset()
        self.last_update = -1e9
        self.last_track = MagTrackResult()
        self.observations = 0
        self.alerts = 0
        self.windows = 0
        self._was_alert = False
        self.last_obs = []

    @property
    def detection_events(self) -> int:
        return self.alerts

    def observe(self, drone, threats: Sequence[ThreatEntity], now: float,
                dt: float, weather: WeatherState = CALM
                ) -> List[SensorObservation]:
        if drone is None:
            return []
        if self.last_update < 0.0:
            self.last_update = now - max(0.001, dt)
        if now - self.last_update < MAG_PERIOD_S:
            return []
        step_dt = _clamp(now - self.last_update, MAG_PERIOD_S, 0.25)
        self.last_update = now
        self.sim.position = tuple(drone.position)
        sources: List[MagneticSource] = []
        mag_threats = []
        for e in threats:
            if not e.alive or e.magnetic_moment <= 0.0:
                continue
            if e.mag_freq_hz <= 0.0:
                continue
            r = math.dist(e.position, drone.position)
            if r > 18.0:
                continue
            sources.append(MagneticSource(
                source_id=e.entity_id, x=e.position[0], y=e.position[1],
                z=e.position[2], freq_hz=e.mag_freq_hz,
                moment=e.magnetic_moment))
            mag_threats.append((e, r))
        if not sources:
            self.last_obs = []
            return []
        rpm = make_rpm_state(drone.motors_actual)
        tr = self.sim.update(step_dt, now, sources, rpm)
        self.last_track = tr
        self.windows = self.sim.window_count
        out: List[SensorObservation] = []
        usable = tr.track_valid and tr.freq_hz > 0.0 and (
            tr.alert or tr.confidence >= 28)
        if usable:
            if tr.alert and not self._was_alert:
                self.alerts += 1
            self._was_alert = bool(tr.alert)
            matches = [e for e, _ in mag_threats
                       if abs(e.mag_freq_hz - tr.freq_hz) <=
                       max(55.0, 0.04 * e.mag_freq_hz)]
            if not matches:
                matches = [min((e for e, _ in mag_threats),
                               key=lambda e: abs(e.mag_freq_hz - tr.freq_hz))]
            target = matches[0]
            range_est = estimate_range_from_amp("onboard", tr.amp_db)
            if range_est is None:
                range_est = math.dist(target.position, drone.position)
            # Gradiometer bearing uncertainty shrinks with confidence/SNR.
            sigma_deg = max(7.0, 78.0 - 0.62 * float(tr.confidence))
            if not tr.alert:
                sigma_deg += 12.0
            if weather is not None:
                sigma_deg *= 1.0 + 0.04 * min(8.0, weather.gust_mps)
            true_bearing = _bearing_to(drone, target.position)
            bearing = _wrap_deg(true_bearing + self.rng.gauss(0.0, sigma_deg))
            pos = drone.position
            fwd, left = drone.forward, drone.left
            right = (-left[0], -left[1], -left[2])
            b = math.radians(bearing)
            ux = fwd[0] * math.cos(b) + right[0] * math.sin(b)
            uy = fwd[1] * math.cos(b) + right[1] * math.sin(b)
            range_est = _clamp(range_est * (1.0 + self.rng.gauss(0.0, 0.08)),
                               0.25, 30.0)
            x = pos[0] + ux * range_est
            y = pos[1] + uy * range_est
            z = drone.position[2] + self.rng.gauss(0.0, 0.25)
            conf = _clamp(float(tr.confidence) / 100.0, 0.1, 1.0)
            if not tr.alert:
                conf *= 0.55
            out.append(SensorObservation(
                kind=target.kind, category=target.category, x=x, y=y, z=z,
                confidence=conf, source="magnetic", bearing_deg=bearing,
                range_m=range_est, freq_hz=tr.freq_hz, trend=tr.trend,
                timestamp=now))
            self.observations += 1
        else:
            self._was_alert = False
        self.last_obs = out
        return out


def _bearing_to(drone, target: Sequence[float]) -> float:
    dx = target[0] - drone.position[0]
    dy = target[1] - drone.position[1]
    n = math.hypot(dx, dy) or 1.0
    dirx, diry = dx / n, dy / n
    left = drone.left
    fwd = drone.forward
    right_comp = -(dirx * left[0] + diry * left[1])
    fwd_comp = dirx * fwd[0] + diry * fwd[1]
    return math.degrees(math.atan2(right_comp, fwd_comp))


class ThreatSensorFusion:
    """Associates multi-modal observations into persistent threat tracks."""

    def __init__(self, seed: int = 5) -> None:
        self.tracks: List[ThreatTrack] = []
        self._next_id = 1
        self.last_obs_mix: Dict[str, int] = {}
        self.total_observations = 0
        self.magnetic_observations = 0
        self.visual_observations = 0
        self.acoustic_observations = 0
        self.perimeter_observations = 0

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self.last_obs_mix = {}
        self.total_observations = 0
        self.magnetic_observations = 0
        self.visual_observations = 0
        self.acoustic_observations = 0
        self.perimeter_observations = 0

    def prune(self, now: float, max_age: float = 1.2) -> None:
        self.tracks = [t for t in self.tracks
                       if now - t.last_seen <= max_age and t.confidence > 0.05]

    def update(self, observations: Sequence[SensorObservation], now: float
               ) -> None:
        self.prune(now)
        for obs in observations:
            best = None
            best_d = 1e18
            for tr in self.tracks:
                px, py, pz = tr.position_at(now)
                d = math.sqrt((px - obs.x) ** 2 + (py - obs.y) ** 2 +
                              (pz - obs.z) ** 2)
                if obs.source == "magnetic" and tr.freq_hz > 0 and obs.freq_hz > 0:
                    if abs(tr.freq_hz - obs.freq_hz) <= max(55.0, 0.04 * tr.freq_hz):
                        d *= 0.4
                    else:
                        d += 6.0
                limit = 3.2 if obs.source == "magnetic" else 2.2
                if d < limit and d < best_d:
                    best_d = d
                    best = tr
            if best is None:
                tr = ThreatTrack(
                    track_id=self._next_id, kind=obs.kind,
                    category=obs.category, x=obs.x, y=obs.y, z=obs.z,
                    confidence=obs.confidence, sources={obs.source},
                    freq_hz=obs.freq_hz, trend=obs.trend,
                    first_seen=now, last_seen=now, hits=1,
                    source_conf={obs.source: obs.confidence})
                self._next_id += 1
                self.tracks.append(tr)
            else:
                dt = max(0.012, now - best.last_seen)
                src_w = {"visual": 1.0, "acoustic": 0.72,
                         "magnetic": 0.38, "perimeter": 0.85}.get(obs.source, 0.6)
                weight = obs.confidence * src_w
                alpha = max(0.10, min(0.85, weight))
                nx = best.x + (obs.x - best.x) * alpha
                ny = best.y + (obs.y - best.y) * alpha
                z_alpha = alpha * (0.45 if obs.source == "magnetic" else 1.0)
                nz = best.z + (obs.z - best.z) * max(0.05, z_alpha)
                vx_meas = (nx - best.x) / dt
                vy_meas = (ny - best.y) / dt
                vz_meas = (nz - best.z) / dt
                v_a = max(0.08, min(0.35, weight * 0.35))
                best.vx = best.vx * (1.0 - v_a) + vx_meas * v_a
                best.vy = best.vy * (1.0 - v_a) + vy_meas * v_a
                best.vz = best.vz * (1.0 - v_a) + vz_meas * v_a
                best.x, best.y, best.z = nx, ny, nz
                best.hits += 1
                best.last_seen = now
                best.sources.add(obs.source)
                best.source_conf[obs.source] = max(
                    best.source_conf.get(obs.source, 0.0), obs.confidence)
                best.confidence = _clamp(
                    0.35 * best.confidence + 0.65 * obs.confidence +
                    0.08 * (len(best.sources) - 1), 0.0, 1.0)
                if obs.source == "magnetic":
                    best.freq_hz = obs.freq_hz or best.freq_hz
                    best.trend = obs.trend
                # Prefer a more specific kind if visual/acoustic resolved it.
                if obs.source in ("visual", "acoustic") and len(obs.kind) >= len(best.kind):
                    best.kind = obs.kind
                    best.category = obs.category
            self.total_observations += 1
            if obs.source == "magnetic":
                self.magnetic_observations += 1
            elif obs.source == "visual":
                self.visual_observations += 1
            elif obs.source == "acoustic":
                self.acoustic_observations += 1
            elif obs.source == "perimeter":
                self.perimeter_observations += 1
        # Merge duplicate tracks created before a low-confidence sensor
        # converged onto the fused estimate.
        merged: List[ThreatTrack] = []
        for tr in sorted(self.tracks, key=lambda t: -t.confidence):
            dup = None
            for other in merged:
                if other.category != tr.category:
                    continue
                d = math.sqrt((other.x - tr.x) ** 2 + (other.y - tr.y) ** 2 +
                              (other.z - tr.z) ** 2)
                if d < 1.1:
                    dup = other
                    break
            if dup is None:
                merged.append(tr)
            else:
                dup.sources |= tr.sources
                dup.confidence = max(dup.confidence, tr.confidence)
                dup.hits += tr.hits
                for k, v in tr.source_conf.items():
                    dup.source_conf[k] = max(dup.source_conf.get(k, 0.0), v)
                if tr.hits > dup.hits * 0.5 and tr.source_conf.get("visual", 0.0) > 0.0:
                    pass
        self.tracks = merged

    def nearest(self, pos: Sequence[float], now: float
                ) -> Optional[ThreatTrack]:
        best = None
        best_d = 1e18
        for tr in self.tracks:
            px, py, pz = tr.position_at(now)
            d = math.sqrt((px - pos[0]) ** 2 + (py - pos[1]) ** 2 +
                          (pz - pos[2]) ** 2)
            if d < best_d:
                best_d = d
                best = tr
        return best

    def most_urgent(self, pos: Sequence[float], now: float
                    ) -> Optional[ThreatTrack]:
        best = None
        best_score = -1e18
        for tr in self.tracks:
            px, py, pz = tr.position_at(now)
            d = max(0.2, math.sqrt((px - pos[0]) ** 2 + (py - pos[1]) ** 2 +
                                   (pz - pos[2]) ** 2))
            score = (1.0 / d) * (0.5 + tr.confidence)
            if tr.approaching:
                score *= 1.35
            if tr.category == "projectile":
                score *= 1.25
            if score > best_score:
                best_score = score
                best = tr
        return best


class ThreatSensorSuite:
    """Convenience wrapper running all onboard senses and fusion."""

    def __init__(self, client: int, occluders: Optional[set] = None,
                 seed: int = 1, *, threshold_db: Optional[float] = None,
                 alert_min_conf: Optional[float] = None) -> None:
        self.client = client
        self.acoustic = AcousticSensor(seed=seed + 1, client=client,
                                       occluders=occluders)
        self.visual = VisualThreatSensor(seed=seed + 2, client=client,
                                         occluders=occluders)
        self.magnetic = MagneticThreatSensor(
            seed=seed + 3, threshold_db=threshold_db,
            alert_min_conf=alert_min_conf)
        self.fusion = ThreatSensorFusion(seed=seed + 4)
        self.last_mag_track = MagTrackResult()

    def reset(self) -> None:
        self.acoustic.reset()
        self.visual.reset()
        self.magnetic.reset()
        self.fusion.reset()

    def update(self, drone, threats: Sequence[ThreatEntity], now: float,
               dt: float, weather: WeatherState = CALM) -> List[ThreatTrack]:
        obs: List[SensorObservation] = []
        obs.extend(self.visual.observe(drone, threats, now, weather))
        obs.extend(self.acoustic.observe(drone, threats, now, weather))
        mag_obs = self.magnetic.observe(drone, threats, now, dt, weather)
        obs.extend(mag_obs)
        self.last_mag_track = self.magnetic.last_track
        self.fusion.update(obs, now)
        return self.fusion.tracks

    def inject_perimeter_fixes(self, fixes: Iterable, now: float,
                               friend_id=None) -> None:
        """Inject external Perimeter post fixes into the fused picture."""
        from mag_detector import PerimeterFix
        obs: List[SensorObservation] = []
        for fix in fixes:
            if not getattr(fix, "valid", False):
                continue
            obs.append(SensorObservation(
                kind="drone", category="drone", x=fix.x, y=fix.y, z=0.8,
                confidence=min(1.0, max(0.15, fix.confidence / 100.0)),
                source="perimeter", range_m=fix.error_m, freq_hz=fix.freq_hz,
                timestamp=now))
        self.fusion.update(obs, now)

    def latest_mag_track(self) -> MagTrackResult:
        return self.magnetic.last_track
