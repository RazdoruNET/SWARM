"""Wi-Fi CSI motion/presence sensing fused across swarm ESP-NOW links.

Each CAM node exports raw CSI frames (``WifiCsiPacket``) received from every
probe/beacon transmitter on the shared channel.  A link is identified by the
(receiver drone_id, transmitter MAC) pair.  Motion behind a door/wall shows up
as a fast fluctuation of the subcarrier amplitudes relative to the link's
baseline; the engine turns that into per-link motion scores and an aggregate
presence state.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is a server requirement
    np = None

try:
    from . import config as _config_module
except ImportError:
    import config as _config_module

from protocol import (
    SWARM_CSI_FLAG_FIRST_WORD_INVALID,
    SWARM_CSI_MAX_SUBCARRIERS,
    WifiCsiPacket,
)

log = logging.getLogger("wifi_sensing")

LinkKey = Tuple[int, str]

_MAX_BUF_FRAMES = 512


@dataclass
class LinkActivity:
    rx_id: int
    tx_mac: str
    score: float = 0.0
    motion: bool = False
    peak_hz: float = 0.0
    frames: int = 0
    n_subcarriers: int = 0
    rssi_dbm: int = 0
    channel: int = 0
    sample_hz: float = 0.0
    last_seen: float = 0.0
    classification: str = "none"
    confidence: float = 0.0
    path: str = "direct"
    zone: str = ""
    snr_db: Optional[float] = None
    features: Dict[str, Any] = field(default_factory=dict)
    spectrogram: Optional[dict] = None


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _fuse_confidence(values: List[float]) -> float:
    acc = 1.0
    for value in values:
        acc *= 1.0 - _clamp01(value)
    return 1.0 - acc


def _zone_for(rx_id: int, tx_mac: str) -> str:
    tail = (tx_mac or "")[-6:] or "unknown"
    return f"rx{int(rx_id)}-{tail}"


class _LinkBuffer:
    def __init__(self, rx_id: int, tx_mac: str) -> None:
        self.rx_id = rx_id
        self.tx_mac = tx_mac
        self.times: Deque[float] = deque(maxlen=_MAX_BUF_FRAMES)
        self.amps: Deque[object] = deque(maxlen=_MAX_BUF_FRAMES)
        self.n_subcarriers = 0
        self.last_eval = -1e9
        self.score = 0.0
        self.baseline = None
        self.motion = False
        self.peak_hz = 0.0
        self.sample_hz = 0.0
        self.rssi_dbm = 0
        self.noise_floor_dbm = 0
        self.channel = 0
        self.last_seen = 0.0
        self.classification = "none"
        self.confidence = 0.0
        self.features: Dict[str, Any] = {}
        self.path = "direct"
        self.spectrogram: Optional[dict] = None
        self.zone = _zone_for(rx_id, tx_mac)

    def push(self, now: float, amps) -> None:
        n = len(amps)
        if self.n_subcarriers != n:
            self.times.clear()
            self.amps.clear()
            self.n_subcarriers = n
            self.peak_hz = 0.0
            self.spectrogram = None
        self.times.append(now)
        self.amps.append(amps)
        self.last_seen = now

    @property
    def snr_db(self) -> Optional[float]:
        if not self.noise_floor_dbm:
            return None
        return float(self.rssi_dbm - self.noise_floor_dbm)

    def classify_path(self, cfg) -> str:
        """Coarse link path class from RSSI plus SNR signal features.

        This is a link-quality proxy, not ray tracing: weak RSSI/SNR means the
        direct path is likely blocked by a wall or heavy furniture.
        """
        wall_rssi = float(getattr(cfg, "csi_wall_rssi_dbm", -72.0))
        direct_rssi = float(getattr(cfg, "csi_direct_rssi_dbm", -60.0))
        wall_snr = float(getattr(cfg, "csi_wall_snr_db", 15.0))
        direct_snr = float(getattr(cfg, "csi_direct_snr_db", 25.0))
        snr = self.snr_db
        if self.rssi_dbm <= wall_rssi or (snr is not None and snr < wall_snr):
            path = "behind_wall"
        elif self.rssi_dbm < direct_rssi or (snr is not None and snr < direct_snr):
            path = "attenuated"
        else:
            path = "direct"
        self.path = path
        return path

    def prune(self, cutoff: float) -> None:
        while self.times and self.times[0] < cutoff:
            self.times.popleft()
            self.amps.popleft()

    def _reset_eval(self) -> None:
        self.score = 0.0
        self.peak_hz = 0.0
        self.motion = False
        self.classification = "none"
        self.confidence = 0.0
        self.features = {}
        self.spectrogram = None

    def evaluate(self, now: float, cfg, force: bool = False) -> None:
        if np is None:
            return
        if not force and (now - self.last_eval) < cfg.csi_score_interval_s:
            return
        self.last_eval = now
        self.prune(now - cfg.csi_window_s)
        self.classify_path(cfg)
        n = len(self.amps)
        min_frames = max(2, getattr(cfg, "csi_min_frames", 8))
        if n < min_frames:
            self._reset_eval()
            return
        mat = np.asarray(self.amps, dtype=np.float64)
        times = np.asarray(self.times, dtype=np.float64)
        span = float(times[-1] - times[0])
        if span > 0.0:
            self.sample_hz = (n - 1) / span
        mean_amp = mat.mean(axis=0)
        scale = float(mean_amp.mean())
        if scale <= 1e-6:
            self._reset_eval()
            return
        resid = mat - mean_amp
        self.score = float(np.sqrt(np.mean(resid * resid)) / scale)

        uniform, fs, _grid = self._uniform_matrix(times, resid)
        spec = self._spectral_features(uniform, fs, cfg) if uniform is not None else None
        periodicity = self._periodicity(uniform, fs, cfg) if uniform is not None else 0.0
        if spec is not None:
            self.peak_hz = spec["peak_hz"]
            self.features = {
                "human_band_ratio": round(spec["human_band_ratio"], 4),
                "high_band_ratio": round(spec["high_band_ratio"], 4),
                "spectral_concentration": round(spec["spectral_concentration"], 4),
                "periodicity": round(periodicity, 4),
                "in_human_band": spec["in_human_band"],
                "snr_db": (round(self.snr_db, 1)
                           if self.snr_db is not None else None),
            }
        else:
            self.peak_hz = 0.0
            self.features = {
                "human_band_ratio": 0.0,
                "high_band_ratio": 0.0,
                "spectral_concentration": 0.0,
                "periodicity": round(periodicity, 4),
                "in_human_band": False,
                "snr_db": (round(self.snr_db, 1)
                           if self.snr_db is not None else None),
            }
        # Per-link adaptive baseline: static links (including noisy constant
        # senders with mixed frame formats) settle at their own noise floor,
        # so only a sharp rise above it counts as motion.
        if self.baseline is None:
            self.baseline = self.score
        threshold = max(getattr(cfg, "csi_motion_threshold", 0.03),
                        self.baseline * 1.4 + 0.04)
        self.motion = n >= min_frames and self.score >= threshold
        if not self.motion:
            self.baseline += 0.002 * (self.score - self.baseline)
        self._classify(cfg, threshold)
        if uniform is not None:
            self.spectrogram = self._build_spectrogram(uniform, fs, cfg)
        else:
            self.spectrogram = None

    @staticmethod
    def _uniform_matrix(times, resid):
        n = len(times)
        if n < 8:
            return None, 0.0, None
        span = float(times[-1] - times[0])
        if span < 0.2:
            return None, 0.0, None
        dts = np.diff(times)
        dt = float(np.median(dts)) if len(dts) else 0.0
        if dt <= 1e-4:
            return None, 0.0, None
        fs = min(250.0, max(4.0, 1.0 / dt))
        grid = np.arange(0.0, span, 1.0 / fs)
        if len(grid) < 8:
            return None, 0.0, None
        t_rel = times - times[0]
        mat = np.asarray(resid, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat[:, None]
        cols = []
        for i in range(mat.shape[1]):
            col = np.interp(grid, t_rel, mat[:, i])
            col = col - col.mean()
            cols.append(col)
        uniform = np.column_stack(cols) if cols else np.zeros((len(grid), 0))
        return uniform, fs, grid

    @staticmethod
    def _spectral_features(uniform, fs: float, cfg) -> Optional[dict]:
        n = len(uniform)
        if n < 8 or uniform.shape[1] == 0:
            return None
        window = np.hanning(n)
        fft = np.fft.rfft(uniform * window[:, None], axis=0)
        power = (np.abs(fft) ** 2).mean(axis=1)
        freqs = np.fft.rfftfreq(n, 1.0 / fs)
        human_min = float(getattr(cfg, "csi_human_min_hz", 0.2))
        human_max = float(getattr(cfg, "csi_human_max_hz", 4.0))
        max_f = min(50.0, fs * 0.5)
        search_lo = max(0.05, human_min)
        band = (freqs >= search_lo) & (freqs <= max_f)
        if not np.any(band):
            return None
        band_idx = np.flatnonzero(band)
        rel_idx = int(np.argmax(power[band]))
        peak_idx = int(band_idx[rel_idx])
        peak_hz = float(freqs[peak_idx])
        total = float(power[band].sum())
        if total <= 1e-12:
            return {
                "peak_hz": 0.0,
                "human_band_ratio": 0.0,
                "high_band_ratio": 0.0,
                "spectral_concentration": 0.0,
                "in_human_band": False,
            }
        human_mask = ((freqs >= human_min) & (freqs <= human_max) &
                      (freqs <= max_f))
        high_mask = (freqs > human_max) & (freqs <= max_f)
        return {
            "peak_hz": peak_hz,
            "human_band_ratio": float(power[human_mask].sum() / total),
            "high_band_ratio": float(power[high_mask].sum() / total),
            "spectral_concentration": float(power[peak_idx] / total),
            "in_human_band": human_min <= peak_hz <= human_max,
        }

    @staticmethod
    def _periodicity(uniform, fs: float, cfg) -> float:
        if uniform is None or len(uniform) < 8:
            return 0.0
        y = uniform.mean(axis=1)
        y = y - y.mean()
        if float(np.dot(y, y)) <= 1e-12:
            return 0.0
        n = len(y)
        nfft = 1 << int(np.ceil(np.log2(max(2, 2 * n - 1))))
        spec = np.fft.rfft(y, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:n]
        if ac[0] <= 1e-12:
            return 0.0
        ac = ac / ac[0]
        human_min = max(0.05, float(getattr(cfg, "csi_human_min_hz", 0.2)))
        human_max = max(human_min + 0.1,
                        float(getattr(cfg, "csi_human_max_hz", 4.0)))
        min_lag = max(1, int(round(fs / human_max)))
        max_lag = min(n - 1, max(min_lag + 1, int(round(fs / human_min))))
        if max_lag <= min_lag:
            return 0.0
        value = float(np.max(ac[min_lag:max_lag + 1]))
        return _clamp01(value)

    def _classify(self, cfg, threshold: float) -> None:
        if not self.motion:
            self.classification = "none"
            ratio = self.score / max(float(threshold), 1e-6)
            self.confidence = round(_clamp01(1.0 - ratio), 3)
            return
        human_min = float(getattr(cfg, "csi_human_min_hz", 0.2))
        human_max = float(getattr(cfg, "csi_human_max_hz", 4.0))
        human_ratio_min = float(getattr(cfg, "csi_human_band_ratio_min", 0.35))
        periodicity_min = float(getattr(cfg, "csi_periodicity_min", 0.25))
        peak_min = float(getattr(cfg, "csi_spectral_peak_min", 0.15))
        high_ratio_min = float(getattr(cfg, "csi_interference_high_ratio", 0.45))
        human_ratio = float(self.features.get("human_band_ratio", 0.0))
        high_ratio = float(self.features.get("high_band_ratio", 0.0))
        periodicity = float(self.features.get("periodicity", 0.0))
        concentration = float(self.features.get("spectral_concentration", 0.0))
        in_band = human_min <= self.peak_hz <= human_max
        periodic = periodicity >= periodicity_min or concentration >= peak_min
        high_freq = self.peak_hz > human_max and high_ratio >= high_ratio_min
        human_evidence = _clamp01(0.45 * human_ratio +
                                  0.35 * periodicity +
                                  0.20 * (1.0 if in_band else 0.0))
        human_deficit = 1.0 - min(1.0, human_ratio / max(human_ratio_min, 1e-6))
        interference_evidence = _clamp01(
            0.35 * high_ratio +
            0.30 * (1.0 - periodicity) +
            0.20 * (1.0 if self.peak_hz > human_max else 0.0) +
            0.15 * human_deficit)
        if high_freq:
            self.classification = "interference"
            self.confidence = round(interference_evidence, 3)
        elif human_ratio < human_ratio_min and not periodic:
            self.classification = "interference"
            self.confidence = round(interference_evidence, 3)
        elif in_band and (human_ratio >= human_ratio_min or periodic):
            self.classification = "human"
            self.confidence = round(human_evidence, 3)
        elif human_ratio >= human_ratio_min:
            # Low-frequency energy dominates even if the peak search snapped
            # to a neighbouring band edge (e.g. slow breathing).
            self.classification = "human"
            self.confidence = round(human_evidence, 3)
        else:
            self.classification = "interference"
            self.confidence = round(interference_evidence, 3)

    @staticmethod
    def _build_spectrogram(uniform, fs: float, cfg) -> Optional[dict]:
        n = len(uniform)
        n_sub = uniform.shape[1] if uniform.ndim == 2 else 0
        if n < 8 or n_sub == 0:
            return None
        t_bins = max(2, int(getattr(cfg, "csi_spec_time_bins", 12)))
        f_bins = max(2, int(getattr(cfg, "csi_spec_freq_bins", 16)))
        max_hz = min(float(getattr(cfg, "csi_spec_max_hz", 20.0)), fs * 0.5)
        if max_hz <= 0.0:
            return None
        nfft = min(64, 1 << int(np.floor(np.log2(max(8, n)))))
        if nfft > n:
            nfft = n
        if nfft < 8:
            return None
        window = np.hanning(nfft)
        starts = np.linspace(0, n - nfft, t_bins).round().astype(int)
        frames = []
        for start in starts:
            seg = uniform[start:start + nfft, :]
            seg = (seg - seg.mean(axis=0)) * window[:, None]
            fft = np.fft.rfft(seg, axis=0)
            frames.append((np.abs(fft) ** 2).mean(axis=1))
        spec = np.vstack(frames)
        fft_freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        edges = np.linspace(0.0, max_hz, f_bins + 1)
        out = np.zeros((t_bins, f_bins), dtype=np.float64)
        for b in range(f_bins):
            lo, hi = float(edges[b]), float(edges[b + 1])
            if b == f_bins - 1:
                mask = (fft_freqs >= lo) & (fft_freqs <= hi)
            else:
                mask = (fft_freqs >= lo) & (fft_freqs < hi)
            if np.any(mask):
                out[:, b] = spec[:, mask].mean(axis=1)
            else:
                idx = int(np.argmin(np.abs(fft_freqs - 0.5 * (lo + hi))))
                out[:, b] = spec[:, idx]
        peak = float(out.max())
        if peak <= 1e-12:
            db = np.full_like(out, -60.0)
        else:
            db = 10.0 * np.log10(np.clip(out / peak, 1e-6, 1.0))
            db = np.clip(db, -60.0, 0.0)
        centers = (edges[:-1] + edges[1:]) / 2.0
        span_s = n / fs if fs > 0 else 0.0
        t_edges = np.linspace(0.0, span_s, t_bins + 1)
        t_centers = (t_edges[:-1] + t_edges[1:]) / 2.0
        return {
            "shape": [int(t_bins), int(f_bins)],
            "freq_hz": [round(float(v), 2) for v in centers],
            "time_s": [round(float(v), 3) for v in t_centers],
            "power_db": [[round(float(v), 1) for v in row] for row in db],
            "scale": "dB_rel_max",
            "max_hz": round(float(max_hz), 2),
            "sample_hz": round(float(fs), 1),
        }

    @staticmethod
    def _dominant_hz(times, resid) -> float:
        n = len(times)
        if n < 8:
            return 0.0
        span = float(times[-1] - times[0])
        if span < 0.2:
            return 0.0
        dts = np.diff(times)
        dt = float(np.median(dts)) if len(dts) else 0.0
        if dt <= 1e-4:
            return 0.0
        fs = min(250.0, max(4.0, 1.0 / dt))
        grid = np.arange(0.0, span, 1.0 / fs)
        if len(grid) < 8:
            return 0.0
        signal = resid.mean(axis=1)
        uniform = np.interp(grid, times - times[0], signal)
        uniform = uniform - uniform.mean()
        window = np.hanning(len(uniform))
        spectrum = np.abs(np.fft.rfft(uniform * window)) ** 2
        freqs = np.fft.rfftfreq(len(uniform), 1.0 / fs)
        band = (freqs >= 0.5) & (freqs <= min(50.0, fs * 0.5))
        if not np.any(band):
            return 0.0
        idx = int(np.argmax(spectrum[band]))
        return float(freqs[band][idx])


class WifiSensingEngine:
    """Aggregates per-link CSI motion scores into a presence state."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.links: Dict[LinkKey, _LinkBuffer] = {}
        self.packets = 0
        self.bad_packets = 0
        self.last_motion_time = -1e9
        self.motion = False
        self.presence = False
        self._prev_motion = False
        self._prev_presence = False
        self._transitions: Deque[str] = deque(maxlen=32)

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.cfg, "csi_enabled", True))

    def ingest(self, pkt: WifiCsiPacket, addr, now: float) -> Optional[LinkActivity]:
        if not self.enabled:
            return None
        if not pkt.valid():
            self.bad_packets += 1
            return None
        amps = pkt.amplitudes()
        if pkt.flags & SWARM_CSI_FLAG_FIRST_WORD_INVALID and len(amps) > 2:
            amps = amps[2:]
        if len(amps) < 4 or len(amps) > SWARM_CSI_MAX_SUBCARRIERS:
            self.bad_packets += 1
            return None
        tx_mac = pkt.tx_mac.hex()
        key: LinkKey = (int(pkt.drone_id), tx_mac)
        buf = self.links.get(key)
        if buf is None:
            buf = _LinkBuffer(key[0], tx_mac)
            self.links[key] = buf
        buf.rssi_dbm = int(pkt.rssi_dbm)
        buf.noise_floor_dbm = int(pkt.noise_floor_dbm)
        buf.channel = int(pkt.channel)
        buf.push(now, amps)
        buf.evaluate(now, self.cfg)
        self.packets += 1
        self._update_state(now)
        return LinkActivity(
            rx_id=buf.rx_id,
            tx_mac=tx_mac,
            score=buf.score,
            motion=buf.motion,
            peak_hz=buf.peak_hz,
            frames=len(buf.amps),
            n_subcarriers=buf.n_subcarriers,
            rssi_dbm=buf.rssi_dbm,
            channel=buf.channel,
            sample_hz=buf.sample_hz,
            last_seen=buf.last_seen,
            classification=buf.classification,
            confidence=buf.confidence,
            path=buf.path,
            zone=buf.zone,
            snr_db=buf.snr_db,
            features=dict(buf.features),
            spectrogram=buf.spectrogram,
        )

    def expire(self, now: float) -> None:
        timeout = getattr(self.cfg, "csi_link_timeout_s", 2.0)
        stale = [k for k, b in self.links.items() if now - b.last_seen > timeout]
        for key in stale:
            self.links.pop(key, None)
        self._update_state(now)

    def _update_state(self, now: float) -> None:
        self.motion = any(b.motion for b in self.links.values())
        if self.motion:
            self.last_motion_time = now
        timeout = getattr(self.cfg, "csi_presence_timeout_s", 3.0)
        self.presence = self.motion or (now - self.last_motion_time) <= timeout
        if self.motion and not self._prev_motion:
            self._transitions.append("motion_start")
        elif not self.motion and self._prev_motion:
            self._transitions.append("motion_end")
        if self.presence and not self._prev_presence:
            self._transitions.append("presence_start")
        elif not self.presence and self._prev_presence:
            self._transitions.append("presence_end")
        self._prev_motion = self.motion
        self._prev_presence = self.presence

    def pop_transitions(self) -> List[str]:
        out = list(self._transitions)
        self._transitions.clear()
        return out

    def max_score(self) -> float:
        return max((b.score for b in self._visible_buffers()), default=0.0)

    def _visible_buffers(self) -> List[_LinkBuffer]:
        min_frames = getattr(self.cfg, "csi_min_frames", 8)
        return [b for b in self.links.values() if len(b.amps) >= min_frames]

    def links_summary(self, now: Optional[float] = None) -> List[dict]:
        out: List[dict] = []
        for buf in self._visible_buffers():
            age = None
            if now is not None:
                age = round(max(0.0, now - buf.last_seen), 3)
            out.append({
                "rx_id": buf.rx_id,
                "tx_mac": buf.tx_mac,
                "zone": buf.zone,
                "path": buf.path,
                "score": round(buf.score, 4),
                "motion": buf.motion,
                "classification": buf.classification,
                "confidence": round(buf.confidence, 3),
                "peak_hz": round(buf.peak_hz, 2),
                "frames": len(buf.amps),
                "n_subcarriers": buf.n_subcarriers,
                "rssi_dbm": buf.rssi_dbm,
                "channel": buf.channel,
                "sample_hz": round(buf.sample_hz, 1),
                "snr_db": (round(buf.snr_db, 1)
                           if buf.snr_db is not None else None),
                "features": dict(buf.features),
                "spectrogram": buf.spectrogram,
                "last_seen_age_s": age,
            })
        out.sort(key=lambda item: item["score"], reverse=True)
        return out

    def spectrograms(self, now: Optional[float] = None) -> List[dict]:
        """Dedicated compact spectrogram payload per visible link."""
        out: List[dict] = []
        for buf in self._visible_buffers():
            if buf.spectrogram is None:
                continue
            age = None
            if now is not None:
                age = round(max(0.0, now - buf.last_seen), 3)
            out.append({
                "rx_id": buf.rx_id,
                "tx_mac": buf.tx_mac,
                "zone": buf.zone,
                "path": buf.path,
                "score": round(buf.score, 4),
                "classification": buf.classification,
                "confidence": round(buf.confidence, 3),
                "peak_hz": round(buf.peak_hz, 2),
                "last_seen_age_s": age,
                "spectrogram": buf.spectrogram,
            })
        out.sort(key=lambda item: item["score"], reverse=True)
        return out

    def _localization_from(self, visible: List[_LinkBuffer]) -> dict:
        zones: List[dict] = []
        active_zones: List[str] = []
        human_zones: List[str] = []
        interference_zones: List[str] = []
        human_conf: List[float] = []
        interference_conf: List[float] = []
        counts = {"none": 0, "human": 0, "interference": 0}
        paths = {"direct": 0, "attenuated": 0, "behind_wall": 0}
        for buf in visible:
            cls = buf.classification if buf.classification in counts else "none"
            counts[cls] += 1
            if buf.path in paths:
                paths[buf.path] += 1
            zones.append({
                "zone": buf.zone,
                "rx_id": buf.rx_id,
                "tx_mac": buf.tx_mac,
                "path": buf.path,
                "classification": cls,
                "confidence": round(buf.confidence, 3),
                "motion": buf.motion,
                "score": round(buf.score, 4),
                "peak_hz": round(buf.peak_hz, 2),
                "rssi_dbm": buf.rssi_dbm,
            })
            if buf.motion:
                active_zones.append(buf.zone)
            if cls == "human":
                human_zones.append(buf.zone)
                human_conf.append(buf.confidence)
            elif cls == "interference":
                interference_zones.append(buf.zone)
                interference_conf.append(buf.confidence)
        active_zones = list(dict.fromkeys(active_zones))
        human_zones = list(dict.fromkeys(human_zones))
        interference_zones = list(dict.fromkeys(interference_zones))
        human_fused = _fuse_confidence(human_conf)
        interference_fused = _fuse_confidence(interference_conf)
        if human_fused > 0.0 and human_fused >= interference_fused:
            hypothesis = "human"
            confidence = human_fused
        elif interference_fused > 0.0:
            hypothesis = "interference"
            confidence = interference_fused
        else:
            hypothesis = "none"
            confidence = 0.0
        return {
            "active": bool(active_zones),
            "active_zones": active_zones,
            "human_zones": human_zones,
            "interference_zones": interference_zones,
            "zones": zones,
            "hypothesis": hypothesis,
            "dominant_class": hypothesis,
            "confidence": round(confidence, 3),
            "classifications": counts,
            "paths": paths,
            "metric_coordinates": False,
            "note": ("coarse zone-level fusion from CSI links; "
                     "no metric coordinates without actual geometry"),
        }

    def localization_summary(self, now: Optional[float] = None) -> dict:
        return self._localization_from(self._visible_buffers())

    def summary(self, now: Optional[float] = None) -> dict:
        visible = self._visible_buffers()
        active_links = sum(1 for b in visible if b.motion)
        max_score = max((b.score for b in visible), default=0.0)
        age = None
        if self.last_motion_time > -1e8:
            if now is not None:
                age = max(0.0, now - self.last_motion_time)
            else:
                age = 0.0
        localization = self._localization_from(visible)
        return {
            "enabled": self.enabled,
            "packets": self.packets,
            "bad_packets": self.bad_packets,
            "links": len(visible),
            "active_links": active_links,
            "motion": self.motion,
            "presence": self.presence,
            "max_score": max_score,
            "threshold": getattr(self.cfg, "csi_motion_threshold", 0.0),
            "last_motion_age_s": age,
            "active_zones": localization["active_zones"],
            "human_zones": localization["human_zones"],
            "interference_zones": localization["interference_zones"],
            "classifications": localization["classifications"],
            "paths": localization["paths"],
            "localization": localization,
        }
