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
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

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
        self.channel = 0
        self.last_seen = 0.0

    def push(self, now: float, amps) -> None:
        n = len(amps)
        if self.n_subcarriers != n:
            self.times.clear()
            self.amps.clear()
            self.n_subcarriers = n
            self.peak_hz = 0.0
        self.times.append(now)
        self.amps.append(amps)
        self.last_seen = now

    def prune(self, cutoff: float) -> None:
        while self.times and self.times[0] < cutoff:
            self.times.popleft()
            self.amps.popleft()

    def evaluate(self, now: float, cfg, force: bool = False) -> None:
        if np is None:
            return
        if not force and (now - self.last_eval) < cfg.csi_score_interval_s:
            return
        self.last_eval = now
        self.prune(now - cfg.csi_window_s)
        n = len(self.amps)
        min_frames = getattr(cfg, "csi_min_frames", 8)
        if n < max(2, min_frames):
            self.score = 0.0
            self.peak_hz = 0.0
            self.motion = False
            return
        mat = np.asarray(self.amps, dtype=np.float64)
        times = np.asarray(self.times, dtype=np.float64)
        span = float(times[-1] - times[0])
        if span > 0.0:
            self.sample_hz = (n - 1) / span
        mean_amp = mat.mean(axis=0)
        scale = float(mean_amp.mean())
        if scale <= 1e-6:
            self.score = 0.0
            self.peak_hz = 0.0
            self.motion = False
            return
        resid = mat - mean_amp
        self.score = float(np.sqrt(np.mean(resid * resid)) / scale)
        self.peak_hz = self._dominant_hz(times, resid)
        # Per-link adaptive baseline: static links (including noisy constant
        # senders with mixed frame formats) settle at their own noise floor,
        # so only a sharp rise above it counts as motion.
        if self.baseline is None:
            self.baseline = self.score
        threshold = max(getattr(cfg, "csi_motion_threshold", 0.03),
                        self.baseline * 1.4 + 0.04)
        self.motion = n >= cfg.csi_min_frames and self.score >= threshold
        if not self.motion:
            self.baseline += 0.002 * (self.score - self.baseline)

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
                "score": round(buf.score, 4),
                "motion": buf.motion,
                "peak_hz": round(buf.peak_hz, 2),
                "frames": len(buf.amps),
                "n_subcarriers": buf.n_subcarriers,
                "rssi_dbm": buf.rssi_dbm,
                "channel": buf.channel,
                "sample_hz": round(buf.sample_hz, 1),
                "last_seen_age_s": age,
            })
        out.sort(key=lambda item: item["score"], reverse=True)
        return out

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
        }
