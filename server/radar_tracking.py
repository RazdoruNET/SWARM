"""Server-side radar dome tracker (60 GHz radar gateway over UDP).

The radar nodes produce ``RadarTrackPacket``/``RadarStatusPacket`` frames
(shared/protocol).  A gateway (or the RS-485-to-UDP bridge on the main post)
forwards them to UDP port 5604.  This module keeps the live picture:

* per-node heartbeat and scanner/vital summary;
* per-target Cartesian coordinates relative to the radar node (x forward,
  y left, z up), derived from slant range/azimuth/elevation;
* TTL expiry for stale tracks/nodes;
* deterministic assignment of UAV tracks to interceptor drone IDs.

The tracker is intentionally independent of the vision/coordinator code so it
can be unit-tested without hardware.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from . import config as _config_module
except ImportError:
    import config as _config_module

from protocol import (
    RadarStatusPacket,
    RadarTrackPacket,
    SWARM_RADAR_CLASS_HUMAN,
    SWARM_RADAR_CLASS_UAV,
    SWARM_RADAR_SOURCE_IWR6843,
    SWARM_RADAR_STATUS_FLAG_VITAL_VALID,
    SWARM_RADAR_TRACK_FLAG_HUMAN,
    SWARM_RADAR_TRACK_FLAG_UAV,
    SWARM_RADAR_TRACK_FLAG_VALID,
)

log = logging.getLogger("radar")

TrackKey = Tuple[int, int]  # (node_id, target_id)


@dataclass
class RadarContact:
    node_id: int
    target_id: int
    source: int
    target_class: int
    x_m: float = 0.0
    y_m: float = 0.0
    z_m: float = 0.0
    range_m: float = 0.0
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0
    velocity_mps: float = 0.0
    snr_db: float = 0.0
    rcs_dbsm: Optional[float] = None
    confidence: float = 0.0
    extra_x10: int = 0
    extra_y_x10: int = 0
    zone_mask: int = 0
    flags: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    assigned_drone_id: Optional[int] = None

    @property
    def is_uav(self) -> bool:
        return bool(self.target_class == SWARM_RADAR_CLASS_UAV or
                    (self.flags & SWARM_RADAR_TRACK_FLAG_UAV))

    @property
    def is_human(self) -> bool:
        return bool(self.target_class == SWARM_RADAR_CLASS_HUMAN or
                    (self.flags & SWARM_RADAR_TRACK_FLAG_HUMAN))

    @property
    def label(self) -> str:
        if self.is_uav:
            return "uav"
        if self.is_human:
            return "human"
        return "unknown"


class RadarTracker:
    """Aggregates radar tracks/status packets and assigns UAV interceptors."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.tracks: Dict[TrackKey, RadarContact] = {}
        self.nodes: Dict[int, dict] = {}
        self.packets = 0
        self.bad_packets = 0
        self._uav_count_prev = 0

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.cfg, "radar_enabled", True))

    def _track_ttl_s(self) -> float:
        return float(getattr(self.cfg, "radar_track_ttl_s", 2.0))

    def _node_timeout_s(self) -> float:
        return float(getattr(self.cfg, "radar_node_timeout_s", 5.0))

    @staticmethod
    def _target_id(pkt: RadarTrackPacket) -> int:
        if pkt.source == SWARM_RADAR_SOURCE_IWR6843:
            return int(pkt.target_id) | (int(pkt.reserved0) << 8)
        return int(pkt.target_id)

    def ingest_track(self, pkt: RadarTrackPacket, now: float) -> Optional[RadarContact]:
        if not self.enabled or not pkt.valid():
            self.bad_packets += 1
            return None
        self.packets += 1
        tid = self._target_id(pkt)
        key: TrackKey = (int(pkt.node_id), tid)
        contact = self.tracks.get(key)
        if contact is None:
            contact = RadarContact(node_id=int(pkt.node_id), target_id=tid,
                                   source=int(pkt.source),
                                   target_class=int(pkt.target_class),
                                   first_seen=now)
            self.tracks[key] = contact
        contact.source = int(pkt.source)
        contact.target_class = int(pkt.target_class)
        contact.flags = int(pkt.flags)
        contact.range_m = max(0.0, float(pkt.range_mm) / 1000.0)
        contact.azimuth_deg = float(pkt.azimuth_mdeg) / 1000.0
        contact.elevation_deg = float(pkt.elevation_mdeg) / 1000.0
        az = math.radians(contact.azimuth_deg)
        el = math.radians(contact.elevation_deg)
        r = contact.range_m
        contact.x_m = r * math.cos(el) * math.cos(az)
        contact.y_m = r * math.cos(el) * math.sin(az)
        contact.z_m = r * math.sin(el)
        contact.velocity_mps = float(pkt.velocity_mm_s) / 1000.0
        contact.snr_db = float(pkt.snr_db_x10) / 10.0
        contact.rcs_dbsm = (None if int(pkt.rcs_dbsm_x10) == -32768
                            else float(pkt.rcs_dbsm_x10) / 10.0)
        contact.confidence = float(pkt.confidence) / 100.0
        contact.extra_x10 = int(pkt.extra_x10)
        contact.extra_y_x10 = int(pkt.extra_y_x10)
        contact.zone_mask = int(pkt.zone_mask)
        contact.last_seen = now
        return contact

    def ingest_status(self, pkt: RadarStatusPacket, now: float) -> Optional[dict]:
        if not self.enabled or not pkt.valid():
            self.bad_packets += 1
            return None
        self.packets += 1
        node_id = int(pkt.node_id)
        node = {
            "node_id": node_id,
            "source": int(pkt.source),
            "state": int(pkt.state),
            "flags": int(pkt.flags),
            "target_count": int(pkt.target_count),
            "pan_deg": float(pkt.pan_mdeg) / 1000.0,
            "tilt_deg": float(pkt.tilt_mdeg) / 1000.0,
            "breath_bpm": float(pkt.breath_bpm_x10) / 10.0,
            "heart_bpm": float(pkt.heart_bpm_x10) / 10.0,
            "vital_confidence": float(pkt.vital_confidence) / 100.0,
            "vital_valid": bool(pkt.flags & SWARM_RADAR_STATUS_FLAG_VITAL_VALID),
            "noise_floor_db": float(pkt.noise_floor_db_x10) / 10.0,
            "temperature_c": float(pkt.temperature_c_x10) / 10.0,
            "uptime_ms": int(pkt.uptime_ms),
            "last_seen": now,
        }
        self.nodes[node_id] = node
        return node

    def ingest_packet(self, pkt, now: float):
        if isinstance(pkt, RadarTrackPacket):
            return self.ingest_track(pkt, now)
        if isinstance(pkt, RadarStatusPacket):
            return self.ingest_status(pkt, now)
        self.bad_packets += 1
        return None

    def expire(self, now: float) -> None:
        ttl = self._track_ttl_s()
        stale = [k for k, c in self.tracks.items() if now - c.last_seen > ttl]
        for key in stale:
            self.tracks.pop(key, None)
        timeout = self._node_timeout_s()
        stale_nodes = [nid for nid, n in self.nodes.items()
                       if now - float(n.get("last_seen", 0.0)) > timeout]
        for nid in stale_nodes:
            self.nodes.pop(nid, None)

    def active_tracks(self, now: Optional[float] = None) -> List[RadarContact]:
        if now is None:
            now = time.monotonic()
        return [c for c in self.tracks.values()
                if now - c.last_seen <= self._track_ttl_s()]

    def uav_tracks(self, now: Optional[float] = None) -> List[RadarContact]:
        tracks = [c for c in self.active_tracks(now) if c.is_uav]
        tracks.sort(key=lambda c: (c.range_m, c.node_id, c.target_id))
        return tracks

    def assign_interceptors(self, drone_ids: Iterable[int],
                            now: Optional[float] = None) -> Dict[int, RadarContact]:
        """Deterministically assign UAV tracks to available interceptor IDs.

        Closest UAV tracks get the first drone IDs in ascending order.  The
        assignment is stable for tracks that are already assigned and still
        alive; new tracks fill the remaining drones.
        """
        if now is None:
            now = time.monotonic()
        ids = sorted(int(d) for d in drone_ids)
        if not ids:
            return {}
        uavs = self.uav_tracks(now)
        used = set()
        out: Dict[int, RadarContact] = {}
        for contact in uavs:
            did = contact.assigned_drone_id
            if did in ids and did not in used:
                out[did] = contact
                used.add(did)
        for contact in uavs:
            if contact.assigned_drone_id in used:
                continue
            free = [d for d in ids if d not in used]
            if not free:
                break
            did = free[0]
            contact.assigned_drone_id = did
            out[did] = contact
            used.add(did)
        for contact in self.tracks.values():
            if not contact.is_uav or now - contact.last_seen > self._track_ttl_s():
                if contact.assigned_drone_id is not None:
                    contact.assigned_drone_id = None
        return out

    def tracks_summary(self, now: Optional[float] = None) -> List[dict]:
        if now is None:
            now = time.monotonic()
        out = []
        for c in sorted(self.active_tracks(now),
                        key=lambda x: (x.range_m, x.node_id, x.target_id)):
            out.append({
                "node_id": c.node_id,
                "target_id": c.target_id,
                "source": c.source,
                "class": c.label,
                "x_m": round(c.x_m, 2),
                "y_m": round(c.y_m, 2),
                "z_m": round(c.z_m, 2),
                "range_m": round(c.range_m, 2),
                "azimuth_deg": round(c.azimuth_deg, 1),
                "elevation_deg": round(c.elevation_deg, 1),
                "velocity_mps": round(c.velocity_mps, 2),
                "snr_db": round(c.snr_db, 1),
                "confidence": round(c.confidence, 2),
                "age_s": round(max(0.0, now - c.last_seen), 2),
                "assigned_drone_id": c.assigned_drone_id,
            })
        return out

    def summary(self, now: Optional[float] = None) -> dict:
        if now is None:
            now = time.monotonic()
        tracks = self.active_tracks(now)
        uavs = [c for c in tracks if c.is_uav]
        humans = [c for c in tracks if c.is_human]
        return {
            "enabled": self.enabled,
            "nodes": len(self.nodes),
            "tracks": len(tracks),
            "uav_tracks": len(uavs),
            "human_tracks": len(humans),
            "max_range_m": round(max((c.range_m for c in tracks), default=0.0), 2),
            "packets": self.packets,
            "bad_packets": self.bad_packets,
            "uav_alert": bool(uavs),
            "nodes_detail": [
                {"node_id": nid, **{k: v for k, v in node.items()
                                   if k != "node_id"}}
                for nid, node in sorted(self.nodes.items())
            ],
        }
