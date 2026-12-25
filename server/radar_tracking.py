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

import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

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
class RadarPost:
    """Stationary radar post with a known global position/heading."""

    node_id: int
    x_m: float = 0.0
    y_m: float = 0.0
    z_m: float = 0.0
    yaw_deg: float = 0.0

    def to_dict(self) -> dict:
        return {
            "node_id": int(self.node_id),
            "x_m": round(float(self.x_m), 3),
            "y_m": round(float(self.y_m), 3),
            "z_m": round(float(self.z_m), 3),
            "yaw_deg": round(float(self.yaw_deg), 1),
        }


def _post_from_value(node_id: int, value: Any) -> Optional[RadarPost]:
    if isinstance(value, RadarPost):
        post = value
        if int(post.node_id) != int(node_id):
            post = RadarPost(node_id=int(node_id), x_m=post.x_m,
                             y_m=post.y_m, z_m=post.z_m, yaw_deg=post.yaw_deg)
        return post
    if isinstance(value, dict):
        try:
            return RadarPost(
                node_id=int(node_id),
                x_m=float(value.get("x_m", value.get("x", 0.0))),
                y_m=float(value.get("y_m", value.get("y", 0.0))),
                z_m=float(value.get("z_m", value.get("z", 0.0))),
                yaw_deg=float(value.get("yaw_deg", value.get("yaw", 0.0))),
            )
        except (TypeError, ValueError):
            return None
    if isinstance(value, str):
        parts = [p.strip() for p in value.strip().strip("[]()").split(",")
                 if p.strip()]
        try:
            vals = [float(p) for p in parts]
            return RadarPost(node_id=int(node_id),
                             x_m=vals[0] if len(vals) > 0 else 0.0,
                             y_m=vals[1] if len(vals) > 1 else 0.0,
                             z_m=vals[2] if len(vals) > 2 else 0.0,
                             yaw_deg=vals[3] if len(vals) > 3 else 0.0)
        except (IndexError, TypeError, ValueError):
            return None
    if isinstance(value, (list, tuple)):
        try:
            vals = [float(v) for v in value]
            return RadarPost(node_id=int(node_id),
                             x_m=vals[0] if len(vals) > 0 else 0.0,
                             y_m=vals[1] if len(vals) > 1 else 0.0,
                             z_m=vals[2] if len(vals) > 2 else 0.0,
                             yaw_deg=vals[3] if len(vals) > 3 else 0.0)
        except (IndexError, TypeError, ValueError):
            return None
    return None


def parse_radar_posts(raw: Any) -> Dict[int, RadarPost]:
    """Parse post positions from env string, JSON or iterable config."""
    posts: Dict[int, RadarPost] = {}
    if raw is None:
        return posts
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return posts
        if text[0] in "[{":
            try:
                raw = json.loads(text)
            except (TypeError, ValueError):
                log.warning("Invalid SWARM_RADAR_POSTS JSON: %s", text)
                return posts
        else:
            entries = [e.strip() for e in re.split(r"[;\n]+", text) if e.strip()]
            if entries and ":" in entries[0] and entries[0].split(":", 1)[0].strip().isdigit():
                for entry in entries:
                    if ":" not in entry:
                        continue
                    key, value = entry.split(":", 1)
                    try:
                        nid = int(key.strip())
                    except ValueError:
                        continue
                    post = _post_from_value(nid, value)
                    if post is not None:
                        posts[nid] = post
                return posts
            # Fall through to dict/list parser if the string looks like JSON
            # without a leading bracket (rare).
    if isinstance(raw, dict):
        for key, value in raw.items():
            try:
                nid = int(key)
            except (TypeError, ValueError):
                continue
            post = _post_from_value(nid, value)
            if post is not None:
                posts[nid] = post
        return posts
    if isinstance(raw, (list, tuple, set)):
        for item in raw:
            if isinstance(item, RadarPost):
                posts[int(item.node_id)] = item
            elif isinstance(item, dict):
                try:
                    nid = int(item.get("node_id", item.get("id")))
                except (TypeError, ValueError):
                    continue
                post = _post_from_value(nid, item)
                if post is not None:
                    posts[nid] = post
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    nid = int(item[0])
                except (TypeError, ValueError):
                    continue
                post = _post_from_value(nid, tuple(item[1:]))
                if post is not None:
                    posts[nid] = post
        return posts
    return posts


@dataclass
class RadarGlobalTrack:
    """Fused global target track triangulated from radar post observations."""

    fused_id: int
    target_class: int
    flags: int
    source: int
    x_m: float
    y_m: float
    z_m: float
    range_m: float
    azimuth_deg: float
    elevation_deg: float
    velocity_mps: float
    snr_db: float
    rcs_dbsm: Optional[float]
    confidence: float
    residual_m: float
    posts: List[int] = field(default_factory=list)
    members: Dict[int, dict] = field(default_factory=dict)
    first_seen: float = 0.0
    last_seen: float = 0.0
    assigned_drone_id: Optional[int] = None

    @property
    def fused(self) -> bool:
        return True

    @property
    def node_id(self) -> int:
        return int(self.posts[0]) if self.posts else 0

    @property
    def target_id(self) -> int:
        return int(self.fused_id)

    @property
    def posts_used(self) -> int:
        return len(self.members)

    @property
    def multi_post(self) -> bool:
        return self.posts_used >= 2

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
    source_seq: int = -1
    source_timestamp_ms: int = 0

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
        self.posts: Dict[int, RadarPost] = {}
        self._global_tracks: Dict[int, RadarGlobalTrack] = {}
        self._next_global_id = 1
        raw_posts = getattr(cfg, "radar_posts", None)
        if raw_posts:
            self.configure_posts(raw_posts)

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.cfg, "radar_enabled", True))

    @property
    def fusion_enabled(self) -> bool:
        return bool(getattr(self.cfg, "radar_fusion_enabled", True))

    @property
    def fusion_ready(self) -> bool:
        """Global fusion runs when at least one post position is known."""
        return self.fusion_enabled and bool(self.posts)

    @property
    def fusion_active(self) -> bool:
        """Multi-post mode (legacy single-node assignment is kept below 2)."""
        return self.fusion_enabled and len(self.posts) >= 2

    def _track_ttl_s(self) -> float:
        return float(getattr(self.cfg, "radar_track_ttl_s", 2.0))

    def _node_timeout_s(self) -> float:
        return float(getattr(self.cfg, "radar_node_timeout_s", 5.0))

    def configure_posts(self, posts: Any) -> Dict[int, RadarPost]:
        parsed = parse_radar_posts(posts)
        self.posts = parsed
        self._global_tracks = {}
        self._next_global_id = 1
        if self.posts:
            log.info("Radar posts configured: %s",
                     ", ".join(f"{p.node_id}@({p.x_m:.1f},{p.y_m:.1f},"
                               f"yaw={p.yaw_deg:.0f})"
                               for p in sorted(self.posts.values(),
                                               key=lambda p: p.node_id)))
        return dict(self.posts)

    def _fusion_gate_m(self) -> float:
        return max(0.1, float(getattr(self.cfg, "radar_fusion_gate_m", 4.0)))

    def _to_global(self, contact: RadarContact) -> Tuple[float, float, float]:
        post = self.posts.get(contact.node_id)
        if post is None:
            return contact.x_m, contact.y_m, contact.z_m
        psi = math.radians(post.yaw_deg)
        c, s = math.cos(psi), math.sin(psi)
        gx = post.x_m + contact.x_m * c - contact.y_m * s
        gy = post.y_m + contact.x_m * s + contact.y_m * c
        gz = post.z_m + contact.z_m
        return gx, gy, gz

    @staticmethod
    def _labels_compatible(a: RadarContact, b: RadarContact) -> bool:
        la, lb = a.label, b.label
        return la == lb or la == "unknown" or lb == "unknown"

    def _fuse_global(self, now: float) -> List[RadarGlobalTrack]:
        if not self.fusion_ready:
            self._global_tracks = {}
            return []
        active = self.active_tracks(now)
        items = []
        for contact in active:
            if contact.node_id not in self.posts:
                continue
            gx, gy, gz = self._to_global(contact)
            items.append({"contact": contact, "x": gx, "y": gy, "z": gz})
        items.sort(key=lambda it: (it["contact"].node_id,
                                   it["contact"].target_id))
        gate = self._fusion_gate_m()
        clusters: List[List[dict]] = []
        for item in items:
            contact = item["contact"]
            best_idx: Optional[int] = None
            best_dist = gate
            for idx, cluster in enumerate(clusters):
                if any(m["contact"].node_id == contact.node_id
                       for m in cluster):
                    continue
                if any(not self._labels_compatible(contact, m["contact"])
                       for m in cluster):
                    continue
                cx = sum(m["x"] for m in cluster) / len(cluster)
                cy = sum(m["y"] for m in cluster) / len(cluster)
                cz = sum(m["z"] for m in cluster) / len(cluster)
                dist = math.sqrt((item["x"] - cx) ** 2 +
                                 (item["y"] - cy) ** 2 +
                                 (item["z"] - cz) ** 2)
                if dist <= best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is None:
                clusters.append([item])
            else:
                clusters[best_idx].append(item)

        old_tracks = dict(self._global_tracks)
        used_old = set()
        new_tracks: Dict[int, RadarGlobalTrack] = {}
        clusters.sort(key=lambda cl: (
            min(m["contact"].node_id for m in cl),
            min(m["contact"].target_id for m in cl),
            round(sum(m["x"] for m in cl) / len(cl), 3),
            round(sum(m["y"] for m in cl) / len(cl), 3),
        ))
        for cluster in clusters:
            contacts = [m["contact"] for m in cluster]
            keys = {(c.node_id, c.target_id) for c in contacts}
            cx = sum(m["x"] for m in cluster) / len(cluster)
            cy = sum(m["y"] for m in cluster) / len(cluster)
            cz = sum(m["z"] for m in cluster) / len(cluster)
            best_old: Optional[int] = None
            best_score: Optional[Tuple[int, float]] = None
            for oid, ot in old_tracks.items():
                if oid in used_old:
                    continue
                old_keys = {(nid, int(m.get("target_id", -1)))
                            for nid, m in ot.members.items()}
                shared = len(keys & old_keys)
                dist = math.sqrt((cx - ot.x_m) ** 2 +
                                 (cy - ot.y_m) ** 2 +
                                 (cz - ot.z_m) ** 2)
                if shared == 0 and dist > gate:
                    continue
                score = (shared, -dist)
                if best_score is None or score > best_score:
                    best_score = score
                    best_old = oid
            if best_old is None:
                fid = self._next_global_id
                self._next_global_id += 1
            else:
                fid = best_old
                used_old.add(best_old)
                self._next_global_id = max(self._next_global_id, fid + 1)

            weights = [max(0.05, float(c.confidence)) for c in contacts]
            wsum = sum(weights)
            x_m = sum(w * m["x"] for w, m in zip(weights, cluster)) / wsum
            y_m = sum(w * m["y"] for w, m in zip(weights, cluster)) / wsum
            z_m = sum(w * m["z"] for w, m in zip(weights, cluster)) / wsum
            residual_m = math.sqrt(sum(
                w * ((m["x"] - x_m) ** 2 + (m["y"] - y_m) ** 2 +
                     (m["z"] - z_m) ** 2)
                for w, m in zip(weights, cluster)) / wsum)
            range_m = math.sqrt(x_m * x_m + y_m * y_m + z_m * z_m)
            azimuth_deg = (math.degrees(math.atan2(y_m, x_m))
                           if range_m > 1e-6 else 0.0)
            elevation_deg = (math.degrees(math.atan2(
                z_m, math.hypot(x_m, y_m))) if range_m > 1e-6 else 0.0)
            velocity_mps = sum(
                w * float(c.velocity_mps) for w, c in zip(weights, contacts)
            ) / wsum
            snr_db = sum(
                w * float(c.snr_db) for w, c in zip(weights, contacts)
            ) / wsum
            rcs_vals = [c.rcs_dbsm for c in contacts if c.rcs_dbsm is not None]
            rcs_dbsm = (sum(w * float(c.rcs_dbsm)
                            for w, c in zip(weights, contacts)
                            if c.rcs_dbsm is not None) /
                        max(1e-9, sum(w for w, c in zip(weights, contacts)
                                      if c.rcs_dbsm is not None))
                        if rcs_vals else None)
            uav = any(c.is_uav for c in contacts)
            human = any(c.is_human for c in contacts)
            if uav:
                target_class = SWARM_RADAR_CLASS_UAV
            elif human:
                target_class = SWARM_RADAR_CLASS_HUMAN
            else:
                target_class = int(contacts[0].target_class)
            flags = 0
            for c in contacts:
                flags |= int(c.flags)
            if len(contacts) == 1:
                confidence = float(contacts[0].confidence)
            else:
                mean_conf = sum(float(c.confidence) for c in contacts) / len(contacts)
                combined = min(1.0, mean_conf * (1.0 + 0.1 * (len(contacts) - 1)))
                penalty = max(0.5, 1.0 - (residual_m / gate) * 0.5) if gate > 0 else 1.0
                confidence = max(0.0, min(1.0, combined * penalty))
            posts = sorted({c.node_id for c in contacts})
            members: Dict[int, dict] = {}
            for m, c in zip(cluster, contacts):
                members[c.node_id] = {
                    "node_id": int(c.node_id),
                    "target_id": int(c.target_id),
                    "x_m": round(m["x"], 3),
                    "y_m": round(m["y"], 3),
                    "z_m": round(m["z"], 3),
                    "local_x_m": round(c.x_m, 3),
                    "local_y_m": round(c.y_m, 3),
                    "local_z_m": round(c.z_m, 3),
                    "range_m": round(c.range_m, 3),
                    "azimuth_deg": round(c.azimuth_deg, 1),
                    "elevation_deg": round(c.elevation_deg, 1),
                    "confidence": round(c.confidence, 3),
                    "snr_db": round(c.snr_db, 1),
                    "velocity_mps": round(c.velocity_mps, 2),
                    "last_seen": c.last_seen,
                }
            old = old_tracks.get(fid)
            track = RadarGlobalTrack(
                fused_id=fid,
                target_class=target_class,
                flags=flags,
                source=int(contacts[0].source),
                x_m=x_m,
                y_m=y_m,
                z_m=z_m,
                range_m=range_m,
                azimuth_deg=azimuth_deg,
                elevation_deg=elevation_deg,
                velocity_mps=velocity_mps,
                snr_db=snr_db,
                rcs_dbsm=rcs_dbsm,
                confidence=confidence,
                residual_m=residual_m,
                posts=posts,
                members=members,
                first_seen=min(float(c.first_seen) for c in contacts),
                last_seen=max(float(c.last_seen) for c in contacts),
                assigned_drone_id=(old.assigned_drone_id if old is not None else None),
            )
            new_tracks[fid] = track
        self._global_tracks = new_tracks
        return list(new_tracks.values())

    def global_tracks(self, now: Optional[float] = None) -> List[RadarGlobalTrack]:
        if now is None:
            now = time.monotonic()
        if not self.fusion_ready:
            return []
        self._fuse_global(now)
        return [t for t in self._global_tracks.values()
                if now - t.last_seen <= self._track_ttl_s()]

    def global_uav_tracks(self, now: Optional[float] = None) -> List[RadarGlobalTrack]:
        tracks = [t for t in self.global_tracks(now) if t.is_uav]
        tracks.sort(key=lambda t: (t.range_m, t.fused_id))
        return tracks

    def global_tracks_summary(self, now: Optional[float] = None) -> List[dict]:
        if now is None:
            now = time.monotonic()
        out = []
        for t in sorted(self.global_tracks(now),
                        key=lambda x: (x.range_m, x.fused_id)):
            out.append({
                "track_id": int(t.fused_id),
                "target_id": int(t.fused_id) & 0xFF,
                "primary_node_id": int(t.node_id),
                "source": int(t.source),
                "class": t.label,
                "x_m": round(t.x_m, 2),
                "y_m": round(t.y_m, 2),
                "z_m": round(t.z_m, 2),
                "range_m": round(t.range_m, 2),
                "azimuth_deg": round(t.azimuth_deg, 1),
                "elevation_deg": round(t.elevation_deg, 1),
                "velocity_mps": round(t.velocity_mps, 2),
                "snr_db": round(t.snr_db, 1),
                "confidence": round(t.confidence, 3),
                "residual_m": round(t.residual_m, 3),
                "posts_used": int(t.posts_used),
                "posts": list(t.posts),
                "multi_post": bool(t.multi_post),
                "members": [dict(v) for v in t.members.values()],
                "age_s": round(max(0.0, now - t.last_seen), 2),
                "assigned_drone_id": t.assigned_drone_id,
            })
        return out

    def _assign_fused_interceptors(self, ids: List[int],
                                   now: float) -> Dict[int, RadarGlobalTrack]:
        uavs = self.global_uav_tracks(now)
        used = set()
        out: Dict[int, RadarGlobalTrack] = {}
        for track in uavs:
            did = track.assigned_drone_id
            if did in ids and did not in used:
                out[did] = track
                used.add(did)
        for track in uavs:
            if track.assigned_drone_id in used:
                continue
            free = [d for d in ids if d not in used]
            if not free:
                break
            did = free[0]
            track.assigned_drone_id = did
            out[did] = track
            used.add(did)
        ttl = self._track_ttl_s()
        for track in self._global_tracks.values():
            if not track.is_uav or now - track.last_seen > ttl:
                track.assigned_drone_id = None
        for contact in self.tracks.values():
            contact.assigned_drone_id = None
        return out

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
        if contact is not None:
            if contact.source_seq >= 0 and (
                    int(pkt.seq) != 0 or int(pkt.timestamp_ms) != 0):
                seq_delta = (int(pkt.seq) - contact.source_seq) & 0xFFFF
                timestamp_changed = (
                    int(pkt.timestamp_ms) != contact.source_timestamp_ms)
                if seq_delta == 0 and not timestamp_changed:
                    self.bad_packets += 1
                    return None
                if seq_delta > 32768:
                    self.bad_packets += 1
                    return None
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
        contact.source_seq = int(pkt.seq)
        contact.source_timestamp_ms = int(pkt.timestamp_ms)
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
        if self.fusion_ready:
            self._global_tracks = {
                fid: t for fid, t in self._global_tracks.items()
                if now - t.last_seen <= ttl
            }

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
        if self.fusion_active:
            return self._assign_fused_interceptors(ids, now)  # type: ignore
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
        global_tracks = self.global_tracks(now) if self.fusion_ready else []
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
            "posts": len(self.posts),
            "fusion_active": self.fusion_active,
            "global_tracks": len(global_tracks),
            "global_uav_tracks": sum(1 for t in global_tracks if t.is_uav),
            "multi_post_tracks": sum(1 for t in global_tracks if t.multi_post),
            "posts_detail": [p.to_dict() for p in sorted(
                self.posts.values(), key=lambda p: p.node_id)],
            "nodes_detail": [
                {"node_id": nid, **{k: v for k, v in node.items()
                                   if k != "node_id"}}
                for nid, node in sorted(self.nodes.items())
            ],
        }
