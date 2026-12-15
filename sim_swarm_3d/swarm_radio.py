"""Simulated ESP-NOW radio medium between virtual drones.

Everything exchanged on the air is encoded with the real binary packet
classes from ``shared/protocol.py`` (SwarmBeaconPacket / SwarmMissionPacket /
SwarmRelayPacket).  RSSI is derived from the 3D distance between drones with
a log-distance path-loss model, and multi-hop relay paths are computed with a
TTL-limited BFS.  Coordinates/velocity vectors are attached as simulated
radio metadata (the real beacon carries velocity, yaw, altitude, battery and
distance-to-target; the simulator knows exact positions for avoidance).
"""

from __future__ import annotations

import math
import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

_SHARED = Path(__file__).resolve().parent.parent / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from protocol import (
    BEACON_FLAG_AUTONOMOUS,
    BEACON_FLAG_TARGET_FOUND,
    MISSION_FLAG_RELAY_CHAIN,
    MISSION_FLAG_SERVER_LINK_OK,
    MISSION_FLAG_TARGET_FOUND,
    SWARM_MISSION_MODE_AUTONOMOUS,
    SWARM_RELAY_DEFAULT_TTL,
    SWARM_RELAY_KIND_CAM_STATUS,
    SWARM_RELAY_KIND_TELEMETRY,
    SWARM_TARGET_NONE,
    SwarmBeaconPacket,
    SwarmMissionPacket,
    pack_relay,
)

# Callback: (gateway_drone_id, raw_bytes_for_server_5601, is_relay)
ServerSend = Callable[[int, bytes, bool], bool]


def _wrap_deg(a: float) -> float:
    while a > 180.0:
        a -= 360.0
    while a <= -180.0:
        a += 360.0
    return a


def _body_to_world(yaw_cw_deg: float, fwd: float, left: float, up: float = 0.0) -> Tuple[float, float, float]:
    """Convert a vector in body axes (X forward, Y left, Z up) to world."""
    psi = math.radians(yaw_cw_deg)
    fx, fy = math.cos(psi), -math.sin(psi)
    lx, ly = math.sin(psi), math.cos(psi)
    return (fx * fwd + lx * left, fy * fwd + ly * left, up)


@dataclass
class NeighborInfo:
    drone_id: int
    rssi_dbm: float
    position: Tuple[float, float, float]
    velocity: Tuple[float, float, float]
    yaw_cw_deg: float
    altitude_mm: int
    battery_mv: int
    dist_to_target_mm: int
    status: int
    flags: int
    last_seen: float
    timestamp_ms: int = 0
    seq: int = 0


class SwarmRadio:
    def __init__(self, *, range_m: float = 8.0, path_loss_exp: float = 2.2,
                 beacon_period_s: float = 0.066, mission_period_s: float = 0.2,
                 relay_period_s: float = 0.2, send_to_server: Optional[ServerSend] = None,
                 seed: int = 1234) -> None:
        self.range_m = float(range_m)
        self.path_loss_exp = float(path_loss_exp)
        self.beacon_period_s = float(beacon_period_s)
        self.mission_period_s = float(mission_period_s)
        self.relay_period_s = float(relay_period_s)
        self.send_to_server = send_to_server
        self.rng = random.Random(seed)

        self._neighbors: Dict[int, Dict[int, NeighborInfo]] = {}
        self._shared_targets: Dict[int, Tuple[Tuple[float, float, float], float, int]] = {}
        self._next_beacon: Dict[int, float] = {}
        self._next_mission: Dict[int, float] = {}
        self._next_relay: Dict[int, float] = {}
        self._beacon_seq: Dict[int, int] = {}
        self._mission_seq: Dict[int, int] = {}
        self._relay_seq: Dict[int, int] = {}
        self._relay_seen: Deque[Tuple[int, int, int]] = deque(maxlen=256)

        self.stats = {
            "tx_beacons": 0,
            "rx_beacons": 0,
            "tx_missions": 0,
            "rx_missions": 0,
            "relay_originated": 0,
            "relay_delivered": 0,
            "relay_forwarded": 0,
            "relay_dropped": 0,
            "relay_max_hops": 0,
            "shared_target_updates": 0,
        }

    # ----------------------------------------------------------------- rssi
    def distance(self, a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    def estimate_rssi(self, dist_m: float, add_noise: bool = True) -> float:
        d = max(0.5, dist_m)
        rssi = -42.0 - 10.0 * self.path_loss_exp * math.log10(d)
        if add_noise:
            rssi += self.rng.gauss(0.0, 1.5)
        return max(-100.0, min(-25.0, rssi))

    def _link_ok(self, a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[bool, float]:
        dist = self.distance(a, b)
        if dist > self.range_m:
            return False, -100.0
        rssi = self.estimate_rssi(dist, add_noise=False)
        return rssi > -92.0, rssi

    def link_ok(self, a: Tuple[float, float, float],
                b: Tuple[float, float, float]) -> bool:
        """Public ESP-NOW reachability check between two world positions."""
        return self._link_ok(a, b)[0]

    # --------------------------------------------------------------- update
    def update(self, now: float, drones: Dict[int, object],
               target_pos: Optional[Tuple[float, float, float]] = None) -> None:
        snaps = {did: drone.snapshot() for did, drone in drones.items()}

        # --- 15 Hz ESP-NOW beacons --------------------------------------
        for did, snap in snaps.items():
            due = self._next_beacon.get(did, 0.0)
            if now < due:
                continue
            self._next_beacon[did] = now + self.beacon_period_s * (0.9 + 0.2 * self.rng.random())
            seq = self._beacon_seq.get(did, 0) & 0xFFFF
            self._beacon_seq[did] = seq + 1
            pkt = SwarmBeaconPacket(
                drone_id=did,
                status=int(snap.get("status", 0)) & 0xFF,
                flags=int(snap.get("beacon_flags", 0)) & 0xFF,
                seq=seq,
                timestamp_ms=int(now * 1000.0) & 0xFFFFFFFF,
                vel_cms=tuple(int(v * 100.0) for v in snap["velocity"]),
                yaw_cdeg=int(round(snap["yaw_cw_deg"] * 100.0)),
                altitude_mm=int(snap.get("altitude_mm", 0)) & 0xFFFF,
                battery_mv=int(snap.get("battery_mv", 0)) & 0xFFFF,
                dist_to_target_mm=int(snap.get("dist_to_target_mm", SWARM_TARGET_NONE)) & 0xFFFF,
                ttl=SWARM_RELAY_DEFAULT_TTL,
                relay_id=did,
            )
            raw = pkt.pack()
            self.stats["tx_beacons"] += 1
            src_pos = snap["position"]
            for rx_id, rx_snap in snaps.items():
                if rx_id == did:
                    continue
                ok, _ = self._link_ok(src_pos, rx_snap["position"])
                if not ok:
                    continue
                rssi = self.estimate_rssi(self.distance(src_pos, rx_snap["position"]))
                if rssi <= -92.0:
                    continue
                decoded = SwarmBeaconPacket.unpack(raw)
                if not decoded.valid():
                    continue
                info = NeighborInfo(
                    drone_id=did,
                    rssi_dbm=rssi,
                    position=tuple(src_pos),
                    velocity=tuple(snap["velocity"]),
                    yaw_cw_deg=float(snap["yaw_cw_deg"]),
                    altitude_mm=decoded.altitude_mm,
                    battery_mv=decoded.battery_mv,
                    dist_to_target_mm=decoded.dist_to_target_mm,
                    status=decoded.status,
                    flags=decoded.flags,
                    last_seen=now,
                    timestamp_ms=decoded.timestamp_ms,
                    seq=decoded.seq,
                )
                # Keep simulated coordinates as metadata alongside the wire
                # payload (the beacon itself carries velocity/yaw/altitude).
                self._neighbors.setdefault(rx_id, {})[did] = info
                self.stats["rx_beacons"] += 1
                rx = drones[rx_id]
                if hasattr(rx, "note_swarm_rx"):
                    rx.note_swarm_rx(now)

        # --- 5 Hz mission / target-sharing packets ----------------------
        for did, snap in snaps.items():
            if not snap.get("target_found", False):
                continue
            due = self._next_mission.get(did, 0.0)
            if now < due:
                continue
            self._next_mission[did] = now + self.mission_period_s
            pkt = self._build_mission_packet(did, snap, target_pos, now)
            raw = pkt.pack()
            self.stats["tx_missions"] += 1
            self._deliver_mission(did, snap, pkt, raw, snaps, drones, now)
            if self.send_to_server is not None:
                # Server's NetworkEngine accepts SwarmMissionPacket on 5601.
                self.send_to_server(did, raw, False)

        # --- 5 Hz multi-hop relayed telemetry / cam status --------------
        for did, snap in snaps.items():
            due = self._next_relay.get(did, 0.0)
            if now < due:
                continue
            self._next_relay[did] = now + self.relay_period_s
            telemetry_bytes = snap.get("telemetry_bytes")
            if telemetry_bytes:
                self._originate_relay(did, SWARM_RELAY_KIND_TELEMETRY,
                                      telemetry_bytes, snaps, now)
            cam_bytes = snap.get("cam_status_bytes")
            if cam_bytes:
                self._originate_relay(did, SWARM_RELAY_KIND_CAM_STATUS,
                                      cam_bytes, snaps, now)

    def _build_mission_packet(self, did: int, snap: dict,
                              target_pos: Optional[Tuple[float, float, float]],
                              now: float) -> SwarmMissionPacket:
        seq = self._mission_seq.get(did, 0) & 0xFFFF
        self._mission_seq[did] = seq + 1
        pos = snap["position"]
        yaw = float(snap["yaw_cw_deg"])
        if target_pos is None:
            rel = (0.0, 0.0, 0.0)
            dist_mm = SWARM_TARGET_NONE
        else:
            d = (target_pos[0] - pos[0], target_pos[1] - pos[1], target_pos[2] - pos[2])
            # Project into the source drone's body frame (forward, left, up).
            psi = math.radians(yaw)
            fx, fy = math.cos(psi), -math.sin(psi)
            lx, ly = math.sin(psi), math.cos(psi)
            fwd = d[0] * fx + d[1] * fy
            left = d[0] * lx + d[1] * ly
            rel = (int(round(fwd * 100.0)), int(round(left * 100.0)),
                   int(round(d[2] * 100.0)))
            dist_mm = int(max(0, min(65534, round(math.sqrt(sum(v * v for v in d)) * 1000.0))))
        mode_flags = SWARM_MISSION_MODE_AUTONOMOUS | MISSION_FLAG_TARGET_FOUND
        if snap.get("server_link_ok", False):
            mode_flags |= MISSION_FLAG_SERVER_LINK_OK
        if snap.get("relay_chain", False):
            mode_flags |= MISSION_FLAG_RELAY_CHAIN
        best_rssi = self.best_rssi(did, now)
        return SwarmMissionPacket(
            drone_id=did,
            mode_flags=mode_flags & 0xFF,
            ttl=SWARM_RELAY_DEFAULT_TTL,
            seq=seq,
            timestamp_ms=int(now * 1000.0) & 0xFFFFFFFF,
            target_rel_cm=rel,
            vel_cms=(int(snap["velocity"][0] * 100), int(snap["velocity"][1] * 100)),
            altitude_layer_mm=int(snap.get("altitude_layer_mm", 0)) & 0xFFFF,
            target_dist_mm=dist_mm,
            confidence=int(snap.get("confidence", 0)) & 0xFF,
            rssi_dbm=int(max(-128, min(127, round(best_rssi)))),
        )

    def _deliver_mission(self, src_id: int, src_snap: dict, pkt: SwarmMissionPacket,
                         raw: bytes, snaps: Dict[int, dict], drones: Dict[int, object],
                         now: float) -> None:
        src_pos = src_snap["position"]
        src_yaw = float(src_snap["yaw_cw_deg"])
        for rx_id, rx_snap in snaps.items():
            if rx_id == src_id:
                continue
            ok, _ = self._link_ok(src_pos, rx_snap["position"])
            if not ok:
                continue
            decoded = SwarmMissionPacket.unpack(raw)
            if not decoded.valid() or not (decoded.mode_flags & MISSION_FLAG_TARGET_FOUND):
                continue
            tx, ty, tz = decoded.target_rel_cm
            world_vec = _body_to_world(src_yaw, tx / 100.0, ty / 100.0, tz / 100.0)
            target_world = (src_pos[0] + world_vec[0],
                            src_pos[1] + world_vec[1],
                            src_pos[2] + world_vec[2])
            self._shared_targets[rx_id] = (target_world, now, src_id)
            self.stats["rx_missions"] += 1
            self.stats["shared_target_updates"] += 1
            rx = drones[rx_id]
            if hasattr(rx, "note_swarm_rx"):
                rx.note_swarm_rx(now)

    # ---------------------------------------------------------- relay path
    def _reachable_graph(self, snaps: Dict[int, dict]) -> Dict[int, Dict[int, float]]:
        graph: Dict[int, Dict[int, float]] = {did: {} for did in snaps}
        ids = list(snaps.keys())
        for i, a in enumerate(ids):
            pa = snaps[a]["position"]
            for b in ids[i + 1:]:
                pb = snaps[b]["position"]
                ok, rssi = self._link_ok(pa, pb)
                if ok:
                    graph[a][b] = rssi
                    graph[b][a] = rssi
        return graph

    def _originate_relay(self, origin_id: int, kind: int, payload: bytes,
                         snaps: Dict[int, dict], now: float) -> None:
        if len(snaps) < 2 or self.send_to_server is None:
            return
        msg_id = self._relay_seq.get(origin_id, 0) & 0xFFFF
        self._relay_seq[origin_id] = msg_id + 1
        graph = self._reachable_graph(snaps)
        max_ttl = SWARM_RELAY_DEFAULT_TTL
        visited = {origin_id}
        frontier: Deque[Tuple[int, int]] = deque([(origin_id, 0)])
        reachable: Dict[int, int] = {}
        while frontier:
            node, hops = frontier.popleft()
            if hops >= max_ttl:
                continue
            for nb in graph.get(node, {}):
                if nb in visited:
                    continue
                visited.add(nb)
                reachable[nb] = hops + 1
                frontier.append((nb, hops + 1))
        if not reachable:
            self.stats["relay_dropped"] += 1
            return
        # Pick the most distant reachable node to demonstrate multi-hop.
        gateway = max(reachable, key=lambda nid: (reachable[nid], graph.get(origin_id, {}).get(nid, -100.0)))
        hops = reachable[gateway]
        key = (origin_id, msg_id, kind)
        if key in self._relay_seen:
            return
        self._relay_seen.append(key)
        relay_pkt = pack_relay(
            kind, origin_id, msg_id, payload,
            relay_id=gateway,
            ttl=max(0, max_ttl - hops),
            hops=hops,
            timestamp_ms=int(now * 1000.0) & 0xFFFFFFFF,
        )
        self.stats["relay_originated"] += 1
        self.stats["relay_delivered"] += 1
        if hops > 1:
            self.stats["relay_forwarded"] += hops - 1
        self.stats["relay_max_hops"] = max(self.stats["relay_max_hops"], hops)
        self.send_to_server(gateway, relay_pkt, True)

    # -------------------------------------------------------------- queries
    def neighbors_of(self, drone_id: int, now: Optional[float] = None,
                     max_age: float = 1.0) -> List[NeighborInfo]:
        now = time.monotonic() if now is None else now
        table = self._neighbors.get(drone_id, {})
        return [info for info in table.values() if (now - info.last_seen) <= max_age]

    def shared_target_for(self, drone_id: int, now: float,
                          max_age: float = 1.5) -> Optional[Tuple[float, float, float]]:
        entry = self._shared_targets.get(drone_id)
        if entry is None:
            return None
        world_pos, ts, _src = entry
        if (now - ts) > max_age:
            return None
        return world_pos

    def best_rssi(self, drone_id: int, now: Optional[float] = None) -> float:
        now = time.monotonic() if now is None else now
        best = -100.0
        for info in self._neighbors.get(drone_id, {}).values():
            if (now - info.last_seen) <= 2.0 and info.rssi_dbm > best:
                best = info.rssi_dbm
        return best
