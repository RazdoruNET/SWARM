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
    BEACON_FLAG_IR_LINK,
    BEACON_FLAG_TARGET_FOUND,
    MISSION_FLAG_IR_LINK,
    MISSION_FLAG_RELAY_CHAIN,
    MISSION_FLAG_SERVER_LINK_OK,
    MISSION_FLAG_TARGET_FOUND,
    SWARM_IR_BEACON_PERIOD_MS,
    SWARM_IR_MISSION_PERIOD_MS,
    SWARM_IR_TYPE_BEACON,
    SWARM_IR_TYPE_MISSION,
    SWARM_MISSION_MODE_AUTONOMOUS,
    SWARM_RELAY_DEFAULT_TTL,
    SWARM_RELAY_KIND_CAM_STATUS,
    SWARM_RELAY_KIND_TELEMETRY,
    SWARM_RF_RESTORE_TIMEOUT_MS,
    SWARM_RF_SUPPRESS_TIMEOUT_MS,
    SWARM_TARGET_NONE,
    SwarmBeaconPacket,
    SwarmIrFrame,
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
    via_ir: bool = False


class SwarmRadio:
    def __init__(self, *, range_m: float = 8.0, path_loss_exp: float = 2.2,
                 beacon_period_s: float = 0.066, mission_period_s: float = 0.2,
                 relay_period_s: float = 0.2, send_to_server: Optional[ServerSend] = None,
                 ir_enabled: bool = True, ir_range_m: float = 5.0,
                 ir_beacon_period_s: float = SWARM_IR_BEACON_PERIOD_MS / 1000.0,
                 ir_mission_period_s: float = SWARM_IR_MISSION_PERIOD_MS / 1000.0,
                 rf_suppress_timeout_s: float = SWARM_RF_SUPPRESS_TIMEOUT_MS / 1000.0,
                 rf_restore_time_s: float = SWARM_RF_RESTORE_TIMEOUT_MS / 1000.0,
                 seed: int = 1234) -> None:
        self.range_m = float(range_m)
        self.path_loss_exp = float(path_loss_exp)
        self.beacon_period_s = float(beacon_period_s)
        self.mission_period_s = float(mission_period_s)
        self.relay_period_s = float(relay_period_s)
        self.send_to_server = send_to_server
        self.ir_enabled = bool(ir_enabled)
        self.ir_range_m = float(ir_range_m)
        self.ir_beacon_period_s = float(ir_beacon_period_s)
        self.ir_mission_period_s = float(ir_mission_period_s)
        self.rf_suppress_timeout_s = float(rf_suppress_timeout_s)
        self.rf_restore_time_s = float(rf_restore_time_s)
        self.rng = random.Random(seed)

        self._now = 0.0
        self._rf_jammed_manual = False
        self._rf_jammed_until = 0.0

        self._neighbors: Dict[int, Dict[int, NeighborInfo]] = {}
        self._shared_targets: Dict[int, Tuple[Tuple[float, float, float], float, int]] = {}
        self._next_beacon: Dict[int, float] = {}
        self._next_mission: Dict[int, float] = {}
        self._next_relay: Dict[int, float] = {}
        self._beacon_seq: Dict[int, int] = {}
        self._mission_seq: Dict[int, int] = {}
        self._relay_seq: Dict[int, int] = {}
        self._relay_seen: Deque[Tuple[int, int, int]] = deque(maxlen=256)

        # IR fallback state (per drone): RF silence triggers the IR link.
        self._rf_last_rx: Dict[int, float] = {}
        self._ir_active: Dict[int, bool] = {}
        self._ir_restore_since: Dict[int, Optional[float]] = {}
        self._next_ir_beacon: Dict[int, float] = {}
        self._next_ir_mission: Dict[int, float] = {}
        self._ir_beacon_seq: Dict[int, int] = {}
        self._ir_mission_seq: Dict[int, int] = {}

        self.stats = {
            "tx_beacons": 0,
            "rx_beacons": 0,
            "tx_missions": 0,
            "rx_missions": 0,
            "tx_ir_beacons": 0,
            "rx_ir_beacons": 0,
            "tx_ir_missions": 0,
            "rx_ir_missions": 0,
            "ir_activations": 0,
            "ir_deactivations": 0,
            "relay_originated": 0,
            "relay_delivered": 0,
            "relay_forwarded": 0,
            "relay_dropped": 0,
            "relay_max_hops": 0,
            "shared_target_updates": 0,
        }

    # ------------------------------------------------------- RF suppression
    def set_rf_jammed(self, jammed: bool, now: Optional[float] = None) -> None:
        """Manual RF-band jammer switch (simulated broadband suppression)."""
        self._rf_jammed_manual = bool(jammed)
        if not jammed:
            self._rf_jammed_until = 0.0

    def jam_rf(self, now: float, duration_s: Optional[float] = None) -> None:
        self._rf_jammed_until = (float("inf") if duration_s is None
                                 else float(now) + float(duration_s))

    def rf_jammed(self, now: Optional[float] = None) -> bool:
        t = self._now if now is None else float(now)
        return self._rf_jammed_manual or t < self._rf_jammed_until

    def ir_active(self, drone_id: int) -> bool:
        return bool(self._ir_active.get(drone_id, False))

    def active_ir_drones(self) -> List[int]:
        return [did for did, active in self._ir_active.items() if active]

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
        if self.rf_jammed():
            return False, -100.0
        dist = self.distance(a, b)
        if dist > self.range_m:
            return False, -100.0
        rssi = self.estimate_rssi(dist, add_noise=False)
        return rssi > -92.0, rssi

    def _ir_link_ok(self, a: Tuple[float, float, float],
                    b: Tuple[float, float, float]) -> bool:
        if not self.ir_enabled:
            return False
        # IR is optical: line-of-sight in the simulator, no RF jamming impact.
        return self.distance(a, b) <= self.ir_range_m

    def link_ok(self, a: Tuple[float, float, float],
                b: Tuple[float, float, float]) -> bool:
        """Public ESP-NOW reachability check between two world positions."""
        return self._link_ok(a, b)[0]

    def resilient_link_ok(self, a: Tuple[float, float, float],
                          b: Tuple[float, float, float],
                          now: Optional[float] = None) -> bool:
        """RF link, or IR line-of-sight fallback while the band is jammed."""
        if self._link_ok(a, b)[0]:
            return True
        if not self.ir_enabled:
            return False
        t = self._now if now is None else float(now)
        if self.rf_jammed(t):
            return self._ir_link_ok(a, b)
        return False

    def _ensure_drone_state(self, did: int, now: float) -> None:
        if did not in self._rf_last_rx:
            self._rf_last_rx[did] = now
            self._ir_active[did] = False
            self._ir_restore_since[did] = None
            self._next_ir_beacon[did] = now + 0.05 * (did % 5)
            self._next_ir_mission[did] = now + 0.1
            self._ir_beacon_seq[did] = 0
            self._ir_mission_seq[did] = 0

    def _set_ir_active(self, did: int, active: bool,
                       drones: Dict[int, object]) -> None:
        if self._ir_active.get(did, False) == active:
            return
        self._ir_active[did] = active
        self._ir_restore_since[did] = None
        if active:
            self.stats["ir_activations"] += 1
            self._next_ir_beacon[did] = self._now
            self._next_ir_mission[did] = self._now
        else:
            self.stats["ir_deactivations"] += 1
        drone = drones.get(did)
        if drone is not None and hasattr(drone, "set_ir_fallback"):
            drone.set_ir_fallback(active)

    def _update_ir_fallback_state(self, now: float,
                                  drones: Dict[int, object]) -> None:
        for did in drones:
            self._ensure_drone_state(did, now)
            last_rf = self._rf_last_rx.get(did, now)
            rf_silent = (now - last_rf) > self.rf_suppress_timeout_s
            if not self._ir_active.get(did, False):
                if rf_silent:
                    self._set_ir_active(did, True, drones)
            else:
                if not rf_silent:
                    since = self._ir_restore_since.get(did)
                    if since is None:
                        self._ir_restore_since[did] = now
                    elif (now - since) >= self.rf_restore_time_s:
                        self._set_ir_active(did, False, drones)
                else:
                    self._ir_restore_since[did] = None

    # --------------------------------------------------------------- update
    def update(self, now: float, drones: Dict[int, object],
               target_pos: Optional[Tuple[float, float, float]] = None) -> None:
        self._now = now
        snaps = {did: drone.snapshot() for did, drone in drones.items()}
        for did in snaps:
            self._ensure_drone_state(did, now)
        self._update_ir_fallback_state(now, drones)

        # --- 15 Hz ESP-NOW beacons --------------------------------------
        for did, snap in snaps.items():
            due = self._next_beacon.get(did, 0.0)
            if now < due:
                continue
            self._next_beacon[did] = now + self.beacon_period_s * (0.9 + 0.2 * self.rng.random())
            pkt = self._build_beacon_packet(did, snap, now)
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
                self._store_neighbor(rx_id, did, decoded, snap, rssi, now)
                self._rf_last_rx[rx_id] = now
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

        # --- IR fallback beacons / missions (only while RF is suppressed) -
        self._update_ir_link(now, snaps, drones, target_pos)

    def _build_beacon_packet(self, did: int, snap: dict, now: float,
                             via_ir: bool = False) -> SwarmBeaconPacket:
        seq = self._ir_beacon_seq.get(did, 0) if via_ir else self._beacon_seq.get(did, 0)
        seq &= 0xFFFF
        if via_ir:
            self._ir_beacon_seq[did] = seq + 1
        else:
            self._beacon_seq[did] = seq + 1
        flags = int(snap.get("beacon_flags", 0)) & 0xFF
        if via_ir:
            flags |= BEACON_FLAG_IR_LINK
        return SwarmBeaconPacket(
            drone_id=did,
            status=int(snap.get("status", 0)) & 0xFF,
            flags=flags,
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

    def _store_neighbor(self, rx_id: int, did: int, decoded: SwarmBeaconPacket,
                        snap: dict, rssi: float, now: float,
                        via_ir: bool = False) -> None:
        info = NeighborInfo(
            drone_id=did,
            rssi_dbm=rssi,
            position=tuple(snap["position"]),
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
            via_ir=via_ir,
        )
        # Keep simulated coordinates as metadata alongside the wire payload.
        self._neighbors.setdefault(rx_id, {})[did] = info

    def _update_ir_link(self, now: float, snaps: Dict[int, dict],
                        drones: Dict[int, object],
                        target_pos: Optional[Tuple[float, float, float]]) -> None:
        if not self.ir_enabled:
            return
        for did, snap in snaps.items():
            if not self._ir_active.get(did, False):
                continue
            due = self._next_ir_beacon.get(did, 0.0)
            if now >= due:
                self._next_ir_beacon[did] = now + self.ir_beacon_period_s
                pkt = self._build_beacon_packet(did, snap, now, via_ir=True)
                frame = SwarmIrFrame(
                    frame_type=SWARM_IR_TYPE_BEACON,
                    src_id=did,
                    seq=pkt.seq,
                    payload=pkt.pack(),
                )
                raw = frame.pack()
                self.stats["tx_ir_beacons"] += 1
                self._deliver_ir_beacon(did, snap, raw, snaps, drones, now)

            if not snap.get("target_found", False):
                continue
            due = self._next_ir_mission.get(did, 0.0)
            if now < due:
                continue
            self._next_ir_mission[did] = now + self.ir_mission_period_s
            pkt = self._build_mission_packet(did, snap, target_pos, now, via_ir=True)
            frame = SwarmIrFrame(
                frame_type=SWARM_IR_TYPE_MISSION,
                src_id=did,
                seq=pkt.seq,
                payload=pkt.pack(),
            )
            raw = frame.pack()
            self.stats["tx_ir_missions"] += 1
            self._deliver_ir_mission(did, snap, raw, snaps, drones, now)

    def _deliver_ir_beacon(self, src_id: int, src_snap: dict, raw: bytes,
                           snaps: Dict[int, dict], drones: Dict[int, object],
                           now: float) -> None:
        src_pos = src_snap["position"]
        decoded_frame = SwarmIrFrame.unpack(raw)
        if not decoded_frame.valid() or decoded_frame.frame_type != SWARM_IR_TYPE_BEACON:
            return
        decoded = SwarmBeaconPacket.unpack(decoded_frame.payload)
        if not decoded.valid():
            return
        for rx_id, rx_snap in snaps.items():
            if rx_id == src_id:
                continue
            if not self._ir_link_ok(src_pos, rx_snap["position"]):
                continue
            # A peer transmitting on IR means the RF band is unusable here;
            # join the IR relay immediately instead of waiting for timeout.
            if not self._ir_active.get(rx_id, False):
                self._set_ir_active(rx_id, True, drones)
            self._store_neighbor(rx_id, src_id, decoded, src_snap,
                                 -55.0, now, via_ir=True)
            self.stats["rx_ir_beacons"] += 1
            rx = drones[rx_id]
            if hasattr(rx, "note_swarm_rx"):
                rx.note_swarm_rx(now)

    def _deliver_ir_mission(self, src_id: int, src_snap: dict, raw: bytes,
                            snaps: Dict[int, dict], drones: Dict[int, object],
                            now: float) -> None:
        src_pos = src_snap["position"]
        decoded_frame = SwarmIrFrame.unpack(raw)
        if not decoded_frame.valid() or decoded_frame.frame_type != SWARM_IR_TYPE_MISSION:
            return
        decoded = SwarmMissionPacket.unpack(decoded_frame.payload)
        if not decoded.valid() or not (decoded.mode_flags & MISSION_FLAG_TARGET_FOUND):
            return
        for rx_id, rx_snap in snaps.items():
            if rx_id == src_id:
                continue
            if not self._ir_link_ok(src_pos, rx_snap["position"]):
                continue
            if not self._ir_active.get(rx_id, False):
                self._set_ir_active(rx_id, True, drones)
            self._apply_mission(src_id, rx_id, decoded, src_snap, now)
            self.stats["rx_ir_missions"] += 1
            self.stats["shared_target_updates"] += 1
            rx = drones[rx_id]
            if hasattr(rx, "note_swarm_rx"):
                rx.note_swarm_rx(now)

    def _apply_mission(self, src_id: int, rx_id: int, decoded: SwarmMissionPacket,
                       src_snap: dict, now: float) -> None:
        src_pos = src_snap["position"]
        src_yaw = float(src_snap["yaw_cw_deg"])
        tx, ty, tz = decoded.target_rel_cm
        world_vec = _body_to_world(src_yaw, tx / 100.0, ty / 100.0, tz / 100.0)
        target_world = (src_pos[0] + world_vec[0],
                        src_pos[1] + world_vec[1],
                        src_pos[2] + world_vec[2])
        self._shared_targets[rx_id] = (target_world, now, src_id)

    def _build_mission_packet(self, did: int, snap: dict,
                              target_pos: Optional[Tuple[float, float, float]],
                              now: float, via_ir: bool = False) -> SwarmMissionPacket:
        if via_ir:
            seq = self._ir_mission_seq.get(did, 0) & 0xFFFF
            self._ir_mission_seq[did] = seq + 1
        else:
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
        if via_ir:
            mode_flags |= MISSION_FLAG_IR_LINK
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
        for rx_id, rx_snap in snaps.items():
            if rx_id == src_id:
                continue
            ok, _ = self._link_ok(src_pos, rx_snap["position"])
            if not ok:
                continue
            decoded = SwarmMissionPacket.unpack(raw)
            if not decoded.valid() or not (decoded.mode_flags & MISSION_FLAG_TARGET_FOUND):
                continue
            self._apply_mission(src_id, rx_id, decoded, src_snap, now)
            self._rf_last_rx[rx_id] = now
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
        if len(snaps) < 2 or self.send_to_server is None or self.rf_jammed(now):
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
