"""Honest UDP network stack for the virtual drone swarm (SITL bridge).

Topology
--------
* ``server`` binds video 5600 and telemetry 5601 and sends all
  commands (``ControlPacket``, ``CamConfigPacket``, ``MissionTargetPacket``)
  back to ``<source_ip>:5602``.  Because all simulated drones share
  ``127.0.0.1`` (macOS does not route 127.0.0.0/8 aliases by default), a
  small router socket binds ``127.0.0.1:5602`` (``bind_ip``) and forwards each
  datagram to the per-drone socket selected by ``drone_id`` (byte 5 in every
  server packet).  Broadcast ``0xFF`` packets are replicated to all drones.
  Server packets carry a 16-byte HMAC-SHA256 tag verified here with
  ``SWARM_AUTH_KEY`` (matching the firmware authentication).
* Every virtual drone owns an independent UDP client bound to a unique
  local port (``local_base_port + drone_id - 1``).  That socket is used
  both to receive its forwarded commands and to transmit fragmented JPEG
  video to 5600, 50 Hz telemetry and cam-status to 5601.

No server code changes are required.
"""

from __future__ import annotations

import logging
import os
import select
import socket
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

_SHARED = Path(__file__).resolve().parent.parent / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from protocol import (
    CamConfigPacket,
    CamStatusPacket,
    ControlPacket,
    DEFAULT_AUTH_KEY,
    MissionLeasePacket,
    MissionTargetPacket,
    RadarInterceptPacket,
    SWARM_AUTH_TAG_LEN,
    SWARM_DRONE_ID_BROADCAST,
    SWARM_MAGIC_BEACON,
    SWARM_MAGIC_CAM_CFG,
    SWARM_MAGIC_CTRL,
    SWARM_MAGIC_MISSION_LEASE,
    SWARM_MAGIC_MISSION_TARGET,
    SWARM_MAGIC_RADAR_INTERCEPT,
    SWARM_MAGIC_SWARM_MISSION,
    SWARM_MAGIC_VIDEO,
    SWARM_TOF_NONE,
    SWARM_UDP_PORT_CTRL,
    SWARM_UDP_PORT_TELEM,
    SWARM_UDP_PORT_VIDEO,
    SWARM_VIDEO_CHUNK_MAX,
    SwarmMissionPacket,
    TelemetryPacket,
    VIDEO_FLAG_KEYFRAME,
    VideoChunkHeader,
    verify_auth_tag,
)

log = logging.getLogger("sim_net")

_AUTH_KEY = os.environ.get("SWARM_AUTH_KEY", DEFAULT_AUTH_KEY.decode()).encode()

_SERVER_PACKET_LENGTHS = {
    SWARM_MAGIC_CTRL: 24 + SWARM_AUTH_TAG_LEN,
    SWARM_MAGIC_CAM_CFG: 20 + SWARM_AUTH_TAG_LEN,
    SWARM_MAGIC_MISSION_TARGET: 32 + SWARM_AUTH_TAG_LEN,
    SWARM_MAGIC_RADAR_INTERCEPT: 32 + SWARM_AUTH_TAG_LEN,
    SWARM_MAGIC_MISSION_LEASE: 32 + SWARM_AUTH_TAG_LEN,
    SWARM_MAGIC_SWARM_MISSION: 32 + SWARM_AUTH_TAG_LEN,
    SWARM_MAGIC_BEACON: 32 + SWARM_AUTH_TAG_LEN,
}


def _parse_server_packet(data: bytes):
    """Decode a datagram received from server; returns (kind, pkt)."""
    if len(data) < 20 + SWARM_AUTH_TAG_LEN:
        return None
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic == SWARM_MAGIC_CTRL and len(data) == 24 + SWARM_AUTH_TAG_LEN:
        body, tag = data[:24], data[24:]
        if not verify_auth_tag(_AUTH_KEY, body, tag):
            return None
        pkt = ControlPacket.unpack(body)
        return ("control", pkt) if pkt.valid() else None
    if magic == SWARM_MAGIC_CAM_CFG and len(data) == 20 + SWARM_AUTH_TAG_LEN:
        body, tag = data[:20], data[20:]
        if not verify_auth_tag(_AUTH_KEY, body, tag):
            return None
        pkt = CamConfigPacket.unpack(body)
        return ("cam_config", pkt) if pkt.valid() else None
    if magic == SWARM_MAGIC_MISSION_TARGET and len(data) == 32 + SWARM_AUTH_TAG_LEN:
        body, tag = data[:32], data[32:]
        if not verify_auth_tag(_AUTH_KEY, body, tag):
            return None
        pkt = MissionTargetPacket.unpack(body)
        return ("mission_target", pkt) if pkt.valid() else None
    if magic == SWARM_MAGIC_RADAR_INTERCEPT and len(data) == 32 + SWARM_AUTH_TAG_LEN:
        body, tag = data[:32], data[32:]
        if not verify_auth_tag(_AUTH_KEY, body, tag):
            return None
        pkt = RadarInterceptPacket.unpack(body)
        return ("radar_intercept", pkt) if pkt.valid() else None
    if magic == SWARM_MAGIC_MISSION_LEASE and len(data) == 32 + SWARM_AUTH_TAG_LEN:
        body, tag = data[:32], data[32:]
        if not verify_auth_tag(_AUTH_KEY, body, tag):
            return None
        pkt = MissionLeasePacket.unpack(body)
        return ("mission_lease", pkt) if pkt.valid() else None
    return None


class DroneNetClient:
    """Independent UDP endpoint for one virtual drone (unique local port)."""

    def __init__(self, drone_id: int, local_port: int, server_ip: str = "127.0.0.1",
                 video_port: int = SWARM_UDP_PORT_VIDEO,
                 telem_port: int = SWARM_UDP_PORT_TELEM,
                 bind_ip: str = "127.0.0.1") -> None:
        self.drone_id = drone_id
        self.local_port = local_port
        self.server_ip = server_ip
        self.video_addr = (server_ip, video_port)
        self.telem_addr = (server_ip, telem_port)
        self.bind_ip = bind_ip

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        try:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2 * 1024 * 1024)
        except OSError:
            pass
        self.sock.bind((bind_ip, local_port))
        self.sock.setblocking(False)

        self.rx_queue: Deque[Tuple[str, object, float]] = deque(maxlen=512)
        self.stats = {
            "rx_control": 0,
            "rx_cam_config": 0,
            "rx_mission_target": 0,
            "rx_radar_intercept": 0,
            "rx_mission_lease": 0,
            "rx_invalid": 0,
            "tx_video_frames": 0,
            "tx_video_chunks": 0,
            "tx_telemetry": 0,
            "tx_cam_status": 0,
            "tx_relay": 0,
            "tx_bytes": 0,
            "tx_errors": 0,
        }
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._rx_loop, name=f"udp-rx-{self.drone_id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        try:
            self.sock.close()
        except OSError:
            pass

    def _rx_loop(self) -> None:
        while not self._stop.is_set():
            try:
                readable, _, _ = select.select([self.sock], [], [], 0.02)
            except (OSError, ValueError):
                break
            if not readable:
                continue
            while True:
                try:
                    data, addr = self.sock.recvfrom(65535)
                except BlockingIOError:
                    break
                except OSError:
                    break
                now = time.monotonic()
                parsed = _parse_server_packet(data)
                if parsed is None:
                    self.stats["rx_invalid"] += 1
                    continue
                kind, pkt = parsed
                if kind == "control":
                    self.stats["rx_control"] += 1
                elif kind == "cam_config":
                    self.stats["rx_cam_config"] += 1
                elif kind == "mission_target":
                    self.stats["rx_mission_target"] += 1
                elif kind == "radar_intercept":
                    self.stats["rx_radar_intercept"] += 1
                elif kind == "mission_lease":
                    self.stats["rx_mission_lease"] += 1
                self.rx_queue.append((kind, pkt, now))

    # ------------------------------------------------------------------ rx
    def poll(self) -> List[Tuple[str, object, float]]:
        out: List[Tuple[str, object, float]] = []
        while True:
            try:
                out.append(self.rx_queue.popleft())
            except IndexError:
                break
        return out

    def last_rx_age(self, now: Optional[float] = None) -> float:
        now = time.monotonic() if now is None else now
        # Only valid controls matter for link age; the adapter tracks the
        # exact timestamp in VirtualDrone, this is a coarse health helper.
        return 0.0 if self.rx_queue else 1e9

    # ------------------------------------------------------------------ tx
    def _send(self, addr: Tuple[str, int], data: bytes) -> bool:
        try:
            self.sock.sendto(data, addr)
            self.stats["tx_bytes"] += len(data)
            return True
        except (BlockingIOError, OSError):
            self.stats["tx_errors"] += 1
            return False

    def send_video_frame(self, jpeg: bytes, frame_id: int, flags: int = 0) -> int:
        if not jpeg:
            return 0
        frame_len = len(jpeg)
        chunk_count = (frame_len + SWARM_VIDEO_CHUNK_MAX - 1) // SWARM_VIDEO_CHUNK_MAX
        sent = 0
        for idx in range(chunk_count):
            chunk = jpeg[idx * SWARM_VIDEO_CHUNK_MAX:(idx + 1) * SWARM_VIDEO_CHUNK_MAX]
            hdr = VideoChunkHeader(
                drone_id=self.drone_id,
                flags=flags,
                reserved=0,
                frame_id=frame_id & 0xFFFF,
                chunk_idx=idx,
                chunk_count=chunk_count,
                payload_len=len(chunk),
                frame_len=frame_len,
            )
            if self._send(self.video_addr, hdr.pack(chunk)):
                sent += 1
        self.stats["tx_video_frames"] += 1
        self.stats["tx_video_chunks"] += sent
        return sent

    def send_telemetry(self, pkt: TelemetryPacket) -> bool:
        ok = self._send(self.telem_addr, pkt.pack())
        if ok:
            self.stats["tx_telemetry"] += 1
        return ok

    def send_cam_status(self, st: CamStatusPacket) -> bool:
        ok = self._send(self.telem_addr, st.pack())
        if ok:
            self.stats["tx_cam_status"] += 1
        return ok

    def send_raw_telemetry(self, data: bytes, relay: bool = False) -> bool:
        ok = self._send(self.telem_addr, data)
        if ok and relay:
            self.stats["tx_relay"] += 1
        return ok


class SwarmNetBridge:
    """Router on control_port 5602 + one DroneNetClient per drone."""

    def __init__(
        self,
        drone_ids: List[int],
        server_ip: str = "127.0.0.1",
        video_port: int = SWARM_UDP_PORT_VIDEO,
        telem_port: int = SWARM_UDP_PORT_TELEM,
        control_port: int = SWARM_UDP_PORT_CTRL,
        local_base_port: int = 5610,
        bind_ip: str = "127.0.0.1",
    ) -> None:
        self.drone_ids = list(drone_ids)
        self.server_ip = server_ip
        self.video_port = video_port
        self.telem_port = telem_port
        self.control_port = control_port
        self.local_base_port = local_base_port
        self.bind_ip = bind_ip
        self._stop = threading.Event()
        self.router_thread: Optional[threading.Thread] = None
        self.blackhole_control = False

        self.clients: Dict[int, DroneNetClient] = {}
        for index, did in enumerate(self.drone_ids):
            self.clients[did] = DroneNetClient(
                did, local_base_port + index, server_ip=server_ip,
                video_port=video_port, telem_port=telem_port, bind_ip=bind_ip,
            )

        self.router_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM,
                                         socket.IPPROTO_UDP)
        try:
            self.router_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
        except OSError:
            pass
        self.router_sock.bind((self.bind_ip, control_port))
        self.router_sock.setblocking(False)

        self._router_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM,
                                        socket.IPPROTO_UDP)
        self._router_tx.bind(("127.0.0.1", 0))

        self.stats = {
            "router_rx": 0,
            "router_forwarded": 0,
            "router_dropped": 0,
            "router_invalid": 0,
            "control_rx": 0,
            "control_blackholed": 0,
            "cam_config_rx": 0,
            "mission_target_rx": 0,
            "radar_intercept_rx": 0,
            "mission_lease_rx": 0,
        }
        self.last_server_addr: Optional[Tuple[str, int]] = None

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        for client in self.clients.values():
            client.start()
        self.router_thread = threading.Thread(
            target=self._router_loop, name="udp-router-5602", daemon=True)
        self.router_thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self.router_thread is not None:
            self.router_thread.join(timeout=0.5)
            self.router_thread = None
        for client in self.clients.values():
            client.stop()
        for sock in (self.router_sock, self._router_tx):
            try:
                sock.close()
            except OSError:
                pass

    def client(self, drone_id: int) -> DroneNetClient:
        return self.clients[drone_id]

    def set_control_blackhole(self, enabled: bool) -> None:
        """Simulate losing the server radio link (hotkey B)."""
        self.blackhole_control = bool(enabled)
        log.info("ControlPacket blackhole %s", "ENABLED" if enabled else "DISABLED")

    # --------------------------------------------------------------- router
    def _route(self, data: bytes, drone_id: int) -> None:
        if drone_id == SWARM_DRONE_ID_BROADCAST:
            targets = list(self.clients.values())
        else:
            client = self.clients.get(drone_id)
            targets = [client] if client is not None else []
        if not targets:
            self.stats["router_dropped"] += 1
            return
        for client in targets:
            try:
                self._router_tx.sendto(data, (self.bind_ip, client.local_port))
                self.stats["router_forwarded"] += 1
            except OSError:
                self.stats["router_dropped"] += 1

    def _router_loop(self) -> None:
        while not self._stop.is_set():
            try:
                readable, _, _ = select.select([self.router_sock], [], [], 0.02)
            except (OSError, ValueError):
                break
            if not readable:
                continue
            while True:
                try:
                    data, addr = self.router_sock.recvfrom(65535)
                except BlockingIOError:
                    break
                except OSError:
                    break
                self.stats["router_rx"] += 1
                self.last_server_addr = addr
                if len(data) < 6:
                    self.stats["router_invalid"] += 1
                    continue
                magic = struct.unpack_from("<I", data, 0)[0]
                expected = _SERVER_PACKET_LENGTHS.get(magic)
                if expected is None or len(data) != expected:
                    self.stats["router_invalid"] += 1
                    continue
                if magic == SWARM_MAGIC_CTRL:
                    self.stats["control_rx"] += 1
                    if self.blackhole_control:
                        self.stats["control_blackholed"] += 1
                        continue
                elif magic == SWARM_MAGIC_CAM_CFG:
                    self.stats["cam_config_rx"] += 1
                elif magic == SWARM_MAGIC_MISSION_TARGET:
                    self.stats["mission_target_rx"] += 1
                elif magic == SWARM_MAGIC_RADAR_INTERCEPT:
                    self.stats["radar_intercept_rx"] += 1
                elif magic == SWARM_MAGIC_MISSION_LEASE:
                    self.stats["mission_lease_rx"] += 1
                drone_id = data[5]
                self._route(data, drone_id)
