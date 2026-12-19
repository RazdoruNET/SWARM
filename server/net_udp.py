"""Asyncio UDP receive/send engine for the swarm server."""

from __future__ import annotations

import asyncio
import logging
import socket
import struct
from typing import Callable, Optional, Tuple

try:
    from . import config as _config_module
except ImportError:
    import config as _config_module

from protocol import (
    AssessmentPacket,
    CamStatusPacket,
    SWARM_MAGIC_ASSESS,
    SWARM_MAGIC_BEACON,
    SWARM_MAGIC_CAM_STATUS,
    SWARM_MAGIC_CSI,
    SWARM_MAGIC_RELAY,
    SWARM_MAGIC_RADAR_STATUS,
    SWARM_MAGIC_RADAR_TRACK,
    SWARM_MAGIC_SIM_OPPONENTS,
    SWARM_MAGIC_SWARM_MISSION,
    SWARM_MAGIC_TELEM,
    SWARM_RELAY_KIND_CAM_STATUS,
    SWARM_RELAY_KIND_TELEMETRY,
    RadarStatusPacket,
    RadarTrackPacket,
    TelemetryPacket,
    WifiCsiPacket,
    unpack_relay,
)

log = logging.getLogger("net_udp")

VideoCallback = Callable[[bytes, Tuple[str, int]], None]
TelemetryCallback = Callable[[TelemetryPacket, Tuple[str, int], bool], None]
CamStatusCallback = Callable[[CamStatusPacket, Tuple[str, int], bool], None]
AssessCallback = Callable[[AssessmentPacket, Tuple[str, int]], None]
CsiCallback = Callable[[WifiCsiPacket, Tuple[str, int]], None]
RadarCallback = Callable[[object, Tuple[str, int]], None]
RelayCallback = Callable[[dict, Tuple[str, int]], None]
SwarmPacketCallback = Callable[[str, object, Tuple[str, int]], None]


class _DatagramSink(asyncio.DatagramProtocol):
    def __init__(self, callback):
        self.callback = callback
        self.transport: Optional[asyncio.DatagramTransport] = None

    def connection_made(self, transport) -> None:
        self.transport = transport

    def datagram_received(self, data: bytes, addr: Tuple[str, int]) -> None:
        try:
            self.callback(data, addr)
        except Exception:
            log.exception("UDP callback failed")

    def error_received(self, exc: Exception) -> None:
        log.debug("UDP receive error: %s", exc)


class NetworkEngine:
    """Binds ports 5600/5601 and sends Control/CamConfig/MissionTarget to 5602."""

    def __init__(
        self,
        cfg: _config_module.Config,
        on_video: VideoCallback,
        on_telemetry: TelemetryCallback,
        on_cam_status: CamStatusCallback,
        on_relay: Optional[RelayCallback] = None,
        on_swarm_packet: Optional[SwarmPacketCallback] = None,
        on_csi: Optional[CsiCallback] = None,
        on_radar: Optional[RadarCallback] = None,
        on_assess: Optional[AssessCallback] = None,
    ) -> None:
        self.cfg = cfg
        self.on_video = on_video
        self.on_telemetry = on_telemetry
        self.on_cam_status = on_cam_status
        self.on_relay = on_relay
        self.on_swarm_packet = on_swarm_packet
        self.on_csi = on_csi
        self.on_radar = on_radar
        self.on_assess = on_assess
        self._allowed_ips = set(cfg.allowed_drone_ips)
        self._radar_ips = set(getattr(cfg, "radar_allowed_ips", ()))

        self.video_transport: Optional[asyncio.DatagramTransport] = None
        self.telemetry_transport: Optional[asyncio.DatagramTransport] = None
        self.csi_transport: Optional[asyncio.DatagramTransport] = None
        self.radar_transport: Optional[asyncio.DatagramTransport] = None
        self.send_transport: Optional[asyncio.DatagramTransport] = None
        self.bytes_received_video = 0
        self.bytes_received_telemetry = 0
        self.bytes_received_csi = 0
        self.bytes_received_radar = 0
        self.packets_received_video = 0
        self.packets_received_telemetry = 0
        self.packets_received_csi = 0
        self.packets_received_radar = 0
        self.packets_received_assess = 0

    @staticmethod
    def _make_socket(host: str, port: int, rcvbuf: int) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
        except OSError:
            pass
        sock.bind((host, port))
        sock.setblocking(False)
        return sock

    async def start(self) -> None:
        loop = asyncio.get_running_loop()

        video_sock = self._make_socket(self.cfg.host, self.cfg.video_port,
                                       self.cfg.socket_rcvbuf)
        self.video_transport, _ = await loop.create_datagram_endpoint(
            lambda: _DatagramSink(self._handle_video), sock=video_sock)

        telem_sock = self._make_socket(self.cfg.host, self.cfg.telemetry_port,
                                       self.cfg.socket_rcvbuf)
        self.telemetry_transport, _ = await loop.create_datagram_endpoint(
            lambda: _DatagramSink(self._handle_telemetry), sock=telem_sock)

        csi_port = None
        if self.on_csi is not None and getattr(self.cfg, "csi_enabled", False):
            csi_sock = self._make_socket(self.cfg.host, self.cfg.csi_port,
                                         self.cfg.socket_rcvbuf)
            self.csi_transport, _ = await loop.create_datagram_endpoint(
                lambda: _DatagramSink(self._handle_csi), sock=csi_sock)
            csi_port = self.cfg.csi_port

        radar_port = None
        if self.on_radar is not None and getattr(self.cfg, "radar_enabled", True):
            radar_sock = self._make_socket(self.cfg.host, self.cfg.radar_port,
                                           self.cfg.socket_rcvbuf)
            self.radar_transport, _ = await loop.create_datagram_endpoint(
                lambda: _DatagramSink(self._handle_radar), sock=radar_sock)
            radar_port = self.cfg.radar_port

        send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM,
                                  socket.IPPROTO_UDP)
        send_sock.setblocking(False)
        self.send_transport, _ = await loop.create_datagram_endpoint(
            asyncio.DatagramProtocol, sock=send_sock)
        log.info("UDP listening video=%d telemetry=%d csi=%s radar=%s -> control=%d",
                 self.cfg.video_port, self.cfg.telemetry_port,
                 csi_port if csi_port is not None else "off",
                 radar_port if radar_port is not None else "off",
                 self.cfg.control_port)

    def stop(self) -> None:
        for tr in (self.video_transport, self.telemetry_transport,
                   self.csi_transport, self.radar_transport,
                   self.send_transport):
            if tr is not None:
                try:
                    tr.close()
                except Exception:
                    pass
        self.video_transport = None
        self.telemetry_transport = None
        self.csi_transport = None
        self.radar_transport = None
        self.send_transport = None

    def _source_allowed(self, addr: Tuple[str, int]) -> bool:
        if not self._allowed_ips:
            return True
        if addr[0] in self._allowed_ips:
            return True
        log.warning("Dropping UDP packet from unlisted source %s", addr[0])
        return False

    def _handle_video(self, data: bytes, addr: Tuple[str, int]) -> None:
        if not self._source_allowed(addr):
            return
        self.packets_received_video += 1
        self.bytes_received_video += len(data)
        self.on_video(data, addr)

    def _handle_telemetry(self, data: bytes, addr: Tuple[str, int]) -> None:
        if not self._source_allowed(addr):
            return
        self.packets_received_telemetry += 1
        self.bytes_received_telemetry += len(data)
        if len(data) < 4:
            return
        magic = struct.unpack_from("<I", data, 0)[0]

        if magic == SWARM_MAGIC_TELEM and len(data) == 86:
            try:
                pkt = TelemetryPacket.unpack(data)
            except ValueError:
                return
            if pkt.valid():
                self.on_telemetry(pkt, addr, False)
        elif magic == SWARM_MAGIC_CAM_STATUS and len(data) == 24:
            try:
                st = CamStatusPacket.unpack(data)
            except ValueError:
                return
            if st.valid():
                self.on_cam_status(st, addr, False)
        elif magic == SWARM_MAGIC_RELAY and len(data) == 106:
            try:
                info = unpack_relay(data)
            except ValueError:
                return
            self._handle_relay(info, addr)
        elif magic == SWARM_MAGIC_BEACON and len(data) == 32:
            if self.on_swarm_packet is not None:
                self.on_swarm_packet("beacon", data, addr)
        elif magic == SWARM_MAGIC_SWARM_MISSION and len(data) == 32:
            if self.on_swarm_packet is not None:
                self.on_swarm_packet("mission", data, addr)
        elif magic == SWARM_MAGIC_SIM_OPPONENTS:
            if self.on_swarm_packet is not None:
                self.on_swarm_packet("opponents", data, addr)
        elif magic == SWARM_MAGIC_ASSESS and len(data) == 34:
            if self.on_assess is None:
                return
            try:
                pkt = AssessmentPacket.unpack(data)
            except ValueError:
                return
            if pkt.valid():
                self.packets_received_assess += 1
                self.on_assess(pkt, addr)

    def _handle_csi(self, data: bytes, addr: Tuple[str, int]) -> None:
        if not self._source_allowed(addr):
            return
        self.packets_received_csi += 1
        self.bytes_received_csi += len(data)
        if self.on_csi is None or len(data) != 154:
            return
        if struct.unpack_from("<I", data, 0)[0] != SWARM_MAGIC_CSI:
            return
        try:
            pkt = WifiCsiPacket.unpack(data)
        except ValueError:
            return
        if pkt.valid():
            self.on_csi(pkt, addr)

    def _radar_source_allowed(self, addr: Tuple[str, int]) -> bool:
        if not self._radar_ips:
            return True
        if addr[0] in self._radar_ips:
            return True
        log.warning("Dropping radar packet from unlisted source %s", addr[0])
        return False

    def _handle_radar(self, data: bytes, addr: Tuple[str, int]) -> None:
        if not self._radar_source_allowed(addr):
            return
        self.packets_received_radar += 1
        self.bytes_received_radar += len(data)
        if self.on_radar is None or len(data) < 4:
            return
        magic = struct.unpack_from("<I", data, 0)[0]
        try:
            if magic == SWARM_MAGIC_RADAR_TRACK and len(data) == 50:
                pkt = RadarTrackPacket.unpack(data)
                if pkt.valid():
                    self.on_radar(pkt, addr)
            elif magic == SWARM_MAGIC_RADAR_STATUS and len(data) == 42:
                pkt = RadarStatusPacket.unpack(data)
                if pkt.valid():
                    self.on_radar(pkt, addr)
        except ValueError:
            return

    def _handle_relay(self, info: dict, addr: Tuple[str, int]) -> None:
        kind = info.get("kind")
        payload = info.get("payload", b"")
        if self.on_relay is not None:
            self.on_relay(info, addr)
        if kind == SWARM_RELAY_KIND_TELEMETRY and len(payload) == 86:
            try:
                pkt = TelemetryPacket.unpack(payload)
            except ValueError:
                return
            if pkt.valid():
                self.on_telemetry(pkt, addr, True)
        elif kind == SWARM_RELAY_KIND_CAM_STATUS and len(payload) == 24:
            try:
                st = CamStatusPacket.unpack(payload)
            except ValueError:
                return
            if st.valid():
                self.on_cam_status(st, addr, True)

    def send_to(self, ip: str, data: bytes, port: Optional[int] = None) -> bool:
        if self.send_transport is None or not ip:
            return False
        try:
            dst_port = self.cfg.control_port if port is None else port
            self.send_transport.sendto(data, (ip, dst_port))
            return True
        except Exception as exc:
            log.debug("UDP send to %s:%s failed: %s", ip, port, exc)
            return False

    def send_control_raw(self, ip: str, data: bytes) -> bool:
        return self.send_to(ip, data, self.cfg.control_port)
