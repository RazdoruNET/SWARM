"""Mirror of shared/protocol.h (little-endian, packed, no alignment).

All wire formats use ``struct`` with the ``<`` prefix.  Keep this file in sync
with shared/protocol.h and README.md.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import struct
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

SWARM_VERSION = 1

SWARM_MAGIC_CTRL = 0x53574301
SWARM_MAGIC_TELEM = 0x53575401
SWARM_MAGIC_VIDEO = 0x53575601
SWARM_MAGIC_CAM_CFG = 0x53574343
SWARM_MAGIC_CAM_STATUS = 0x53574353
SWARM_MAGIC_BEACON = 0x5357424E
SWARM_MAGIC_RELAY = 0x5357524C
SWARM_MAGIC_MISSION_TARGET = 0x53574D54
SWARM_MAGIC_SWARM_MISSION = 0x53574D53
SWARM_MAGIC_IR_FRAME = 0x53574946
# SITL-only scenario feed (simulator -> server): opponent positions for the
# command-centre map. Not used on real hardware.
SWARM_MAGIC_SIM_OPPONENTS = 0x53574F50
SWARM_SIM_OPPONENTS_MAX = 32
SWARM_MAGIC_CSI = 0x53574349
SWARM_MAGIC_CSI_PROBE = 0x53575052
SWARM_MAGIC_MAG_DETECT = 0x53574D44
SWARM_MAGIC_MAG_UNIFIED = 0x53574D55
SWARM_MAGIC_RPM_TELEMETRY = 0x53575250
SWARM_MAGIC_RADAR_TRACK = 0x53575244
SWARM_MAGIC_RADAR_STATUS = 0x53575253
SWARM_MAGIC_RADAR_INTERCEPT = 0x53575249
SWARM_MAGIC_MISSION_LEASE = 0x53574D4C
SWARM_MAGIC_ASSESS = 0x53574153
SWARM_MAGIC_DOCK_NAV = 0x5357444E
SWARM_MAGIC_FIBER_PAIR = 0x53574650
SWARM_MAGIC_FIBER_TRACK = 0x53574654
SWARM_MAGIC_ACOUSTIC_STATUS = 0x53574143
SWARM_MAGIC_ACOUSTIC_ECHO = 0x53574145
SWARM_MAGIC_FIBER_PAIR = 0x53574650
SWARM_MAGIC_FIBER_TRACK = 0x53574654

SWARM_UDP_PORT_VIDEO = 5600
SWARM_UDP_PORT_TELEM = 5601
SWARM_UDP_PORT_CTRL = 5602
SWARM_UDP_PORT_CSI = 5603
SWARM_UDP_PORT_RADAR = 5604
# CAM target assessment rides the telemetry uplink (magic-dispatched).
SWARM_UDP_PORT_ASSESS = SWARM_UDP_PORT_TELEM

SWARM_CSI_MAX_SUBCARRIERS = 64
SWARM_CSI_MAX_BYTES = SWARM_CSI_MAX_SUBCARRIERS * 2
SWARM_CSI_FLAG_FIRST_WORD_INVALID = 0x01
SWARM_CSI_FLAG_HT = 0x02

# HMAC-SHA256 authentication tag (truncated) appended to authenticated
# server->drone and ESP-NOW frames.
SWARM_AUTH_TAG_LEN = 16
# Placeholder default shared key. Override with SWARM_AUTH_KEY on the server
# and CAM_AUTH_KEY in firmware secrets; never deploy with this value.
DEFAULT_AUTH_KEY = b"CHANGE_ME_SWARM_SHARED_KEY"

SWARM_VIDEO_CHUNK_MAX = 1400
SWARM_TOF_COUNT = 5
SWARM_TOF_NONE = 0xFFFF
SWARM_TARGET_NONE = 0xFFFF
SWARM_DRONE_ID_BROADCAST = 0xFF

SWARM_TOF_DOWN = 0
SWARM_TOF_FRONT = 1
SWARM_TOF_LEFT = 2
SWARM_TOF_RIGHT = 3
SWARM_TOF_REAR = 4

SWARM_STATE_DISARMED = 0
SWARM_STATE_ARMED = 1
SWARM_STATE_FS_DESCEND = 2
SWARM_STATE_FS_DISARM = 3
SWARM_STATE_ERROR = 4
SWARM_STATE_CALIBRATING = 5
SWARM_STATE_AUTONOMOUS_SWARM = 6
SWARM_STATE_EMERGENCY_LAND = 7
SWARM_STATE_RETURN_TO_CHARGE = 8  # default low-battery policy
SWARM_STATE_CHARGING = 9  # landed on dock, disarmed, battery charging
SWARM_STATE_SERVER_GUIDED = SWARM_STATE_ARMED

# Low-battery policy in the low bits of ControlPacket/MissionTargetPacket.reserved.
SWARM_BATTERY_POLICY_RETURN_TO_CHARGE = 0
SWARM_BATTERY_POLICY_LAST_PASS = 1
SWARM_BATTERY_POLICY_MASK = 0x03

CTRL_FLAG_ARM = 0x01
CTRL_FLAG_ANGLE_MODE = 0x02
CTRL_FLAG_ALT_HOLD = 0x04
CTRL_FLAG_ESTOP = 0x08
CTRL_FLAG_LOCAL_GUIDE = 0x10
CTRL_FLAG_TARGET_FOUND = 0x20
CTRL_FLAG_RADAR_INTERCEPT = 0x40
CTRL_FLAG_OPTICAL_BLIND = 0x80  # CAM optics blinded: use EM+swarm fallback

TELEM_FLAG_IMU_OK = 0x01
TELEM_FLAG_TOF_OK = 0x02
TELEM_FLAG_FLOW_OK = 0x04
TELEM_FLAG_LINK_OK = 0x08
TELEM_FLAG_FAILSAFE = 0x10
TELEM_FLAG_AUTONOMOUS = 0x20
TELEM_FLAG_EMERGENCY = 0x40
TELEM_FLAG_TARGET_FOUND = 0x80

SWARM_ROLE_SEARCH = 0
SWARM_ROLE_TRACK = 1
SWARM_ROLE_RETURN = 2
SWARM_ROLE_FAILSAFE = 3
SWARM_ROLE_AUTONOMOUS_SEARCH = 4
SWARM_ROLE_AUTONOMOUS_TRACK = 5
SWARM_ROLE_EMERGENCY_LAND = 6
SWARM_ROLE_AUTONOMOUS_PATROL = 7
SWARM_ROLE_AUTONOMOUS_RTB = 8
SWARM_ROLE_AUTONOMOUS_MAPPING = 9
SWARM_ROLE_AUTONOMOUS_RECON = 10

BEACON_FLAG_AUTONOMOUS = 0x01
BEACON_FLAG_TARGET_FOUND = 0x02
BEACON_FLAG_EMERGENCY_LAND = 0x04
BEACON_FLAG_SERVER_LINK_OK = 0x08
BEACON_FLAG_RELAY_CHAIN = 0x10
# "Dead hand" latched: mothership/ground link considered lost for the whole
# sortie, the swarm operates autonomously with onboard/ESP-NOW intelligence.
BEACON_FLAG_DEAD_HAND = 0x20
BEACON_FLAG_IR_LINK = 0x40
BEACON_FLAG_SHARED_VISION = 0x80

MISSION_FLAG_TARGET_FOUND = 0x10
MISSION_FLAG_SERVER_LINK_OK = 0x20
MISSION_FLAG_RELAY_CHAIN = 0x40
MISSION_FLAG_IR_LINK = 0x80
MISSION_MODE_MASK = 0x0F

SWARM_MISSION_MODE_IDLE = 0
SWARM_MISSION_MODE_AUTONOMOUS = 1
SWARM_MISSION_MODE_EMERGENCY = 2
SWARM_MISSION_MODE_MAPPING = 3
SWARM_MISSION_MODE_RECON = 4

SWARM_RELAY_KIND_TELEMETRY = 1
SWARM_RELAY_KIND_CONTROL = 2
SWARM_RELAY_KIND_CAM_STATUS = 3
SWARM_RELAY_DEFAULT_TTL = 16
SWARM_RELAY_PAYLOAD_MAX = 86

# IR fallback link (IrDA transceiver on ESP32-CAM, UART-framed)
SWARM_IR_TYPE_BEACON = 1
SWARM_IR_TYPE_MISSION = 2
SWARM_IR_PAYLOAD_MAX = 48
SWARM_IR_CARRIER_HZ = 38000
SWARM_IR_UART_BAUD = 57600
SWARM_IR_BEACON_PERIOD_MS = 350
SWARM_IR_MISSION_PERIOD_MS = 700
SWARM_RF_SUPPRESS_TIMEOUT_MS = 1200
SWARM_RF_RESTORE_TIMEOUT_MS = 1500

VIDEO_FLAG_KEYFRAME = 0x01
CAM_FRAME_SIZE_QVGA = 0
CAM_FRAME_SIZE_VGA = 1
CAM_FRAME_SIZE_QQVGA = 2

TARGET_TYPE_HSV_COLOR = 0
TARGET_TYPE_CONTRAST_BLOB = 1
TARGET_TYPE_ARUCO = 2
TARGET_TYPE_THERMAL_LIGHT = 3
TARGET_TYPE_CNN_FLAG = 4  # achromatic blob + on-board CNN verify
TARGET_TYPE_WEAPON_SHAPE = 5  # colour-invariant grayscale silhouette CNN
TARGET_TYPE_DRONE_CHARGE = 6  # colour-invariant drone + payload/charge CNN
TARGET_CFG_FLAG_ENABLED = 0x01
TARGET_CFG_FLAG_GRID_SEARCH = 0x02
TARGET_CFG_FLAG_MAPPING = 0x04
TARGET_CFG_FLAG_RECON = 0x08
TARGET_CFG_FLAG_TARGET_ALERT = 0x10  # server sees a target -> CAM LED alarm

# CAM -> server target selectivity / ASSESS states and flags.
SWARM_ASSESS_STATE_UNKNOWN = 0
SWARM_ASSESS_STATE_ARMED = 1
SWARM_ASSESS_STATE_WHITE_FLAG = 2
SWARM_ASSESS_STATE_DROPPED_WEAPON = 3
SWARM_ASSESS_STATE_CIVILIAN = 4

SWARM_ASSESS_FLAG_VALID = 0x01
SWARM_ASSESS_FLAG_TARGET_FOUND = 0x02
SWARM_ASSESS_FLAG_SURRENDER = 0x04
SWARM_ASSESS_FLAG_RE_ARM = 0x08

_ASSESS_STATE_NAMES = {
    SWARM_ASSESS_STATE_UNKNOWN: "unknown",
    SWARM_ASSESS_STATE_ARMED: "armed",
    SWARM_ASSESS_STATE_WHITE_FLAG: "white_flag",
    SWARM_ASSESS_STATE_DROPPED_WEAPON: "dropped_weapon",
    SWARM_ASSESS_STATE_CIVILIAN: "civilian",
}


def assess_state_name(state: int) -> str:
    return _ASSESS_STATE_NAMES.get(int(state), "unknown")


def assess_is_non_threat(state: int) -> bool:
    return int(state) in (
        SWARM_ASSESS_STATE_WHITE_FLAG,
        SWARM_ASSESS_STATE_DROPPED_WEAPON,
        SWARM_ASSESS_STATE_CIVILIAN,
    )

SWARM_UART_SYNC0 = 0xAA
SWARM_UART_SYNC1 = 0x55
SWARM_UART_TYPE_CONTROL = 0x01
SWARM_UART_TYPE_TELEMETRY = 0x02
SWARM_UART_TYPE_CAM_CONFIG = 0x03
SWARM_UART_TYPE_CAM_STATUS = 0x04
SWARM_UART_TYPE_MISSION_TARGET = 0x05
SWARM_UART_TYPE_SWARM_BEACON = 0x06
SWARM_UART_TYPE_SWARM_MISSION = 0x07
SWARM_UART_TYPE_MAG_DETECT = 0x08
SWARM_UART_TYPE_MAG_UNIFIED = 0x09
SWARM_UART_TYPE_THREAT_ALERT = SWARM_UART_TYPE_MAG_UNIFIED
SWARM_UART_TYPE_RPM_TELEMETRY = 0x0A
SWARM_UART_TYPE_RADAR_TRACK = 0x0B
SWARM_UART_TYPE_RADAR_STATUS = 0x0C
SWARM_UART_TYPE_RADAR_INTERCEPT = 0x0D
SWARM_UART_TYPE_MISSION_LEASE = 0x0E
SWARM_UART_TYPE_DOCK_NAV = 0x0F
SWARM_UART_TYPE_FIBER_PAIR = 0x10
SWARM_UART_TYPE_FIBER_TRACK = 0x11
SWARM_UART_MAX_PAYLOAD = 128

# ---------------------------------------------------------------------------
# Binary layouts (explicit '<' = little-endian, standard sizes, no padding)
# ---------------------------------------------------------------------------

CONTROL_STRUCT = struct.Struct("<IBBBBHIhhhHH")
TELEMETRY_STRUCT = struct.Struct("<IBBBBHHI" + "12f" + "4H5HHH")
VIDEO_HEADER_STRUCT = struct.Struct("<IBBBBHHHHIH")
CAM_CONFIG_STRUCT = struct.Struct("<IBBBBBBHIHH")
CAM_STATUS_STRUCT = struct.Struct("<IBBBBBBBBHHHIH")
BEACON_STRUCT = struct.Struct("<IBBBBHI3hhHHHBBH")
MISSION_TARGET_STRUCT = struct.Struct("<IBBBBHI6B4HBBH")
SWARM_MISSION_STRUCT = struct.Struct("<IBBBBHI3h2hHHBbH")
IR_FRAME_STRUCT = struct.Struct("<IBBBBH48sH")
RELAY_HEADER_STRUCT = struct.Struct("<IBBBBHBBHI")
RELAY_STRUCT = struct.Struct("<IBBBBHBBHI86sH")
WIFI_CSI_STRUCT = struct.Struct("<IBBBB6sHIbbBB128sH")
WIFI_CSI_PROBE_STRUCT = struct.Struct("<IBBHH")
MAG_DETECT_STRUCT = struct.Struct("<IBBBBHIHhhhHH")
MAG_UNIFIED_STRUCT = struct.Struct("<IBBBBBBBBHIHhhhhHHHH")
RPM_TELEMETRY_STRUCT = struct.Struct("<IBBBBHI4HH")
RADAR_TRACK_STRUCT = struct.Struct("<I8BHIIiiihhiiHH")
RADAR_STATUS_STRUCT = struct.Struct("<I8BHIiiHHBBhhIH")
RADAR_INTERCEPT_STRUCT = struct.Struct("<I6BHIhhhhhHBBH")
MISSION_LEASE_STRUCT = struct.Struct("<I6B5HIIBBH")
ASSESS_STRUCT = struct.Struct("<IBBBBBBHIhhH4HBBH")
DOCK_NAV_STRUCT = struct.Struct("<IBBBBHIhhhhHhHHhH")
FIBER_PAIR_STRUCT = struct.Struct("<I5BHI8s16sHH3BH")
FIBER_TRACK_STRUCT = struct.Struct("<IBBBBBHIBB6hHBH")
ACOUSTIC_STATUS_STRUCT = struct.Struct("<IBBBBHIHHHIIH")
ACOUSTIC_ECHO_STRUCT = struct.Struct("<IBBBBHIIIHBBH")

assert CONTROL_STRUCT.size == 24
assert TELEMETRY_STRUCT.size == 86
assert VIDEO_HEADER_STRUCT.size == 22
assert CAM_CONFIG_STRUCT.size == 20
assert CAM_STATUS_STRUCT.size == 24
assert BEACON_STRUCT.size == 32
assert MISSION_TARGET_STRUCT.size == 32
assert SWARM_MISSION_STRUCT.size == 32
assert IR_FRAME_STRUCT.size == 60
assert RELAY_STRUCT.size == 106
assert WIFI_CSI_STRUCT.size == 154
assert WIFI_CSI_PROBE_STRUCT.size == 10
assert MAG_DETECT_STRUCT.size == 26
assert MAG_UNIFIED_STRUCT.size == 36
assert RPM_TELEMETRY_STRUCT.size == 24
assert RADAR_TRACK_STRUCT.size == 50
assert RADAR_STATUS_STRUCT.size == 42
assert RADAR_INTERCEPT_STRUCT.size == 32
assert MISSION_LEASE_STRUCT.size == 32
assert ASSESS_STRUCT.size == 34
assert DOCK_NAV_STRUCT.size == 34
assert FIBER_PAIR_STRUCT.size == 48
assert FIBER_TRACK_STRUCT.size == 34
assert ACOUSTIC_STATUS_STRUCT.size == 30
assert ACOUSTIC_ECHO_STRUCT.size == 28


def _make_crc_table() -> List[int]:
    table: List[int] = []
    for i in range(256):
        crc = i << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
        table.append(crc)
    return table


_CRC_TABLE = _make_crc_table()


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC16-CCITT, poly 0x1021, init 0xFFFF, no final XOR."""
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC_TABLE[((crc >> 8) ^ byte) & 0xFF]
    return crc & 0xFFFF


def video_crc16(header_without_crc: bytes, payload: bytes) -> int:
    crc = crc16_ccitt(header_without_crc)
    if payload:
        crc = crc16_ccitt(payload, crc)
    return crc


def relay_crc16(prefix: bytes, payload: bytes) -> int:
    crc = crc16_ccitt(prefix)
    if payload:
        crc = crc16_ccitt(payload[:SWARM_RELAY_PAYLOAD_MAX], crc)
    return crc


# ---------------------------------------------------------------------------
# ControlPacket
# ---------------------------------------------------------------------------

@dataclass
class ControlPacket:
    magic: int = SWARM_MAGIC_CTRL
    version: int = SWARM_VERSION
    drone_id: int = SWARM_DRONE_ID_BROADCAST
    flags: int = 0
    reserved: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    roll: int = 0
    pitch: int = 0
    yaw_rate: int = 0
    throttle: int = 0
    crc16: int = 0

    def pack(self, with_crc: bool = True) -> bytes:
        body = CONTROL_STRUCT.pack(
            self.magic, self.version, self.drone_id, self.flags, self.reserved,
            self.seq, self.timestamp_ms, self.roll, self.pitch, self.yaw_rate,
            self.throttle, self.crc16,
        )
        if not with_crc:
            return body[:-2]
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "ControlPacket":
        if len(data) != CONTROL_STRUCT.size:
            raise ValueError(f"ControlPacket size {len(data)} != 24")
        vals = CONTROL_STRUCT.unpack(data)
        return cls(*vals)

    def valid(self) -> bool:
        return (
            self.magic == SWARM_MAGIC_CTRL
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(CONTROL_STRUCT.pack(*self.__dict__.values())[:-2])
        )

    @property
    def battery_policy(self) -> int:
        return int(self.reserved) & SWARM_BATTERY_POLICY_MASK

    @battery_policy.setter
    def battery_policy(self, value: int) -> None:
        self.reserved = ((int(self.reserved) & ~SWARM_BATTERY_POLICY_MASK) |
                         (int(value) & SWARM_BATTERY_POLICY_MASK))


# ---------------------------------------------------------------------------
# TelemetryPacket
# ---------------------------------------------------------------------------

@dataclass
class TelemetryPacket:
    magic: int = SWARM_MAGIC_TELEM
    version: int = SWARM_VERSION
    drone_id: int = 0
    state: int = SWARM_STATE_DISARMED
    flags: int = 0
    seq: int = 0
    link_age_ms: int = 0
    timestamp_us: int = 0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    gyro_dps: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    accel_g: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    altitude_m: float = -1.0
    flow_vx_mps: float = 0.0
    flow_vy_mps: float = 0.0
    motor: Tuple[int, int, int, int] = (0, 0, 0, 0)
    dist_mm: Tuple[int, int, int, int, int] = (0xFFFF,) * 5
    battery_mv: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        gx, gy, gz = self.gyro_dps
        ax, ay, az = self.accel_g
        return (
            self.magic, self.version, self.drone_id, self.state, self.flags,
            self.seq, self.link_age_ms, self.timestamp_us,
            self.roll_deg, self.pitch_deg, self.yaw_deg,
            gx, gy, gz, ax, ay, az, self.altitude_m,
            self.flow_vx_mps, self.flow_vy_mps,
            *self.motor, *self.dist_mm, self.battery_mv, self.crc16,
        )

    def pack(self) -> bytes:
        body = TELEMETRY_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "TelemetryPacket":
        if len(data) != TELEMETRY_STRUCT.size:
            raise ValueError(f"TelemetryPacket size {len(data)} != 86")
        v = TELEMETRY_STRUCT.unpack(data)
        return cls(
            magic=v[0], version=v[1], drone_id=v[2], state=v[3], flags=v[4],
            seq=v[5], link_age_ms=v[6], timestamp_us=v[7],
            roll_deg=v[8], pitch_deg=v[9], yaw_deg=v[10],
            gyro_dps=(v[11], v[12], v[13]),
            accel_g=(v[14], v[15], v[16]),
            altitude_m=v[17], flow_vx_mps=v[18], flow_vy_mps=v[19],
            motor=(v[20], v[21], v[22], v[23]),
            dist_mm=(v[24], v[25], v[26], v[27], v[28]),
            battery_mv=v[29], crc16=v[30],
        )

    def valid(self) -> bool:
        body = TELEMETRY_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_TELEM
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )


# ---------------------------------------------------------------------------
# VideoChunkHeader (22 bytes) + payload
# ---------------------------------------------------------------------------

@dataclass
class VideoChunkHeader:
    magic: int = SWARM_MAGIC_VIDEO
    version: int = SWARM_VERSION
    drone_id: int = 0
    flags: int = 0
    reserved: int = 0
    frame_id: int = 0
    chunk_idx: int = 0
    chunk_count: int = 0
    payload_len: int = 0
    frame_len: int = 0
    crc16: int = 0

    def pack(self, payload: bytes = b"") -> bytes:
        if len(payload) > SWARM_VIDEO_CHUNK_MAX:
            raise ValueError("video payload too large")
        self.payload_len = len(payload)
        body = VIDEO_HEADER_STRUCT.pack(
            self.magic, self.version, self.drone_id, self.flags, self.reserved,
            self.frame_id, self.chunk_idx, self.chunk_count,
            self.payload_len, self.frame_len, 0,
        )
        crc = video_crc16(body[:-2], payload)
        return body[:-2] + struct.pack("<H", crc) + payload

    @classmethod
    def unpack(cls, data: bytes) -> Tuple["VideoChunkHeader", bytes]:
        if len(data) < VIDEO_HEADER_STRUCT.size:
            raise ValueError("video chunk shorter than header")
        vals = VIDEO_HEADER_STRUCT.unpack_from(data, 0)
        hdr = cls(*vals)
        payload = data[VIDEO_HEADER_STRUCT.size:VIDEO_HEADER_STRUCT.size + hdr.payload_len]
        return hdr, payload

    def valid(self, payload: bytes) -> bool:
        body = VIDEO_HEADER_STRUCT.pack(
            self.magic, self.version, self.drone_id, self.flags, self.reserved,
            self.frame_id, self.chunk_idx, self.chunk_count,
            self.payload_len, self.frame_len, 0,
        )
        return (
            self.magic == SWARM_MAGIC_VIDEO
            and self.version == SWARM_VERSION
            and self.payload_len == len(payload)
            and self.payload_len <= SWARM_VIDEO_CHUNK_MAX
            and self.crc16 == video_crc16(body[:-2], payload)
        )


# ---------------------------------------------------------------------------
# CamConfigPacket / CamStatusPacket
# ---------------------------------------------------------------------------

@dataclass
class CamConfigPacket:
    magic: int = SWARM_MAGIC_CAM_CFG
    version: int = SWARM_VERSION
    drone_id: int = SWARM_DRONE_ID_BROADCAST
    target_fps: int = 10
    jpeg_quality: int = 15
    frame_size: int = CAM_FRAME_SIZE_VGA
    drop_ratio: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    reserved: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.drone_id, self.target_fps,
            self.jpeg_quality, self.frame_size, self.drop_ratio,
            self.seq, self.timestamp_ms, self.reserved, self.crc16,
        )

    def pack(self) -> bytes:
        body = CAM_CONFIG_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "CamConfigPacket":
        if len(data) != CAM_CONFIG_STRUCT.size:
            raise ValueError("CamConfigPacket size != 20")
        return cls(*CAM_CONFIG_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = CAM_CONFIG_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_CAM_CFG
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )


@dataclass
class CamStatusPacket:
    magic: int = SWARM_MAGIC_CAM_STATUS
    version: int = SWARM_VERSION
    drone_id: int = 0
    cam_ok: int = 1
    active_fps: int = 0
    jpeg_quality: int = 0
    frame_size: int = CAM_FRAME_SIZE_VGA
    drop_ratio: int = 0
    reserved: int = 0
    seq: int = 0
    width: int = 640
    height: int = 480
    timestamp_ms: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.drone_id, self.cam_ok,
            self.active_fps, self.jpeg_quality, self.frame_size,
            self.drop_ratio, self.reserved, self.seq, self.width,
            self.height, self.timestamp_ms, self.crc16,
        )

    def pack(self) -> bytes:
        body = CAM_STATUS_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "CamStatusPacket":
        if len(data) != CAM_STATUS_STRUCT.size:
            raise ValueError("CamStatusPacket size != 24")
        return cls(*CAM_STATUS_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = CAM_STATUS_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_CAM_STATUS
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )


# ---------------------------------------------------------------------------
# SwarmBeaconPacket (32 bytes)
# ---------------------------------------------------------------------------

@dataclass
class SwarmBeaconPacket:
    magic: int = SWARM_MAGIC_BEACON
    version: int = SWARM_VERSION
    drone_id: int = 0
    status: int = SWARM_ROLE_SEARCH
    flags: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    vel_cms: Tuple[int, int, int] = (0, 0, 0)
    yaw_cdeg: int = 0
    altitude_mm: int = 0
    battery_mv: int = 0
    dist_to_target_mm: int = SWARM_TARGET_NONE
    ttl: int = SWARM_RELAY_DEFAULT_TTL
    relay_id: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        vx, vy, vz = self.vel_cms
        return (
            self.magic, self.version, self.drone_id, self.status, self.flags,
            self.seq, self.timestamp_ms, vx, vy, vz, self.yaw_cdeg,
            self.altitude_mm, self.battery_mv, self.dist_to_target_mm,
            self.ttl, self.relay_id, self.crc16,
        )

    def pack(self) -> bytes:
        body = BEACON_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "SwarmBeaconPacket":
        if len(data) != BEACON_STRUCT.size:
            raise ValueError("SwarmBeaconPacket size != 32")
        v = BEACON_STRUCT.unpack(data)
        return cls(
            magic=v[0], version=v[1], drone_id=v[2], status=v[3], flags=v[4],
            seq=v[5], timestamp_ms=v[6], vel_cms=(v[7], v[8], v[9]),
            yaw_cdeg=v[10], altitude_mm=v[11], battery_mv=v[12],
            dist_to_target_mm=v[13], ttl=v[14], relay_id=v[15], crc16=v[16],
        )

    def valid(self) -> bool:
        body = BEACON_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_BEACON
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )


# ---------------------------------------------------------------------------
# MissionTargetPacket (32 bytes, server preload) / SwarmMissionPacket (32 B)
# ---------------------------------------------------------------------------

@dataclass
class MissionTargetPacket:
    magic: int = SWARM_MAGIC_MISSION_TARGET
    version: int = SWARM_VERSION
    drone_id: int = SWARM_DRONE_ID_BROADCAST
    target_type: int = TARGET_TYPE_HSV_COLOR
    flags: int = TARGET_CFG_FLAG_ENABLED
    seq: int = 0
    timestamp_ms: int = 0
    h_min: int = 0
    h_max: int = 30
    s_min: int = 120
    s_max: int = 255
    v_min: int = 100
    v_max: int = 255
    min_area_px: int = 80
    max_area_px: int = 30720
    target_width_mm: int = 100
    target_height_mm: int = 100
    min_confidence: int = 40
    reserved: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.drone_id, self.target_type,
            self.flags, self.seq, self.timestamp_ms,
            self.h_min, self.h_max, self.s_min, self.s_max,
            self.v_min, self.v_max, self.min_area_px, self.max_area_px,
            self.target_width_mm, self.target_height_mm,
            self.min_confidence, self.reserved, self.crc16,
        )

    def pack(self) -> bytes:
        body = MISSION_TARGET_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "MissionTargetPacket":
        if len(data) != MISSION_TARGET_STRUCT.size:
            raise ValueError("MissionTargetPacket size != 32")
        return cls(*MISSION_TARGET_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = MISSION_TARGET_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_MISSION_TARGET
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )

    @property
    def battery_policy(self) -> int:
        return int(self.reserved) & SWARM_BATTERY_POLICY_MASK

    @battery_policy.setter
    def battery_policy(self, value: int) -> None:
        self.reserved = ((int(self.reserved) & ~SWARM_BATTERY_POLICY_MASK) |
                         (int(value) & SWARM_BATTERY_POLICY_MASK))


@dataclass
class SwarmMissionPacket:
    magic: int = SWARM_MAGIC_SWARM_MISSION
    version: int = SWARM_VERSION
    drone_id: int = 0
    mode_flags: int = SWARM_MISSION_MODE_AUTONOMOUS
    ttl: int = SWARM_RELAY_DEFAULT_TTL
    seq: int = 0
    timestamp_ms: int = 0
    target_rel_cm: Tuple[int, int, int] = (0, 0, 0)
    vel_cms: Tuple[int, int] = (0, 0)
    altitude_layer_mm: int = 0
    target_dist_mm: int = SWARM_TARGET_NONE
    confidence: int = 0
    rssi_dbm: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        tx, ty, tz = self.target_rel_cm
        vx, vy = self.vel_cms
        return (
            self.magic, self.version, self.drone_id, self.mode_flags,
            self.ttl, self.seq, self.timestamp_ms,
            tx, ty, tz, vx, vy, self.altitude_layer_mm,
            self.target_dist_mm, self.confidence, self.rssi_dbm, self.crc16,
        )

    def pack(self) -> bytes:
        body = SWARM_MISSION_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "SwarmMissionPacket":
        if len(data) != SWARM_MISSION_STRUCT.size:
            raise ValueError("SwarmMissionPacket size != 32")
        v = SWARM_MISSION_STRUCT.unpack(data)
        return cls(
            magic=v[0], version=v[1], drone_id=v[2], mode_flags=v[3], ttl=v[4],
            seq=v[5], timestamp_ms=v[6],
            target_rel_cm=(v[7], v[8], v[9]), vel_cms=(v[10], v[11]),
            altitude_layer_mm=v[12], target_dist_mm=v[13], confidence=v[14],
            rssi_dbm=v[15], crc16=v[16],
        )

    def valid(self) -> bool:
        body = SWARM_MISSION_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_SWARM_MISSION
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )


# ---------------------------------------------------------------------------
# WifiCsiPacket (154 bytes, CSI sensing uplink) / WifiCsiProbePacket (10 B)
# ---------------------------------------------------------------------------

@dataclass
class WifiCsiPacket:
    magic: int = SWARM_MAGIC_CSI
    version: int = SWARM_VERSION
    drone_id: int = 0
    n_subcarriers: int = 0
    flags: int = 0
    tx_mac: bytes = b"\x00" * 6
    seq: int = 0
    timestamp_us: int = 0
    rssi_dbm: int = 0
    noise_floor_dbm: int = 0
    channel: int = 0
    reserved: int = 0
    csi: bytes = b"\x00" * SWARM_CSI_MAX_BYTES
    crc16: int = 0

    def _values(self) -> tuple:
        mac = (self.tx_mac or b"")[:6].ljust(6, b"\x00")
        csi = (self.csi or b"")[:SWARM_CSI_MAX_BYTES].ljust(
            SWARM_CSI_MAX_BYTES, b"\x00")
        return (
            self.magic, self.version, self.drone_id, self.n_subcarriers,
            self.flags, mac, self.seq, self.timestamp_us, self.rssi_dbm,
            self.noise_floor_dbm, self.channel, self.reserved, csi, self.crc16,
        )

    def pack(self) -> bytes:
        body = WIFI_CSI_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "WifiCsiPacket":
        if len(data) != WIFI_CSI_STRUCT.size:
            raise ValueError("WifiCsiPacket size != 154")
        return cls(*WIFI_CSI_STRUCT.unpack(data))

    def valid(self) -> bool:
        if self.n_subcarriers > SWARM_CSI_MAX_SUBCARRIERS:
            return False
        body = WIFI_CSI_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_CSI
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )

    def amplitudes(self) -> List[float]:
        """Per-subcarrier amplitude sqrt(real^2 + imag^2). ESP32 reports the
        imaginary component first in each (imag, real) int8 pair."""
        n = min(int(self.n_subcarriers), SWARM_CSI_MAX_SUBCARRIERS)
        raw = (self.csi or b"")[:2 * n].ljust(2 * n, b"\x00")
        out: List[float] = []
        for i in range(n):
            imag = struct.unpack_from("<b", raw, 2 * i)[0]
            real = struct.unpack_from("<b", raw, 2 * i + 1)[0]
            out.append(math.hypot(real, imag))
        return out


@dataclass
class WifiCsiProbePacket:
    magic: int = SWARM_MAGIC_CSI_PROBE
    version: int = SWARM_VERSION
    drone_id: int = 0
    seq: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (self.magic, self.version, self.drone_id, self.seq, self.crc16)

    def pack(self) -> bytes:
        body = WIFI_CSI_PROBE_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "WifiCsiProbePacket":
        if len(data) != WIFI_CSI_PROBE_STRUCT.size:
            raise ValueError("WifiCsiProbePacket size != 10")
        return cls(*WIFI_CSI_PROBE_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = WIFI_CSI_PROBE_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_CSI_PROBE
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )


# ---------------------------------------------------------------------------
# MagDetectPacket (26 bytes, inductive magnetic detector -> main controller)
# ---------------------------------------------------------------------------

SWARM_MAG_DETECT_FLAG_ALERT = 0x01
SWARM_MAG_DETECT_FLAG_TRACK_VALID = 0x02
SWARM_MAG_DETECT_FLAG_HARMONIC = 0x04
SWARM_MAG_DETECT_FLAG_SATURATED = 0x08

SWARM_MAG_DETECT_TREND_UNKNOWN = 0
SWARM_MAG_DETECT_TREND_STABLE = 1
SWARM_MAG_DETECT_TREND_APPROACHING = 2
SWARM_MAG_DETECT_TREND_RECEDING = 3


@dataclass
class MagDetectPacket:
    magic: int = SWARM_MAGIC_MAG_DETECT
    version: int = SWARM_VERSION
    flags: int = 0
    trend: int = SWARM_MAG_DETECT_TREND_UNKNOWN
    confidence: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    peak_freq_hz: int = 0
    snr_db_x10: int = 0
    amplitude_db_x10: int = 0
    noise_floor_db_x10: int = 0
    peak_raw: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.flags, self.trend,
            self.confidence, self.seq, self.timestamp_ms,
            self.peak_freq_hz, self.snr_db_x10, self.amplitude_db_x10,
            self.noise_floor_db_x10, self.peak_raw, self.crc16,
        )

    def pack(self) -> bytes:
        body = MAG_DETECT_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "MagDetectPacket":
        if len(data) != MAG_DETECT_STRUCT.size:
            raise ValueError("MagDetectPacket size != 26")
        return cls(*MAG_DETECT_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = MAG_DETECT_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_MAG_DETECT
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )


# ---------------------------------------------------------------------------
# MagUnifiedPacket (36 bytes, Project A perimeter + Project B onboard)
# ---------------------------------------------------------------------------

SWARM_MAG_SOURCE_PERIMETER = 0
SWARM_MAG_SOURCE_ONBOARD = 1

SWARM_MAG_FLAG_ALERT = 0x01
SWARM_MAG_FLAG_TRACK_VALID = 0x02
SWARM_MAG_FLAG_HARMONIC = 0x04
SWARM_MAG_FLAG_SATURATED = 0x08
SWARM_MAG_FLAG_RPM_CANCELLED = 0x10
SWARM_MAG_FLAG_DIFF_MODE = 0x20
SWARM_MAG_FLAG_PPS_SYNC = 0x40
SWARM_MAG_FLAG_TARGET_LOCK = 0x80


@dataclass
class MagUnifiedPacket:
    magic: int = SWARM_MAGIC_MAG_UNIFIED
    version: int = SWARM_VERSION
    source: int = SWARM_MAG_SOURCE_PERIMETER
    node_id: int = 0
    flags: int = 0
    trend: int = SWARM_MAG_DETECT_TREND_UNKNOWN
    confidence: int = 0
    axis_mask: int = 1
    reserved0: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    peak_freq_hz: int = 0
    snr_db_x10: int = 0
    amplitude_db_x10: int = 0
    noise_floor_db_x10: int = 0
    bearing_deg_x10: int = -1
    peak_raw: int = 0
    rpm_hz_x10: int = 0
    clock_pps: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.source, self.node_id,
            self.flags, self.trend, self.confidence, self.axis_mask,
            self.reserved0, self.seq, self.timestamp_ms, self.peak_freq_hz,
            self.snr_db_x10, self.amplitude_db_x10, self.noise_floor_db_x10,
            self.bearing_deg_x10, self.peak_raw, self.rpm_hz_x10,
            self.clock_pps, self.crc16,
        )

    def pack(self) -> bytes:
        body = MAG_UNIFIED_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "MagUnifiedPacket":
        if len(data) != MAG_UNIFIED_STRUCT.size:
            raise ValueError("MagUnifiedPacket size != 36")
        return cls(*MAG_UNIFIED_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = MAG_UNIFIED_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_MAG_UNIFIED
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )


# ---------------------------------------------------------------------------
# TelemetryRpmPacket (24 bytes, FC -> onboard detector)
# ---------------------------------------------------------------------------

SWARM_RPM_FLAG_VALID = 0x01
SWARM_RPM_FLAG_VALUE_IS_THROTTLE = 0x02


@dataclass
class TelemetryRpmPacket:
    magic: int = SWARM_MAGIC_RPM_TELEMETRY
    version: int = SWARM_VERSION
    flags: int = SWARM_RPM_FLAG_VALID
    pole_pairs: int = 0
    motor_count: int = 4
    seq: int = 0
    timestamp_ms: int = 0
    motor: Tuple[int, int, int, int] = (0, 0, 0, 0)
    crc16: int = 0

    def _values(self) -> tuple:
        m = tuple(int(x) & 0xFFFF for x in self.motor)[:4]
        if len(m) < 4:
            m = m + (0,) * (4 - len(m))
        return (
            self.magic, self.version, self.flags, self.pole_pairs,
            self.motor_count, self.seq, self.timestamp_ms,
            m[0], m[1], m[2], m[3], self.crc16,
        )

    def pack(self) -> bytes:
        body = RPM_TELEMETRY_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "TelemetryRpmPacket":
        if len(data) != RPM_TELEMETRY_STRUCT.size:
            raise ValueError("TelemetryRpmPacket size != 24")
        vals = RPM_TELEMETRY_STRUCT.unpack(data)
        return cls(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5],
                   vals[6], (vals[7], vals[8], vals[9], vals[10]), vals[11])

    def valid(self) -> bool:
        body = RPM_TELEMETRY_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_RPM_TELEMETRY
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )


ThreatAlertPacket = MagUnifiedPacket


# ---------------------------------------------------------------------------
# RadarTrackPacket (50 bytes, Variant 1 / Variant 2 radar node -> main post)
# ---------------------------------------------------------------------------

SWARM_RADAR_SOURCE_LD6002_LENS = 0
SWARM_RADAR_SOURCE_MR60BHA1 = 1
SWARM_RADAR_SOURCE_IWR6843 = 2

SWARM_RADAR_TRACK_FLAG_VALID = 0x01
SWARM_RADAR_TRACK_FLAG_HUMAN = 0x02
SWARM_RADAR_TRACK_FLAG_UAV = 0x04
SWARM_RADAR_TRACK_FLAG_VITAL = 0x08
SWARM_RADAR_TRACK_FLAG_MICRO_DOPPLER = 0x10
SWARM_RADAR_TRACK_FLAG_SCANNER = 0x20
SWARM_RADAR_TRACK_FLAG_LOCKED = 0x40
SWARM_RADAR_TRACK_FLAG_ALERT = 0x80

SWARM_RADAR_CLASS_UNKNOWN = 0
SWARM_RADAR_CLASS_HUMAN = 1
SWARM_RADAR_CLASS_UAV = 2
SWARM_RADAR_CLASS_CLUTTER = 3

SWARM_RADAR_STATE_IDLE = 0
SWARM_RADAR_STATE_SCAN = 1
SWARM_RADAR_STATE_TRACK = 2
SWARM_RADAR_STATE_VITAL = 3
SWARM_RADAR_STATE_LOCK = 4
SWARM_RADAR_STATE_ERROR = 5

SWARM_RADAR_STATUS_FLAG_SCANNER_READY = 0x01
SWARM_RADAR_STATUS_FLAG_RADAR_OK = 0x02
SWARM_RADAR_STATUS_FLAG_VITAL_VALID = 0x04
SWARM_RADAR_STATUS_FLAG_UAV_ALERT = 0x08
SWARM_RADAR_STATUS_FLAG_OVERFLOW = 0x10
SWARM_RADAR_STATUS_FLAG_WIND_REJECT = 0x20

SWARM_RADAR_INTERCEPT_FLAG_VALID = 0x01
SWARM_RADAR_INTERCEPT_FLAG_ENGAGE = 0x02
SWARM_RADAR_INTERCEPT_FLAG_UAV = 0x04
SWARM_RADAR_INTERCEPT_FLAG_HUMAN = 0x08

SWARM_LEASE_TASK_ATTACK = 0
SWARM_LEASE_TASK_PATROL = 1
SWARM_LEASE_TASK_RECON = 2
SWARM_LEASE_TASK_RETURN = 3
SWARM_LEASE_FLAG_ATTACK_ONLY = 0x01
SWARM_LEASE_FLAG_ACTIVE = 0x02
SWARM_LEASE_FLAG_CQB = 0x04  # CQB waypoint/role navigation (SWARM_CQB=1)
SWARM_CTRL_RESERVED_CAM_ESTOP_RESET = 0x80  # CAM red-button E-STOP reset pulse


@dataclass
class RadarTrackPacket:
    magic: int = SWARM_MAGIC_RADAR_TRACK
    version: int = SWARM_VERSION
    source: int = SWARM_RADAR_SOURCE_LD6002_LENS
    node_id: int = 0
    flags: int = 0
    target_class: int = SWARM_RADAR_CLASS_UNKNOWN
    target_id: int = 0
    confidence: int = 0
    reserved0: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    range_mm: int = 0
    azimuth_mdeg: int = 0
    elevation_mdeg: int = 0
    velocity_mm_s: int = 0
    snr_db_x10: int = 0
    rcs_dbsm_x10: int = -32768
    extra_x10: int = 0
    extra_y_x10: int = 0
    zone_mask: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.source, self.node_id,
            self.flags, self.target_class, self.target_id, self.confidence,
            self.reserved0, self.seq, self.timestamp_ms, self.range_mm,
            self.azimuth_mdeg, self.elevation_mdeg, self.velocity_mm_s,
            self.snr_db_x10, self.rcs_dbsm_x10, self.extra_x10,
            self.extra_y_x10, self.zone_mask, self.crc16,
        )

    def pack(self) -> bytes:
        body = RADAR_TRACK_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "RadarTrackPacket":
        if len(data) != RADAR_TRACK_STRUCT.size:
            raise ValueError("RadarTrackPacket size != 50")
        return cls(*RADAR_TRACK_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = RADAR_TRACK_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_RADAR_TRACK
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
            and self.source in (
                SWARM_RADAR_SOURCE_LD6002_LENS,
                SWARM_RADAR_SOURCE_MR60BHA1,
                SWARM_RADAR_SOURCE_IWR6843,
            )
            and self.target_class in (
                SWARM_RADAR_CLASS_UNKNOWN,
                SWARM_RADAR_CLASS_HUMAN,
                SWARM_RADAR_CLASS_UAV,
                SWARM_RADAR_CLASS_CLUTTER,
            )
            and 0 <= self.confidence <= 100
            and 0 <= self.range_mm <= 100000
            and -180000 <= self.azimuth_mdeg <= 180000
            and -90000 <= self.elevation_mdeg <= 90000
            and -30000 <= self.velocity_mm_s <= 30000
            and -1000 <= self.snr_db_x10 <= 1000
            and (self.rcs_dbsm_x10 == -32768 or -1000 <= self.rcs_dbsm_x10 <= 1000)
        )


# ---------------------------------------------------------------------------
# RadarStatusPacket (42 bytes, radar node heartbeat / scanner / vitals)
# ---------------------------------------------------------------------------

@dataclass
class RadarStatusPacket:
    magic: int = SWARM_MAGIC_RADAR_STATUS
    version: int = SWARM_VERSION
    source: int = SWARM_RADAR_SOURCE_LD6002_LENS
    node_id: int = 0
    state: int = SWARM_RADAR_STATE_IDLE
    flags: int = 0
    target_count: int = 0
    reserved0: int = 0
    reserved1: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    pan_mdeg: int = 0
    tilt_mdeg: int = 0
    breath_bpm_x10: int = 0
    heart_bpm_x10: int = 0
    vital_confidence: int = 0
    reserved2: int = 0
    noise_floor_db_x10: int = 0
    temperature_c_x10: int = 0
    uptime_ms: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.source, self.node_id,
            self.state, self.flags, self.target_count, self.reserved0,
            self.reserved1, self.seq, self.timestamp_ms, self.pan_mdeg,
            self.tilt_mdeg, self.breath_bpm_x10, self.heart_bpm_x10,
            self.vital_confidence, self.reserved2, self.noise_floor_db_x10,
            self.temperature_c_x10, self.uptime_ms, self.crc16,
        )

    def pack(self) -> bytes:
        body = RADAR_STATUS_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "RadarStatusPacket":
        if len(data) != RADAR_STATUS_STRUCT.size:
            raise ValueError("RadarStatusPacket size != 42")
        return cls(*RADAR_STATUS_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = RADAR_STATUS_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_RADAR_STATUS
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )


# ---------------------------------------------------------------------------
# RadarInterceptPacket (32 bytes, server -> CAM/FC intercept order)
# ---------------------------------------------------------------------------

@dataclass
class RadarInterceptPacket:
    magic: int = SWARM_MAGIC_RADAR_INTERCEPT
    version: int = SWARM_VERSION
    drone_id: int = SWARM_DRONE_ID_BROADCAST
    node_id: int = 0
    target_id: int = 0
    flags: int = 0
    target_class: int = SWARM_RADAR_CLASS_UNKNOWN
    seq: int = 0
    timestamp_ms: int = 0
    x_cm: int = 0
    y_cm: int = 0
    z_cm: int = 0
    vx_cms: int = 0
    vy_cms: int = 0
    range_cm: int = 0
    confidence: int = 0
    reserved: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.drone_id, self.node_id,
            self.target_id, self.flags, self.target_class, self.seq,
            self.timestamp_ms, self.x_cm, self.y_cm, self.z_cm,
            self.vx_cms, self.vy_cms, self.range_cm, self.confidence,
            self.reserved, self.crc16,
        )

    def pack(self) -> bytes:
        body = RADAR_INTERCEPT_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "RadarInterceptPacket":
        if len(data) != RADAR_INTERCEPT_STRUCT.size:
            raise ValueError("RadarInterceptPacket size != 32")
        return cls(*RADAR_INTERCEPT_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = RADAR_INTERCEPT_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_RADAR_INTERCEPT
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )


# ---------------------------------------------------------------------------
# MissionLeasePacket (32 bytes, server -> CAM/FC mission contract)
# ---------------------------------------------------------------------------

@dataclass
class MissionLeasePacket:
    magic: int = SWARM_MAGIC_MISSION_LEASE
    version: int = SWARM_VERSION
    drone_id: int = SWARM_DRONE_ID_BROADCAST
    task_type: int = SWARM_LEASE_TASK_ATTACK
    sector_id: int = 0
    backup_sector_id: int = 0
    flags: int = SWARM_LEASE_FLAG_ATTACK_ONLY
    epoch: int = 1
    seq: int = 0
    altitude_layer_mm: int = 350
    lease_ttl_s: int = 0
    time_slot_period_s: int = 0
    issued_at_ms: int = 0
    mission_id: int = 1
    time_slot: int = 0
    battery_policy: int = SWARM_BATTERY_POLICY_RETURN_TO_CHARGE
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.drone_id, self.task_type,
            self.sector_id, self.backup_sector_id, self.flags,
            self.epoch, self.seq, self.altitude_layer_mm, self.lease_ttl_s,
            self.time_slot_period_s, self.issued_at_ms, self.mission_id,
            self.time_slot, self.battery_policy, self.crc16,
        )

    def pack(self) -> bytes:
        body = MISSION_LEASE_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "MissionLeasePacket":
        if len(data) != MISSION_LEASE_STRUCT.size:
            raise ValueError("MissionLeasePacket size != 32")
        return cls(*MISSION_LEASE_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = MISSION_LEASE_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_MISSION_LEASE
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )

    @property
    def attack_only(self) -> bool:
        return bool(self.flags & SWARM_LEASE_FLAG_ATTACK_ONLY)


# ---------------------------------------------------------------------------
# DockNavPacket (34 bytes, CAM/dock link -> FC dock navigation/beacon/status)
# ---------------------------------------------------------------------------

SWARM_DOCK_NAV_FLAG_VALID = 0x01
SWARM_DOCK_NAV_FLAG_COORDS_VALID = 0x02
SWARM_DOCK_NAV_FLAG_BEACON_VALID = 0x04
SWARM_DOCK_NAV_FLAG_LANDED = 0x08
SWARM_DOCK_NAV_FLAG_CHARGING = 0x10
SWARM_DOCK_NAV_FLAG_FULL = 0x20
SWARM_DOCK_RANGE_UNKNOWN = 0xFFFF

SWARM_FIBER_PAIR_STATE_HELLO = 1
SWARM_FIBER_PAIR_STATE_CHALLENGE = 2
SWARM_FIBER_PAIR_STATE_RESPONSE = 3
SWARM_FIBER_PAIR_STATE_PAIRED = 4
SWARM_FIBER_PAIR_STATE_LOST = 5

SWARM_FIBER_PAIR_FLAG_HMAC_PROVEN = 0x01
SWARM_FIBER_PAIR_FLAG_CAPTURE_READY = 0x02
SWARM_FIBER_PAIR_FLAG_SHARED_VISION = 0x04
SWARM_FIBER_PAIR_FLAG_OVERCURRENT = 0x80

SWARM_FIBER_TRACK_STATE_SEARCH = 1
SWARM_FIBER_TRACK_STATE_LOCKED = 2
SWARM_FIBER_TRACK_STATE_LOST = 3

SWARM_FIBER_TRACK_FLAG_VALID = 0x01
SWARM_FIBER_TRACK_FLAG_LINE_VALID = 0x02
SWARM_FIBER_TRACK_FLAG_IR_VALID = 0x04
SWARM_FIBER_TRACK_FLAG_TENSION_OK = 0x08
SWARM_FIBER_TRACK_FLAG_ALERT = 0x80

SWARM_FIBER_KIND_UNKNOWN = 0
SWARM_FIBER_KIND_GLASS = 1
SWARM_FIBER_KIND_PLASTIC = 2
SWARM_FIBER_KIND_COATED = 3


@dataclass
class DockNavPacket:
    magic: int = SWARM_MAGIC_DOCK_NAV
    version: int = SWARM_VERSION
    drone_id: int = SWARM_DRONE_ID_BROADCAST
    flags: int = 0
    dock_id: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    x_cm: int = 0
    y_cm: int = 0
    z_cm: int = 0
    beacon_bearing_cdeg: int = 0
    beacon_range_cm: int = SWARM_DOCK_RANGE_UNKNOWN
    beacon_rssi_dbm: int = 0
    pad_radius_cm: int = 0
    charge_voltage_mv: int = 0
    charge_current_ma: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.drone_id, self.flags,
            self.dock_id, self.seq, self.timestamp_ms,
            self.x_cm, self.y_cm, self.z_cm,
            self.beacon_bearing_cdeg, self.beacon_range_cm,
            self.beacon_rssi_dbm, self.pad_radius_cm,
            self.charge_voltage_mv, self.charge_current_ma, self.crc16,
        )

    def pack(self) -> bytes:
        body = DOCK_NAV_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "DockNavPacket":
        if len(data) != DOCK_NAV_STRUCT.size:
            raise ValueError("DockNavPacket size != 34")
        return cls(*DOCK_NAV_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = DOCK_NAV_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_DOCK_NAV
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )

    @property
    def coords_valid(self) -> bool:
        return bool(self.flags & SWARM_DOCK_NAV_FLAG_COORDS_VALID)

    @property
    def beacon_valid(self) -> bool:
        return bool(self.flags & SWARM_DOCK_NAV_FLAG_BEACON_VALID)

    @property
    def landed(self) -> bool:
        return bool(self.flags & SWARM_DOCK_NAV_FLAG_LANDED)

    @property
    def charging(self) -> bool:
        return bool(self.flags & SWARM_DOCK_NAV_FLAG_CHARGING)

    @property
    def battery_full(self) -> bool:
        return bool(self.flags & SWARM_DOCK_NAV_FLAG_FULL)


@dataclass
class FiberPairPacket:
    magic: int = SWARM_MAGIC_FIBER_PAIR
    version: int = SWARM_VERSION
    payload_id: int = 0
    drone_id: int = 0
    state: int = SWARM_FIBER_PAIR_STATE_HELLO
    flags: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    challenge: bytes = bytes(8)
    response: bytes = bytes(16)
    firmware_version: int = 0
    battery_mv: int = 0
    reserved0: int = 0
    reserved1: int = 0
    pad: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.payload_id, self.drone_id,
            self.state, self.flags, self.seq, self.timestamp_ms,
            bytes(self.challenge[:8]).ljust(8, b"\0"),
            bytes(self.response[:16]).ljust(16, b"\0"),
            self.firmware_version, self.battery_mv,
            self.reserved0, self.reserved1, self.pad, self.crc16,
        )

    def pack(self) -> bytes:
        body = FIBER_PAIR_STRUCT.pack(*self._values()[:-1], 0)
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "FiberPairPacket":
        if len(data) != FIBER_PAIR_STRUCT.size:
            raise ValueError("FiberPairPacket size != 48")
        v = FIBER_PAIR_STRUCT.unpack(data)
        return cls(
            magic=v[0], version=v[1], payload_id=v[2], drone_id=v[3],
            state=v[4], flags=v[5], seq=v[6], timestamp_ms=v[7],
            challenge=v[8], response=v[9], firmware_version=v[10],
            battery_mv=v[11], reserved0=v[12], reserved1=v[13],
            pad=v[14], crc16=v[15],
        )

    def valid(self) -> bool:
        body = FIBER_PAIR_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_FIBER_PAIR
            and self.version == SWARM_VERSION
            and SWARM_FIBER_PAIR_STATE_HELLO <= self.state <= SWARM_FIBER_PAIR_STATE_LOST
            and self.payload_id != 0
            and self.crc16 == crc16_ccitt(body[:-2])
        )


@dataclass
class FiberTrackPacket:
    magic: int = SWARM_MAGIC_FIBER_TRACK
    version: int = SWARM_VERSION
    payload_id: int = 0
    drone_id: int = 0
    state: int = SWARM_FIBER_TRACK_STATE_SEARCH
    flags: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    confidence: int = 0
    fiber_kind: int = SWARM_FIBER_KIND_UNKNOWN
    line_x_cm: int = 0
    line_y_cm: int = 0
    angle_mdeg: int = 0
    tension_milli: int = 0
    ir_power_db_x10: int = -1000
    range_mm: int = 0
    bearing_mdeg: int = 0
    reserved: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.payload_id, self.drone_id,
            self.state, self.flags, self.seq, self.timestamp_ms,
            self.confidence, self.fiber_kind,
            self.line_x_cm, self.line_y_cm, self.angle_mdeg,
            self.tension_milli, self.ir_power_db_x10,
            self.range_mm, self.bearing_mdeg, self.reserved, self.crc16,
        )

    def pack(self) -> bytes:
        body = FIBER_TRACK_STRUCT.pack(*self._values()[:-1], 0)
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "FiberTrackPacket":
        if len(data) != FIBER_TRACK_STRUCT.size:
            raise ValueError("FiberTrackPacket size != 34")
        v = FIBER_TRACK_STRUCT.unpack(data)
        return cls(
            magic=v[0], version=v[1], payload_id=v[2], drone_id=v[3],
            state=v[4], flags=v[5], seq=v[6], timestamp_ms=v[7],
            confidence=v[8], fiber_kind=v[9], line_x_cm=v[10],
            line_y_cm=v[11], angle_mdeg=v[12], tension_milli=v[13],
            ir_power_db_x10=v[14], range_mm=v[15],
            bearing_mdeg=v[16], reserved=v[17], crc16=v[18],
        )

    def valid(self) -> bool:
        body = FIBER_TRACK_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_FIBER_TRACK
            and self.version == SWARM_VERSION
            and SWARM_FIBER_TRACK_STATE_SEARCH <= self.state <= SWARM_FIBER_TRACK_STATE_LOST
            and 0 <= self.confidence <= 100
            and self.fiber_kind <= SWARM_FIBER_KIND_COATED
            and self.range_mm <= 10000
            and -180000 <= self.bearing_mdeg <= 180000
            and self.crc16 == crc16_ccitt(body[:-2])
        )


@dataclass
class AcousticStatusPacket:
    magic: int = SWARM_MAGIC_ACOUSTIC_STATUS
    version: int = SWARM_VERSION
    drone_id: int = 0
    pattern: int = 0
    flags: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    duration_ms: int = 0
    tone_hz: int = 0
    confidence: int = 0
    reserved0: int = 0
    reserved1: int = 0
    crc16: int = 0

    def pack(self) -> bytes:
        vals = (
            self.magic, self.version, self.drone_id, self.pattern,
            self.flags, self.seq, self.timestamp_ms, self.duration_ms,
            self.tone_hz, self.confidence, self.reserved0,
            self.reserved1, self.crc16,
        )
        body = ACOUSTIC_STATUS_STRUCT.pack(*vals[:-1], 0)
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)


@dataclass
class AcousticEchoPacket:
    magic: int = SWARM_MAGIC_ACOUSTIC_ECHO
    version: int = SWARM_VERSION
    drone_id: int = 0
    receiver_id: int = 0
    flags: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    ping_timestamp_ms: int = 0
    delay_us: int = 0
    range_mm: int = 0
    confidence: int = 0
    snr_db: int = 0
    crc16: int = 0

    def pack(self) -> bytes:
        vals = (
            self.magic, self.version, self.drone_id, self.receiver_id,
            self.flags, self.seq, self.timestamp_ms,
            self.ping_timestamp_ms, self.delay_us, self.range_mm,
            self.confidence, self.snr_db,
        )
        body = ACOUSTIC_ECHO_STRUCT.pack(*vals, 0)
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)


# ---------------------------------------------------------------------------
# AssessmentPacket (34 bytes, CAM -> server target selectivity / ASSESS)
# ---------------------------------------------------------------------------

@dataclass
class AssessmentPacket:
    magic: int = SWARM_MAGIC_ASSESS
    version: int = SWARM_VERSION
    drone_id: int = 0
    state: int = SWARM_ASSESS_STATE_UNKNOWN
    target_type: int = TARGET_TYPE_HSV_COLOR
    flags: int = SWARM_ASSESS_FLAG_VALID
    confidence: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    err_x_milli: int = 0
    err_y_milli: int = 0
    dist_mm: int = 0
    bbox_x: int = 0
    bbox_y: int = 0
    bbox_w: int = 0
    bbox_h: int = 0
    reserved0: int = 0
    reserved1: int = 0
    crc16: int = 0

    def _values(self) -> tuple:
        return (
            self.magic, self.version, self.drone_id, self.state,
            self.target_type, self.flags, self.confidence, self.seq,
            self.timestamp_ms, self.err_x_milli, self.err_y_milli,
            self.dist_mm, self.bbox_x, self.bbox_y, self.bbox_w, self.bbox_h,
            self.reserved0, self.reserved1, self.crc16,
        )

    def pack(self) -> bytes:
        body = ASSESS_STRUCT.pack(*self._values())
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "AssessmentPacket":
        if len(data) != ASSESS_STRUCT.size:
            raise ValueError("AssessmentPacket size != 34")
        return cls(*ASSESS_STRUCT.unpack(data))

    def valid(self) -> bool:
        body = ASSESS_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_ASSESS
            and self.version == SWARM_VERSION
            and self.crc16 == crc16_ccitt(body[:-2])
        )

    @property
    def non_threat(self) -> bool:
        return assess_is_non_threat(self.state)


# ---------------------------------------------------------------------------
# SwarmIrFrame (60 bytes, IR fallback: beacon/mission payload + optional HMAC)
# ---------------------------------------------------------------------------

@dataclass
class SwarmIrFrame:
    magic: int = SWARM_MAGIC_IR_FRAME
    version: int = SWARM_VERSION
    frame_type: int = SWARM_IR_TYPE_BEACON
    src_id: int = 0
    seq: int = 0
    payload_len: int = 0
    payload: bytes = b""
    crc16: int = 0

    def _values(self) -> tuple:
        padded = self.payload[:SWARM_IR_PAYLOAD_MAX]
        padded = padded + bytes(SWARM_IR_PAYLOAD_MAX - len(padded))
        return (
            self.magic, self.version, self.frame_type, self.src_id, self.seq,
            self.payload_len, padded, self.crc16,
        )

    def pack(self) -> bytes:
        payload = self.payload[:SWARM_IR_PAYLOAD_MAX]
        self.payload_len = len(payload)
        padded = payload + bytes(SWARM_IR_PAYLOAD_MAX - len(payload))
        body = IR_FRAME_STRUCT.pack(
            self.magic, self.version, self.frame_type, self.src_id, self.seq,
            self.payload_len, padded, 0,
        )
        crc = crc16_ccitt(body[:-2])
        return body[:-2] + struct.pack("<H", crc)

    @classmethod
    def unpack(cls, data: bytes) -> "SwarmIrFrame":
        if len(data) != IR_FRAME_STRUCT.size:
            raise ValueError("SwarmIrFrame size != 60")
        v = IR_FRAME_STRUCT.unpack(data)
        return cls(
            magic=v[0], version=v[1], frame_type=v[2], src_id=v[3],
            seq=v[4], payload_len=v[5], payload=v[6][:v[5]], crc16=v[7],
        )

    def valid(self) -> bool:
        body = IR_FRAME_STRUCT.pack(*self._values())
        return (
            self.magic == SWARM_MAGIC_IR_FRAME
            and self.version == SWARM_VERSION
            and self.payload_len <= SWARM_IR_PAYLOAD_MAX
            and len(self.payload) == self.payload_len
            and self.crc16 == crc16_ccitt(body[:-2])
        )


# ---------------------------------------------------------------------------
# SwarmRelayPacket
# ---------------------------------------------------------------------------

def pack_relay(
    kind: int,
    origin_id: int,
    msg_id: int,
    payload: bytes,
    *,
    relay_id: int = 0,
    ttl: int = SWARM_RELAY_DEFAULT_TTL,
    hops: int = 0,
    timestamp_ms: int = 0,
) -> bytes:
    if len(payload) > SWARM_RELAY_PAYLOAD_MAX:
        raise ValueError("relay payload too large")
    prefix = RELAY_HEADER_STRUCT.pack(
        SWARM_MAGIC_RELAY, SWARM_VERSION, kind, origin_id, relay_id,
        msg_id, ttl, hops, len(payload), timestamp_ms,
    )
    payload_padded = payload + bytes(SWARM_RELAY_PAYLOAD_MAX - len(payload))
    crc = relay_crc16(prefix, payload)
    return prefix + payload_padded + struct.pack("<H", crc)


def unpack_relay(data: bytes) -> dict:
    if len(data) != RELAY_STRUCT.size:
        raise ValueError("SwarmRelayPacket size != 106")
    v = RELAY_STRUCT.unpack(data)
    magic, version, kind, origin_id, relay_id, msg_id, ttl, hops, payload_len, ts, payload, crc = v
    prefix = RELAY_HEADER_STRUCT.pack(
        magic, version, kind, origin_id, relay_id, msg_id, ttl, hops,
        payload_len, ts,
    )
    if magic != SWARM_MAGIC_RELAY or version != SWARM_VERSION:
        raise ValueError("bad relay header")
    if payload_len > SWARM_RELAY_PAYLOAD_MAX:
        raise ValueError("bad relay payload_len")
    payload = payload[:payload_len]
    if crc != relay_crc16(prefix, payload):
        raise ValueError("bad relay CRC")
    return {
        "magic": magic, "version": version, "kind": kind,
        "origin_id": origin_id, "relay_id": relay_id, "msg_id": msg_id,
        "ttl": ttl, "hops": hops, "payload_len": payload_len,
        "timestamp_ms": ts, "payload": payload, "crc16": crc,
    }


# ---------------------------------------------------------------------------
# UART frame codec: 0xAA 0x55 | type | len(2 LE) | payload | crc16(2 LE)
# ---------------------------------------------------------------------------

def pack_uart_frame(packet_type: int, payload: bytes) -> bytes:
    if len(payload) > SWARM_UART_MAX_PAYLOAD:
        raise ValueError("UART payload too large")
    header = struct.pack("<BH", packet_type, len(payload))
    crc = crc16_ccitt(header)
    if payload:
        crc = crc16_ccitt(payload, crc)
    return bytes((SWARM_UART_SYNC0, SWARM_UART_SYNC1)) + header + payload + struct.pack("<H", crc)


class UartFrameParser:
    """Byte-wise state machine mirroring the FC/CAM parser."""

    _SYNC0, _SYNC1, _TYPE, _LEN0, _LEN1, _PAYLOAD, _CRC0, _CRC1 = range(8)

    def __init__(self) -> None:
        self._state = self._SYNC0
        self._type = 0
        self._len = 0
        self._len_lo = 0
        self._buf = bytearray()
        self._crc_lo = 0
        self.errors = 0

    def reset(self) -> None:
        self._state = self._SYNC0
        self._buf.clear()

    def feed(self, byte: int) -> Optional[Tuple[int, bytes]]:
        if self._state == self._SYNC0:
            if byte == SWARM_UART_SYNC0:
                self._state = self._SYNC1
            return None
        if self._state == self._SYNC1:
            if byte == SWARM_UART_SYNC1:
                self._state = self._TYPE
            elif byte == SWARM_UART_SYNC0:
                self._state = self._SYNC1
            else:
                self._state = self._SYNC0
            return None
        if self._state == self._TYPE:
            self._type = byte
            self._state = self._LEN0
            return None
        if self._state == self._LEN0:
            self._len_lo = byte
            self._state = self._LEN1
            return None
        if self._state == self._LEN1:
            self._len = self._len_lo | (byte << 8)
            if self._len > SWARM_UART_MAX_PAYLOAD:
                self.errors += 1
                self._state = self._SYNC0
                return None
            self._buf.clear()
            self._state = self._PAYLOAD if self._len else self._CRC0
            return None
        if self._state == self._PAYLOAD:
            self._buf.append(byte)
            if len(self._buf) == self._len:
                self._state = self._CRC0
            return None
        if self._state == self._CRC0:
            self._crc_lo = byte
            self._state = self._CRC1
            return None
        # _CRC1
        crc_rx = self._crc_lo | (byte << 8)
        header = struct.pack("<BHH", self._type, self._len, 0)[:3]
        crc = crc16_ccitt(header)
        if self._len:
            crc = crc16_ccitt(bytes(self._buf), crc)
        self._state = self._SYNC0
        if crc == crc_rx:
            return self._type, bytes(self._buf)
        self.errors += 1
        return None


# ---------------------------------------------------------------------------
# Message authentication (HMAC-SHA256, truncated to SWARM_AUTH_TAG_LEN)
# ---------------------------------------------------------------------------

def compute_auth_tag(key: bytes, packet: bytes) -> bytes:
    """Return the truncated HMAC-SHA256 tag for ``packet``."""
    return hmac.new(key, packet, hashlib.sha256).digest()[:SWARM_AUTH_TAG_LEN]


def verify_auth_tag(key: bytes, packet: bytes, tag: bytes) -> bool:
    """Constant-time verification of an authentication tag."""
    if len(tag) != SWARM_AUTH_TAG_LEN:
        return False
    return hmac.compare_digest(compute_auth_tag(key, packet), tag)


# ---------------------------------------------------------------------------
# SITL scenario feed: opponent positions for the command-centre map
# <magic:4> <version:1> <count:1> then count * <x_cm:i16> <y_cm:i16>
# <flags:u8> <mannequin_id:u8>; coordinates are relative to the launch centre.
# ---------------------------------------------------------------------------

def _clamp_i16(value: int) -> int:
    return max(-32768, min(32767, int(value)))


def pack_sim_opponents(opponents: Iterable[Tuple[int, float, float, int]]) -> bytes:
    items = list(opponents)[:SWARM_SIM_OPPONENTS_MAX]
    out = bytearray(struct.pack("<IBB", SWARM_MAGIC_SIM_OPPONENTS,
                                SWARM_VERSION, len(items)))
    for mannequin_id, x_m, y_m, flags in items:
        out += struct.pack(
            "<hhBB",
            _clamp_i16(int(round(float(x_m) * 100.0))),
            _clamp_i16(int(round(float(y_m) * 100.0))),
            int(flags) & 0xFF,
            int(mannequin_id) & 0xFF,
        )
    return bytes(out)


def unpack_sim_opponents(data: bytes) -> List[dict]:
    if len(data) < 6:
        raise ValueError("sim opponents packet too short")
    magic, version, count = struct.unpack_from("<IBB", data, 0)
    if magic != SWARM_MAGIC_SIM_OPPONENTS or version != SWARM_VERSION:
        raise ValueError("bad sim opponents header")
    if count > SWARM_SIM_OPPONENTS_MAX or len(data) != 6 + count * 6:
        raise ValueError("bad sim opponents size")
    out: List[dict] = []
    offset = 6
    for _ in range(count):
        x_cm, y_cm, flags, mannequin_id = struct.unpack_from("<hhBB", data, offset)
        offset += 6
        out.append({
            "id": int(mannequin_id),
            "x": x_cm / 100.0,
            "y": y_cm / 100.0,
            "flags": int(flags),
        })
    return out
