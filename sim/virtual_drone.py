"""Digital twin of a 3.5" cinewhoop micro-UAV for the PyBullet simulator.

Implements:
* rigid-body flight in PyBullet (420 g, ducted frame, aerodynamic drag,
  motor spin-up inertia, elastic wall bounces, battery discharge);
* 5x VL53L1X rangefinders via ``pybullet.rayTestBatch`` with Gaussian noise;
* OV2640 FPV rendering through ``pybullet.getCameraImage``;
* full emulation of ``firmware/fc`` (PID rate/angle mixer, virtual bumper,
  arming sequence, 200 ms server-loss timeout, autonomous swarm fallback,
  failsafe / emergency landing) and ``firmware/cam`` (JPEG camera
  policy, onboard HSV target detector, local guidance);
* ESP-NOW neighbour avoidance, shared target vectors and multi-hop relay are
  driven by :class:`swarm_radio.SwarmRadio`.
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

import pybullet as p

from frame_model import BASE_MASS_KG, FRAME, frame_inertia_diagonal
from policy_runtime import (
    combat_weights_in_trust_region,
    policy_apply,
    policy_features,
)
from weather import CALM, WeatherState

_SHARED = Path(__file__).resolve().parent.parent / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from protocol import (
    BEACON_FLAG_AUTONOMOUS,
    BEACON_FLAG_DEAD_HAND,
    BEACON_FLAG_EMERGENCY_LAND,
    BEACON_FLAG_IR_LINK,
    BEACON_FLAG_RELAY_CHAIN,
    BEACON_FLAG_SERVER_LINK_OK,
    BEACON_FLAG_TARGET_FOUND,
    CAM_FRAME_SIZE_QVGA,
    CAM_FRAME_SIZE_VGA,
    CTRL_FLAG_ANGLE_MODE,
    CTRL_FLAG_ARM,
    CTRL_FLAG_ALT_HOLD,
    CTRL_FLAG_ESTOP,
    CTRL_FLAG_LOCAL_GUIDE,
    CTRL_FLAG_RADAR_INTERCEPT,
    CamConfigPacket,
    CamStatusPacket,
    ControlPacket,
    MissionLeasePacket,
    MissionTargetPacket,
    RadarInterceptPacket,
    SWARM_RADAR_INTERCEPT_FLAG_ENGAGE,
    SWARM_RADAR_INTERCEPT_FLAG_VALID,
    SWARM_ROLE_AUTONOMOUS_PATROL,
    SWARM_ROLE_AUTONOMOUS_RTB,
    SWARM_ROLE_AUTONOMOUS_SEARCH,
    SWARM_ROLE_AUTONOMOUS_TRACK,
    SWARM_ROLE_RETURN,
    SWARM_ROLE_SEARCH,
    SWARM_ROLE_TRACK,
    SWARM_STATE_ARMED,
    SWARM_STATE_AUTONOMOUS_SWARM,
    SWARM_STATE_CHARGING,
    SWARM_STATE_DISARMED,
    SWARM_STATE_EMERGENCY_LAND,
    SWARM_STATE_ERROR,
    SWARM_STATE_FS_DESCEND,
    SWARM_STATE_RETURN_TO_CHARGE,
    SWARM_STATE_FS_DISARM,
    SWARM_STATE_SERVER_GUIDED,
    SWARM_TARGET_NONE,
    SWARM_TOF_COUNT,
    SWARM_TOF_DOWN,
    SWARM_TOF_FRONT,
    SWARM_TOF_LEFT,
    SWARM_BATTERY_POLICY_LAST_PASS,
    SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
    SWARM_TOF_NONE,
    SWARM_TOF_REAR,
    SWARM_TOF_RIGHT,
    TARGET_CFG_FLAG_ENABLED,
    TARGET_TYPE_CNN_FLAG,
    TARGET_TYPE_HSV_COLOR,
    TELEM_FLAG_AUTONOMOUS,
    TELEM_FLAG_EMERGENCY,
    TELEM_FLAG_FAILSAFE,
    TELEM_FLAG_FLOW_OK,
    TELEM_FLAG_IMU_OK,
    TELEM_FLAG_LINK_OK,
    TELEM_FLAG_TARGET_FOUND,
    TELEM_FLAG_TOF_OK,
    TelemetryPacket,
    VIDEO_FLAG_KEYFRAME,
)

# ---------------------------------------------------------------- constants
MOTOR_COUNT = 4
MOTOR_IDLE = 50
MOTOR_MAX = 1000
MAX_ANGLE_SETPOINT_DEG = 45.0
MAX_RATE_SETPOINT_DPS = 250.0
# One-way ramming attack: the final straight leg may tilt to 60 deg at full
# throttle.  60 deg is the level-flight ceiling for T/W = 2
# (T_max * cos(60 deg) = mg); steeper tilts sink and lose aiming stability.
ATTACK_SPRINT_ANGLE_DEG = 60.0
# Combat damage / degraded-sensor model for enemy special forces.
DRONE_HULL_HP = 250.0
GUN_HIT_DAMAGE = 34.0
FLASH_DURATION_S = 2.8
FLASH_COUNTERMEASURE_FACTOR = 0.45
FLASH_COUNTERMEASURE_COOLDOWN_S = 7.0
SMOKE_DURATION_S = 6.0
COLLISION_RECOVER_S = 0.35
EM_DETECTION_RANGE_M = 11.0
# Special pyrotechnic payload ("firecracker"): the toss attack pulls a fast
# pitch loop and releases the load on the way up so the loop flings it
# forward/up onto the target.
PAYLOAD_MASS = 0.06
PAYLOAD_RADIUS = 0.035
PAYLOAD_HEIGHT = 0.14
PAYLOAD_MOUNT_Z = -0.085
PAYLOAD_LOOP_RATE_DPS = 700.0
PAYLOAD_LOOP_TIMEOUT_S = 1.6
PAYLOAD_LOOP_RELEASE_DELAY_S = 0.22
PAYLOAD_LOOP_THROTTLE = 700.0
PAYLOAD_LOOP_INVERTED_THROTTLE = 120.0
PAYLOAD_APPROACH_TILT_DEG = 30.0
PAYLOAD_APPROACH_ALT_MM = 1300.0
# Fire suppression counter-attack: when the swarm is shot at, the targeted
# drones dive below the line of fire (bidirectional reverse thrust + braking
# before the floor) and the swarm splits into a low ram/pyro team and a high
# aerobatic team that passes overhead and descends from the rear.
EVASION_DURATION_S = 2.4
COUNTER_ALERT_HOLD_S = 3.0
COUNTER_DIRECT_HOLD_S = 1.1
COUNTER_DIVE_ALT_MM = 300.0
COUNTER_DIVE_CLEARANCE_MM = 190.0
COUNTER_DIVE_MAX_MPS = 3.6
COUNTER_LOW_ALT_MM = 300.0
COUNTER_LOW_POP_DIST_M = 2.2
COUNTER_LOW_SPEED_MPS = 2.2
COUNTER_HIGH_SPEED_MPS = 2.5
COUNTER_HIGH_OVERFLY_ALT_M = 2.0
COUNTER_CEILING_STANDOFF_M = 0.25
COUNTER_MAX_RATE_DPS = 480.0
COUNTER_HIGH_USABLE_CEILING_M = 2.0

BUMPER_D0_MM = 450.0
BUMPER_D_MIN_MM = 30.0
BUMPER_MAX_DEG = 15.0
BUMPER_K_DEG_MM = 3375.0
BUMPER_EMERGENCY_MM = 150.0
BUMPER_FLOOR_GUARD_MM = 100.0
FLOOR_GUARD_THROTTLE = 450.0

SERVER_LOSS_AUTONOMY_MS = 200.0
FULL_LOSS_EMERGENCY_MS = 2000.0
# "Dead hand": mothership link considered lost for the sortie; the swarm
# keeps fighting autonomously on onboard/ESP-NOW intelligence.
DEAD_HAND_MS = 1000.0
ARM_PACKETS_REQUIRED = 10
BATTERY_CRITICAL_MV = 6000
BATTERY_RETURN_MV = 7250        # default low-battery return-to-charge threshold
BATTERY_FULL_MV = 8400          # 2S LiPo
BATTERY_CAPACITY_MAH = 850.0
# Dock pad / charging (mirrors firmware/fc/src/dock_nav.h).
DOCK_PAD_RADIUS_M = 0.35
DOCK_LANDED_DOWN_MM = 80
DOCK_DESCEND_RATE = 180.0       # motor units / s (same as FC)
DOCK_HOMING_TIMEOUT_S = 30.0
DOCK_LAND_TIMEOUT_S = 4.0
DOCK_CHARGE_CURRENT_MA = 1200.0  # default 1C charge current
DOCK_UNDOCK_HYSTERESIS_MV = 400  # re-arm only after pack recovers above return threshold

# VL53L1X in Short Distance mode (firmware/fc/src/tof_array.cpp) reaches ~1.3 m.
TOF_MAX_RANGE_M = 1.3
TOF_NOISE_SIGMA_MM = 6.0
TOF_UPDATE_PERIOD_S = 0.02      # VL53L1X timing budget 20 ms
CAMERA_TILT_DEG = 15.0
CAMERA_VFOV_DEG = 52.0

# Autonomous navigation (mirrors firmware/fc/src/autonomous_nav.h)
NAV_FRONT_SLOW_MM = 700.0
NAV_FRONT_TURN_MM = 450.0
NAV_SIDE_WALL_MM = 450.0
NAV_CENTER_GAIN_DEG_MM = 0.02
NAV_CENTER_MAX_ROLL_DEG = 12.0
NAV_FORWARD_TILT_DEG = 8.0
NAV_TURN_RATE_DPS = 60.0
NAV_TURN_ANGLE_DEG = 75.0
NAV_TURN_TIMEOUT_MS = 1400.0
NAV_HOVER_THROTTLE = 500.0
NAV_ALT_KP = 0.5
NAV_THROTTLE_MIN = 280.0
NAV_THROTTLE_MAX = 820.0
NAV_DEFAULT_ALTITUDE_MM = 400.0


# --------------------------------------------------------------- math utils
def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _wrap_deg(a: float) -> float:
    a = math.fmod(a + 180.0, 360.0)
    if a < 0.0:
        a += 360.0
    return a - 180.0


def qrot(q: Sequence[float], v: Sequence[float]) -> Tuple[float, float, float]:
    """Rotate vector v by quaternion q (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def qconj(q: Sequence[float]) -> Tuple[float, float, float, float]:
    return (-q[0], -q[1], -q[2], q[3])


def qmul(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def q_rotvec(q: Sequence[float]) -> Tuple[float, float, float]:
    """Shortest-angle rotation vector (axis * angle) of quaternion (x,y,z,w)."""
    x, y, z, w = q
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-9:
        return (0.0, 0.0, 0.0)
    k = 2.0 * math.atan2(n, w) / n
    return (x * k, y * k, z * k)


def quat_from_basis(x: Sequence[float], y: Sequence[float],
                    z: Sequence[float]) -> Tuple[float, float, float, float]:
    """Quaternion (x,y,z,w) from orthonormal body axes in world coords."""
    m00, m10, m20 = x[0], x[1], x[2]
    m01, m11, m21 = y[0], y[1], y[2]
    m02, m12, m22 = z[0], z[1], z[2]
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (m21 - m12) * s
        qy = (m02 - m20) * s
        qz = (m10 - m01) * s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22))
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22))
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11))
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    return (qx / n, qy / n, qz / n, qw / n)


def _default_mission_target() -> MissionTargetPacket:
    return MissionTargetPacket(
        drone_id=0,
        target_type=TARGET_TYPE_HSV_COLOR,
        flags=TARGET_CFG_FLAG_ENABLED,
        h_min=0, h_max=15, s_min=120, s_max=255, v_min=80, v_max=255,
        min_area_px=80, max_area_px=30720,
        target_width_mm=100, target_height_mm=100, min_confidence=35,
    )


# ---------------------------------------------------- white-flag vision (CV+ML)
WHITE_FLAG_CROP = 16
_WHITE_FLAG_MODEL: Optional[dict] = None


def white_flag_candidates(frame_bgr) -> List[Tuple[int, int, int, int, float, float]]:
    """HSV achromatic blob candidates: (x, y, w, h, area, heuristic_conf)."""
    if cv2 is None or frame_bgr is None:
        return []
    h, w = frame_bgr.shape[:2]
    half_w, half_h = max(8, w // 2), max(8, h // 2)
    small = cv2.resize(frame_bgr, (half_w, half_h),
                       interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # White cloth is achromatic; shaded faces render around V~150-230,
    # while walls/columns are blue-gray (higher saturation).
    mask = cv2.inRange(hsv, np.array([0, 0, 150], dtype=np.uint8),
                       np.array([179, 35, 255], dtype=np.uint8))
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    scale_x = float(w) / float(half_w)
    scale_y = float(h) / float(half_h)
    out: List[Tuple[int, int, int, int, float, float]] = []
    min_area = max(36.0, 0.0006 * w * h)
    max_area = 0.20 * w * h
    for cnt in contours:
        area = float(cv2.contourArea(cnt)) * scale_x * scale_y
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw <= 1 or bh <= 1:
            continue
        fx, fy = int(round(x * scale_x)), int(round(y * scale_y))
        fw, fh = max(1, int(round(bw * scale_x))), max(1, int(round(bh * scale_y)))
        aspect = float(fw) / float(max(1, fh))
        if aspect < 0.25 or aspect > 4.2:
            continue
        fill = area / float(max(1.0, fw * fh))
        if fill < 0.28:
            continue
        conf = _clamp(0.40 + 0.60 * fill, 0.0, 1.0)
        out.append((fx, fy, fw, fh, area, conf))
    return out


def white_flag_crop_features(frame_bgr, bbox: Tuple[int, int, int, int],
                             size: int = WHITE_FLAG_CROP):
    """Crop around a candidate bbox and flatten to a normalized vector."""
    if cv2 is None or frame_bgr is None:
        return None
    H, W = frame_bgr.shape[:2]
    x, y, w, h = bbox
    pad = max(2, int(0.25 * max(w, h)))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    small = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    arr = small.astype(np.float32) / 255.0
    return arr.reshape(-1)


def load_white_flag_classifier(path: Optional[str]) -> bool:
    """Load a trained MLP white-flag classifier (numpy .npz)."""
    global _WHITE_FLAG_MODEL
    if not path:
        _WHITE_FLAG_MODEL = None
        return False
    try:
        data = np.load(path)
        model = {
            "mean": data["mean"].astype(np.float64),
            "std": data["std"].astype(np.float64),
            "w1": data["w1"].astype(np.float64),
            "b1": data["b1"].astype(np.float64),
            "w2": data["w2"].astype(np.float64),
            "b2": float(data["b2"]),
            "threshold": float(data["threshold"]),
        }
        # Sanity check shapes.
        if model["w1"].shape[0] != model["mean"].shape[0]:
            raise ValueError("feature size mismatch")
        _WHITE_FLAG_MODEL = model
        return True
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[vision] cannot load white-flag model {path}: {exc}", flush=True)
        _WHITE_FLAG_MODEL = None
        return False


def white_flag_model_loaded() -> bool:
    return _WHITE_FLAG_MODEL is not None


def white_flag_model_score(features) -> float:
    m = _WHITE_FLAG_MODEL
    if m is None or features is None:
        return -1.0
    x = (np.asarray(features, dtype=np.float64) - m["mean"]) / m["std"]
    h = np.tanh(x @ m["w1"] + m["b1"])
    logit = float(h @ m["w2"] + m["b2"])
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))


# ------------------------------------------------------------------ filters
class PidController:
    """PID with conditional integration, matching firmware pid_mixer.cpp."""

    def __init__(self, kp: float, ki: float, kd: float,
                 integral_limit: float, output_limit: float) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = abs(integral_limit)
        self.output_limit = abs(output_limit)
        self.integral = 0.0
        self.prev_measurement = 0.0
        self.has_prev = False

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_measurement = 0.0
        self.has_prev = False

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        if dt <= 0.0:
            return 0.0
        error = setpoint - measurement
        derivative = (measurement - self.prev_measurement) / dt if self.has_prev else 0.0
        candidate = self.integral + error * dt
        candidate = _clamp(candidate, -self.integral_limit, self.integral_limit)
        output = self.kp * error + self.ki * candidate - self.kd * derivative
        sat_high = output >= self.output_limit and error > 0.0
        sat_low = output <= -self.output_limit and error < 0.0
        if not sat_high and not sat_low:
            self.integral = candidate
        output = self.kp * error + self.ki * self.integral - self.kd * derivative
        output = _clamp(output, -self.output_limit, self.output_limit)
        self.prev_measurement = measurement
        self.has_prev = True
        return output


class PidMixer:
    """Firmware-compatible angle->rate cascade and X-quad mixer."""

    def __init__(self) -> None:
        self.angle_roll = PidController(6.0, 0.0, 0.0, 0.0, MAX_RATE_SETPOINT_DPS)
        self.angle_pitch = PidController(6.0, 0.0, 0.0, 0.0, MAX_RATE_SETPOINT_DPS)
        self.rate_roll = PidController(1.4, 0.04, 0.006, 100.0, 400.0)
        self.rate_pitch = PidController(1.4, 0.04, 0.006, 100.0, 400.0)
        self.rate_yaw = PidController(2.0, 0.05, 0.0, 100.0, 400.0)

    def reset(self) -> None:
        for pid in (self.angle_roll, self.angle_pitch, self.rate_roll,
                    self.rate_pitch, self.rate_yaw):
            pid.reset()

    def update(self, dt: float, motors_active: bool, angle_mode: bool,
               throttle_cmd: float, roll_cmd: float, pitch_cmd: float,
               yaw_cmd: float, roll_deg: float, pitch_deg: float,
               roll_rate_dps: float, pitch_rate_dps: float,
               yaw_rate_dps: float,
               pitch_limit: float = MAX_ANGLE_SETPOINT_DEG,
               rate_limit: float = MAX_RATE_SETPOINT_DPS,
               roll_limit: float = MAX_ANGLE_SETPOINT_DEG) -> List[int]:
        if not motors_active:
            self.reset()
            return [0, 0, 0, 0]

        if angle_mode:
            roll_sp = _clamp(roll_cmd, -roll_limit, roll_limit)
            pitch_sp = _clamp(pitch_cmd, -pitch_limit, pitch_limit)
            roll_rate_sp = self.angle_roll.update(roll_sp, roll_deg, dt)
            pitch_rate_sp = self.angle_pitch.update(pitch_sp, pitch_deg, dt)
        else:
            self.angle_roll.reset()
            self.angle_pitch.reset()
            roll_rate_sp = _clamp(roll_cmd, -rate_limit, rate_limit)
            pitch_rate_sp = _clamp(pitch_cmd, -rate_limit, rate_limit)

        roll_out = self.rate_roll.update(roll_rate_sp, roll_rate_dps, dt)
        pitch_out = self.rate_pitch.update(pitch_rate_sp, pitch_rate_dps, dt)
        yaw_out = self.rate_yaw.update(
            _clamp(yaw_cmd, -MAX_RATE_SETPOINT_DPS, MAX_RATE_SETPOINT_DPS),
            yaw_rate_dps, dt)

        reverse = throttle_cmd < 0.0
        t = (_clamp(throttle_cmd, -float(MOTOR_MAX), 0.0) if reverse
             else _clamp(throttle_cmd, MOTOR_IDLE, MOTOR_MAX))
        # M1 FR CW, M2 FL CCW, M3 RR CCW, M4 RL CW.
        # In this simulator pitch + means nose-up: raise the front motors.
        m1 = t - roll_out + pitch_out - yaw_out
        m2 = t + roll_out + pitch_out + yaw_out
        m3 = t - roll_out - pitch_out + yaw_out
        m4 = t + roll_out - pitch_out - yaw_out
        out: List[int] = []
        for raw in (m1, m2, m3, m4):
            if reverse:
                v = _clamp(raw, -float(MOTOR_MAX), float(MOTOR_MAX))
            else:
                v = _clamp(raw, 0.0, float(MOTOR_MAX))
                if v < MOTOR_IDLE:
                    v = MOTOR_IDLE
            out.append(int(v + (0.5 if v >= 0.0 else -0.5)))
        return out


@dataclass
class TargetDetection:
    found: bool = False
    err_x: float = 0.0
    err_y: float = 0.0
    area_px: int = 0
    confidence: float = 0.0
    dist_mm: int = 0
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    frame_width: int = 0
    frame_height: int = 0
    timestamp: float = 0.0


@dataclass
class WhiteFlagDetection:
    found: bool = False
    err_x: float = 0.0
    err_y: float = 0.0
    area_px: int = 0
    confidence: float = 0.0
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    frame_width: int = 0
    frame_height: int = 0
    timestamp: float = 0.0


@dataclass
class CamConfigState:
    target_fps: int = 7
    jpeg_quality: int = 18
    frame_size: int = CAM_FRAME_SIZE_VGA
    drop_ratio: int = 0
    seq: int = 0
    timestamp_ms: int = 0
    last_rx: float = 0.0
    received: bool = False


@dataclass
class NavOutput:
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_rate_dps: float = 0.0
    throttle: float = NAV_HOVER_THROTTLE
    active: bool = False
    state_name: str = "STOP"


class LocalNavigator:
    """Autonomous maze exploration using only the five ToF sensors."""

    def __init__(self) -> None:
        self.rng = random.Random(2024)
        self.state = 1  # 0 STOP, 1 FORWARD, 2 TURN_LEFT, 3 TURN_RIGHT
        self.turn_start_yaw = 0.0
        self.turn_start_ms = 0.0
        self.turn_angle_deg = NAV_TURN_ANGLE_DEG
        self.last_throttle = NAV_HOVER_THROTTLE
        self._last_turn_end_ms = 0.0
        self._next_intersection_check_ms = 0.0

    def reset(self) -> None:
        self.state = 1
        self.turn_start_yaw = 0.0
        self.turn_start_ms = 0.0
        self.turn_angle_deg = NAV_TURN_ANGLE_DEG
        self._last_turn_end_ms = 0.0
        self._next_intersection_check_ms = 0.0

    def _state_name(self) -> str:
        return {0: "STOP", 1: "FORWARD", 2: "TURN_LEFT", 3: "TURN_RIGHT"}.get(self.state, "?")

    def update(self, dt: float, now_ms: float, tof_mm: Sequence[int],
               tof_fresh: bool, yaw_cw_deg: float,
               altitude_layer_mm: int = 0) -> NavOutput:
        out = NavOutput()
        if not tof_fresh:
            out.active = False
            out.throttle = self.last_throttle
            out.state_name = self._state_name()
            return out

        # Altitude hold on the downward rangefinder.
        down = tof_mm[SWARM_TOF_DOWN]
        if down != SWARM_TOF_NONE:
            target = float(altitude_layer_mm) if altitude_layer_mm > 0 else float(NAV_DEFAULT_ALTITUDE_MM)
            err = target - float(down)
            desired = _clamp(NAV_HOVER_THROTTLE + NAV_ALT_KP * err,
                             NAV_THROTTLE_MIN, NAV_THROTTLE_MAX)
            alpha = _clamp(dt * 5.0, 0.0, 1.0)
            self.last_throttle += (desired - self.last_throttle) * alpha
        out.throttle = _clamp(self.last_throttle, NAV_THROTTLE_MIN, NAV_THROTTLE_MAX)
        out.active = True
        out.state_name = self._state_name()

        front = tof_mm[SWARM_TOF_FRONT]
        left = tof_mm[SWARM_TOF_LEFT]
        right = tof_mm[SWARM_TOF_RIGHT]

        if self.state == 1:  # FORWARD
            # Corridor centering roll.
            roll = 0.0
            if left != SWARM_TOF_NONE and right != SWARM_TOF_NONE:
                roll = NAV_CENTER_GAIN_DEG_MM * (float(right) - float(left))
            elif left != SWARM_TOF_NONE and float(left) < NAV_SIDE_WALL_MM:
                roll = NAV_CENTER_GAIN_DEG_MM * (NAV_SIDE_WALL_MM - float(left))
            elif right != SWARM_TOF_NONE and float(right) < NAV_SIDE_WALL_MM:
                roll = -NAV_CENTER_GAIN_DEG_MM * (NAV_SIDE_WALL_MM - float(right))
            out.roll_deg = _clamp(roll, -NAV_CENTER_MAX_ROLL_DEG, NAV_CENTER_MAX_ROLL_DEG)
            out.yaw_rate_dps = 0.0

            if front == SWARM_TOF_NONE or float(front) < NAV_FRONT_TURN_MM:
                if left != SWARM_TOF_NONE and right != SWARM_TOF_NONE:
                    turn_left = float(left) >= float(right)
                elif left != SWARM_TOF_NONE:
                    turn_left = False
                elif right != SWARM_TOF_NONE:
                    turn_left = True
                else:
                    turn_left = False
                self.turn_angle_deg = NAV_TURN_ANGLE_DEG
                self.state = 2 if turn_left else 3
                self.turn_start_yaw = yaw_cw_deg
                self.turn_start_ms = now_ms
                out.roll_deg = 0.0
                out.pitch_deg = 0.0
                out.yaw_rate_dps = -NAV_TURN_RATE_DPS if turn_left else NAV_TURN_RATE_DPS
                out.state_name = self._state_name()
                return out

            scale = 1.0
            if float(front) < NAV_FRONT_SLOW_MM:
                scale = (float(front) - NAV_FRONT_TURN_MM) / (NAV_FRONT_SLOW_MM - NAV_FRONT_TURN_MM)
                scale = _clamp(scale, 0.0, 1.0)
            out.pitch_deg = -NAV_FORWARD_TILT_DEG * scale
            out.state_name = "FORWARD"
            return out

        # Turning in place until target angle or timeout.
        left_turn = (self.state == 2)
        out.roll_deg = 0.0
        out.pitch_deg = 0.0
        out.yaw_rate_dps = -NAV_TURN_RATE_DPS if left_turn else NAV_TURN_RATE_DPS
        delta = _wrap_deg(yaw_cw_deg - self.turn_start_yaw)
        if left_turn:
            angle_done = delta <= -self.turn_angle_deg
        else:
            angle_done = delta >= self.turn_angle_deg
        if angle_done or (now_ms - self.turn_start_ms) > NAV_TURN_TIMEOUT_MS:
            self.state = 1
            self._last_turn_end_ms = now_ms
            out.yaw_rate_dps = 0.0
        out.state_name = self._state_name()
        return out


class VirtualDrone:
    def __init__(self, drone_id: int, client: int, start_pos: Sequence[float],
                 *,
                 mass: float = BASE_MASS_KG,
                 max_total_thrust: Optional[float] = None,
                 weather: Optional[WeatherState] = None,
                 strict_failsafe: bool = False,
                 random_seed: Optional[int] = None) -> None:
        self.drone_id = drone_id
        self.client = client
        self.mass = float(mass)
        self.base_mass = float(BASE_MASS_KG)
        # Real propulsion is fixed; extra payload changes T/W, not max thrust.
        if max_total_thrust is None:
            max_total_thrust = 2.0 * self.base_mass * 9.81
        self.max_total_thrust = float(max_total_thrust)
        self.hover_total_thrust = self.mass * 9.81
        self.weather: WeatherState = weather if weather is not None else CALM
        self.strict_failsafe = strict_failsafe
        self.rng = random.Random(random_seed if random_seed is not None else drone_id * 977)

        # Geometry taken from the uploaded 180 mm STL frame (frame_model.py).
        self.motor_offset_x = FRAME.motor_offset_x_m
        self.motor_offset_y = FRAME.motor_offset_y_m
        self.motor_offset = 0.5 * (self.motor_offset_x + self.motor_offset_y)
        self.duct_radius = FRAME.duct_radius_m
        self.duct_height = FRAME.duct_height_m
        self.arm_length = self.motor_offset_y
        self.arm_roll = self.motor_offset_y
        self.arm_pitch = self.motor_offset_x
        self.yaw_arm = 0.020
        self.drag_quad = 0.058
        self.policy_guidance_fn = None
        self.angle_limit_deg = MAX_ANGLE_SETPOINT_DEG

        self.start_pos = (float(start_pos[0]), float(start_pos[1]), float(start_pos[2]))
        self.body_id = self._create_body()
        self.home_pos = self.start_pos

        # Flight state (firmware/fc emulation).
        self.state = SWARM_STATE_DISARMED
        self.server_ctrl = ControlPacket()
        self.have_server = False
        self.last_server_time = 0.0
        self.last_control_server_ts_ms = 0
        self.last_control_latency_ms = 0.0
        self.arm_count = 0
        self.await_arm_release = False
        self.active_throttle = float(MOTOR_IDLE)
        self.emerg_throttle = float(MOTOR_IDLE)
        self.emerg_start = 0.0
        self.state_enter_time = 0.0
        self.target_found_flag = False
        self.local_guidance = False
        self.last_swarm_rx_time = 0.0
        self.altitude_layer_mm = 350 + (drone_id % 3) * 150
        self.relay_chain_active = False
        self.ir_fallback_active = False

        self.mixer = PidMixer()
        self.nav = LocalNavigator()
        self.motors_actual = [0.0, 0.0, 0.0, 0.0]
        self.last_accel_g = (0.0, 0.0, 1.0)

        # Sensors and mission.
        self.tof_mm: Tuple[int, int, int, int, int] = (SWARM_TOF_NONE,) * SWARM_TOF_COUNT
        self.last_tof_time = -1e9
        self.ray_visuals: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], bool]] = []
        self.detection = TargetDetection()
        self.mission = _default_mission_target()
        self.mission_last_rx = 0.0
        self.radar_intercept: Optional[RadarInterceptPacket] = None
        self.radar_intercept_time = 0.0
        self.radar_guidance_active = False
        self.mission_lease: Optional[MissionLeasePacket] = None
        self.lease_epoch = -1
        self.lease_seq = -1
        self.cam_cfg = CamConfigState()
        self.server_tracking_config_seen = False
        self.server_tracking_time = 0.0
        self.standalone = False

        # Network payload caches for relayed packets.
        self.last_telemetry_bytes = b""
        self.last_cam_status_bytes = b""
        self.training_target: Optional[Tuple[float, float, float]] = None
        self.training_chase = False
        self.training_assess = False
        self.training_sprint = False
        # CQB tactics overlays: aim-while-moving, full-speed sweep and tag.
        self.training_face: Optional[Tuple[float, float]] = None
        self.cqb_speed_mps: Optional[float] = None
        self.cqb_tactic = ""
        # Special pyrotechnic payload (installed via --payload pyro).
        self.payload_installed = False
        self.payload_body_id = -1
        self.payload_constraint_id = -1
        self.payload_released = False
        self.payload_detonated = False
        self.payload_release_time = -1e9
        self.payload_run = False
        self.payload_loop_active = False
        self.payload_loop_start = 0.0
        self.payload_loop_angle = 0.0
        # Base loadout: payload kind is None/'coilgun'/'pyro'/'taser'.
        self.payload_kind = None
        self.taser_installed = False
        self.taser_charges = 0
        self.taser_charges_max = 15
        self.kamikaze_mode = False
        self.base_return = False
        self.training_land = False
        # Fire-suppression counter-attack state ("fight, not flight").
        self.evading_until = -1e9
        self.evasion_start = -1e9
        self.evasion_source: Optional[Tuple[float, float]] = None
        self.evasion_events = 0
        self.under_fire_until = -1e9
        self.counter_team: Optional[str] = None
        self.counter_phase: str = "idle"
        self.counter_target_id: Optional[int] = None
        self.counter_target_xy: Optional[Tuple[float, float]] = None
        self.counter_rear_xy: Optional[Tuple[float, float]] = None
        self.counter_ceiling_z: Optional[float] = None
        self.counter_high_alt_m: float = COUNTER_HIGH_OVERFLY_ALT_M
        self._counter_rate_mode: bool = False
        self._counter_rate_cmds: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._counter_release_pending: bool = False
        self._now = 0.0
        self._smoke_frame = 0
        self._smoke_rng = np.random.RandomState(
            (int(drone_id) * 1009) % (2 ** 31 - 1))
        self.policy_weights = None       # learned linear defense policy (3 x 10)
        self.white_flag = WhiteFlagDetection()
        self.dead_hand = False
        self.dead_hand_since = 0.0
        self.battery_policy = SWARM_BATTERY_POLICY_RETURN_TO_CHARGE
        self.charging = False
        self.autonomous_role = SWARM_ROLE_AUTONOMOUS_SEARCH
        # Mixed-role swarm: 'ram', 'pyro', 'scout', 'shock' or 'emag'.
        self.swarm_role = "ram"
        # PVO is a swarm function/mode, not a separate airframe type.
        self.pvo_mode = False
        # Hybrid electromagnetic accelerator launcher (15 shots, then RTB).
        self.emag_launcher_installed = False
        self.emag_magazine = 15
        self.emag_ammo = 0
        self.emag_shots_fired = 0
        self.emag_cooldown_until = -1e9
        self.emag_recharging = False
        self.emag_recharge_until = -1.0
        self.cam_fps_override = None
        # Combat damage and degraded-sensor fallback.
        self.shot_down = False
        self.hull_hp = DRONE_HULL_HP
        self.damage_events = 0
        self.last_damage_time = -1e9
        self.failed_motors = set()
        self.com_offset_x_m = 0.0
        self.com_offset_y_m = 0.0
        self.damaged_flight = False
        self.failed_motors = set()
        self.com_offset_x_m = 0.0
        self.com_offset_y_m = 0.0
        self.damaged_flight = False
        self.optics_blind_until = -1e9
        self.smoke_until = -1e9
        self.sensor_failures = 0
        self.backup_sensor_mode = False
        self.collision_recover_until = -1e9
        self.training_intercept = False
        self.shock_cooldown_until = -1e9
        self.flash_countermeasures = 0
        self.flash_protection_ready_at = -1e9
        self.flash_countermeasure_until = -1e9
        self.blast_events = 0
        self.em_sensor_enabled = True
        self.em_detections = 0

        # Metrics.
        self.wall_touches = 0
        self._touching_wall = False
        self._last_wall_touch_time = -1e9
        self.touching_wall = False
        self.frames_sent = 0
        self.last_control_rx_time = 0.0

        # Pose cache filled by _read_pose().
        self.position = (0.0, 0.0, 0.0)
        self.orientation = (0.0, 0.0, 0.0, 1.0)
        self.velocity = (0.0, 0.0, 0.0)
        self.angular_velocity = (0.0, 0.0, 0.0)
        self.roll_deg = 0.0
        self.pitch_deg = 0.0
        self.yaw_cw_deg = 0.0
        self.forward = (1.0, 0.0, 0.0)
        self.left = (0.0, 1.0, 0.0)
        self.up = (0.0, 0.0, 1.0)
        self.roll_rate_dps = 0.0
        self.pitch_rate_dps = 0.0
        self.yaw_rate_dps = 0.0
        self.body_velocity = (0.0, 0.0, 0.0)
        self.last_wind = (0.0, 0.0, 0.0)

        # Battery (2S LiPo).
        self.battery_full_mv = BATTERY_FULL_MV
        self.battery_capacity_mah = BATTERY_CAPACITY_MAH
        self.battery_used_mah = 0.0
        self.battery_mv = BATTERY_FULL_MV
        self.charge_current_ma = 0.0
        self.charge_voltage_mv = BATTERY_FULL_MV
        self.dock_charge_current_ma = DOCK_CHARGE_CURRENT_MA

        # Charge dock pad (defaults to the launch/home position).
        self.dock_pos = self.home_pos
        self.dock_available = True
        self.dock_pad_radius_m = DOCK_PAD_RADIUS_M
        self.dock_phase = "IDLE"
        self.dock_landed = False
        self.dock_on_pad = False
        self.dock_homing_start = 0.0
        self.dock_descend_start = -1e9
        self.dock_homing_timeout_s = DOCK_HOMING_TIMEOUT_S
        self.dock_land_timeout_s = DOCK_LAND_TIMEOUT_S

        self.telemetry_seq = 0
        self.cam_status_seq = 0

        self._read_pose()
        self.update_tof(0.0)

    # ------------------------------------------------------------- body shape
    def _create_body(self) -> int:
        ox, oy = self.motor_offset_x, self.motor_offset_y
        positions = [
            (0.0, 0.0, 0.0),          # central frame box
            (ox, -oy, 0.0),           # M1 FR duct
            (ox, oy, 0.0),            # M2 FL duct
            (-ox, -oy, 0.0),          # M3 RR duct
            (-ox, oy, 0.0),           # M4 RL duct
        ]
        orientations = [(0.0, 0.0, 0.0, 1.0)] * 5
        half = FRAME.central_half_extents_m
        try:
            col = p.createCollisionShapeArray(
                shapeTypes=[p.GEOM_BOX, p.GEOM_CYLINDER, p.GEOM_CYLINDER,
                            p.GEOM_CYLINDER, p.GEOM_CYLINDER],
                radii=[0.0, self.duct_radius, self.duct_radius,
                       self.duct_radius, self.duct_radius],
                lengths=[0.0, self.duct_height, self.duct_height,
                         self.duct_height, self.duct_height],
                halfExtents=[half, (0, 0, 0), (0, 0, 0),
                             (0, 0, 0), (0, 0, 0)],
                collisionFramePositions=positions,
                collisionFrameOrientations=orientations,
                physicsClientId=self.client,
            )
            vis = p.createVisualShapeArray(
                shapeTypes=[p.GEOM_BOX, p.GEOM_CYLINDER, p.GEOM_CYLINDER,
                            p.GEOM_CYLINDER, p.GEOM_CYLINDER],
                radii=[0.0, self.duct_radius, self.duct_radius,
                       self.duct_radius, self.duct_radius],
                lengths=[0.0, self.duct_height, self.duct_height,
                         self.duct_height, self.duct_height],
                halfExtents=[half, (0, 0, 0), (0, 0, 0),
                             (0, 0, 0), (0, 0, 0)],
                rgbaColors=[
                    (0.93, 0.36, 0.07, 1.0),
                    (0.11, 0.11, 0.13, 1.0),
                    (0.11, 0.11, 0.13, 1.0),
                    (0.11, 0.11, 0.13, 1.0),
                    (0.11, 0.11, 0.13, 1.0),
                ],
                visualFramePositions=positions,
                visualFrameOrientations=orientations,
                physicsClientId=self.client,
            )
            body = p.createMultiBody(
                baseMass=self.mass,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=list(self.start_pos),
                physicsClientId=self.client,
            )
        except Exception:
            # Fallback: single protective disc + box (still duct-like bounce).
            col = p.createCollisionShape(
                p.GEOM_CYLINDER, radius=0.125, height=0.05,
                physicsClientId=self.client)
            vis = p.createVisualShape(
                p.GEOM_CYLINDER, radius=0.125, height=0.05,
                rgbaColor=(0.2, 0.6, 0.9, 1.0), physicsClientId=self.client)
            body = p.createMultiBody(
                baseMass=self.mass, baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis, basePosition=list(self.start_pos),
                physicsClientId=self.client,
            )

        try:
            p.changeDynamics(
                body, -1, restitution=0.45, lateralFriction=0.55,
                linearDamping=0.16, angularDamping=0.35,
                localInertiaDiagonal=list(frame_inertia_diagonal(self.mass)),
                physicsClientId=self.client,
            )
        except Exception:
            p.changeDynamics(
                body, -1, restitution=0.45, lateralFriction=0.55,
                linearDamping=0.16, angularDamping=0.35,
                physicsClientId=self.client,
            )
        # group 4 = drones, mask 1|2|4 = maze | mannequins | drones.
        try:
            p.setCollisionFilterGroupMask(
                body, -1, 4, 7, physicsClientId=self.client)
        except Exception:
            pass
        return body

    @property
    def alive(self) -> bool:
        """True while this airframe is still available (not shot down)."""
        return not self.shot_down

    # ---------------------------------------------------- combat damage/sensors
    def optics_available(self, now: Optional[float] = None) -> bool:
        t = self._now if now is None else float(now)
        return (not self.shot_down and t >= self.optics_blind_until and
                t >= self.smoke_until)

    def backup_sensors_active(self, now: Optional[float] = None) -> bool:
        return not self.optics_available(now) and not self.shot_down

    def electromagnetic_available(self, now: Optional[float] = None) -> bool:
        """Electromagnetic/magnetic sensing stays available without optics."""
        return bool(self.em_sensor_enabled) and not self.shot_down

    def em_detection_range(self, signature: float,
                           now: Optional[float] = None) -> float:
        if not self.electromagnetic_available(now):
            return 0.0
        return EM_DETECTION_RANGE_M * max(0.0, float(signature))

    def apply_flash(self, now: float, duration: float = FLASH_DURATION_S) -> bool:
        """Flashbang: blind optics, unless the anti-flash countermeasure fires."""
        already = not self.optics_available(now)
        dur = float(duration)
        countered = False
        if not already and now >= self.flash_protection_ready_at:
            dur *= FLASH_COUNTERMEASURE_FACTOR
            self.flash_protection_ready_at = (
                float(now) + FLASH_COUNTERMEASURE_COOLDOWN_S)
            self.flash_countermeasures += 1
            countered = True
        self.optics_blind_until = max(self.optics_blind_until,
                                      float(now) + dur)
        if countered:
            self.flash_countermeasure_until = max(
                self.flash_countermeasure_until, float(now) + dur)
        self.backup_sensor_mode = True
        if not already:
            self.sensor_failures += 1
        return not already

    def apply_blast(self, origin: Sequence[float], impulse_ns: float,
                    now: float, damage: float = 0.0) -> bool:
        """Kinematic blast kick from a nearby flashbang explosion."""
        if self.shot_down:
            return False
        dx = self.position[0] - float(origin[0])
        dy = self.position[1] - float(origin[1])
        dz = self.position[2] - float(origin[2])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 1e-3:
            ux, uy, uz = 0.0, 0.0, 1.0
        else:
            ux, uy, uz = dx / dist, dy / dist, dz / dist
        uz = max(uz, 0.25) + 0.28
        n = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
        ux, uy, uz = ux / n, uy / n, uz / n
        dv = float(impulse_ns) / max(0.1, self.effective_mass())
        try:
            lin, ang = p.getBaseVelocity(self.body_id,
                                         physicsClientId=self.client)
            spin = 3.5 if (self.drone_id % 2 == 0) else -3.5
            p.resetBaseVelocity(
                self.body_id,
                (lin[0] + ux * dv, lin[1] + uy * dv, lin[2] + uz * dv),
                (ang[0] + spin * 0.5, ang[1] - spin * 0.4, ang[2] + spin),
                physicsClientId=self.client)
        except Exception:
            pass
        self.velocity = (self.velocity[0] + ux * dv,
                         self.velocity[1] + uy * dv,
                         self.velocity[2] + uz * dv)
        self.collision_recover_until = max(self.collision_recover_until,
                                           float(now) + 0.22)
        self.blast_events += 1
        if damage > 0.0:
            self.apply_damage(damage, now)
        return True

    def apply_smoke(self, now: float, duration: float = SMOKE_DURATION_S) -> bool:
        """Smoke cloud: obscure optics and force the ToF/IMU fallback."""
        already = not self.optics_available(now)
        self.smoke_until = max(self.smoke_until, float(now) + float(duration))
        self.backup_sensor_mode = True
        if not already:
            self.sensor_failures += 1
        return not already

    def apply_motor_damage(self, motor_index: int, now: float,
                           com_shift_m: Tuple[float, float] = (0.0, 0.0)
                           ) -> bool:
        """Damage up to two motors; a third failed motor grounds the drone."""
        idx = max(0, min(3, int(motor_index)))
        if idx not in self.failed_motors:
            self.failed_motors.add(idx)
        self.com_offset_x_m = float(com_shift_m[0])
        self.com_offset_y_m = float(com_shift_m[1])
        self.damage_events += 1
        self.last_damage_time = float(now)
        self.damaged_flight = len(self.failed_motors) > 0
        if len(self.failed_motors) >= 3:
            self.shot_down = True
            self.state = SWARM_STATE_FS_DISARM
            self.await_arm_release = True
            self.damaged_flight = False
            return True
        return False

    def damaged_flight_guidance(self, target: Tuple[float, float, float]
                                ) -> Tuple[float, float, float, float]:
        """Yaw-safe navigation after one/two motor failures or COM shift."""
        tx, ty, tz = target
        dx = tx - self.position[0]
        dy = ty - self.position[1]
        dz = tz - self.position[2]
        dist = math.hypot(dx, dy)
        yaw_des = math.degrees(math.atan2(-dy, dx))
        yaw_err = _wrap_deg(yaw_des - self.yaw_cw_deg)
        # One or two failures are compensated with a slow, low-angle hold.
        roll_sp = _clamp(
            self.com_offset_x_m * 5.0 + (len(self.failed_motors) * 2.5),
            -8.0, 8.0)
        pitch_sp = _clamp(
            self.com_offset_y_m * 5.0 - dz * 0.8,
            -8.0, 8.0)
        yaw_sp = _clamp(yaw_err * 0.8, -45.0, 45.0)
        # Never exceed the normal hover+payload thrust; damaged flight uses
        # only a conservative 72 % throttle ceiling.
        throttle = _clamp(
            650.0 - min(250.0, dist * 40.0),
            450.0, 720.0)
        return roll_sp, pitch_sp, yaw_sp, throttle

    def apply_damage(self, amount: float, now: float) -> bool:
        """Apply enemy fire damage; returns True if the drone is shot down."""
        if self.shot_down:
            return False
        self.hull_hp = max(0.0, self.hull_hp - max(0.0, float(amount)))
        self.damage_events += 1
        self.last_damage_time = float(now)
        if self.hull_hp <= 0.0:
            self.shot_down = True
            self.state = SWARM_STATE_FS_DISARM
            self.await_arm_release = True
            self.have_server = False
            self.server_ctrl = ControlPacket()
            self.mixer.reset()
            self.training_target = None
            self.training_chase = False
            self.training_sprint = False
            self.training_assess = False
            self.payload_run = False
            return True
        return False

    def register_collision(self, now: float) -> None:
        """Short recovery pause after a physical drone-human impact."""
        self.collision_recover_until = max(self.collision_recover_until,
                                           float(now) + COLLISION_RECOVER_S)
        self.training_sprint = False
        if not self.shot_down:
            try:
                lin, ang = p.getBaseVelocity(
                    self.body_id, physicsClientId=self.client)
                p.resetBaseVelocity(
                    self.body_id, lin,
                    (ang[0] * 0.1, ang[1] * 0.1, ang[2] * 0.35),
                    physicsClientId=self.client)
            except Exception:
                pass

    # --------------------------------------------------------------- pose
    def _read_pose(self) -> None:
        pos, orn = p.getBasePositionAndOrientation(self.body_id, physicsClientId=self.client)
        lin, ang = p.getBaseVelocity(self.body_id, physicsClientId=self.client)
        self.position = tuple(pos)
        self.orientation = tuple(orn)
        self.velocity = tuple(lin)
        self.angular_velocity = tuple(ang)
        euler = p.getEulerFromQuaternion(orn)
        self.roll_deg = math.degrees(euler[0])
        self.pitch_deg = -math.degrees(euler[1])     # nose-up positive
        self.yaw_cw_deg = _wrap_deg(-math.degrees(euler[2]))  # clockwise positive
        self.forward = qrot(orn, (1.0, 0.0, 0.0))
        self.left = qrot(orn, (0.0, 1.0, 0.0))
        self.up = qrot(orn, (0.0, 0.0, 1.0))
        body_ang = qrot(qconj(orn), ang)
        self.roll_rate_dps = math.degrees(body_ang[0])
        self.pitch_rate_dps = -math.degrees(body_ang[1])
        self.yaw_rate_dps = -math.degrees(body_ang[2])
        self.body_velocity = qrot(qconj(orn), lin)

    # ------------------------------------------------------------ networking
    def handle_packet(self, kind: str, pkt, recv_time: float,
                      now: float) -> None:
        if kind == "control":
            if pkt.drone_id not in (self.drone_id, 0xFF):
                return
            self.server_ctrl = pkt
            self.battery_policy = int(pkt.battery_policy)
            self.last_control_rx_time = recv_time
            self.last_server_time = recv_time
            self.last_control_server_ts_ms = pkt.timestamp_ms
            # One-way delivery latency (server and sim share the host clock).
            local_ms = int(recv_time * 1000.0) & 0xFFFFFFFF
            latency = (local_ms - pkt.timestamp_ms) & 0xFFFFFFFF
            self.last_control_latency_ms = float(latency) if latency < 2000 else 0.0
            if self.have_server is False:
                self.have_server = True
            if self.await_arm_release:
                if (pkt.flags & CTRL_FLAG_ARM) == 0:
                    self.await_arm_release = False
                self.arm_count = 0
            elif ((pkt.flags & CTRL_FLAG_ARM) != 0 and
                  (pkt.flags & CTRL_FLAG_ESTOP) == 0 and pkt.throttle < 50):
                if self.arm_count < 255:
                    self.arm_count += 1
            else:
                self.arm_count = 0
        elif kind == "cam_config":
            if pkt.drone_id not in (self.drone_id, 0xFF):
                return
            self.cam_cfg = CamConfigState(
                target_fps=int(_clamp(pkt.target_fps, 1, 30)),
                jpeg_quality=int(_clamp(pkt.jpeg_quality, 1, 63)),
                frame_size=pkt.frame_size,
                drop_ratio=pkt.drop_ratio,
                seq=pkt.seq,
                timestamp_ms=pkt.timestamp_ms,
                last_rx=recv_time,
                received=True,
            )
            # Server switches the primary tracker to 28 FPS / quality 12.
            if pkt.target_fps >= 20:
                self.server_tracking_config_seen = True
                if self.server_tracking_time == 0.0:
                    self.server_tracking_time = now
        elif kind == "mission_target":
            if pkt.drone_id not in (self.drone_id, 0xFF):
                return
            self.mission = pkt
            self.mission_last_rx = recv_time
        elif kind == "radar_intercept":
            if pkt.drone_id not in (self.drone_id, 0xFF):
                return
            self.radar_intercept = pkt
            self.radar_intercept_time = recv_time
        elif kind == "mission_lease":
            if pkt.drone_id not in (self.drone_id, 0xFF):
                return
            if (pkt.epoch > self.lease_epoch or
                    (pkt.epoch == self.lease_epoch and pkt.seq > self.lease_seq)):
                self.mission_lease = pkt
                self.lease_epoch = int(pkt.epoch)
                self.lease_seq = int(pkt.seq)
                self.battery_policy = int(pkt.battery_policy) & 0x03
                if pkt.altitude_layer_mm > 0:
                    self.altitude_layer_mm = int(pkt.altitude_layer_mm)

    def note_swarm_rx(self, now: float) -> None:
        self.last_swarm_rx_time = now

    def set_ir_fallback(self, active: bool) -> None:
        self.ir_fallback_active = bool(active)

    def snapshot(self) -> Dict[str, object]:
        self._read_pose()
        now = self.last_control_rx_time
        local_det = self.detection.found and (self.detection.timestamp >= now)
        target_found = self.target_found_flag or self.detection.found
        status = SWARM_ROLE_SEARCH
        if self.state in (SWARM_STATE_RETURN_TO_CHARGE, SWARM_STATE_CHARGING):
            status = SWARM_ROLE_RETURN
        elif self.state == SWARM_STATE_AUTONOMOUS_SWARM:
            status = SWARM_ROLE_AUTONOMOUS_TRACK if self.local_guidance else SWARM_ROLE_AUTONOMOUS_SEARCH
        elif target_found:
            status = SWARM_ROLE_TRACK
        flags = 0
        if self.state == SWARM_STATE_AUTONOMOUS_SWARM:
            flags |= BEACON_FLAG_AUTONOMOUS
        if self.dead_hand:
            flags |= BEACON_FLAG_DEAD_HAND
            status = self.autonomous_role
        if target_found:
            flags |= BEACON_FLAG_TARGET_FOUND
        if self.state in (SWARM_STATE_EMERGENCY_LAND, SWARM_STATE_FS_DESCEND):
            flags |= BEACON_FLAG_EMERGENCY_LAND
        server_link_ok = self.have_server and (self._server_age_s_now() <= 0.25)
        if server_link_ok:
            flags |= BEACON_FLAG_SERVER_LINK_OK
        if self.relay_chain_active:
            flags |= BEACON_FLAG_RELAY_CHAIN
        if self.ir_fallback_active:
            flags |= BEACON_FLAG_IR_LINK

        down = self.tof_mm[SWARM_TOF_DOWN]
        altitude_mm = int(down) if down != SWARM_TOF_NONE else int(self.position[2] * 1000.0)
        det = self.detection
        dist_target = int(det.dist_mm) if det.found and det.dist_mm > 0 else SWARM_TARGET_NONE
        return {
            "drone_id": self.drone_id,
            "position": self.position,
            "velocity": self.velocity,
            "yaw_cw_deg": self.yaw_cw_deg,
            "altitude_mm": altitude_mm,
            "battery_mv": self.battery_mv,
            "status": status,
            "beacon_flags": flags,
            "dist_to_target_mm": dist_target,
            "altitude_layer_mm": self.altitude_layer_mm,
            "confidence": int(max(0.0, min(1.0, det.confidence)) * 100.0) if det.found else 0,
            "target_found": bool(target_found),
            "server_link_ok": bool(server_link_ok),
            "relay_chain": bool(self.relay_chain_active),
            "ir_fallback": bool(self.ir_fallback_active),
            "dead_hand": bool(self.dead_hand),
            "radar_guidance": bool(self.radar_guidance_active),
            "lease_epoch": int(self.lease_epoch),
            "lease_altitude_mm": int(self.altitude_layer_mm),
            "charging": bool(self.charging),
            "dock_phase": self.dock_phase,
            "dock_available": bool(self.dock_available),
            "dock_pos": self.dock_pos,
            "dock_landed": bool(self.dock_landed),
            "dock_on_pad": bool(self.dock_on_pad),
            "dock_distance_m": float(
                math.hypot(self.dock_pos[0] - self.position[0],
                           self.dock_pos[1] - self.position[1])
                if self.dock_pos is not None else -1.0),
            "charge_current_ma": float(self.charge_current_ma),
            "charge_voltage_mv": int(self.charge_voltage_mv),
            "telemetry_bytes": self.last_telemetry_bytes,
            "cam_status_bytes": self.last_cam_status_bytes,
        }

    def _server_age_s_now(self) -> float:
        # Set by step_control(); snapshot fallback uses a coarse value.
        return getattr(self, "_server_age_s", 1e9)

    # ----------------------------------------------------------------- ToF
    def update_tof(self, now: float) -> None:
        self._read_pose()
        pos = self.position
        fwd, left, up = self.forward, self.left, self.up

        def add(p0, v0, k):
            return (p0[0] + v0[0] * k, p0[1] + v0[1] * k, p0[2] + v0[2] * k)

        origins = [
            pos,                      # DOWN (ray starts at frame centre)
            add(pos, fwd, 0.140),     # FRONT
            add(pos, left, 0.140),    # LEFT
            add(pos, left, -0.140),   # RIGHT
            add(pos, fwd, -0.140),    # REAR
        ]
        dirs = [
            (-up[0], -up[1], -up[2]),
            fwd, left, (-left[0], -left[1], -left[2]),
            (-fwd[0], -fwd[1], -fwd[2]),
        ]
        ends = [add(origins[i], dirs[i], TOF_MAX_RANGE_M) for i in range(5)]

        try:
            results = p.rayTestBatch(
                origins, ends, numThreads=0, collisionFilterMask=1,
                physicsClientId=self.client)
        except Exception:
            results = []

        dist_values: List[int] = []
        visuals: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], bool]] = []
        for i in range(5):
            if i >= len(results):
                dist_values.append(SWARM_TOF_NONE)
                visuals.append((origins[i], ends[i], False))
                continue
            obj, _link, frac, hit_pos, _normal = results[i]
            if obj < 0 or frac >= 0.9999:
                dist_values.append(SWARM_TOF_NONE)
                visuals.append((origins[i], ends[i], False))
                continue
            dist_mm = frac * TOF_MAX_RANGE_M * 1000.0
            if dist_mm > TOF_MAX_RANGE_M * 1000.0:
                dist_values.append(SWARM_TOF_NONE)
                visuals.append((origins[i], ends[i], False))
                continue
            noisy = dist_mm + self.rng.gauss(
                0.0, TOF_NOISE_SIGMA_MM * self.weather.tof_noise_scale())
            noisy = _clamp(noisy, 20.0, TOF_MAX_RANGE_M * 1000.0)
            mm = int(round(noisy))
            dist_values.append(mm)
            bumper = mm < BUMPER_D0_MM
            visuals.append((origins[i], tuple(hit_pos), bumper))

        self.tof_mm = tuple(dist_values)  # type: ignore
        self.ray_visuals = visuals
        self.last_tof_time = now

    def _compute_bumper(self) -> Tuple[float, float, bool, bool]:
        """Return roll_cdeg, pitch_cdeg, emergency, floor_guard."""
        roll_cdeg = 0.0
        pitch_cdeg = 0.0
        emergency = False
        floor_guard = False

        def add(mm: int, sign: float) -> float:
            nonlocal emergency
            if mm == SWARM_TOF_NONE:
                return 0.0
            if mm < BUMPER_EMERGENCY_MM:
                emergency = True
            d = max(float(mm), BUMPER_D_MIN_MM)
            if d >= BUMPER_D0_MM:
                return 0.0
            mag = BUMPER_K_DEG_MM * (1.0 / d - 1.0 / BUMPER_D0_MM)
            mag = min(mag, BUMPER_MAX_DEG)
            return sign * mag * 100.0

        pitch_cdeg += add(self.tof_mm[SWARM_TOF_FRONT], +1.0)
        pitch_cdeg += add(self.tof_mm[SWARM_TOF_REAR], -1.0)
        roll_cdeg += add(self.tof_mm[SWARM_TOF_LEFT], +1.0)
        roll_cdeg += add(self.tof_mm[SWARM_TOF_RIGHT], -1.0)
        down = self.tof_mm[SWARM_TOF_DOWN]
        if down != SWARM_TOF_NONE and down < BUMPER_FLOOR_GUARD_MM:
            floor_guard = True
        return roll_cdeg, pitch_cdeg, emergency, floor_guard

    # ------------------------------------------------------------- camera / CV
    def fpv_view_proj(self, width: int, height: int):
        """Return (cam_pos, view_matrix, projection_matrix) for the FPV camera."""
        self._read_pose()
        pos = self.position
        fwd, up = self.forward, self.up
        cam_pos = (
            pos[0] + fwd[0] * 0.085 + up[0] * 0.015,
            pos[1] + fwd[1] * 0.085 + up[1] * 0.015,
            pos[2] + fwd[2] * 0.085 + up[2] * 0.015,
        )
        # FPV camera is tilted 15 degrees up relative to the body frame.
        cos_t = math.cos(math.radians(CAMERA_TILT_DEG))
        sin_t = math.sin(math.radians(CAMERA_TILT_DEG))
        cam_dir = qrot(self.orientation, (cos_t, 0.0, sin_t))
        target = (cam_pos[0] + cam_dir[0], cam_pos[1] + cam_dir[1],
                  cam_pos[2] + cam_dir[2])
        view = p.computeViewMatrix(cam_pos, target, up)
        proj = p.computeProjectionMatrixFOV(
            CAMERA_VFOV_DEG, float(width) / float(height), 0.03, 45.0)
        return cam_pos, view, proj

    def render_fpv(self, width: int, height: int, renderer=None):
        if cv2 is None:
            return None
        if self._now < self.optics_blind_until:
            return np.full((height, width, 3), 250, dtype=np.uint8)
        if self._now < self.smoke_until:
            self._smoke_frame += 1
            noise = self._smoke_rng.randint(0, 12, (height, width, 3),
                                              dtype=np.uint8)
            return np.clip(90 + noise, 0, 255).astype(np.uint8)
        cam_pos, view, proj = self.fpv_view_proj(width, height)
        try:
            img = p.getCameraImage(
                width=width, height=height, viewMatrix=view,
                projectionMatrix=proj, shadow=0,
                lightDirection=(-0.4, -0.3, -1.0), lightColor=(1.0, 1.0, 1.0),
                lightDistance=20.0,
                renderer=(p.ER_TINY_RENDERER if renderer is None else renderer),
                flags=p.ER_NO_SEGMENTATION_MASK, physicsClientId=self.client,
            )
        except Exception:
            return None
        rgb = img[2]
        arr = np.asarray(rgb)
        if arr.ndim == 1:
            arr = arr.reshape(height, width, -1)
        arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            if arr.dtype.kind == 'f' and float(arr.max(initial=0.0)) <= 1.0001:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def detect_target_hsv(self, frame_bgr, now: float) -> TargetDetection:
        """Onboard edge HSV detector (esp32-cam / edge_cv.cpp emulation)."""
        det = TargetDetection(frame_width=frame_bgr.shape[1],
                              frame_height=frame_bgr.shape[0],
                              timestamp=now)
        if cv2 is None or frame_bgr is None or not self.optics_available(now):
            self.detection = det
            return det
        if (self.mission.flags & TARGET_CFG_FLAG_ENABLED) == 0:
            self.detection = det
            return det

        h, w = frame_bgr.shape[:2]
        half_w, half_h = max(8, w // 2), max(8, h // 2)
        small = cv2.resize(frame_bgr, (half_w, half_h), interpolation=cv2.INTER_NEAREST)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        m = self.mission
        if m.target_type in (TARGET_TYPE_HSV_COLOR, TARGET_TYPE_CNN_FLAG):
            if m.h_min <= m.h_max:
                mask = cv2.inRange(
                    hsv,
                    np.array([m.h_min, m.s_min, m.v_min], dtype=np.uint8),
                    np.array([m.h_max, m.s_max, m.v_max], dtype=np.uint8),
                )
            else:
                lo = cv2.inRange(
                    hsv,
                    np.array([m.h_min, m.s_min, m.v_min], dtype=np.uint8),
                    np.array([179, m.s_max, m.v_max], dtype=np.uint8),
                )
                hi = cv2.inRange(
                    hsv,
                    np.array([0, m.s_min, m.v_min], dtype=np.uint8),
                    np.array([m.h_max, m.s_max, m.v_max], dtype=np.uint8),
                )
                mask = cv2.bitwise_or(lo, hi)
        else:
            mask = cv2.inRange(
                hsv,
                np.array([0, 0, m.v_min], dtype=np.uint8),
                np.array([179, 255, m.v_max], dtype=np.uint8),
            )
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        scale_x = float(w) / float(half_w)
        scale_y = float(h) / float(half_h)
        best = None
        best_score = -1.0
        for cnt in contours:
            area = float(cv2.contourArea(cnt)) * scale_x * scale_y
            if area < m.min_area_px or area > m.max_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw <= 1 or bh <= 1:
                continue
            fx, fy = int(round(x * scale_x)), int(round(y * scale_y))
            fw, fh = max(1, int(round(bw * scale_x))), max(1, int(round(bh * scale_y)))
            fill = area / float(max(1.0, fw * fh))
            confidence = _clamp(0.35 + 0.65 * fill, 0.0, 1.0)
            if confidence * 100.0 < m.min_confidence:
                continue
            score = area * confidence
            if score <= best_score:
                continue
            best_score = score
            best = (fx, fy, fw, fh, area, confidence)

        if best is None:
            self.detection = det
            return det

        bx, by, bw, bh, area, confidence = best
        cx = bx + bw * 0.5
        cy = by + bh * 0.5
        focal = 500.0 if w >= 640 else 250.0
        dist_mm = 0
        if bw > 0 and m.target_width_mm > 0:
            dist_mm = int(_clamp(focal * float(m.target_width_mm) / float(bw), 100.0, 10000.0))
        det.found = True
        det.err_x = _clamp((cx - w * 0.5) / max(1.0, w * 0.5), -1.0, 1.0)
        det.err_y = _clamp((cy - h * 0.5) / max(1.0, h * 0.5), -1.0, 1.0)
        det.area_px = int(area)
        det.confidence = confidence
        det.dist_mm = dist_mm
        det.bbox = (bx, by, bw, bh)
        det.timestamp = now
        self.detection = det
        return det

    def detect_white_flag(self, frame_bgr, now: float) -> WhiteFlagDetection:
        """Onboard white-flag detector: HSV blob candidates + learned MLP.

        If a trained classifier is loaded (``load_white_flag_classifier``),
        every achromatic candidate crop is scored by the MLP and the best
        candidate above the learned threshold is used; otherwise the
        heuristic HSV confidence is used.
        """
        det = WhiteFlagDetection(frame_width=0, frame_height=0, timestamp=now)
        if cv2 is None or frame_bgr is None or not self.optics_available(now):
            self.white_flag = det
            return det
        h, w = frame_bgr.shape[:2]
        det.frame_width = w
        det.frame_height = h
        candidates = white_flag_candidates(frame_bgr)
        if not candidates:
            self.white_flag = det
            return det
        best = None
        best_score = -1.0
        use_model = _WHITE_FLAG_MODEL is not None
        for cand in candidates:
            fx, fy, fw, fh, area, conf = cand
            if use_model:
                feats = white_flag_crop_features(frame_bgr, (fx, fy, fw, fh))
                prob = white_flag_model_score(feats)
                if prob < float(_WHITE_FLAG_MODEL["threshold"]):
                    continue
                score = prob
                final_conf = prob
            else:
                score = area * conf
                final_conf = conf
            if score <= best_score:
                continue
            best_score = score
            best = (fx, fy, fw, fh, area, final_conf)
        if best is None:
            self.white_flag = det
            return det
        bx, by, bw, bh, area, confidence = best
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        det.found = True
        det.err_x = _clamp((cx - w * 0.5) / max(1.0, w * 0.5), -1.0, 1.0)
        det.err_y = _clamp((cy - h * 0.5) / max(1.0, h * 0.5), -1.0, 1.0)
        det.area_px = int(area)
        det.confidence = confidence
        det.bbox = (bx, by, bw, bh)
        det.timestamp = now
        self.white_flag = det
        return det

    def process_camera_frame(self, frame_bgr, now: float) -> TargetDetection:
        self._now = float(now)
        if not self.optics_available(now):
            self.white_flag = WhiteFlagDetection(timestamp=now)
            self.detection = TargetDetection(timestamp=now)
            return self.detection
        self.detect_white_flag(frame_bgr, now)
        return self.detect_target_hsv(frame_bgr, now)

    # -------------------------------------------------------------- camera cfg
    def effective_cam_config(self) -> Tuple[int, int, int, int, int, int]:
        """Return (fps, quality, frame_size, width, height, cv_quality)."""
        if self.state == SWARM_STATE_AUTONOMOUS_SWARM or self.standalone:
            fps, quality, frame_size = 15, 12, CAM_FRAME_SIZE_QVGA
            if self.cam_fps_override is not None:
                fps = max(1, int(round(float(self.cam_fps_override))))
        elif self.cam_cfg.received:
            fps = int(_clamp(self.cam_cfg.target_fps, 1, 30))
            quality = int(_clamp(self.cam_cfg.jpeg_quality, 1, 63))
            frame_size = self.cam_cfg.frame_size
        else:
            fps, quality, frame_size = 7, 18, CAM_FRAME_SIZE_VGA
        if frame_size == CAM_FRAME_SIZE_QVGA:
            width, height = 320, 240
        else:
            width, height = 640, 480
            frame_size = CAM_FRAME_SIZE_VGA
        # ESP32 jpeg_quality is inverted vs OpenCV (12..18 = good quality).
        cv_quality = int(_clamp(100.0 - 1.5 * quality, 10.0, 95.0))
        return fps, quality, frame_size, width, height, cv_quality

    # -------------------------------------------------------- control / physics
    def _apply_neighbor_avoidance(self, radio, now: float, angle_mode: bool,
                                  roll_sp: float, pitch_sp: float,
                                  roll_deg: float, pitch_deg: float) -> Tuple[float, float]:
        if radio is None:
            self.relay_chain_active = False
            return roll_sp, pitch_sp
        shared = radio.shared_target_for(self.drone_id, now, max_age=1.5)
        self.relay_chain_active = shared is not None
        self._shared_target = shared
        neighbors = radio.neighbors_of(self.drone_id, now, max_age=1.0)
        if not neighbors:
            return roll_sp, pitch_sp
        r_comp = 0.0
        f_comp = 0.0
        for nb in neighbors:
            dx = self.position[0] - nb.position[0]
            dy = self.position[1] - nb.position[1]
            dz = self.position[2] - nb.position[2]
            if abs(dz) > 0.45:
                continue
            dist_h = math.hypot(dx, dy)
            if dist_h > 1.0:
                continue
            strength = (1.0 - dist_h / 1.0)
            if strength <= 0.0:
                continue
            forward = self.forward
            left = self.left
            f = dx * forward[0] + dy * forward[1]
            l = dx * left[0] + dy * left[1]
            r = -l
            f_norm = f / max(dist_h, 1e-3)
            r_norm = r / max(dist_h, 1e-3)
            f_comp += f_norm * strength
            r_comp += r_norm * strength
        if abs(f_comp) < 1e-4 and abs(r_comp) < 1e-4:
            return roll_sp, pitch_sp
        d_roll_deg = _clamp(r_comp * 18.0, -12.0, 12.0)
        d_pitch_deg = _clamp(-f_comp * 18.0, -12.0, 12.0)
        if angle_mode:
            roll_sp += d_roll_deg
            pitch_sp += d_pitch_deg
        else:
            roll_sp += d_roll_deg * 8.0
            pitch_sp += d_pitch_deg * 8.0
        return roll_sp, pitch_sp

    def effective_mass(self) -> float:
        """All-up mass including a still-attached pyrotechnic payload."""
        attached = 0.0
        if (self.payload_installed and not self.payload_released and
                self.payload_body_id >= 0):
            attached = PAYLOAD_MASS
        return float(self.mass) + attached

    def set_weather(self, weather: WeatherState) -> None:
        self.weather = weather if weather is not None else CALM

    def set_mass(self, mass: float) -> None:
        """Change all-up mass while keeping the same propulsion hardware."""
        self.mass = float(max(0.20, mass))
        self.hover_total_thrust = self.mass * 9.81
        try:
            p.changeDynamics(
                self.body_id, -1, mass=self.mass,
                localInertiaDiagonal=list(frame_inertia_diagonal(self.mass)),
                physicsClientId=self.client)
        except Exception:
            pass

    def _hover_throttle_ff(self) -> float:
        """Throttle feed-forward that compensates weight and airframe tilt."""
        weight_scale = self.effective_mass() / self.base_mass
        up_z = max(0.30, float(self.up[2]))
        return NAV_HOVER_THROTTLE * weight_scale / up_z

    def _throttle_ceil(self) -> float:
        # Heavy racing/payload configurations need more than the nominal
        # firmware 820 limit; never exceed the physical 980 headroom.
        return min(980.0, max(NAV_THROTTLE_MAX, self._hover_throttle_ff() * 1.12))

    def _autonomous_altitude_throttle(self, dt: float, target_mm: float) -> float:
        down = self.tof_mm[SWARM_TOF_DOWN]
        if down == SWARM_TOF_NONE:
            return self.nav.last_throttle
        weight_scale = self.effective_mass() / self.base_mass
        hi = self._throttle_ceil()
        desired = _clamp(
            self._hover_throttle_ff() + NAV_ALT_KP * weight_scale *
            (target_mm - float(down)),
            NAV_THROTTLE_MIN, hi)
        alpha = _clamp(dt * 5.0, 0.0, 1.0)
        self.nav.last_throttle += (desired - self.nav.last_throttle) * alpha
        return _clamp(self.nav.last_throttle, NAV_THROTTLE_MIN, hi)

    def _training_altitude_throttle(self, dt: float) -> float:
        target_mm = 120.0 if getattr(self, "training_land", False) else 500.0
        return self._autonomous_altitude_throttle(dt, target_mm)

    def _policy_features(self, dx: float, dy: float, yaw_err: float):
        fwd, left = self.forward, self.left
        vel = self.velocity
        tof = self.tof_mm

        def mm(idx: int):
            v = tof[idx]
            return None if v == SWARM_TOF_NONE else int(v)

        return policy_features(
            t_fwd_m=dx * fwd[0] + dy * fwd[1],
            t_right_m=-(dx * left[0] + dy * left[1]),
            v_fwd_mps=vel[0] * fwd[0] + vel[1] * fwd[1],
            v_right_mps=-(vel[0] * left[0] + vel[1] * left[1]),
            front_mm=mm(SWARM_TOF_FRONT),
            left_mm=mm(SWARM_TOF_LEFT),
            right_mm=mm(SWARM_TOF_RIGHT),
            down_mm=mm(SWARM_TOF_DOWN),
            yaw_err_deg=yaw_err,
            chase=self.training_chase)

    def _policy_guidance(self, dt: float, dx: float, dy: float,
                         yaw_err: float) -> Tuple[float, float, float, float]:
        """Learned linear defense policy: features -> velocity/yaw commands."""
        feats = self._policy_features(dx, dy, yaw_err)
        _v_fwd, _v_right, yaw_sp, pitch_sp, roll_sp = policy_apply(
            self.policy_weights, feats)
        if self.training_intercept:
            # Aggressive counter-attack transit: use the trained policy
            # direction but allow steeper bank/pitch to meet attackers early.
            pitch_sp = _clamp(pitch_sp * 1.8, -30.0, 30.0)
            roll_sp = _clamp(roll_sp * 1.8, -30.0, 30.0)
            yaw_sp = _clamp(yaw_sp * 1.25, -100.0, 100.0)
        throttle_cmd = self._autonomous_altitude_throttle(dt, 500.0)
        return roll_sp, pitch_sp, yaw_sp, throttle_cmd

    # --------------------------------------------- counter-attack under fire
    def trigger_counterattack(self, now: float,
                              source_xy: Optional[Tuple[float, float]] = None,
                              *, duration: float = COUNTER_ALERT_HOLD_S,
                              direct: bool = False) -> bool:
        """Start/refresh the fight-back state (never a retreat from fire)."""
        fresh = now >= self.evading_until - 0.05
        if source_xy is not None:
            self.evasion_source = (float(source_xy[0]), float(source_xy[1]))
        if fresh:
            self.evasion_start = now
            self.evasion_events += 1
            self.counter_phase = "idle"
        self.evading_until = max(self.evading_until, now + duration)
        if direct:
            self.under_fire_until = max(
                self.under_fire_until, now + COUNTER_DIRECT_HOLD_S)
        return fresh

    def alert_counterattack(self, now: float,
                            source_xy: Optional[Tuple[float, float]] = None,
                            *, duration: float = COUNTER_ALERT_HOLD_S,
                            team: Optional[str] = None,
                            target_id: Optional[int] = None,
                            target_xy: Optional[Tuple[float, float]] = None,
                            rear_xy: Optional[Tuple[float, float]] = None,
                            ceiling_z: Optional[float] = None,
                            high_alt_m: Optional[float] = None,
                            direct: bool = False) -> bool:
        """Swarm broadcast: this drone joins the counter-attack split."""
        fresh = self.trigger_counterattack(
            now, source_xy=source_xy, duration=duration, direct=direct)
        if team is not None and self.counter_team != team:
            self.counter_team = team
            self.counter_phase = "idle"
        if target_id is not None:
            self.counter_target_id = int(target_id)
        if target_xy is not None:
            self.counter_target_xy = (float(target_xy[0]), float(target_xy[1]))
        if rear_xy is not None:
            self.counter_rear_xy = (float(rear_xy[0]), float(rear_xy[1]))
        self.counter_ceiling_z = (
            None if ceiling_z is None else float(ceiling_z))
        if high_alt_m is not None:
            self.counter_high_alt_m = float(high_alt_m)
        return fresh

    def trigger_evasion(self, now: float,
                        duration: float = COUNTER_ALERT_HOLD_S,
                        source_xy: Optional[Tuple[float, float]] = None) -> bool:
        """Compatibility entry point: incoming fire starts the fight-back."""
        return self.alert_counterattack(
            now, source_xy=source_xy, duration=duration, direct=True)

    def is_evading(self, now: Optional[float] = None) -> bool:
        t = self._now if now is None else now
        return t < self.evading_until

    def under_fire(self, now: Optional[float] = None) -> bool:
        t = self._now if now is None else now
        return t < self.under_fire_until

    def _counter_in_progress(self) -> bool:
        return self.counter_phase in (
            "dive", "low_charge", "high_climb", "high_flip",
            "high_transit", "high_rear_flip", "high_descend",
            "high_overfly")

    def counterattack_active(self, now: Optional[float] = None) -> bool:
        t = self._now if now is None else now
        return t < self.evading_until or self._counter_in_progress()

    def clear_counterattack(self) -> None:
        """Drop the fight-back state and return to normal guidance."""
        if (self.counter_phase in ("high_flip", "high_transit",
                                   "high_rear_flip")
                and float(self.up[2]) < 0.6):
            # Finish the roll back upright before releasing the controls.
            self.counter_phase = "high_rear_flip"
            self._counter_release_pending = True
            return
        self.evading_until = -1e9
        self.under_fire_until = -1e9
        self.counter_team = None
        self.counter_phase = "idle"
        self.counter_target_id = None
        self.counter_target_xy = None
        self.counter_rear_xy = None
        self.counter_ceiling_z = None
        self._counter_rate_mode = False
        self._counter_rate_cmds = (0.0, 0.0, 0.0)
        self._counter_release_pending = False

    def _thrust_throttle_for_az(self, a_z_world: float,
                                reverse_frac: float = 1.0) -> float:
        """Collective throttle for a desired world-Z acceleration.

        The motor model is bidirectional, so a negative value is reverse
        thrust.  When the airframe is inverted, the required upward force
        naturally maps to a negative (reverse) throttle.
        """
        weather_f = (self.weather.thrust_factor()
                     if self.weather is not None else 1.0)
        mass = max(0.05, self.effective_mass())
        up_z = float(self.up[2])
        if abs(up_z) < 0.25:
            up_z = 0.25 if up_z >= 0.0 else -0.25
        max_total = max(0.1, self.max_total_thrust * weather_f)
        q = mass * (a_z_world + 9.81) * 1000.0 / (max_total * up_z)
        if q >= 0.0:
            return _clamp(q, float(MOTOR_IDLE), float(MOTOR_MAX))
        return _clamp(q, -float(MOTOR_MAX) * max(0.0, reverse_frac), 0.0)

    def _steer_upright_xy(self, tx: float, ty: float, speed_mps: float,
                          weave_angle: float = 0.0
                          ) -> Tuple[float, float, float]:
        """Upright horizontal pursuit -> (roll, pitch, yaw) setpoints."""
        pos = self.position
        vel = self.velocity
        dx = float(tx) - pos[0]
        dy = float(ty) - pos[1]
        dist = math.hypot(dx, dy)
        if dist > 1e-4:
            ux, uy = dx / dist, dy / dist
        else:
            ux = uy = 0.0
        if weave_angle:
            ca, sa = math.cos(weave_angle), math.sin(weave_angle)
            ux, uy = ux * ca - uy * sa, ux * sa + uy * ca
        scale = min(1.0, max(0.25, dist / 0.8))
        spd = speed_mps * scale
        vx_des = ux * spd
        vy_des = uy * spd
        ex = vx_des - vel[0]
        ey = vy_des - vel[1]
        fwd, left = self.forward, self.left
        e_fwd = ex * fwd[0] + ey * fwd[1]
        e_right = -(ex * left[0] + ey * left[1])
        pitch_sp = _clamp(-e_fwd * 10.0, -34.0, 34.0)
        roll_sp = _clamp(e_right * 10.0, -34.0, 34.0)
        yaw_des = math.degrees(math.atan2(-dy, dx))
        yaw_err = _wrap_deg(yaw_des - self.yaw_cw_deg)
        yaw_sp = _clamp(yaw_err * 3.2, -150.0, 150.0)
        return roll_sp, pitch_sp, yaw_sp

    def _counter_altitude_throttle_z(self, z_target_m: float,
                                     reverse_frac: float = 1.0) -> float:
        z = float(self.position[2])
        vz = float(self.velocity[2])
        a_z = _clamp(8.0 * (z_target_m - z) - 4.0 * vz, -12.0, 14.0)
        return self._thrust_throttle_for_az(a_z, reverse_frac)

    def _quat_attitude_rate_cmds(self, fwd_h: Sequence[float],
                                 up_des: Sequence[float],
                                 kp: float = 6.0
                                 ) -> Tuple[float, float, float]:
        """Body-rate commands (mixer convention) toward a desired attitude."""
        ux, uy, uz = (float(up_des[0]), float(up_des[1]), float(up_des[2]))
        n = math.sqrt(ux * ux + uy * uy + uz * uz)
        if n < 1e-6:
            ux, uy, uz = 0.0, 0.0, 1.0
        else:
            ux, uy, uz = ux / n, uy / n, uz / n
        z = (ux, uy, uz)
        fx, fy, fz = float(fwd_h[0]), float(fwd_h[1]), 0.0
        dot = fx * z[0] + fy * z[1] + fz * z[2]
        x = (fx - dot * z[0], fy - dot * z[1], fz - dot * z[2])
        xn = math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
        if xn < 1e-5:
            # Any vector perpendicular to z works as a fallback heading.
            if abs(z[2]) < 0.9:
                x = (z[1], -z[0], 0.0)
            else:
                x = (1.0, 0.0, 0.0)
            dot = x[0] * z[0] + x[1] * z[1] + x[2] * z[2]
            x = (x[0] - dot * z[0], x[1] - dot * z[1], x[2] - dot * z[2])
            xn = math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) or 1.0
        x = (x[0] / xn, x[1] / xn, x[2] / xn)
        y = (z[1] * x[2] - z[2] * x[1],
             z[2] * x[0] - z[0] * x[2],
             z[0] * x[1] - z[1] * x[0])
        q_des = quat_from_basis(x, y, z)
        q_cur = tuple(self.orientation)
        q_err = qmul(q_des, qconj(q_cur))
        rotvec_w = q_rotvec(q_err)
        omega_w = (kp * rotvec_w[0], kp * rotvec_w[1], kp * rotvec_w[2])
        omega_b = qrot(qconj(q_cur), omega_w)
        roll_cmd = math.degrees(omega_b[0])
        pitch_cmd = -math.degrees(omega_b[1])
        yaw_cmd = -math.degrees(omega_b[2])
        return (_clamp(roll_cmd, -COUNTER_MAX_RATE_DPS, COUNTER_MAX_RATE_DPS),
                _clamp(pitch_cmd, -COUNTER_MAX_RATE_DPS, COUNTER_MAX_RATE_DPS),
                _clamp(yaw_cmd, -MAX_RATE_SETPOINT_DPS, MAX_RATE_SETPOINT_DPS))

    def _counter_righting_command(self, dt: float, tx: float, ty: float,
                                  z_target_m: float
                                  ) -> Tuple[float, float, float, float]:
        """Recover upright after a tumble, then keep pressing the attack."""
        dx = float(tx) - self.position[0]
        dy = float(ty) - self.position[1]
        dist = math.hypot(dx, dy)
        if dist > 0.05:
            fwd_h = (dx / dist, dy / dist, 0.0)
        else:
            fh = (self.forward[0], self.forward[1], 0.0)
            fwd_h = fh if math.hypot(fh[0], fh[1]) > 1e-3 else (1.0, 0.0, 0.0)
        rr, pr, yr = self._quat_attitude_rate_cmds(fwd_h, (0.0, 0.0, 1.0),
                                                   kp=7.0)
        self._counter_rate_mode = True
        self._counter_rate_cmds = (rr, pr, yr)
        z_hold = max(float(z_target_m), float(self.position[2]) + 0.25)
        throttle = self._counter_altitude_throttle_z(z_hold, 1.0)
        return 0.0, 0.0, 0.0, throttle

    def _counter_quat_flight(self, dt: float, tx: float, ty: float,
                             z_target_m: float, *, inverted: bool,
                             speed_mps: float) -> float:
        """Attitude/collective command for the aerobatic ceiling lane.

        Builds the desired thrust vector from horizontal velocity PD and
        vertical altitude PD, then tracks the resulting attitude in rate mode
        (needed because level flight is 180 deg rolled).
        """
        t = self._now - self.evasion_start
        seed = 0.9 * self.drone_id + 1.3
        tau2 = 2.0 * math.pi
        pos = self.position
        vel = self.velocity
        dx = float(tx) - pos[0]
        dy = float(ty) - pos[1]
        dist = math.hypot(dx, dy)
        if dist > 1e-4:
            ux, uy = dx / dist, dy / dist
        else:
            ux = uy = 0.0
        jink = (0.55 * math.sin(tau2 * 1.45 * t + seed) +
                0.25 * math.sin(tau2 * 2.60 * t + seed * 0.8))
        ca, sa = math.cos(jink), math.sin(jink)
        ux2, uy2 = ux * ca - uy * sa, ux * sa + uy * ca
        scale = min(1.0, max(0.30, dist / 0.8)) if dist > 0.0 else 0.0
        spd = speed_mps * scale
        vx_des = ux2 * spd
        vy_des = uy2 * spd
        ax = _clamp(5.0 * (vx_des - vel[0]), -6.0, 6.0)
        ay = _clamp(5.0 * (vy_des - vel[1]), -6.0, 6.0)
        az = _clamp(10.0 * (z_target_m - pos[2]) - 3.5 * vel[2], -8.0, 10.0)
        fx, fy, fz = ax, ay, az + 9.81
        mag = math.sqrt(fx * fx + fy * fy + fz * fz) or 1.0
        tdir = (fx / mag, fy / mag, fz / mag)
        if inverted:
            up_des = (-tdir[0], -tdir[1], -tdir[2])
        else:
            up_des = tdir
        if dist > 0.15:
            fwd_h = (ux, uy, 0.0)
        else:
            fh = (self.forward[0], self.forward[1], 0.0)
            if math.hypot(fh[0], fh[1]) < 1e-3:
                fh = (1.0, 0.0, 0.0)
            fwd_h = fh
        rr, pr, yr = self._quat_attitude_rate_cmds(fwd_h, up_des)
        self._counter_rate_mode = True
        self._counter_rate_cmds = (rr, pr, yr)
        return self._thrust_throttle_for_az(az, reverse_frac=1.0)

    def _counter_dive_guidance(self, dt: float, tx: float, ty: float
                               ) -> Tuple[float, float, float, float]:
        """Reverse-thrust dive below the line of fire with a brake to the floor."""
        down_mm = self.tof_mm[SWARM_TOF_DOWN]
        down_m = (float(down_mm) / 1000.0
                  if down_mm != SWARM_TOF_NONE else None)
        height = down_m if down_m is not None else float(self.position[2])
        t = self._now - self.evasion_start
        seed = 0.9 * self.drone_id
        tau2 = 2.0 * math.pi
        if float(self.up[2]) < 0.55:
            self.counter_phase = "dive"
            return self._counter_righting_command(
                dt, tx, ty, COUNTER_DIVE_ALT_MM / 1000.0)
        spread = (((self.drone_id - 1) % 5) - 2) * 0.10
        weave = spread + 0.30 * math.sin(tau2 * 1.5 * t + seed)
        roll_sp, pitch_sp, yaw_sp = self._steer_upright_xy(
            tx, ty, 1.8, weave)
        target_m = COUNTER_DIVE_ALT_MM / 1000.0
        clear_m = COUNTER_DIVE_CLEARANCE_MM / 1000.0
        weather_f = (self.weather.thrust_factor()
                     if self.weather is not None else 1.0)
        mass = max(0.05, self.effective_mass())
        a_brake = max(1.0, self.max_total_thrust * weather_f / mass - 9.81)
        h_to_target = max(0.0, height - target_m)
        k_brake = 0.65
        v_limit = min(
            COUNTER_DIVE_MAX_MPS,
            math.sqrt(max(0.0, 2.0 * a_brake * k_brake * h_to_target)))
        if down_m is None:
            reverse_frac = 1.0
            v_des = -COUNTER_DIVE_MAX_MPS
        else:
            reverse_frac = 1.0 if height >= 0.85 else 0.60
            if h_to_target > 0.03:
                v_des = -v_limit
            else:
                v_des = _clamp((target_m - height) * 6.0, -2.0, 2.0)
        vz = float(self.velocity[2])
        a_ff = 0.0
        if v_des < -1e-3:
            # Follow the braking envelope: dv_des/dt = a_brake*k*|vz|/v_limit.
            a_ff = (a_brake * k_brake * max(0.0, -vz) /
                    max(0.30, v_limit))
        a_z = _clamp(a_ff + 14.0 * (v_des - vz), -22.0, 12.0)
        if down_m is not None and down_m <= clear_m:
            throttle = float(MOTOR_MAX)
        else:
            throttle = self._thrust_throttle_for_az(a_z, reverse_frac)
        self.counter_phase = "dive"
        return roll_sp, pitch_sp, yaw_sp, throttle

    def _counter_low_guidance(self, dt: float, tx: float, ty: float
                              ) -> Tuple[float, float, float, float]:
        """Floor-skimming charge with an aerobatic weave and a final pop-up."""
        if float(self.up[2]) < 0.55:
            self.counter_phase = "low_charge"
            return self._counter_righting_command(
                dt, tx, ty, COUNTER_LOW_ALT_MM / 1000.0)
        t = self._now - self.evasion_start
        seed = 0.9 * self.drone_id + 0.4
        tau2 = 2.0 * math.pi
        attacker = self.counter_target_xy or self.evasion_source
        if attacker is not None:
            dist_att = math.hypot(attacker[0] - self.position[0],
                                  attacker[1] - self.position[1])
        else:
            dist_att = math.hypot(float(tx) - self.position[0],
                                  float(ty) - self.position[1])
        weave = (0.40 * math.sin(tau2 * 1.6 * t + seed) +
                 0.18 * math.sin(tau2 * 2.7 * t + seed * 1.7))
        roll_sp, pitch_sp, yaw_sp = self._steer_upright_xy(
            tx, ty, COUNTER_LOW_SPEED_MPS, weave)
        roll_sp = _clamp(
            roll_sp + 12.0 * math.sin(tau2 * 2.1 * t + seed), -40.0, 40.0)
        low_m = COUNTER_LOW_ALT_MM / 1000.0
        z_target_m = low_m
        if dist_att <= COUNTER_LOW_POP_DIST_M:
            frac = 1.0 - max(0.0, dist_att) / COUNTER_LOW_POP_DIST_M
            z_target_m = low_m + frac * (0.65 - low_m)
        throttle = self._counter_altitude_throttle_z(z_target_m, 1.0)
        down = self.tof_mm[SWARM_TOF_DOWN]
        if down != SWARM_TOF_NONE and down < COUNTER_DIVE_CLEARANCE_MM:
            throttle = float(MOTOR_MAX)
        self.counter_phase = "low_charge"
        return roll_sp, pitch_sp, yaw_sp, throttle

    def _counter_high_descend(self, dt: float, tx: float, ty: float
                              ) -> Tuple[float, float, float, float]:
        self._counter_rate_mode = False
        t = self._now - self.evasion_start
        seed = 0.9 * self.drone_id + 2.1
        tau2 = 2.0 * math.pi
        if float(self.up[2]) < 0.55:
            self.counter_phase = "high_descend"
            return self._counter_righting_command(dt, tx, ty, 0.65)
        z = float(self.position[2])
        vz = float(self.velocity[2])
        if z <= 0.78 and vz > -1.0:
            self.counter_phase = "high_attack"
        else:
            self.counter_phase = "high_descend"
        weave = 0.35 * math.sin(tau2 * 2.0 * t + seed)
        roll_sp, pitch_sp, yaw_sp = self._steer_upright_xy(
            tx, ty, COUNTER_HIGH_SPEED_MPS, weave)
        roll_sp = _clamp(
            roll_sp + 18.0 * math.sin(tau2 * 2.4 * t + seed), -40.0, 40.0)
        z_target_m = 0.65
        h = max(0.0, z - z_target_m)
        k_brake = 0.65
        a_brake = max(1.0, self.max_total_thrust * 1.0 /
                      max(0.05, self.effective_mass()) - 9.81)
        v_limit = min(
            COUNTER_DIVE_MAX_MPS,
            math.sqrt(max(0.0, 2.0 * a_brake * k_brake * h)))
        if h > 0.03:
            v_des = -v_limit
        else:
            v_des = _clamp((z_target_m - z) * 6.0, -2.0, 2.0)
        a_ff = 0.0
        if v_des < -1e-3:
            a_ff = (a_brake * k_brake * max(0.0, -vz) /
                    max(0.30, v_limit))
        a_z = _clamp(a_ff + 14.0 * (v_des - vz), -22.0, 12.0)
        reverse_frac = 1.0 if z >= 0.85 else 0.60
        if z < 0.35:
            throttle = float(MOTOR_MAX)
        else:
            throttle = self._thrust_throttle_for_az(a_z, reverse_frac)
        return roll_sp, pitch_sp, yaw_sp, throttle

    def _counter_high_guidance(self, dt: float, tx: float, ty: float
                               ) -> Tuple[float, float, float, float]:
        self._counter_rate_mode = False
        t = self._now - self.evasion_start
        seed = 0.9 * self.drone_id + 2.1
        tau2 = 2.0 * math.pi
        ceiling = self.counter_ceiling_z
        phase = self.counter_phase
        if (float(self.up[2]) < 0.55 and
                phase in ("idle", "", "dive", "high_climb",
                          "high_overfly", "high_descend")):
            if phase in ("idle", "", "dive"):
                self.counter_phase = ("high_climb"
                                      if ceiling is not None else "high_overfly")
            return self._counter_righting_command(dt, tx, ty, 0.80)
        if ceiling is None:
            # No usable ceiling (outdoor / very low ceiling): high aerobatic
            # overfly and rear descent.
            alt = max(0.80, float(self.counter_high_alt_m))
            if phase in ("idle", "", "dive", "high_overfly"):
                self.counter_phase = "high_overfly"
                weave = 0.55 * math.sin(tau2 * 1.5 * t + seed)
                roll_sp, pitch_sp, yaw_sp = self._steer_upright_xy(
                    tx, ty, COUNTER_HIGH_SPEED_MPS, weave)
                # Mandatory aerobatics: barrel-roll weave + pitch jinks.
                roll_sp = _clamp(
                    roll_sp + 34.0 * math.sin(tau2 * 1.8 * t + seed * 1.3),
                    -55.0, 55.0)
                pitch_sp = _clamp(
                    pitch_sp + 9.0 * math.sin(tau2 * 2.6 * t + seed * 0.7),
                    -38.0, 38.0)
                throttle = self._counter_altitude_throttle_z(alt, 1.0)
                rear = self.counter_rear_xy
                if (rear is not None and
                        math.hypot(self.position[0] - rear[0],
                                   self.position[1] - rear[1]) < 0.80
                        and float(self.position[2]) > 0.55):
                    self.counter_phase = "high_descend"
                    return self._counter_high_descend(dt, tx, ty)
                return roll_sp, pitch_sp, yaw_sp, throttle
            if phase in ("high_descend", "high_attack"):
                return self._counter_high_descend(dt, tx, ty)
            self.counter_phase = "high_overfly"
            return self._counter_high_guidance(dt, tx, ty)

        hold_z = max(0.55, float(ceiling) - COUNTER_CEILING_STANDOFF_M)
        preflip_z = max(0.55, float(ceiling) - 0.55)
        if phase in ("idle", "", "dive", "high_overfly"):
            phase = "high_climb"
            self.counter_phase = phase
        if phase == "high_climb":
            weave = 0.45 * math.sin(tau2 * 1.5 * t + seed)
            roll_sp, pitch_sp, yaw_sp = self._steer_upright_xy(
                tx, ty, COUNTER_HIGH_SPEED_MPS, weave)
            roll_sp = _clamp(
                roll_sp + 24.0 * math.sin(tau2 * 1.9 * t + seed * 1.3),
                -42.0, 42.0)
            pitch_sp = _clamp(
                pitch_sp + 6.0 * math.sin(tau2 * 2.3 * t + seed * 0.7),
                -36.0, 36.0)
            throttle = self._counter_altitude_throttle_z(preflip_z, 1.0)
            if (float(self.position[2]) >= preflip_z - 0.05 and
                    float(self.velocity[2]) >= -0.4):
                self.counter_phase = "high_flip"
            return roll_sp, pitch_sp, yaw_sp, throttle
        if phase in ("high_flip", "high_transit", "high_rear_flip"):
            inverted = phase != "high_rear_flip"
            if phase == "high_flip" and float(self.up[2]) <= -0.70:
                self.counter_phase = "high_transit"
                phase = "high_transit"
            if phase == "high_transit":
                rear = self.counter_rear_xy
                if (rear is not None and
                        math.hypot(self.position[0] - rear[0],
                                   self.position[1] - rear[1]) < 0.80):
                    self.counter_phase = "high_rear_flip"
                    phase = "high_rear_flip"
                    inverted = False
            if phase == "high_rear_flip" and float(self.up[2]) >= 0.70:
                self.counter_phase = "high_descend"
                if getattr(self, "_counter_release_pending", False):
                    self.clear_counterattack()
                    return (0.0, 0.0, 0.0,
                            self._counter_altitude_throttle_z(0.75, 1.0))
                return self._counter_high_descend(dt, tx, ty)
            z_target = hold_z
            if phase == "high_transit":
                z_target += 0.04 * math.sin(tau2 * 1.7 * t + seed)
            throttle = self._counter_quat_flight(
                dt, tx, ty, z_target, inverted=inverted,
                speed_mps=COUNTER_HIGH_SPEED_MPS)
            return 0.0, 0.0, 0.0, throttle
        if phase in ("high_descend", "high_attack"):
            return self._counter_high_descend(dt, tx, ty)
        self.counter_phase = "high_climb"
        return self._counter_high_guidance(dt, tx, ty)

    def _counter_by_role(self) -> str:
        if self.swarm_role in ("ram", "pyro"):
            return "low"
        return "high"

    def _counter_should_fall_through(self) -> bool:
        phase = self.counter_phase
        if phase in ("low_attack", "high_attack"):
            return True
        team = self.counter_team or self._counter_by_role()
        if team == "low":
            return bool(self.training_sprint or self.payload_run or
                        self.payload_loop_active)
        return False

    def _counterattack_guidance(self, dt: float,
                                target: Optional[Sequence[float]] = None
                                ) -> Tuple[float, float, float, float]:
        """Fight back under fire: dive, split, charge / ceiling envelopment."""
        self._counter_rate_mode = False
        pos = self.position
        tx = ty = None
        if target is not None:
            try:
                tx, ty = float(target[0]), float(target[1])
            except Exception:
                tx = ty = None
        if tx is None:
            ref = self.counter_target_xy or self.evasion_source
            if ref is not None:
                tx, ty = float(ref[0]), float(ref[1])
        if tx is None:
            tx, ty = float(pos[0]), float(pos[1])
        team = self.counter_team or self._counter_by_role()
        phase = self.counter_phase
        # Phase A: targeted drones drop under the line of fire first.
        if (self.under_fire() and float(self.up[2]) > 0.25 and
                phase in ("idle", "", "dive", "brake") and
                float(pos[2]) > COUNTER_DIVE_ALT_MM / 1000.0 + 0.06):
            return self._counter_dive_guidance(dt, tx, ty)
        if phase in ("idle", "", "dive", "brake"):
            if team == "low":
                self.counter_phase = "low_charge"
            elif self.counter_ceiling_z is not None:
                self.counter_phase = "high_climb"
            else:
                self.counter_phase = "high_overfly"
        if team == "low":
            return self._counter_low_guidance(dt, tx, ty)
        return self._counter_high_guidance(dt, tx, ty)

    def _evasion_guidance(self, dt: float) -> Tuple[float, float, float, float]:
        """Backward-compatible wrapper: incoming fire now starts a counter-attack."""
        return self._counterattack_guidance(dt, None)

    def _return_home_guidance(self, dt: float) -> Tuple[float, float, float, float]:
        """Autopilot to the charge dock pad (defaults to launch/home position)."""
        target = self.dock_pos if self.dock_pos is not None else self.home_pos
        dx = target[0] - self.position[0]
        dy = target[1] - self.position[1]
        dist = math.hypot(dx, dy)
        yaw_des = math.degrees(math.atan2(-dy, dx))
        yaw_err = _wrap_deg(yaw_des - self.yaw_cw_deg)
        vel = self.velocity
        if dist > 0.7:
            yaw_sp = _clamp(yaw_err * 1.8, -55.0, 55.0)
        else:
            yaw_sp = 0.0
        kp, kd, vmax = 2.2, 1.0, 1.2
        vdx = kp * dx - kd * vel[0]
        vdy = kp * dy - kd * vel[1]
        spd = math.hypot(vdx, vdy)
        if spd > vmax:
            vdx *= vmax / spd
            vdy *= vmax / spd
        v_fwd = vdx * self.forward[0] + vdy * self.forward[1]
        v_right = -(vdx * self.left[0] + vdy * self.left[1])
        pitch_sp = _clamp(-v_fwd * 9.0, -14.0, 14.0)
        roll_sp = _clamp(v_right * 9.0, -14.0, 14.0)
        front = self.tof_mm[SWARM_TOF_FRONT]
        if (front != SWARM_TOF_NONE and float(front) < 380.0 and
                (self.velocity[0] * self.forward[0] +
                 self.velocity[1] * self.forward[1]) > 0.25):
            left = self.tof_mm[SWARM_TOF_LEFT]
            right = self.tof_mm[SWARM_TOF_RIGHT]
            lv = 4000.0 if left == SWARM_TOF_NONE else float(left)
            rv = 4000.0 if right == SWARM_TOF_NONE else float(right)
            pitch_sp = max(pitch_sp, 4.0)
            yaw_sp = -70.0 if lv >= rv else 70.0
        throttle_cmd = self._autonomous_altitude_throttle(dt, 500.0)
        return roll_sp, pitch_sp, yaw_sp, throttle_cmd

    def _training_guidance(self, dt: float, target: Tuple[float, float, float]
                           ) -> Tuple[float, float, float, float]:
        """Velocity/waypoint autopilot used by the mannequin training scenario."""
        if getattr(self, "damaged_flight", False):
            return self.damaged_flight_guidance(target)
        if self.policy_guidance_fn is not None:
            return self.policy_guidance_fn(self, dt, target)
        self._counter_rate_mode = False
        if self.counterattack_active():
            if self._counter_should_fall_through():
                if self.counter_phase == "low_charge":
                    self.counter_phase = "low_attack"
            else:
                return self._counterattack_guidance(dt, target)
        if self._now < self.collision_recover_until:
            throttle_cmd = self._training_altitude_throttle(dt)
            return 0.0, 0.0, 0.0, throttle_cmd
        tx, ty, _tz = target
        dx = tx - self.position[0]
        dy = ty - self.position[1]
        dist = math.hypot(dx, dy)
        yaw_des = math.degrees(math.atan2(-dy, dx))
        face = getattr(self, "training_face", None)
        if face is not None and not self.training_chase:
            fdx = float(face[0]) - self.position[0]
            fdy = float(face[1]) - self.position[1]
            if math.hypot(fdx, fdy) > 1e-3:
                yaw_des = math.degrees(math.atan2(-fdy, fdx))
        yaw_err = _wrap_deg(yaw_des - self.yaw_cw_deg)
        vel = self.velocity

        if (self.payload_run and self.payload_installed and
                not self.payload_released and not self.training_assess and
                not self.payload_loop_active):
            # Pyrotechnic payload delivery run: straight approach with altitude
            # hold until the scenario starts the toss loop.
            inv = 1.0 / max(dist, 1e-3)
            t_fwd = (dx * self.forward[0] + dy * self.forward[1]) * inv
            t_right = -(dx * self.left[0] + dy * self.left[1]) * inv
            yaw_sp = _clamp(yaw_err * 4.0, -140.0, 140.0)
            pitch_sp = -PAYLOAD_APPROACH_TILT_DEG * _clamp(t_fwd * 2.0, 0.0, 1.0)
            roll_sp = _clamp(t_right * 55.0, -25.0, 25.0)
            # Tilt-aware altitude hold: the attached payload adds mass and the
            # body-axis down ToF ray stretches by 1/cos(tilt).
            mass_ratio = self.effective_mass() / self.base_mass
            tilt_cos = max(0.35, math.cos(math.radians(abs(self.pitch_deg))))
            desired = NAV_HOVER_THROTTLE * mass_ratio / tilt_cos
            down = self.tof_mm[SWARM_TOF_DOWN]
            if down != SWARM_TOF_NONE:
                desired += (NAV_ALT_KP * mass_ratio *
                            (PAYLOAD_APPROACH_ALT_MM / tilt_cos - float(down)))
            desired = _clamp(desired, NAV_THROTTLE_MIN, NAV_THROTTLE_MAX)
            alpha = _clamp(dt * 5.0, 0.0, 1.0)
            self.nav.last_throttle += (desired - self.nav.last_throttle) * alpha
            throttle_cmd = _clamp(self.nav.last_throttle,
                                  NAV_THROTTLE_MIN, NAV_THROTTLE_MAX)
            return roll_sp, pitch_sp, yaw_sp, throttle_cmd

        if self.training_sprint and not self.training_assess:
            # One-way ramming sprint: nose onto the target at the full 60 deg
            # attack tilt, 100 % throttle, straight at the target point.
            inv = 1.0 / max(dist, 1e-3)
            t_fwd = (dx * self.forward[0] + dy * self.forward[1]) * inv
            t_right = -(dx * self.left[0] + dy * self.left[1]) * inv
            yaw_sp = _clamp(yaw_err * 4.0, -140.0, 140.0)
            pitch_sp = -ATTACK_SPRINT_ANGLE_DEG * _clamp(t_fwd * 2.0, 0.0, 1.0)
            roll_sp = _clamp(t_right * 55.0, -25.0, 25.0)
            return roll_sp, pitch_sp, yaw_sp, float(MOTOR_MAX)

        if self.training_assess:
            # Abort engagement: hold a standoff distance and point the FPV
            # camera at the mannequin so the white-flag detector can assess it.
            standoff = 1.65
            yaw_sp = _clamp(yaw_err * 2.4, -70.0, 70.0)
            radial = dist - standoff
            if abs(radial) > 0.12 and dist > 1e-4:
                vmax = 0.9
                speed_cmd = _clamp(radial * 1.6, -vmax, vmax)
                vdx = dx / dist * speed_cmd
                vdy = dy / dist * speed_cmd
            else:
                vdx = -0.8 * vel[0]
                vdy = -0.8 * vel[1]
            v_fwd = vdx * self.forward[0] + vdy * self.forward[1]
            v_right = -(vdx * self.left[0] + vdy * self.left[1])
            pitch_sp = _clamp(-v_fwd * 9.0, -12.0, 12.0)
            roll_sp = _clamp(v_right * 9.0, -12.0, 12.0)
            front = self.tof_mm[SWARM_TOF_FRONT]
            if front != SWARM_TOF_NONE and float(front) < 330.0:
                pitch_sp = max(pitch_sp, 3.0)
            throttle_cmd = self._autonomous_altitude_throttle(dt, 520.0)
            return roll_sp, pitch_sp, yaw_sp, throttle_cmd

        if self.policy_weights is not None:
            if combat_weights_in_trust_region(self.policy_weights):
                return self._policy_guidance(dt, dx, dy, yaw_err)
            if not getattr(self, "_unstable_policy_reported", False):
                print(f"[policy] d{self.drone_id}: learned weights outside the "
                      f"trust region -> heuristic autopilot", flush=True)
                self._unstable_policy_reported = True

        if self.training_chase:
            yaw_sp = _clamp(yaw_err * 2.2, -70.0, 70.0)
        elif dist > 0.8:
            yaw_sp = _clamp(yaw_err * 1.8, -55.0, 55.0)
        else:
            yaw_sp = 0.0  # hold yaw and side-translate onto the waypoint

        # PD velocity controller in world axes, then map to body roll/pitch.
        if self.training_chase:
            kp, kd, vmax = 2.8, 0.8, 2.2
        else:
            kp, kd, vmax = 2.2, 1.0, 1.6
            cqb_v = getattr(self, "cqb_speed_mps", None)
            if cqb_v:
                vmax = _clamp(float(cqb_v), 0.3, 2.6)
        vdx = kp * dx - kd * vel[0]
        vdy = kp * dy - kd * vel[1]
        spd = math.hypot(vdx, vdy)
        if spd > vmax:
            vdx *= vmax / spd
            vdy *= vmax / spd
        v_fwd = vdx * self.forward[0] + vdy * self.forward[1]
        v_right = -(vdx * self.left[0] + vdy * self.left[1])
        pitch_sp = _clamp(-v_fwd * 9.0, -14.0, 14.0)
        roll_sp = _clamp(v_right * 9.0, -14.0, 14.0)

        front = self.tof_mm[SWARM_TOF_FRONT]
        left = self.tof_mm[SWARM_TOF_LEFT]
        right = self.tof_mm[SWARM_TOF_RIGHT]
        forward_speed = (self.velocity[0] * self.forward[0] +
                         self.velocity[1] * self.forward[1])
        if (front != SWARM_TOF_NONE and float(front) < 380.0 and
                forward_speed > 0.25):
            lv = 4000.0 if left == SWARM_TOF_NONE else float(left)
            rv = 4000.0 if right == SWARM_TOF_NONE else float(right)
            pitch_sp = max(pitch_sp, 4.0)  # brake
            yaw_sp = -70.0 if lv >= rv else 70.0

        throttle_cmd = self._training_altitude_throttle(dt)
        return roll_sp, pitch_sp, yaw_sp, throttle_cmd

    def _enter_dock_return(self, now: float) -> None:
        """Switch to RETURN_TO_CHARGE and start dock homing/fallback logic."""
        self.state = SWARM_STATE_RETURN_TO_CHARGE
        self.nav.reset()
        self.charging = False
        self.dock_phase = "HOMING"
        self.dock_landed = False
        self.dock_on_pad = False
        self.dock_homing_start = now
        self.dock_descend_start = -1e9
        self.emerg_throttle = max(self.active_throttle, float(MOTOR_IDLE))
        self.state_enter_time = now

    def step_control(self, now: float, dt: float, radio=None,
                     target_pos: Optional[Tuple[float, float, float]] = None) -> None:
        self._read_pose()
        self._now = now
        self.radar_guidance_active = False
        if (now - self.last_tof_time) >= TOF_UPDATE_PERIOD_S:
            self.update_tof(now)
        self._read_pose()
        if self.shot_down:
            self.state = SWARM_STATE_FS_DISARM
            self.await_arm_release = True
            self.have_server = False
            self.server_ctrl = ControlPacket()

        # Link ages (firmware/fc/main.cpp logic).
        server_age_ms = (now - self.last_server_time) * 1000.0 if self.have_server else 1e9
        self._server_age_s = server_age_ms / 1000.0
        server_fresh = server_age_ms <= SERVER_LOSS_AUTONOMY_MS
        if (not self.dead_hand and self.have_server and
                server_age_ms > DEAD_HAND_MS):
            # Mothership lost during the sortie: latch the dead-hand mode.
            self.force_dead_hand(now, triggers_mothership=False)
        swarm_age_ms = (now - self.last_swarm_rx_time) * 1000.0 if self.last_swarm_rx_time > 0 else 1e9
        swarm_fresh = swarm_age_ms <= SERVER_LOSS_AUTONOMY_MS
        full_loss = (server_age_ms > FULL_LOSS_EMERGENCY_MS and
                     swarm_age_ms > FULL_LOSS_EMERGENCY_MS)
        estop_cmd = server_fresh and (self.server_ctrl.flags & CTRL_FLAG_ESTOP) != 0
        battery_critical = (self.battery_mv > 0 and
                            self.battery_mv < BATTERY_CRITICAL_MV)
        battery_return = (self.battery_mv > 0 and
                          self.battery_mv <= BATTERY_RETURN_MV)
        tof_all_fresh = True  # simulator sensors are always present/valid

        roll_cdeg, pitch_cdeg, _bumper_emergency, floor_guard = self._compute_bumper()
        bumper_stale = False

        motors_target = [0, 0, 0, 0]
        motors_active = False
        self.local_guidance = False
        target_flag = False
        prev_state = self.state

        def add_bumper(angle_mode: bool, roll_sp: float, pitch_sp: float) -> Tuple[float, float]:
            if bumper_stale:
                return roll_sp, pitch_sp
            if angle_mode:
                return roll_sp + roll_cdeg / 100.0, pitch_sp + pitch_cdeg / 100.0
            return roll_sp + (roll_cdeg / 100.0) * 2.0, pitch_sp + (pitch_cdeg / 100.0) * 2.0

        # ---------------------------------------------------------- FC FSM
        if self.state == SWARM_STATE_DISARMED:
            motors_active = False
            if (tof_all_fresh and self.arm_count >= ARM_PACKETS_REQUIRED and
                    self.have_server and server_fresh and not estop_cmd and
                    not battery_return):
                self.state = SWARM_STATE_ARMED
                self.mixer.reset()
                self.state_enter_time = now

        elif self.state == SWARM_STATE_ARMED:
            if estop_cmd:
                self.state = SWARM_STATE_FS_DISARM
                self.arm_count = 0
                self.await_arm_release = True
                self.state_enter_time = now
                motors_active = False
            elif (battery_return and
                  self.battery_policy == SWARM_BATTERY_POLICY_RETURN_TO_CHARGE):
                self._enter_dock_return(now)
            elif battery_critical:
                self.state = SWARM_STATE_EMERGENCY_LAND
                self.emerg_start = now
                self.emerg_throttle = max(self.active_throttle, float(MOTOR_IDLE))
                self.state_enter_time = now
            elif server_age_ms > SERVER_LOSS_AUTONOMY_MS:
                self.state = SWARM_STATE_AUTONOMOUS_SWARM
                self.nav.reset()
                self.state_enter_time = now
            else:
                motors_active = True
                ctrl = self.server_ctrl
                angle_mode = (ctrl.flags & CTRL_FLAG_ANGLE_MODE) != 0
                if angle_mode:
                    roll_sp = self.server_ctrl.roll / 100.0
                    pitch_sp = self.server_ctrl.pitch / 100.0
                else:
                    roll_sp = self.server_ctrl.roll / 10.0
                    pitch_sp = self.server_ctrl.pitch / 10.0
                yaw_sp = self.server_ctrl.yaw_rate / 10.0
                throttle_cmd = float(self.server_ctrl.throttle)
                radar = self.radar_intercept
                if ((ctrl.flags & CTRL_FLAG_RADAR_INTERCEPT) != 0 and
                        radar is not None and
                        (now - self.radar_intercept_time) <= 1.0 and
                        (radar.flags & SWARM_RADAR_INTERCEPT_FLAG_VALID) != 0 and
                        (radar.flags & SWARM_RADAR_INTERCEPT_FLAG_ENGAGE) != 0):
                    # Radar-derived pure pursuit: the radar node is assumed to
                    # sit at the launch point (home_pos); the packet gives the
                    # target in its local frame (x forward, y left, z up).
                    self.radar_guidance_active = True
                    angle_mode = True
                    tx = self.home_pos[0] + radar.x_cm / 100.0
                    ty = self.home_pos[1] + radar.y_cm / 100.0
                    tz_mm = _clamp(float(radar.z_cm) * 10.0, 150.0, 1500.0)
                    dx = tx - self.position[0]
                    dy = ty - self.position[1]
                    desired_yaw = math.degrees(math.atan2(-dy, dx))
                    diff = _wrap_deg(desired_yaw - self.yaw_cw_deg)
                    yaw_sp = _clamp(diff * 1.5, -80.0, 80.0)
                    pitch_sp = -8.0 if abs(diff) <= 20.0 else 0.0
                    roll_sp = 0.0
                    throttle_cmd = self._autonomous_altitude_throttle(dt, tz_mm)
                else:
                    self.radar_guidance_active = False
                roll_sp, pitch_sp = add_bumper(angle_mode, roll_sp, pitch_sp)
                if floor_guard and throttle_cmd < FLOOR_GUARD_THROTTLE:
                    throttle_cmd = FLOOR_GUARD_THROTTLE
                roll_sp, pitch_sp = self._apply_neighbor_avoidance(
                    radio, now, angle_mode, roll_sp, pitch_sp,
                    self.roll_deg, self.pitch_deg)
                self.active_throttle = throttle_cmd
                motors_target = self.mixer.update(
                    dt, True, angle_mode, throttle_cmd, roll_sp, pitch_sp, yaw_sp,
                    self.roll_deg, self.pitch_deg, self.roll_rate_dps,
                    self.pitch_rate_dps, self.yaw_rate_dps)

        elif self.state == SWARM_STATE_AUTONOMOUS_SWARM:
            if estop_cmd:
                self.state = SWARM_STATE_FS_DISARM
                self.arm_count = 0
                self.await_arm_release = True
                self.state_enter_time = now
                motors_active = False
            elif (battery_return and
                  self.battery_policy == SWARM_BATTERY_POLICY_RETURN_TO_CHARGE):
                self._enter_dock_return(now)
            elif battery_critical or (self.strict_failsafe and full_loss):
                self.state = SWARM_STATE_EMERGENCY_LAND
                self.emerg_start = now
                self.emerg_throttle = max(self.active_throttle, float(MOTOR_IDLE))
                self.state_enter_time = now
            elif (server_fresh and (self.server_ctrl.flags & CTRL_FLAG_ARM) != 0 and
                  not estop_cmd and self.arm_count >= ARM_PACKETS_REQUIRED):
                self.state = SWARM_STATE_ARMED
                self.mixer.reset()
                self.state_enter_time = now
            else:
                motors_active = True
                loop_tick = self.payload_loop_active
                if loop_tick:
                    t_loop = now - self.payload_loop_start
                    if (not self.payload_released and
                            t_loop >= PAYLOAD_LOOP_RELEASE_DELAY_S):
                        self._release_pyro_payload(now)
                    self.payload_loop_angle += max(0.0, self.pitch_rate_dps) * dt
                    if (self.payload_loop_angle >= 350.0 or
                            t_loop >= PAYLOAD_LOOP_TIMEOUT_S):
                        self.payload_loop_active = False
                        self.mixer.reset()
                        loop_tick = False
                if loop_tick:
                    # Pyrotechnic toss: rate-mode fast pitch loop (beyond the
                    # 45 deg ANGLE clamp by design, one-way attack).  Power is
                    # cut while the airframe is inverted so the loop closes
                    # above the floor.
                    upz = self.up[2]
                    if self.payload_released and upz < 0.35:
                        loop_thr = PAYLOAD_LOOP_INVERTED_THROTTLE
                    else:
                        loop_thr = PAYLOAD_LOOP_THROTTLE
                    self.local_guidance = True
                    self.active_throttle = loop_thr
                    motors_target = self.mixer.update(
                        dt, True, False, loop_thr,
                        0.0, PAYLOAD_LOOP_RATE_DPS, 0.0,
                        self.roll_deg, self.pitch_deg,
                        self.roll_rate_dps, self.pitch_rate_dps,
                        self.yaw_rate_dps,
                        rate_limit=PAYLOAD_LOOP_RATE_DPS)
                else:
                    angle_mode = True
                    det = self.detection
                    det_fresh = det.found and (now - det.timestamp) <= 0.9
                    training_waypoint = self.training_target
                    if (training_waypoint is not None or
                            self.counterattack_active()):
                        self.local_guidance = True
                        target_wp = (training_waypoint
                                     if training_waypoint is not None else
                                     (self.position[0], self.position[1], 0.55))
                        roll_sp, pitch_sp, yaw_sp, throttle_cmd = self._training_guidance(
                            dt, target_wp)
                    elif det_fresh:
                        self.local_guidance = True
                        target_flag = True
                        err_x, err_y = det.err_x, det.err_y
                        roll_sp = _clamp(err_x * 22.0, -15.0, 15.0)
                        pitch_sp = _clamp(-err_y * 22.0, -15.0, 15.0)
                        if det.dist_mm > 0:
                            approach = -(float(det.dist_mm) - 600.0) / 1000.0 * 10.0
                            pitch_sp = _clamp(pitch_sp + _clamp(approach, -12.0, 12.0),
                                              -18.0, 18.0)
                        yaw_sp = _clamp(err_x * 70.0, -80.0, 80.0)
                        alt_target = float(self.altitude_layer_mm)
                        throttle_cmd = self._autonomous_altitude_throttle(dt, alt_target)
                    else:
                        self.local_guidance = False
                        now_ms = now * 1000.0
                        nav_out = self.nav.update(
                            dt, now_ms, self.tof_mm, tof_all_fresh,
                            self.yaw_cw_deg, self.altitude_layer_mm)
                        roll_sp = nav_out.roll_deg
                        pitch_sp = nav_out.pitch_deg
                        yaw_sp = nav_out.yaw_rate_dps
                        throttle_cmd = nav_out.throttle
                        # Steer toward a target location shared by a neighbour
                        # over ESP-NOW when the robot itself cannot see it yet.
                        shared = getattr(self, "_shared_target", None)
                        if shared is not None and self.nav.state == 1 and \
                                self.tof_mm[SWARM_TOF_FRONT] != SWARM_TOF_NONE and \
                                self.tof_mm[SWARM_TOF_FRONT] > NAV_FRONT_SLOW_MM:
                            dx = shared[0] - self.position[0]
                            dy = shared[1] - self.position[1]
                            desired_yaw = math.degrees(math.atan2(-dy, dx))
                            diff = _wrap_deg(desired_yaw - self.yaw_cw_deg)
                            if abs(diff) > 12.0:
                                yaw_sp = _clamp(diff * 1.5, -55.0, 55.0)
                    roll_sp, pitch_sp = add_bumper(True, roll_sp, pitch_sp)
                    if (floor_guard and throttle_cmd < FLOOR_GUARD_THROTTLE and
                            float(self.up[2]) > 0.3):
                        throttle_cmd = FLOOR_GUARD_THROTTLE
                    roll_sp, pitch_sp = self._apply_neighbor_avoidance(
                        radio, now, True, roll_sp, pitch_sp,
                        self.roll_deg, self.pitch_deg)
                    self.active_throttle = throttle_cmd
                    sprint = (self.training_sprint and not self.training_assess and
                              (not self.payload_installed or self.payload_released))
                    if self._counter_rate_mode:
                        rr, pr, yr = self._counter_rate_cmds
                        motors_target = self.mixer.update(
                            dt, True, False, throttle_cmd, rr, pr, yr,
                            self.roll_deg, self.pitch_deg,
                            self.roll_rate_dps, self.pitch_rate_dps,
                            self.yaw_rate_dps,
                            rate_limit=COUNTER_MAX_RATE_DPS)
                    else:
                        motors_target = self.mixer.update(
                            dt, True, True, throttle_cmd, roll_sp, pitch_sp, yaw_sp,
                            self.roll_deg, self.pitch_deg, self.roll_rate_dps,
                            self.pitch_rate_dps, self.yaw_rate_dps,
                            pitch_limit=max(
                                ATTACK_SPRINT_ANGLE_DEG if sprint else
                                MAX_ANGLE_SETPOINT_DEG,
                                self.angle_limit_deg),
                            roll_limit=max(MAX_ANGLE_SETPOINT_DEG,
                                           self.angle_limit_deg))

        elif self.state == SWARM_STATE_RETURN_TO_CHARGE:
            motors_active = True
            # Operator LAST_PASS override: resume mission when server guides.
            if (server_fresh and
                    self.battery_policy == SWARM_BATTERY_POLICY_LAST_PASS and
                    (self.server_ctrl.flags & CTRL_FLAG_ARM) != 0):
                self.state = SWARM_STATE_ARMED
                self.charging = False
                self.dock_phase = "IDLE"
                self.dock_landed = False
                self.dock_on_pad = False
                self.mixer.reset()
                self.state_enter_time = now
                motors_active = False
            else:
                target = (self.dock_pos if self.dock_pos is not None
                          else self.home_pos)
                dock_usable = bool(self.dock_available) and \
                    self.dock_pos is not None
                dx = target[0] - self.position[0]
                dy = target[1] - self.position[1]
                dist_dock = math.hypot(dx, dy)
                down = self.tof_mm[SWARM_TOF_DOWN]
                landed_now = (down != SWARM_TOF_NONE and
                              down < DOCK_LANDED_DOWN_MM)

                if not dock_usable or self.dock_phase == "FALLBACK_DESCEND":
                    if self.dock_phase != "FALLBACK_DESCEND":
                        self.dock_phase = "FALLBACK_DESCEND"
                        self.dock_descend_start = now
                        self.dock_on_pad = False
                        self.emerg_throttle = max(self.active_throttle,
                                                  float(MOTOR_IDLE))
                    if (landed_now or
                            (now - self.dock_descend_start) >
                            self.dock_land_timeout_s):
                        self.state = SWARM_STATE_FS_DISARM
                        self.arm_count = 0
                        self.await_arm_release = True
                        self.charging = False
                        self.dock_landed = False
                        self.dock_phase = ("FALLBACK_LANDED" if landed_now
                                           else "TIMEOUT")
                        self.state_enter_time = now
                        motors_active = False
                    else:
                        self.emerg_throttle = max(
                            float(MOTOR_IDLE),
                            self.emerg_throttle - DOCK_DESCEND_RATE * dt)
                        self.active_throttle = self.emerg_throttle
                        motors_target = self.mixer.update(
                            dt, True, True, self.emerg_throttle, 0.0, 0.0,
                            0.0, self.roll_deg, self.pitch_deg,
                            self.roll_rate_dps, self.pitch_rate_dps,
                            self.yaw_rate_dps)
                elif (dist_dock > self.dock_pad_radius_m and
                      (now - self.dock_homing_start) >
                      self.dock_homing_timeout_s):
                    # Homing timeout -> safe controlled descent at current point.
                    self.dock_phase = "FALLBACK_DESCEND"
                    self.dock_descend_start = now
                    self.dock_on_pad = False
                    self.emerg_throttle = max(self.active_throttle,
                                              float(MOTOR_IDLE))
                    self.active_throttle = self.emerg_throttle
                    motors_target = self.mixer.update(
                        dt, True, True, self.emerg_throttle, 0.0, 0.0, 0.0,
                        self.roll_deg, self.pitch_deg, self.roll_rate_dps,
                        self.pitch_rate_dps, self.yaw_rate_dps)
                elif dist_dock <= self.dock_pad_radius_m:
                    if self.dock_phase != "DESCEND":
                        self.dock_phase = "DESCEND"
                        self.dock_descend_start = now
                        self.emerg_throttle = max(self.active_throttle,
                                                  float(MOTOR_IDLE))
                    if landed_now:
                        self.state = SWARM_STATE_CHARGING
                        self.charging = True
                        self.dock_phase = "CHARGING"
                        self.dock_landed = True
                        self.dock_on_pad = True
                        self.charge_current_ma = self.dock_charge_current_ma
                        self.charge_voltage_mv = self.battery_mv
                        self.arm_count = 0
                        self.await_arm_release = True
                        self.state_enter_time = now
                        motors_active = False
                    elif (now - self.dock_descend_start) > \
                            self.dock_land_timeout_s:
                        self.state = SWARM_STATE_FS_DISARM
                        self.arm_count = 0
                        self.await_arm_release = True
                        self.charging = False
                        self.dock_landed = False
                        self.dock_phase = "TIMEOUT"
                        self.state_enter_time = now
                        motors_active = False
                    else:
                        self.emerg_throttle = max(
                            float(MOTOR_IDLE),
                            self.emerg_throttle - DOCK_DESCEND_RATE * dt)
                        self.active_throttle = self.emerg_throttle
                        # Keep the airframe centred over the pad while
                        # descending (horizontal guidance only).
                        roll_sp, pitch_sp, yaw_sp, _thr = \
                            self._return_home_guidance(dt)
                        roll_sp, pitch_sp = add_bumper(
                            True, roll_sp, pitch_sp)
                        roll_sp, pitch_sp = self._apply_neighbor_avoidance(
                            radio, now, True, roll_sp, pitch_sp,
                            self.roll_deg, self.pitch_deg)
                        motors_target = self.mixer.update(
                            dt, True, True, self.emerg_throttle, roll_sp,
                            pitch_sp, yaw_sp, self.roll_deg, self.pitch_deg,
                            self.roll_rate_dps, self.pitch_rate_dps,
                            self.yaw_rate_dps)
                else:
                    self.dock_phase = "HOMING"
                    roll_sp, pitch_sp, yaw_sp, throttle_cmd = \
                        self._return_home_guidance(dt)
                    roll_sp, pitch_sp = add_bumper(True, roll_sp, pitch_sp)
                    if floor_guard and throttle_cmd < FLOOR_GUARD_THROTTLE:
                        throttle_cmd = FLOOR_GUARD_THROTTLE
                    roll_sp, pitch_sp = self._apply_neighbor_avoidance(
                        radio, now, True, roll_sp, pitch_sp,
                        self.roll_deg, self.pitch_deg)
                    self.active_throttle = throttle_cmd
                    motors_target = self.mixer.update(
                        dt, True, True, throttle_cmd, roll_sp, pitch_sp,
                        yaw_sp, self.roll_deg, self.pitch_deg,
                        self.roll_rate_dps, self.pitch_rate_dps,
                        self.yaw_rate_dps)

        elif self.state == SWARM_STATE_CHARGING:
            motors_active = False
            self.charging = True
            self.dock_landed = True
            self.dock_on_pad = True
            self.dock_phase = "CHARGING"
            self.charge_current_ma = (self.dock_charge_current_ma
                                      if self.battery_used_mah > 0.0
                                      else 0.0)
            self.charge_voltage_mv = self.battery_mv
            if (self.battery_mv >=
                    BATTERY_RETURN_MV + DOCK_UNDOCK_HYSTERESIS_MV):
                self.state = SWARM_STATE_DISARMED
                self.charging = False
                self.dock_phase = "UNDOCK_READY"
                self.charge_current_ma = 0.0
                self.arm_count = 0
                self.state_enter_time = now

        elif self.state in (SWARM_STATE_EMERGENCY_LAND, SWARM_STATE_FS_DESCEND):
            motors_active = True
            if self.emerg_throttle <= 0.0:
                self.emerg_throttle = max(self.active_throttle, float(MOTOR_IDLE))
            self.emerg_throttle = max(float(MOTOR_IDLE),
                                      self.emerg_throttle - 180.0 * dt)
            down = self.tof_mm[SWARM_TOF_DOWN]
            landed = (down != SWARM_TOF_NONE and 0 < down < 80)
            if landed or (now - self.emerg_start) > 3.5:
                self.state = SWARM_STATE_FS_DISARM
                self.arm_count = 0
                self.await_arm_release = True
                self.state_enter_time = now
                motors_active = False
            else:
                self.active_throttle = self.emerg_throttle
                motors_target = self.mixer.update(
                    dt, True, True, self.emerg_throttle, 0.0, 0.0, 0.0,
                    self.roll_deg, self.pitch_deg, self.roll_rate_dps,
                    self.pitch_rate_dps, self.yaw_rate_dps)

        elif self.state == SWARM_STATE_FS_DISARM:
            motors_active = False
            if (not self.await_arm_release and
                    self.arm_count >= ARM_PACKETS_REQUIRED and
                    self.have_server and server_fresh and not estop_cmd and
                    not battery_critical):
                self.state = SWARM_STATE_DISARMED
                self.state_enter_time = now

        elif self.state == SWARM_STATE_ERROR:
            motors_active = False

        if self.state != prev_state:
            self.mixer.reset() if self.state in (
                SWARM_STATE_ARMED, SWARM_STATE_DISARMED) else None

        self.target_found_flag = target_flag
        if self.detection.found and (now - self.detection.timestamp) <= 0.9:
            self.target_found_flag = True

        # ------------------------------------------------ motor spin-up lag
        tau = 0.05 if motors_active else 0.08
        alpha = 1.0 - math.exp(-dt / tau)
        for i in range(MOTOR_COUNT):
            target = float(motors_target[i]) if motors_active else 0.0
            self.motors_actual[i] += (target - self.motors_actual[i]) * alpha
        if not motors_active:
            self.mixer.reset()

        # ------------------------------------------------ rigid-body forces
        # Bidirectional propulsion: signed motor commands map to signed thrust
        # (negative = reverse thrust, used for the counter-attack dive / inverted
        # ceiling hold).
        motor_thrust = self.max_total_thrust / 4000.0
        thrusts = [motor_thrust * self.motors_actual[i]
                   for i in range(MOTOR_COUNT)]
        total_thrust = sum(thrusts) * self.weather.thrust_factor()
        up = self.up
        # Aerodynamic drag relative to the local air mass (wind + gusts).
        wind = self.weather.wind_at(now) if self.weather is not None else (0.0, 0.0, 0.0)
        self.last_wind = wind
        vx, vy, vz = self.velocity
        rvx, rvy, rvz = vx - wind[0], vy - wind[1], vz - wind[2]
        speed = math.sqrt(rvx * rvx + rvy * rvy + rvz * rvz)
        drag = (-(self.drag_quad * speed + 0.12) * rvx,
                -(self.drag_quad * speed + 0.12) * rvy,
                -(self.drag_quad * speed + 1.0) * rvz)
        force_world = (
            up[0] * total_thrust + drag[0],
            up[1] * total_thrust + drag[1],
            up[2] * total_thrust + drag[2],
        )

        # Torques from motor thrust differentials (body frame).
        t1, t2, t3, t4 = thrusts
        tau_roll = self.arm_roll * (t2 + t4 - t1 - t3)
        tau_pitch_noseup = self.arm_pitch * (t1 + t2 - t3 - t4)
        tau_yaw_cw = self.yaw_arm * (t2 + t3 - t1 - t4)
        # Gust/weather-vane disturbance torque around the airframe.
        gust = math.hypot(wind[0], wind[1])
        if gust > 1e-6:
            body_wind = qrot(qconj(self.orientation), (wind[0], wind[1], wind[2]))
            tau_gust = (0.0025 * body_wind[1],
                        -0.0025 * body_wind[0],
                        0.0015 * (body_wind[0] - body_wind[1]))
        else:
            tau_gust = (0.0, 0.0, 0.0)
        torque_body = (tau_roll + tau_gust[0],
                       -tau_pitch_noseup + tau_gust[1],
                       -tau_yaw_cw + tau_gust[2])
        torque_world = qrot(self.orientation, torque_body)

        try:
            p.applyExternalForce(
                self.body_id, -1, force_world, self.position,
                p.WORLD_FRAME, physicsClientId=self.client)
            p.applyExternalTorque(
                self.body_id, -1, torque_world,
                p.WORLD_FRAME, physicsClientId=self.client)
        except Exception:
            pass

        # Specific force for the simulated accelerometer (body frame, g).
        g_vec = (0.0, 0.0, 9.81)
        eff_mass = max(0.05, self.effective_mass())
        specific_world = (
            force_world[0] / eff_mass + g_vec[0],
            force_world[1] / eff_mass + g_vec[1],
            force_world[2] / eff_mass + g_vec[2],
        )
        acc_body = qrot(qconj(self.orientation), specific_world)
        self.last_accel_g = (acc_body[0] / 9.81, acc_body[1] / 9.81, acc_body[2] / 9.81)

        # ---------------------------------------------------- battery model
        if self.charging and self.state == SWARM_STATE_CHARGING:
            # Dock charger: replace used charge at the configured current.
            self.charge_current_ma = self.dock_charge_current_ma
            charge_mah = self.charge_current_ma * dt / 3600.0
            self.battery_used_mah = max(0.0, self.battery_used_mah - charge_mah)
            frac = _clamp(1.0 - self.battery_used_mah /
                          max(1.0, self.battery_capacity_mah), 0.0, 1.0)
            pack_mv = 6600.0 + 1800.0 * frac
            self.battery_mv = int(_clamp(pack_mv, 0.0, 9000.0))
            self.charge_voltage_mv = self.battery_mv
            if frac >= 1.0:
                self.charge_current_ma = 0.0
        else:
            avg_motor = sum(self.motors_actual) / 4.0 if motors_active else 0.0
            current_a = 0.35 + 14.0 * (avg_motor / 1000.0)
            self.battery_used_mah += current_a * dt * 1000.0 / 3600.0
            frac = _clamp(1.0 - self.battery_used_mah /
                          max(1.0, self.battery_capacity_mah), 0.0, 1.0)
            pack_mv = 6600.0 + 1800.0 * frac - min(350.0, current_a * 30.0)
            self.battery_mv = int(_clamp(pack_mv, 0.0, 9000.0))
            self.charge_current_ma = 0.0
            self.charge_voltage_mv = self.battery_mv

    # --------------------------------------------------------------- packets
    def make_telemetry(self, now: float) -> Tuple[TelemetryPacket, bytes]:
        self._read_pose()
        server_fresh = (self.have_server and
                        (now - self.last_server_time) * 1000.0 <= SERVER_LOSS_AUTONOMY_MS)
        swarm_fresh = (self.last_swarm_rx_time > 0 and
                       (now - self.last_swarm_rx_time) * 1000.0 <= SERVER_LOSS_AUTONOMY_MS)
        flags = TELEM_FLAG_IMU_OK | TELEM_FLAG_TOF_OK | TELEM_FLAG_FLOW_OK
        if server_fresh or swarm_fresh:
            flags |= TELEM_FLAG_LINK_OK
        if self.state == SWARM_STATE_AUTONOMOUS_SWARM:
            flags |= TELEM_FLAG_AUTONOMOUS
        if self.state in (SWARM_STATE_EMERGENCY_LAND, SWARM_STATE_FS_DESCEND,
                          SWARM_STATE_FS_DISARM):
            flags |= TELEM_FLAG_FAILSAFE
        if self.state in (SWARM_STATE_EMERGENCY_LAND, SWARM_STATE_FS_DESCEND):
            flags |= TELEM_FLAG_EMERGENCY
        det_fresh = self.detection.found and (now - self.detection.timestamp) <= 0.9
        if self.target_found_flag or det_fresh:
            flags |= TELEM_FLAG_TARGET_FOUND

        link_age_ms = 65535
        if self.have_server:
            link_age_ms = int(min(65535, max(0.0, (now - self.last_server_time) * 1000.0)))
        down = self.tof_mm[SWARM_TOF_DOWN]
        altitude_m = (float(down) / 1000.0) if down != SWARM_TOF_NONE else -1.0

        seq = self.telemetry_seq & 0xFFFF
        self.telemetry_seq = (self.telemetry_seq + 1) & 0xFFFF
        pkt = TelemetryPacket(
            drone_id=self.drone_id,
            state=self.state,
            flags=flags,
            seq=seq,
            link_age_ms=link_age_ms,
            timestamp_us=int(now * 1_000_000.0) & 0xFFFFFFFF,
            roll_deg=self.roll_deg,
            pitch_deg=self.pitch_deg,
            yaw_deg=self.yaw_cw_deg,
            gyro_dps=(self.roll_rate_dps, self.pitch_rate_dps, self.yaw_rate_dps),
            accel_g=self.last_accel_g,
            altitude_m=altitude_m,
            flow_vx_mps=self.body_velocity[0],
            flow_vy_mps=self.body_velocity[1],
            motor=(int(self.motors_actual[0]), int(self.motors_actual[1]),
                   int(self.motors_actual[2]), int(self.motors_actual[3])),
            dist_mm=tuple(int(x) for x in self.tof_mm),  # type: ignore
            battery_mv=self.battery_mv,
        )
        raw = pkt.pack()
        self.last_telemetry_bytes = raw
        return pkt, raw

    def make_cam_status(self, now: float, active_fps: int) -> Tuple[CamStatusPacket, bytes]:
        fps, quality, frame_size, width, height, _cvq = self.effective_cam_config()
        seq = self.cam_status_seq & 0xFFFF
        self.cam_status_seq = (self.cam_status_seq + 1) & 0xFFFF
        pkt = CamStatusPacket(
            drone_id=self.drone_id,
            cam_ok=1,
            active_fps=int(_clamp(active_fps, 0, 60)),
            jpeg_quality=int(_clamp(quality, 0, 63)),
            frame_size=frame_size,
            drop_ratio=0,
            reserved=0,
            seq=seq,
            width=width,
            height=height,
            timestamp_ms=int(now * 1000.0) & 0xFFFFFFFF,
        )
        raw = pkt.pack()
        self.last_cam_status_bytes = raw
        return pkt, raw

    # --------------------------------------------------------------- contacts
    def update_contacts(self, maze, now: float) -> None:
        touching = False
        contact_impulse = False
        try:
            contacts = p.getContactPoints(bodyA=self.body_id, physicsClientId=self.client)
        except Exception:
            contacts = None
        for cp in contacts or ():
            other = cp[2]
            if other == self.body_id:
                continue
            if cp[9] > 0.0:
                contact_impulse = True
                if other in maze.wall_ids or other in maze.obstacle_ids:
                    touching = True
        self.touching_wall = touching
        if not self.shot_down and contact_impulse:
            # Duct guards / bumpers absorb the impact: bleed off the collision
            # spin instead of letting the airframe tumble upside down and get
            # stuck on the floor (which looked like a lost drone).
            try:
                lin, ang = p.getBaseVelocity(
                    self.body_id, physicsClientId=self.client)
                p.resetBaseVelocity(
                    self.body_id, lin,
                    (ang[0] * 0.1, ang[1] * 0.1, ang[2] * 0.35),
                    physicsClientId=self.client)
            except Exception:
                pass
        if touching:
            if not self._touching_wall and (now - self._last_wall_touch_time) > 0.25:
                self.wall_touches += 1
                self._last_wall_touch_time = now
        self._touching_wall = touching

    # ---------------------------------------------------------------- reset
    def reset(self, start_pos: Sequence[float], now: float) -> None:
        pos = (float(start_pos[0]), float(start_pos[1]), float(start_pos[2]))
        self.start_pos = pos
        self.home_pos = pos
        self.dock_pos = pos
        p.resetBasePositionAndOrientation(
            self.body_id, pos, (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
        p.resetBaseVelocity(
            self.body_id, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
            physicsClientId=self.client)
        self.state = SWARM_STATE_DISARMED
        self.server_ctrl = ControlPacket()
        self.arm_count = 0
        self.await_arm_release = False
        self.active_throttle = float(MOTOR_IDLE)
        self.emerg_throttle = float(MOTOR_IDLE)
        self.motors_actual = [0.0, 0.0, 0.0, 0.0]
        self.mixer.reset()
        self.nav.reset()
        self.detection = TargetDetection()
        self.target_found_flag = False
        self.local_guidance = False
        self.training_chase = False
        self.training_assess = False
        self.training_sprint = False
        self.training_face = None
        self.cqb_speed_mps = None
        self.cqb_tactic = ""
        self.payload_kind = None
        self.taser_installed = False
        self.taser_charges = 0
        self.kamikaze_mode = False
        self.base_return = False
        self.training_land = False
        self.dead_hand = False
        self.dead_hand_since = 0.0
        self.battery_policy = SWARM_BATTERY_POLICY_RETURN_TO_CHARGE
        self.charging = False
        self.emag_recharging = False
        self.emag_recharge_until = -1.0
        self.emag_cooldown_until = -1e9
        self.dock_available = True
        self.dock_phase = "IDLE"
        self.dock_landed = False
        self.dock_on_pad = False
        self.dock_homing_start = 0.0
        self.dock_descend_start = -1e9
        self.dock_homing_timeout_s = DOCK_HOMING_TIMEOUT_S
        self.dock_land_timeout_s = DOCK_LAND_TIMEOUT_S
        self.charge_current_ma = 0.0
        self.charge_voltage_mv = self.battery_full_mv
        self.dock_charge_current_ma = DOCK_CHARGE_CURRENT_MA
        self.autonomous_role = SWARM_ROLE_AUTONOMOUS_SEARCH
        self.pvo_mode = False
        self.ir_fallback_active = False
        self.wall_touches = 0
        self._touching_wall = False
        self.touching_wall = False
        self.battery_used_mah = 0.0
        self.battery_mv = self.battery_full_mv
        self.charge_voltage_mv = self.battery_full_mv
        self.last_tof_time = -1e9
        self.last_control_latency_ms = 0.0
        self.payload_run = False
        self.payload_loop_active = False
        self.payload_released = False
        self.payload_detonated = False
        self.payload_release_time = -1e9
        self.evading_until = -1e9
        self.evasion_start = -1e9
        self.evasion_source: Optional[Tuple[float, float]] = None
        self.evasion_events = 0
        self.under_fire_until = -1e9
        self.counter_team = None
        self.counter_phase = "idle"
        self.counter_target_id = None
        self.counter_target_xy = None
        self.counter_rear_xy = None
        self.counter_ceiling_z = None
        self.counter_high_alt_m = COUNTER_HIGH_OVERFLY_ALT_M
        self._counter_rate_mode = False
        self._counter_rate_cmds = (0.0, 0.0, 0.0)
        self._counter_release_pending = False
        self.shot_down = False
        self.hull_hp = DRONE_HULL_HP
        self.damage_events = 0
        self.last_damage_time = -1e9
        self.optics_blind_until = -1e9
        self.smoke_until = -1e9
        self.sensor_failures = 0
        self.backup_sensor_mode = False
        self.collision_recover_until = -1e9
        self.training_intercept = False
        self.shock_cooldown_until = -1e9
        self.flash_countermeasures = 0
        self.flash_protection_ready_at = -1e9
        self.flash_countermeasure_until = -1e9
        self.blast_events = 0
        self.em_sensor_enabled = True
        self.em_detections = 0
        # Keep policy_guidance_fn / weather / mass across resets: a scenario
        # may reuse one body with a new episode seed.
        self._read_pose()
        self.update_tof(now)
        if self.payload_installed:
            self._remove_pyro_payload()
            self._spawn_pyro_payload()
        if self.standalone:
            self.state = SWARM_STATE_AUTONOMOUS_SWARM
            self.nav.reset()
            self.state_enter_time = now

    # ------------------------------------------------------ pyro payload
    def install_emag_launcher(self, magazine: int = 3) -> None:
        """Install the coilgun / electromagnetic accelerator (3 shots)."""
        self.emag_launcher_installed = True
        self.emag_magazine = int(max(1, magazine))
        self.emag_ammo = self.emag_magazine
        self.emag_shots_fired = 0
        self.emag_cooldown_until = -1e9
        self.emag_recharging = False
        self.emag_recharge_until = -1.0
        self.payload_kind = "coilgun"
        self.kamikaze_mode = False

    def install_taser(self, charges: int = 15) -> None:
        """Install the single taser payload (15 electric strikes)."""
        self.taser_installed = True
        self.taser_charges_max = int(max(1, charges))
        self.taser_charges = self.taser_charges_max
        self.shock_cooldown_until = -1e9
        self.payload_kind = "taser"
        self.kamikaze_mode = False

    def clear_payload(self) -> None:
        """Remove the current payload/loadout, leaving a plain rammer."""
        if self.payload_body_id >= 0 and not self.payload_released:
            try:
                if self.payload_constraint_id >= 0:
                    p.removeConstraint(self.payload_constraint_id,
                                       physicsClientId=self.client)
                p.removeBody(self.payload_body_id,
                             physicsClientId=self.client)
            except Exception:
                pass
        self.payload_body_id = -1
        self.payload_constraint_id = -1
        self.payload_installed = False
        self.payload_released = False
        self.payload_detonated = False
        self.payload_release_time = -1e9
        self.payload_run = False
        self.payload_loop_active = False
        self.payload_loop_start = 0.0
        self.payload_loop_angle = 0.0
        self.emag_launcher_installed = False
        self.emag_ammo = 0
        self.emag_recharging = False
        self.emag_recharge_until = -1.0
        self.emag_cooldown_until = -1e9
        self.taser_installed = False
        self.taser_charges = 0
        self.payload_kind = None
        self.kamikaze_mode = False

    def install_pyro_payload(self) -> None:
        """Install the special pyrotechnic load (enables the toss attack)."""
        self.payload_kind = "pyro"
        self.kamikaze_mode = False
        if self.payload_installed and self.payload_body_id >= 0:
            return
        self.payload_installed = True
        self._spawn_pyro_payload()

    def _spawn_pyro_payload(self) -> None:
        if self.payload_body_id >= 0:
            return
        try:
            col = p.createCollisionShape(
                p.GEOM_CYLINDER, radius=PAYLOAD_RADIUS, height=PAYLOAD_HEIGHT,
                physicsClientId=self.client)
            vis = p.createVisualShape(
                p.GEOM_CYLINDER, radius=PAYLOAD_RADIUS, length=PAYLOAD_HEIGHT,
                rgbaColor=(0.86, 0.09, 0.04, 1.0), physicsClientId=self.client)
            body = p.createMultiBody(
                baseMass=PAYLOAD_MASS, baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[self.position[0], self.position[1],
                              self.position[2] + PAYLOAD_MOUNT_Z],
                physicsClientId=self.client)
            p.setCollisionFilterGroupMask(body, -1, 8, 0,
                                          physicsClientId=self.client)
            cid = p.createConstraint(
                self.body_id, -1, body, -1, p.JOINT_FIXED, [0, 0, 0],
                parentFramePosition=[0.0, 0.0, PAYLOAD_MOUNT_Z],
                childFramePosition=[0.0, 0.0, 0.0],
                physicsClientId=self.client)
        except Exception:
            return
        self.payload_body_id = body
        self.payload_constraint_id = cid
        self.payload_released = False
        self.payload_detonated = False
        self.payload_loop_active = False
        self.payload_loop_start = 0.0
        self.payload_release_time = -1e9

    def _remove_pyro_payload(self) -> None:
        try:
            if self.payload_constraint_id >= 0:
                p.removeConstraint(self.payload_constraint_id,
                                   physicsClientId=self.client)
        except Exception:
            pass
        try:
            if (self.payload_body_id >= 0 and
                    p.isConnected(physicsClientId=self.client)):
                p.removeBody(self.payload_body_id, physicsClientId=self.client)
        except Exception:
            pass
        self.payload_constraint_id = -1
        self.payload_body_id = -1
        self.payload_loop_active = False

    def start_payload_loop(self, now: float) -> None:
        """Start the toss: fast pitch loop, payload released on the way up."""
        if (not self.payload_installed or self.payload_released or
                self.payload_loop_active):
            return
        self.payload_run = False
        self.payload_loop_active = True
        self.payload_loop_start = now
        self.payload_loop_angle = 0.0
        self.mixer.reset()

    def _release_pyro_payload(self, now: float) -> None:
        if (not self.payload_installed or self.payload_released or
                self.payload_body_id < 0):
            return
        try:
            ppos, _ = p.getBasePositionAndOrientation(
                self.payload_body_id, physicsClientId=self.client)
        except Exception:
            self.payload_released = True
            return
        rel = (ppos[0] - self.position[0], ppos[1] - self.position[1],
               ppos[2] - self.position[2])
        w = self.angular_velocity
        tang = (w[1] * rel[2] - w[2] * rel[1],
                w[2] * rel[0] - w[0] * rel[2],
                w[0] * rel[1] - w[1] * rel[0])
        vel = (self.velocity[0] + tang[0], self.velocity[1] + tang[1],
               self.velocity[2] + tang[2])
        try:
            if self.payload_constraint_id >= 0:
                p.removeConstraint(self.payload_constraint_id,
                                   physicsClientId=self.client)
        except Exception:
            pass
        self.payload_constraint_id = -1
        try:
            p.resetBaseVelocity(self.payload_body_id, vel, (0.0, 6.0, 0.0),
                                physicsClientId=self.client)
            p.setCollisionFilterGroupMask(self.payload_body_id, -1, 8, 1,
                                          physicsClientId=self.client)
        except Exception:
            pass
        self.payload_released = True
        self.payload_release_time = now

    def force_dead_hand(self, now: float, triggers_mothership: bool = True) -> None:
        """Latch the 'dead hand' mode: mothership offline, swarm fights on.

        The flag is broadcast in ESP-NOW beacons (BEACON_FLAG_DEAD_HAND) and
        latched until ``reset()``/``clear_dead_hand()`` so the swarm keeps
        operating autonomously for the rest of the combat sortie.
        """
        if not self.dead_hand:
            self.dead_hand = True
            self.dead_hand_since = now
        if triggers_mothership and self.state not in (
                SWARM_STATE_AUTONOMOUS_SWARM, SWARM_STATE_EMERGENCY_LAND,
                SWARM_STATE_FS_DESCEND, SWARM_STATE_FS_DISARM):
            self.state = SWARM_STATE_AUTONOMOUS_SWARM
            self.nav.reset()
            self.state_enter_time = now
        self.local_guidance = True

    def clear_dead_hand(self, now: float) -> None:
        self.dead_hand = False
        self.dead_hand_since = 0.0
        self.mission_lease = None
        self.lease_epoch = -1
        self.lease_seq = -1
        self.battery_policy = SWARM_BATTERY_POLICY_RETURN_TO_CHARGE
        self.charging = False
        self.dock_phase = "IDLE"
        self.dock_landed = False
        self.dock_on_pad = False
        self.charge_current_ma = 0.0
        self.autonomous_role = SWARM_ROLE_AUTONOMOUS_SEARCH

    def force_autonomous(self, now: float) -> None:
        """Used by --standalone (no ground station) to start exploration."""
        self.standalone = True
        self.state = SWARM_STATE_AUTONOMOUS_SWARM
        self.nav.reset()
        self.state_enter_time = now
        self.have_server = False
        self.last_server_time = 0.0


def assign_mixed_roles(drone_list, pyro_count: Optional[int] = None
                       ) -> Dict[int, str]:
    """Assign SWARM combat roles.

    The standard swarm is one drone of each role: ``ram``, ``shock``, ``emag``
    (electromagnetic-accelerator shooter) and ``pyro``.  Larger swarms keep one
    of each role and add extra ``pyro`` airframes.  Pyro drones get the
    pyrotechnic payload installed automatically, emag drones get the 15-round
    launcher.  Scout remains available for explicit sim_runner overrides but
    is not auto-assigned.
    """
    drones = list(drone_list)
    n = len(drones)
    if n <= 0:
        return {}
    if n == 1:
        roles = ["ram"]
    elif n == 2:
        roles = ["ram", "pyro"]
    elif n == 3:
        roles = ["ram", "shock", "pyro"]
    else:
        roles = ["ram", "shock", "emag", "pyro"] + ["pyro"] * (n - 4)
    if pyro_count is not None:
        want_pyro = max(0, min(n, int(pyro_count)))
        have_pyro = roles.count("pyro")
        if want_pyro > have_pyro:
            for i in range(n):
                if want_pyro <= roles.count("pyro"):
                    break
                if roles[i] == "ram":
                    roles[i] = "pyro"
    assigned: Dict[int, str] = {}
    for drone, role in zip(drones, roles):
        drone.swarm_role = role
        if role == "pyro" and hasattr(drone, "install_pyro_payload"):
            drone.install_pyro_payload()
        if role == "emag" and hasattr(drone, "install_emag_launcher"):
            drone.install_emag_launcher()
        if role == "shock" and hasattr(drone, "install_taser"):
            drone.install_taser()
        assigned[int(getattr(drone, "drone_id", len(assigned) + 1))] = role
    return assigned


def assign_unloaded_swarm(drone_list) -> None:
    """Start every drone as a plain rammer; payloads are taken at the base."""
    for drone in drone_list:
        clear = getattr(drone, "clear_payload", None)
        if callable(clear):
            clear()
        drone.swarm_role = "ram"
        drone.payload_kind = None
        drone.kamikaze_mode = False
        drone.base_return = False
        drone.training_land = False
