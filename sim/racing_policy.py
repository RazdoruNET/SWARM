"""High-speed racing policy runtime (12 features -> v_fwd/v_right/yaw).

Kept separate from the combat 3x10 policy: the racing controller needs much
higher speed/tilt/yaw authority and an explicit weight (mass ratio) feature so
one linear policy can handle 420-700 g configurations on the same motors.
"""

from __future__ import annotations

from typing import Sequence, Tuple

from frame_model import BASE_MASS_KG
from policy_runtime import _clamp

RACING_FEATURE_COUNT = 12
RACING_OUTPUT_COUNT = 3
RACING_SHAPE = (RACING_OUTPUT_COUNT, RACING_FEATURE_COUNT)
RACING_ROW_BOUNDS = [(-120.0, 120.0), (-120.0, 120.0), (-320.0, 320.0)]

RACING_FEATURE_NAMES = (
    "t_fwd", "t_right", "v_fwd", "v_right", "front_block",
    "side_bias", "yaw_err", "alt_err", "mass_dev", "turn_ahead",
    "front_clear", "bias",
)

V_MAX_MPS = 8.0
V_RIGHT_MAX_MPS = 6.0
YAW_MAX_DPS = 250.0
TILT_GAIN_DEG_PER_MPS = 5.6
TILT_MAX_DEG = 50.0
TARGET_SCALE_M = 4.0
VEL_FWD_SCALE_MPS = 8.0
VEL_RIGHT_SCALE_MPS = 6.0
FRONT_BLOCK_MM = 1600.0
SIDE_DEFAULT_M = 3.0
ALT_HOLD_MM = 500.0
YAW_ERR_SCALE_DEG = 60.0
MASS_DEV_LIMIT = 0.8


def racing_features(*, t_fwd_m: float, t_right_m: float,
                    v_fwd_mps: float, v_right_mps: float,
                    front_mm, left_mm, right_mm, down_mm,
                    yaw_err_deg: float, mass_kg: float,
                    turn_ahead: float = 0.0) -> list:
    if front_mm is None:
        front_block = 0.0
        front_clear = 0.0
    else:
        front_block = _clamp((FRONT_BLOCK_MM - float(front_mm)) /
                             FRONT_BLOCK_MM, 0.0, 1.0)
        front_clear = _clamp(float(front_mm) / FRONT_BLOCK_MM, 0.0, 1.0)
    lv = SIDE_DEFAULT_M if left_mm is None else min(
        SIDE_DEFAULT_M, float(left_mm) / 1000.0)
    rv = SIDE_DEFAULT_M if right_mm is None else min(
        SIDE_DEFAULT_M, float(right_mm) / 1000.0)
    side_bias = _clamp((lv - rv) / 2.0, -1.0, 1.0)
    alt_err = 0.0 if down_mm is None else _clamp(
        (ALT_HOLD_MM - float(down_mm)) / ALT_HOLD_MM, -1.0, 1.0)
    mass_dev = _clamp(mass_kg / BASE_MASS_KG - 1.0, -0.5, MASS_DEV_LIMIT)
    return [
        _clamp(t_fwd_m / TARGET_SCALE_M, -2.0, 2.0),
        _clamp(t_right_m / TARGET_SCALE_M, -2.0, 2.0),
        _clamp(v_fwd_mps / VEL_FWD_SCALE_MPS, -1.5, 1.5),
        _clamp(v_right_mps / VEL_RIGHT_SCALE_MPS, -1.5, 1.5),
        front_block,
        side_bias,
        _clamp(yaw_err_deg / YAW_ERR_SCALE_DEG, -2.0, 2.0),
        alt_err,
        mass_dev,
        _clamp(turn_ahead, -1.0, 1.0),
        front_clear,
        1.0,
    ]


def racing_apply(weights: Sequence[Sequence[float]],
                 features: Sequence[float]
                 ) -> Tuple[float, float, float, float, float]:
    """Evaluate racing policy -> (v_fwd, v_right, yaw, pitch_deg, roll_deg)."""
    rows = [list(map(float, r)) for r in weights]
    feats = [float(v) for v in features]
    raw = [sum(w * f for w, f in zip(row, feats)) for row in rows]
    v_fwd = _clamp(raw[0], -2.0, V_MAX_MPS)
    v_right = _clamp(raw[1], -V_RIGHT_MAX_MPS, V_RIGHT_MAX_MPS)
    yaw = _clamp(raw[2], -YAW_MAX_DPS, YAW_MAX_DPS)
    pitch = _clamp(-v_fwd * TILT_GAIN_DEG_PER_MPS,
                   -TILT_MAX_DEG, TILT_MAX_DEG)
    roll = _clamp(v_right * TILT_GAIN_DEG_PER_MPS,
                  -TILT_MAX_DEG, TILT_MAX_DEG)
    return v_fwd, v_right, yaw, pitch, roll


def default_racing_weights() -> list:
    """Reasonable heuristic initial policy for CEM to improve on."""
    w = [[0.0] * RACING_FEATURE_COUNT for _ in range(3)]
    # v_fwd: chase the waypoint fast, damp current speed, brake on walls,
    # use turn_ahead to slow into sharp corners, bias pushes cruise speed.
    w[0][0] = 8.0     # t_fwd
    w[0][2] = -3.2    # v_fwd damping
    w[0][4] = -9.0    # front_block
    w[0][9] = 2.4     # turn_ahead
    w[0][11] = 2.8    # bias
    # v_right: strafe onto the racing line, damp lateral velocity and steer
    # away from the closer wall.
    w[1][1] = 5.0     # t_right
    w[1][3] = -3.0    # v_right damping
    w[1][5] = -4.5    # side_bias
    # yaw: point the camera/body along the target vector.  yaw_err is
    # normalised by 60 deg, so ~100 dps per 60 deg error is a fast racing turn.
    w[2][6] = 105.0   # yaw_err
    w[2][1] = 18.0    # small yaw assist from lateral error
    return w


def clip_racing_weights(W) -> list:
    import numpy as np
    arr = np.asarray(W, dtype=float).reshape(RACING_SHAPE).copy()
    for i, (lo, hi) in enumerate(RACING_ROW_BOUNDS):
        arr[i] = np.clip(arr[i], lo, hi)
    return arr.tolist()
