"""Linear policy runtime shared by the simulator and the firmware exporter.

The trained CEM policy is a ``3 x 10`` linear map: ten normalised features
(see ``FEATURE_NAMES``) -> ``(v_fwd, v_right, yaw_rate)`` plus the tilt
mapping used by the virtual drone.

``virtual_drone.py`` flies this policy in the simulator, while
``export_to_firmware.py`` reuses the very same functions to verify that the
C++ implementation in ``firmware/fc/src/trained_policy.cpp`` produces
comparable outputs before the weights are flashed onto a real board.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

POLICY_FEATURE_COUNT = 10
POLICY_OUTPUT_COUNT = 3
POLICY_SHAPE = (POLICY_OUTPUT_COUNT, POLICY_FEATURE_COUNT)

FEATURE_NAMES = (
    "t_fwd", "t_right", "v_fwd", "v_right", "front_block",
    "side_bias", "yaw_err", "alt_err", "chase", "bias",
)

# Output clamps — mirrored by firmware/fc/src/trained_policy.cpp.
V_MAX_MPS = 1.8
YAW_MAX_DPS = 70.0
TILT_GAIN_DEG_PER_MPS = 9.0
TILT_MAX_DEG = 14.0

# Trust region for trained combat policies.  CEM without regularisation can
# push weights to the clipping bounds, turning the linear policy into a
# saturated bang-bang controller that ignores the target vector (drones
# orbit / oscillate instead of hunting).  Weights outside this envelope are
# rejected in favour of the hand-written PD autopilot.
COMBAT_TRUST_BOUNDS = (
    (-15.0, 15.0),   # v_fwd row
    (-15.0, 15.0),   # v_right row
    (-150.0, 150.0),  # yaw row
)


def combat_weights_in_trust_region(weights) -> bool:
    if weights is None:
        return False
    try:
        rows = [list(map(float, row)) for row in weights]
    except Exception:
        return False
    if len(rows) < len(COMBAT_TRUST_BOUNDS):
        return False
    for row, (lo, hi) in zip(rows, COMBAT_TRUST_BOUNDS):
        if not row or any(v < lo or v > hi or v != v for v in row):
            return False
    return True

# Feature normalisation constants — mirrored by trainedPolicyFeatures().
TARGET_SCALE_M = 4.0
VELOCITY_SCALE_MPS = 1.5
FRONT_BLOCK_MM = 1200.0
SIDE_DEFAULT_M = 4.0
ALT_HOLD_MM = 500.0
YAW_ERR_SCALE_DEG = 60.0


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def policy_features(*, t_fwd_m: float, t_right_m: float,
                    v_fwd_mps: float, v_right_mps: float,
                    front_mm: Optional[int], left_mm: Optional[int],
                    right_mm: Optional[int], down_mm: Optional[int],
                    yaw_err_deg: float, chase: bool = False
                    ) -> list:
    """Normalised 10-feature vector. ``None`` ToF reading = no return."""
    if front_mm is None:
        front_block = 0.0
    else:
        front_block = _clamp((FRONT_BLOCK_MM - float(front_mm)) /
                             FRONT_BLOCK_MM, 0.0, 1.0)
    lv = SIDE_DEFAULT_M if left_mm is None else min(
        SIDE_DEFAULT_M, float(left_mm) / 1000.0)
    rv = SIDE_DEFAULT_M if right_mm is None else min(
        SIDE_DEFAULT_M, float(right_mm) / 1000.0)
    side_bias = _clamp((lv - rv) / 2.0, -1.0, 1.0)
    alt_err = 0.0 if down_mm is None else _clamp(
        (ALT_HOLD_MM - float(down_mm)) / ALT_HOLD_MM, -1.0, 1.0)
    return [
        _clamp(t_fwd_m / TARGET_SCALE_M, -2.0, 2.0),
        _clamp(t_right_m / TARGET_SCALE_M, -2.0, 2.0),
        _clamp(v_fwd_mps / VELOCITY_SCALE_MPS, -2.0, 2.0),
        _clamp(v_right_mps / VELOCITY_SCALE_MPS, -2.0, 2.0),
        front_block,
        side_bias,
        _clamp(yaw_err_deg / YAW_ERR_SCALE_DEG, -2.0, 2.0),
        alt_err,
        1.0 if chase else 0.0,
        1.0,
    ]


def policy_apply(weights, features: Sequence[float]
                 ) -> Tuple[float, float, float, float, float]:
    """Evaluate the linear policy -> (v_fwd, v_right, yaw, pitch, roll)."""
    rows = [list(map(float, r)) for r in weights]
    feats = [float(v) for v in features]
    raw = [sum(w * f for w, f in zip(row, feats)) for row in rows]
    v_fwd = _clamp(raw[0], -V_MAX_MPS, V_MAX_MPS)
    v_right = _clamp(raw[1], -V_MAX_MPS, V_MAX_MPS)
    yaw = _clamp(raw[2], -YAW_MAX_DPS, YAW_MAX_DPS)
    pitch = _clamp(-v_fwd * TILT_GAIN_DEG_PER_MPS, -TILT_MAX_DEG, TILT_MAX_DEG)
    roll = _clamp(v_right * TILT_GAIN_DEG_PER_MPS, -TILT_MAX_DEG, TILT_MAX_DEG)
    return v_fwd, v_right, yaw, pitch, roll
