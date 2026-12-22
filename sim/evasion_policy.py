"""Learned multi-modal counter-attack policy (15 features -> 4 commands).

Features encode the fused threat estimate (bearing/range/approach/type and
which senses contributed), nearby walls/altitude, and a deterministic jink
basis.  Outputs command horizontal velocities, climb rate and yaw; the
scenario converts them through the drone's angle/altitude controllers.

The "fight, not flight" training reward drives the policy toward the threat
(charge + aerobatic jink + ram), never away from it; a trust region keeps CEM
from collapsing the linear policy into a saturated bang-bang controller.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

from policy_runtime import _clamp

EVASION_FEATURE_COUNT = 15
EVASION_OUTPUT_COUNT = 4
EVASION_SHAPE = (EVASION_OUTPUT_COUNT, EVASION_FEATURE_COUNT)
EVASION_ROW_BOUNDS = [
    (-120.0, 120.0),   # v_fwd
    (-120.0, 120.0),   # v_right
    (-80.0, 80.0),     # v_up
    (-320.0, 320.0),   # yaw
]
# Trust region for CEM: keeps the policy from collapsing into a bang-bang
# controller (the old fleeing checkpoints saturated at EVASION_ROW_BOUNDS).
EVASION_TRUST_BOUNDS = [
    (-12.0, 12.0),
    (-12.0, 12.0),
    (-8.0, 8.0),
    (-90.0, 90.0),
]

EVASION_FEATURE_NAMES = (
    "threat_fwd", "threat_right", "threat_range", "threat_approach",
    "is_drone", "is_projectile", "is_melee", "mag_conf", "vis_conf",
    "acoustic_conf", "front_block", "side_bias", "alt_err", "jink", "bias",
)

V_FWD_MAX_MPS = 4.0
V_RIGHT_MAX_MPS = 4.0
V_UP_MAX_MPS = 2.5
YAW_MAX_DPS = 250.0
TILT_GAIN = 8.0
TILT_MAX_DEG = 38.0
THREAT_RANGE_SCALE_M = 8.0
FRONT_BLOCK_MM = 1200.0
SIDE_DEFAULT_M = 2.5


def evasion_features(drone, track: Optional[object], now: float,
                     jink_phase: float) -> list:
    tof = drone.tof_mm
    from protocol import (SWARM_TOF_FRONT, SWARM_TOF_LEFT,
                          SWARM_TOF_RIGHT, SWARM_TOF_DOWN, SWARM_TOF_NONE)
    def mm(idx):
        v = tof[idx]
        return None if v == SWARM_TOF_NONE else int(v)
    front = mm(SWARM_TOF_FRONT)
    left = mm(SWARM_TOF_LEFT)
    right = mm(SWARM_TOF_RIGHT)
    down = mm(SWARM_TOF_DOWN)
    front_block = 0.0 if front is None else _clamp(
        (FRONT_BLOCK_MM - float(front)) / FRONT_BLOCK_MM, 0.0, 1.0)
    lv = SIDE_DEFAULT_M if left is None else min(SIDE_DEFAULT_M, left / 1000.0)
    rv = SIDE_DEFAULT_M if right is None else min(SIDE_DEFAULT_M, right / 1000.0)
    side_bias = _clamp((lv - rv) / 2.0, -1.0, 1.0)
    alt_err = 0.0 if down is None else _clamp((500.0 - down) / 500.0, -1.0, 1.0)

    tf = tr = approach = 0.0
    rng_norm = 0.0
    is_drone = is_proj = is_melee = 0.0
    mag_c = vis_c = ac_c = 0.0
    if track is not None:
        tx, ty, tz = track.position_at(now)
        dx, dy, dz = tx - drone.position[0], ty - drone.position[1], tz - drone.position[2]
        dist = max(0.15, math.sqrt(dx * dx + dy * dy + dz * dz))
        inv = 1.0 / dist
        fwd, leftv = drone.forward, drone.left
        tf = _clamp((dx * fwd[0] + dy * fwd[1]) * inv, -1.0, 1.0)
        tr = _clamp(-(dx * leftv[0] + dy * leftv[1]) * inv, -1.0, 1.0)
        rng_norm = _clamp(1.0 - dist / THREAT_RANGE_SCALE_M, 0.0, 1.0)
        # Positive when the threat is closing on the drone.
        vx, vy, vz = track.vx, track.vy, track.vz
        radial = (vx * dx + vy * dy + vz * dz) / dist
        approach = _clamp(-radial / 3.0, -1.0, 1.0)
        cat = getattr(track, "category", "human")
        is_drone = 1.0 if cat == "drone" else 0.0
        is_proj = 1.0 if cat == "projectile" else 0.0
        is_melee = 1.0 if cat in ("melee", "human") else 0.0
        sc = getattr(track, "source_conf", {})
        mag_c = float(sc.get("magnetic", 0.0))
        vis_c = float(sc.get("visual", 0.0))
        ac_c = float(sc.get("acoustic", 0.0))
    return [
        tf, tr, rng_norm, approach, is_drone, is_proj, is_melee,
        mag_c, vis_c, ac_c, front_block, side_bias, alt_err,
        _clamp(jink_phase, -1.0, 1.0), 1.0,
    ]


def evasion_apply(weights: Sequence[Sequence[float]],
                  features: Sequence[float]
                  ) -> Tuple[float, float, float, float, float, float]:
    """Evaluate evasion policy -> (v_fwd, v_right, v_up, yaw, pitch, roll)."""
    rows = [list(map(float, r)) for r in weights]
    feats = [float(v) for v in features]
    raw = [sum(w * f for w, f in zip(row, feats)) for row in rows]
    v_fwd = _clamp(raw[0], -V_FWD_MAX_MPS, V_FWD_MAX_MPS)
    v_right = _clamp(raw[1], -V_RIGHT_MAX_MPS, V_RIGHT_MAX_MPS)
    v_up = _clamp(raw[2], -V_UP_MAX_MPS, V_UP_MAX_MPS)
    yaw = _clamp(raw[3], -YAW_MAX_DPS, YAW_MAX_DPS)
    pitch = _clamp(-v_fwd * TILT_GAIN, -TILT_MAX_DEG, TILT_MAX_DEG)
    roll = _clamp(v_right * TILT_GAIN, -TILT_MAX_DEG, TILT_MAX_DEG)
    return v_fwd, v_right, v_up, yaw, pitch, roll


def default_evasion_weights() -> list:
    w = [[0.0] * EVASION_FEATURE_COUNT for _ in range(4)]
    # Row 0: v_fwd -- charge the threat as fast as possible, brake only for a
    # wall directly ahead ("fight, not flight").
    w[0][0] = 4.0      # threat_fwd -> charge forward
    w[0][2] = 0.8      # close range -> strong response
    w[0][3] = 0.8      # closing threat -> press the attack harder
    w[0][10] = -2.5    # front_block -> brake when wall ahead
    # Row 1: v_right -- aerobatic lateral jink around the attack bearing.
    w[1][1] = 4.2      # threat_right -> weave across the threat bearing
    w[1][2] = 0.8
    w[1][13] = 2.2     # jink
    w[1][11] = -1.6    # side_bias -> toward closer wall (less space to dodge away)
    # Row 2: v_up -- climb against melee/stone attacks, pop up to attack.
    w[2][6] = 1.6      # is_melee -> climb when melee threat
    w[2][5] = 1.1      # is_projectile -> climb when projectile
    w[2][2] = 0.7      # range close -> climb more when close
    w[2][12] = 0.5
    # Row 3: yaw -- keep the threat in the FPV camera and ram it head-on.
    w[3][1] = 70.0     # threat_right -> turn right (cw positive)
    w[3][13] = 25.0
    return w


def clip_evasion_weights(W) -> list:
    import numpy as np
    arr = np.asarray(W, dtype=float).reshape(EVASION_SHAPE).copy()
    for i, (lo, hi) in enumerate(EVASION_TRUST_BOUNDS):
        arr[i] = np.clip(arr[i], lo, hi)
    return arr.tolist()


def evasion_weights_in_trust_region(weights) -> bool:
    if weights is None:
        return False
    try:
        rows = [list(map(float, row)) for row in weights]
    except Exception:
        return False
    if len(rows) != len(EVASION_TRUST_BOUNDS):
        return False
    for row, (lo, hi) in zip(rows, EVASION_TRUST_BOUNDS):
        if len(row) != EVASION_FEATURE_COUNT:
            return False
        if any(v != v or v < lo or v > hi for v in row):
            return False
    return True
