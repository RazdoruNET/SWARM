#include "autonomous_nav.h"

#include <math.h>

namespace {
inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}
} // namespace

void AutonomousNav::reset() {
    state_ = NAV_FORWARD;
    turn_start_yaw_ = 0.0f;
    turn_start_ms_ = 0;
    last_throttle_ = NAV_HOVER_THROTTLE;
}

float AutonomousNav::wrapAngleDeg(float a) {
    a = fmodf(a + 180.0f, 360.0f);
    if (a < 0.0f) a += 360.0f;
    return a - 180.0f;
}

bool AutonomousNav::enableTrainedPolicy(bool enable) {
    use_policy_ = enable;
    if (!enable) {
        policy_.clear();
    } else if (!policy_.hasSelection()) {
        policy_.select(TrainedPolicy::defaultIndex());
    }
    return trainedPolicyActive();
}

bool AutonomousNav::setTrainedPolicy(const char *name) {
    return policy_.selectByName(name);
}

bool AutonomousNav::setTrainedPolicyIndex(int index) {
    return policy_.select(index);
}

const char *AutonomousNav::stateName() const {
    switch (state_) {
    case NAV_STOP: return "STOP";
    case NAV_FORWARD: return "FORWARD";
    case NAV_TURN_LEFT: return "TURN_LEFT";
    case NAV_TURN_RIGHT: return "TURN_RIGHT";
    default: return "?";
    }
}

uint16_t AutonomousNav::altitudeThrottle(const uint16_t dist_mm[SWARM_TOF_COUNT],
                                         uint16_t altitude_layer_mm, float dt) {
    const uint16_t down = dist_mm[SWARM_TOF_DOWN];
    if (down == SWARM_TOF_NONE) {
        return (uint16_t)(last_throttle_ + 0.5f);
    }
    const float target = (altitude_layer_mm > 0) ? (float)altitude_layer_mm
                                                 : (float)target_altitude_mm_;
    const float error_mm = target - (float)down;
    float desired = NAV_HOVER_THROTTLE + NAV_ALT_KP * error_mm;
    desired = clampf(desired, NAV_THROTTLE_MIN, NAV_THROTTLE_MAX);
    const float alpha = clampf(dt * 5.0f, 0.0f, 1.0f);
    last_throttle_ += (desired - last_throttle_) * alpha;
    return (uint16_t)(clampf(last_throttle_, NAV_THROTTLE_MIN, NAV_THROTTLE_MAX) + 0.5f);
}

float AutonomousNav::centeringRoll(const uint16_t dist_mm[SWARM_TOF_COUNT]) const {
    const uint16_t l = dist_mm[SWARM_TOF_LEFT];
    const uint16_t r = dist_mm[SWARM_TOF_RIGHT];
    float roll = 0.0f;
    if (l != SWARM_TOF_NONE && r != SWARM_TOF_NONE) {
        roll = NAV_CENTER_GAIN_DEG_MM * ((float)r - (float)l);
    } else if (l != SWARM_TOF_NONE && (float)l < NAV_SIDE_WALL_MM) {
        roll = NAV_CENTER_GAIN_DEG_MM * (NAV_SIDE_WALL_MM - (float)l);
    } else if (r != SWARM_TOF_NONE && (float)r < NAV_SIDE_WALL_MM) {
        roll = -NAV_CENTER_GAIN_DEG_MM * (NAV_SIDE_WALL_MM - (float)r);
    }
    return clampf(roll, -NAV_CENTER_MAX_ROLL_DEG, NAV_CENTER_MAX_ROLL_DEG);
}

NavOutput AutonomousNav::update(float dt, uint32_t now_ms,
                                const uint16_t dist_mm[SWARM_TOF_COUNT],
                                bool tof_fresh, float yaw_deg,
                                uint16_t altitude_layer_mm,
                                const TrainedPolicyInputs *policy_in) {
    NavOutput out{};
    if (!tof_fresh) {
        out.active = false;
        out.throttle = (uint16_t)(last_throttle_ + 0.5f);
        return out;
    }
    if (state_ == NAV_STOP) {
        reset();
    }

    out.active = true;
    out.throttle = altitudeThrottle(dist_mm, altitude_layer_mm, dt);

    if (use_policy_ && policy_.hasSelection()) {
        /* Learned policy path — same features/clamps as the simulator
         * (sim_swarm_3d/policy_runtime.py).  The ToF bumper in main.cpp is
         * applied on top exactly as the virtual bumper is in the simulator. */
        TrainedPolicyInputs pin{};
        if (policy_in != nullptr) {
            pin = *policy_in;
        }
        float feats[TRAINED_POLICY_FEATURE_COUNT];
        trainedPolicyFeatures(pin, dist_mm, feats);
        const TrainedPolicyOut po = policy_.apply(feats);
        out.roll_deg = po.roll_deg;
        out.pitch_deg = po.pitch_deg;
        out.yaw_rate_dps = po.yaw_rate_dps;
        return out;
    }

    const uint16_t front = dist_mm[SWARM_TOF_FRONT];

    if (state_ == NAV_FORWARD) {
        out.roll_deg = centeringRoll(dist_mm);
        out.yaw_rate_dps = 0.0f;

        if (front == SWARM_TOF_NONE || (float)front < NAV_FRONT_TURN_MM) {
            const uint16_t l = dist_mm[SWARM_TOF_LEFT];
            const uint16_t r = dist_mm[SWARM_TOF_RIGHT];
            bool turn_left;
            if (l != SWARM_TOF_NONE && r != SWARM_TOF_NONE) {
                turn_left = (l >= r);
            } else if (l != SWARM_TOF_NONE) {
                turn_left = false;
            } else if (r != SWARM_TOF_NONE) {
                turn_left = true;
            } else {
                turn_left = false;
            }

            state_ = turn_left ? NAV_TURN_LEFT : NAV_TURN_RIGHT;
            turn_start_yaw_ = yaw_deg;
            turn_start_ms_ = now_ms;
            out.roll_deg = 0.0f;
            out.pitch_deg = 0.0f;
            out.yaw_rate_dps = turn_left ? -NAV_TURN_RATE_DPS : NAV_TURN_RATE_DPS;
            return out;
        }

        float scale = 1.0f;
        if ((float)front < NAV_FRONT_SLOW_MM) {
            scale = ((float)front - NAV_FRONT_TURN_MM) /
                    (NAV_FRONT_SLOW_MM - NAV_FRONT_TURN_MM);
            scale = clampf(scale, 0.0f, 1.0f);
        }
        /* pitch negative = nose down = forward motion */
        out.pitch_deg = -NAV_FORWARD_TILT_DEG * scale;
        return out;
    }

    /* Turning in place at fixed yaw rate until ~75 deg or timeout */
    const bool left = (state_ == NAV_TURN_LEFT);
    out.roll_deg = 0.0f;
    out.pitch_deg = 0.0f;
    out.yaw_rate_dps = left ? -NAV_TURN_RATE_DPS : NAV_TURN_RATE_DPS;

    const float delta = wrapAngleDeg(yaw_deg - turn_start_yaw_);
    const bool angle_done = left ? (delta <= -NAV_TURN_ANGLE_DEG)
                                 : (delta >= NAV_TURN_ANGLE_DEG);
    const bool timeout = (uint32_t)(now_ms - turn_start_ms_) > NAV_TURN_TIMEOUT_MS;
    if (angle_done || timeout) {
        state_ = NAV_FORWARD;
        out.yaw_rate_dps = 0.0f;
    }
    return out;
}
