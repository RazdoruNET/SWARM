#include "dock_nav.h"

#include <math.h>

namespace {
inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float wrapDeg(float a) {
    a = fmodf(a + 180.0f, 360.0f);
    if (a < 0.0f) a += 360.0f;
    return a - 180.0f;
}
} // namespace

void DockNav::reset() {
    phase_ = PHASE_IDLE;
    start_ms_ = 0;
    phase_ms_ = 0;
    last_fresh_ms_ = 0;
    have_fresh_ = false;
    throttle_ = DOCK_NAV_MOTOR_IDLE;
    on_dock_ = false;
    charging_ = false;
    battery_full_ = false;
    landed_mv_ = 0;
    landed_ms_ = 0;
}

void DockNav::begin(uint32_t now_ms, float entry_throttle) {
    phase_ = PHASE_HOMING;
    start_ms_ = now_ms;
    phase_ms_ = now_ms;
    last_fresh_ms_ = 0;
    have_fresh_ = false;
    throttle_ = clampf(entry_throttle, DOCK_NAV_MOTOR_IDLE, 1000.0f);
    on_dock_ = false;
    charging_ = false;
    battery_full_ = false;
    landed_mv_ = 0;
    landed_ms_ = 0;
}

const char *DockNav::phaseName() const {
    switch (phase_) {
    case PHASE_IDLE: return "IDLE";
    case PHASE_HOMING: return "HOMING";
    case PHASE_DESCEND: return "DESCEND";
    case PHASE_LANDED: return "LANDED";
    case PHASE_CHARGING: return "CHARGING";
    case PHASE_FALLBACK_DESCEND: return "FALLBACK_DESCEND";
    case PHASE_TIMEOUT: return "TIMEOUT";
    default: return "?";
    }
}

bool DockNav::resolveRelative(const DockNavPacket &pkt, float *range_cm,
                              float *bearing_deg) const {
    if ((pkt.flags & SWARM_DOCK_NAV_FLAG_VALID) == 0) {
        return false;
    }
    if ((pkt.flags & SWARM_DOCK_NAV_FLAG_BEACON_VALID) != 0 &&
        pkt.beacon_range_cm != SWARM_DOCK_RANGE_UNKNOWN) {
        *range_cm = (float)pkt.beacon_range_cm;
        *bearing_deg = (float)pkt.beacon_bearing_cdeg / 100.0f;
        return true;
    }
    if ((pkt.flags & SWARM_DOCK_NAV_FLAG_COORDS_VALID) != 0 &&
        pose_fn_ != nullptr) {
        int16_t rel_x = 0;
        int16_t rel_y = 0;
        if (pose_fn_(pose_ctx_, &rel_x, &rel_y)) {
            const float dx = (float)pkt.x_cm - (float)rel_x;
            const float dy = (float)pkt.y_cm - (float)rel_y;
            *range_cm = sqrtf(dx * dx + dy * dy);
            /* Same field heading convention as radar guidance / SITL yaw. */
            *bearing_deg = atan2f(-dy, dx) * 57.29578f;
            return true;
        }
    }
    return false;
}

float DockNav::altitudeThrottle(const DockNavInput &in, float target_mm) {
    if (in.tof_down_mm == SWARM_TOF_NONE) {
        return clampf(throttle_, DOCK_NAV_THROTTLE_MIN, DOCK_NAV_THROTTLE_MAX);
    }
    const float desired = clampf(
        DOCK_NAV_HOVER_THROTTLE + DOCK_NAV_ALT_KP *
            (target_mm - (float)in.tof_down_mm),
        DOCK_NAV_THROTTLE_MIN, DOCK_NAV_THROTTLE_MAX);
    const float alpha = clampf(in.dt * 5.0f, 0.0f, 1.0f);
    throttle_ += (desired - throttle_) * alpha;
    return clampf(throttle_, DOCK_NAV_THROTTLE_MIN, DOCK_NAV_THROTTLE_MAX);
}

void DockNav::enterFallback(uint32_t now_ms) {
    phase_ = PHASE_FALLBACK_DESCEND;
    phase_ms_ = now_ms;
    on_dock_ = false;
    charging_ = false;
    battery_full_ = false;
    throttle_ = clampf(throttle_, DOCK_NAV_MOTOR_IDLE, 1000.0f);
}

DockNavOutput DockNav::update(const DockNavInput &in) {
    DockNavOutput out{};
    if (phase_ == PHASE_IDLE) {
        out.phase = phase_;
        out.throttle = (uint16_t)(throttle_ + 0.5f);
        return out;
    }
    if (in.dock_fresh) {
        last_pkt_ = in.dock;
        last_fresh_ms_ = in.now_ms;
        have_fresh_ = true;
    }

    if (phase_ == PHASE_HOMING) {
        const DockNavPacket *pkt = nullptr;
        if (in.dock_fresh) {
            pkt = &last_pkt_;
        } else if (have_fresh_ &&
                   (uint32_t)(in.now_ms - last_fresh_ms_) <=
                       DOCK_NAV_PACKET_LOSS_MS) {
            pkt = &last_pkt_;
        }
        float range_cm = 0.0f;
        float bearing_deg = 0.0f;
        const bool have_rel = (pkt != nullptr) &&
            resolveRelative(*pkt, &range_cm, &bearing_deg);
        if (!have_rel) {
            /* No usable beacon/coordinates: safe controlled descent at the
             * current point (legacy TD-5 fallback). */
            enterFallback(in.now_ms);
        } else {
            const float pad_radius_cm =
                (pkt->pad_radius_cm > 0u)
                    ? (float)pkt->pad_radius_cm
                    : (float)DOCK_NAV_DEFAULT_PAD_RADIUS_CM;
            if (range_cm <= pad_radius_cm) {
                phase_ = PHASE_DESCEND;
                phase_ms_ = in.now_ms;
            } else if ((uint32_t)(in.now_ms - start_ms_) >
                       DOCK_NAV_HOMING_TIMEOUT_MS) {
                enterFallback(in.now_ms);
            } else {
                const float diff = wrapDeg(bearing_deg - in.yaw_deg);
                out.yaw_rate_dps = clampf(diff * 1.5f,
                                          -DOCK_NAV_MAX_YAW_RATE_DPS,
                                          DOCK_NAV_MAX_YAW_RATE_DPS);
                out.pitch_deg = (fabsf(diff) <= 20.0f)
                                    ? -DOCK_NAV_APPROACH_TILT_DEG
                                    : 0.0f;
                out.roll_deg = 0.0f;
                if (in.tof_front_mm != SWARM_TOF_NONE &&
                    (float)in.tof_front_mm < DOCK_NAV_FRONT_SLOW_MM) {
                    out.pitch_deg = fmaxf(out.pitch_deg, 4.0f);
                    if ((float)in.tof_front_mm < DOCK_NAV_FRONT_STOP_MM) {
                        const uint16_t left = in.tof_left_mm;
                        const uint16_t right = in.tof_right_mm;
                        const float lv = (left == SWARM_TOF_NONE)
                                             ? 4000.0f : (float)left;
                        const float rv = (right == SWARM_TOF_NONE)
                                             ? 4000.0f : (float)right;
                        out.yaw_rate_dps = (lv >= rv) ? -60.0f : 60.0f;
                    }
                }
                out.throttle = (uint16_t)(altitudeThrottle(
                    in, DOCK_NAV_APPROACH_ALT_MM) + 0.5f);
                out.phase = phase_;
                out.fallback = false;
                return out;
            }
        }
    }

    if (phase_ == PHASE_DESCEND || phase_ == PHASE_FALLBACK_DESCEND) {
        out.roll_deg = 0.0f;
        out.pitch_deg = 0.0f;
        out.yaw_rate_dps = 0.0f;
        out.fallback = (phase_ == PHASE_FALLBACK_DESCEND);
        const bool down_ok = in.tof_down_mm != SWARM_TOF_NONE;
        if (down_ok && in.tof_down_mm < DOCK_NAV_LAND_THRESHOLD_MM) {
            phase_ = PHASE_LANDED;
            phase_ms_ = in.now_ms;
            on_dock_ = !out.fallback;
            landed_mv_ = in.battery_mv;
            landed_ms_ = in.now_ms;
            if (on_dock_) {
                updateChargingDetection(in.now_ms, in.battery_mv, &in.dock,
                                        in.dock_fresh);
            } else {
                charging_ = false;
                battery_full_ = false;
            }
            out.phase = phase_;
            out.landed = true;
            out.on_dock = on_dock_;
            out.charging = charging_;
            out.battery_full = battery_full_;
            out.throttle = 0;
            return out;
        }
        if ((uint32_t)(in.now_ms - phase_ms_) > DOCK_NAV_LAND_TIMEOUT_MS) {
            phase_ = PHASE_TIMEOUT;
            phase_ms_ = in.now_ms;
            out.phase = phase_;
            out.timeout = true;
            out.throttle = 0;
            return out;
        }
        throttle_ = fmaxf(DOCK_NAV_MOTOR_IDLE,
                          throttle_ - DOCK_NAV_DESCEND_RATE * in.dt);
        out.throttle = (uint16_t)(throttle_ + 0.5f);
        out.phase = phase_;
        return out;
    }

    /* LANDED / CHARGING / TIMEOUT are driven by FC via updateCharging()
     * or handled as terminal transitions. */
    out.phase = phase_;
    out.landed = (phase_ == PHASE_LANDED || phase_ == PHASE_CHARGING);
    out.on_dock = on_dock_;
    out.charging = charging_;
    out.battery_full = battery_full_;
    out.timeout = (phase_ == PHASE_TIMEOUT);
    out.throttle = 0;
    return out;
}

void DockNav::updateChargingDetection(uint32_t now_ms, uint16_t battery_mv,
                                      const DockNavPacket *pkt,
                                      bool dock_fresh) {
    if (charge_fn_ != nullptr) {
        uint16_t voltage_mv = 0;
        int16_t current_ma = 0;
        if (charge_fn_(charge_ctx_, &voltage_mv, &current_ma)) {
            charging_ = (current_ma > DOCK_NAV_CHARGE_MIN_MA);
            if (pkt != nullptr && dock_fresh &&
                (pkt->flags & SWARM_DOCK_NAV_FLAG_FULL) != 0) {
                battery_full_ = true;
            }
            return;
        }
    }
    if (pkt != nullptr && dock_fresh &&
        (pkt->flags & SWARM_DOCK_NAV_FLAG_VALID) != 0) {
        if ((pkt->flags & SWARM_DOCK_NAV_FLAG_CHARGING) != 0 ||
            pkt->charge_current_ma > DOCK_NAV_CHARGE_MIN_MA) {
            charging_ = true;
        }
        if ((pkt->flags & SWARM_DOCK_NAV_FLAG_FULL) != 0) {
            battery_full_ = true;
        }
    }
    /* Voltage-rise fallback: no sensor/beacon frame, infer charging after
     * the pack recovers above the landing voltage while sitting on the pad. */
    if (!charging_ && landed_mv_ > 0 && battery_mv >= landed_mv_ &&
        (uint32_t)(now_ms - landed_ms_) >= DOCK_NAV_CHARGE_CONFIRM_MS &&
        (battery_mv - landed_mv_) >= DOCK_NAV_CHARGE_RISE_MV) {
        charging_ = true;
    }
}

DockNavOutput DockNav::updateCharging(uint32_t now_ms, uint16_t battery_mv,
                                      uint16_t tof_down_mm,
                                      const DockNavPacket *pkt,
                                      bool dock_fresh) {
    (void)tof_down_mm;
    DockNavOutput out{};
    if (phase_ == PHASE_IDLE) {
        phase_ = PHASE_CHARGING;
        phase_ms_ = now_ms;
    }
    if (phase_ == PHASE_LANDED) {
        phase_ = PHASE_CHARGING;
        phase_ms_ = now_ms;
    }
    phase_ = PHASE_CHARGING;
    on_dock_ = true;
    updateChargingDetection(now_ms, battery_mv, pkt, dock_fresh);
    out.phase = phase_;
    out.landed = true;
    out.on_dock = true;
    out.charging = charging_;
    out.battery_full = battery_full_;
    out.throttle = 0;
    return out;
}
