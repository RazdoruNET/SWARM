#include "solo_mode.h"

#include <string.h>

#include "protocol.h"

void SoloMode::begin(const SoloConfig &cfg) {
    cfg_ = cfg;
    state_ = SOLO_STATE_OFF;
    prev_state_ = SOLO_STATE_OFF;
    state_since_ms_ = 0;
    memset(&out_, 0, sizeof(out_));
    out_.state = SOLO_STATE_OFF;
    out_.reason = "off";
    begun_ = true;
}

SoloOutput SoloMode::reset(uint32_t now_ms) {
    state_ = SOLO_STATE_OFF;
    prev_state_ = SOLO_STATE_OFF;
    state_since_ms_ = now_ms;
    memset(&out_, 0, sizeof(out_));
    out_.state = SOLO_STATE_OFF;
    out_.state_since_ms = now_ms;
    out_.reason = "reset";
    return out_;
}

SoloOutput SoloMode::update(const SoloInput &in, uint32_t now_ms) {
    if (!begun_) {
        begin(cfg_);
    }
    prev_state_ = state_;
    const char *reason = out_.reason;

    const bool safety_block =
        in.red_estop_latched || in.stowed || in.emergency;

    if (safety_block) {
        state_ = SOLO_STATE_OFF;
        state_since_ms_ = now_ms;
        reason = in.red_estop_latched ? "e-stop latched"
                 : (in.stowed ? "transport pouch" : "emergency");
    } else if (cfg_.mode == SOLO_MODE_OFF) {
        state_ = SOLO_STATE_OFF;
        state_since_ms_ = now_ms;
        reason = "disabled";
    } else if (cfg_.mode == SOLO_MODE_FORCED) {
        if (state_ != SOLO_STATE_ACTIVE) {
            state_ = SOLO_STATE_ACTIVE;
            state_since_ms_ = now_ms;
            reason = "forced solo";
        }
    } else {
        switch (state_) {
        case SOLO_STATE_OFF:
            if (in.server_linked) {
                reason = "server linked";
                state_since_ms_ = now_ms;
            } else if (in.fresh_neighbors > 0) {
                reason = "swarm neighbors present";
                state_since_ms_ = now_ms;
            } else {
                state_ = SOLO_STATE_PENDING;
                state_since_ms_ = now_ms;
                reason = "solo grace";
            }
            break;
        case SOLO_STATE_PENDING:
            if (in.server_linked) {
                state_ = SOLO_STATE_OFF;
                state_since_ms_ = now_ms;
                reason = "server linked";
            } else if (in.fresh_neighbors > 0) {
                state_ = SOLO_STATE_OFF;
                state_since_ms_ = now_ms;
                reason = "swarm neighbors present";
            } else if ((uint32_t)(now_ms - state_since_ms_) >=
                       cfg_.enter_grace_ms) {
                state_ = SOLO_STATE_ACTIVE;
                state_since_ms_ = now_ms;
                reason = "solo active";
            } else {
                reason = "solo grace";
            }
            break;
        case SOLO_STATE_ACTIVE:
            if (in.server_linked) {
                state_ = SOLO_STATE_EXITING;
                state_since_ms_ = now_ms;
                reason = "server returned";
            } else if (in.fresh_neighbors > 0) {
                state_ = SOLO_STATE_EXITING;
                state_since_ms_ = now_ms;
                reason = "neighbors returned";
            } else {
                reason = "solo active";
            }
            break;
        case SOLO_STATE_EXITING:
            if (in.server_linked || in.fresh_neighbors > 0) {
                if ((uint32_t)(now_ms - state_since_ms_) >=
                    cfg_.exit_grace_ms) {
                    state_ = SOLO_STATE_OFF;
                    state_since_ms_ = now_ms;
                    reason = "exited solo";
                } else {
                    reason = "exiting solo";
                }
            } else {
                state_ = SOLO_STATE_ACTIVE;
                state_since_ms_ = now_ms;
                reason = "solo active";
            }
            break;
        default:
            state_ = SOLO_STATE_OFF;
            state_since_ms_ = now_ms;
            reason = "invalid state";
            break;
        }
    }

    const bool active = (state_ == SOLO_STATE_ACTIVE) && !safety_block;
    SoloOutput o;
    o.state = state_;
    o.state_since_ms = state_since_ms_;
    o.active = active;
    o.pending = (state_ == SOLO_STATE_PENDING);
    o.reason = reason;
    o.exit_to_server = (prev_state_ == SOLO_STATE_ACTIVE &&
                        state_ == SOLO_STATE_EXITING &&
                        in.server_linked);

    o.local_guidance = active;
    o.suppress_server_control = active;

    if (active && in.target_found) {
        o.priority = SOLO_PRIORITY_TARGET;
        o.target_priority = true;
    } else if (active && in.radar_intercept_valid) {
        o.priority = SOLO_PRIORITY_RADAR;
        o.radar_priority = true;
    } else {
        o.priority = SOLO_PRIORITY_SEARCH;
    }

    o.arm_requested = active && cfg_.auto_arm && in.preflight_passed &&
                      !in.telemetry_armed && !safety_block;

    if (active) {
        o.beacon_flags = (uint8_t)(BEACON_FLAG_AUTONOMOUS |
                                   BEACON_FLAG_DEAD_HAND);
        if (o.target_priority || o.radar_priority) {
            o.role = SWARM_ROLE_AUTONOMOUS_TRACK;
            o.mission_mode_flags = (uint8_t)(SWARM_MISSION_MODE_AUTONOMOUS |
                                             MISSION_FLAG_TARGET_FOUND);
        } else {
            o.role = SWARM_ROLE_AUTONOMOUS_SEARCH;
            o.mission_mode_flags = SWARM_MISSION_MODE_AUTONOMOUS;
        }
    } else {
        o.role = SWARM_ROLE_SEARCH;
        o.beacon_flags = 0;
        o.mission_mode_flags = SWARM_MISSION_MODE_IDLE;
    }

    out_ = o;
    return out_;
}

const char *SoloMode::stateName(uint8_t state) {
    switch (state) {
    case SOLO_STATE_OFF: return "OFF";
    case SOLO_STATE_PENDING: return "PENDING";
    case SOLO_STATE_ACTIVE: return "ACTIVE";
    case SOLO_STATE_EXITING: return "EXITING";
    default: return "UNKNOWN";
    }
}
