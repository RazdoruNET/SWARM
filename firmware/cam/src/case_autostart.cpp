#include "case_autostart.h"

#include <string.h>

void CaseAutostart::begin(const CaseAutostartConfig &cfg) {
    begin(cfg, 0);
}

void CaseAutostart::begin(const CaseAutostartConfig &cfg, uint32_t now_ms) {
    cfg_ = cfg;
    memset(&out_, 0, sizeof(out_));
    out_.state = CASE_STATE_DISABLED;
    out_.request_arm = false;
    out_.block_arm = true;
    out_.case_blocked = true;
    out_.state_since_ms = now_ms;
    out_.arm_requests = 0;
    out_.reason = "disabled";
    last_arm_ms_ = 0;
    arm_requests_ = 0;
    arm_sent_ = false;
    begun_ = true;
}

void CaseAutostart::setState(uint8_t state, uint32_t now_ms,
                             const char *reason) {
    if (out_.state != state) {
        out_.state = state;
        out_.state_since_ms = now_ms;
        if (state != CASE_STATE_READY) {
            arm_sent_ = false;
        }
    }
    out_.reason = reason;
}

CaseAutostartOutput CaseAutostart::update(const CaseAutostartInput &in,
                                          uint32_t now_ms) {
    if (!begun_) {
        begin(cfg_, now_ms);
    }

    out_.request_arm = false;
    out_.block_arm = true;
    out_.case_blocked = true;

    if (!cfg_.enabled) {
        setState(CASE_STATE_DISABLED, now_ms, "disabled");
        return out_;
    }
    if (in.estop_latched) {
        setState(CASE_STATE_ESTOP, now_ms, "e-stop latched");
        return out_;
    }
    if (in.stowed) {
        setState(CASE_STATE_STOWED, now_ms, "transport pouch");
        return out_;
    }
    if (!in.case_open) {
        setState(CASE_STATE_STOWED, now_ms, "case closed");
        return out_;
    }

    /* Case open and not stowed: make sure we enter the preflight phase. */
    if (out_.state == CASE_STATE_DISABLED ||
        out_.state == CASE_STATE_STOWED ||
        out_.state == CASE_STATE_ESTOP) {
        setState(CASE_STATE_PREFLIGHT, now_ms, "case open");
    }

    if (out_.state == CASE_STATE_PREFLIGHT) {
        if (in.preflight_status == PREFLIGHT_PASS) {
            const uint32_t elapsed = (uint32_t)(now_ms - out_.state_since_ms);
            if (elapsed >= cfg_.start_delay_ms) {
                setState(CASE_STATE_WAIT_START, now_ms, "preflight pass");
            } else {
                out_.reason = "settle delay";
                return out_;
            }
        } else if (in.preflight_status == PREFLIGHT_FAIL) {
            setState(CASE_STATE_BLOCKED, now_ms, "preflight failed");
            return out_;
        } else {
            out_.reason = "preflight running";
            return out_;
        }
    }

    if (out_.state == CASE_STATE_BLOCKED) {
        if (in.preflight_status == PREFLIGHT_PASS) {
            setState(CASE_STATE_WAIT_START, now_ms, "preflight recovered");
        } else {
            out_.reason = "preflight failed";
            return out_;
        }
    }

    if (out_.state == CASE_STATE_WAIT_START) {
        if (in.preflight_status == PREFLIGHT_FAIL) {
            setState(CASE_STATE_BLOCKED, now_ms, "preflight failed");
            return out_;
        }
        if (in.preflight_status != PREFLIGHT_PASS) {
            setState(CASE_STATE_PREFLIGHT, now_ms, "preflight not current");
            return out_;
        }
        const bool server_ok = !cfg_.require_server || in.server_link_ok;
        const bool start_ok = !cfg_.require_start || in.start_authorized;
        if (server_ok && start_ok) {
            setState(CASE_STATE_READY, now_ms, "ready");
            /* fall through to READY handling in the same tick */
        } else {
            out_.reason = server_ok ? "waiting for start" : "waiting for server";
            return out_;
        }
    }

    if (out_.state == CASE_STATE_READY) {
        if (in.preflight_status == PREFLIGHT_FAIL) {
            setState(CASE_STATE_BLOCKED, now_ms, "preflight failed");
            return out_;
        }
        if (in.preflight_status != PREFLIGHT_PASS) {
            setState(CASE_STATE_PREFLIGHT, now_ms, "preflight not current");
            return out_;
        }
        if (cfg_.require_server && !in.server_link_ok) {
            setState(CASE_STATE_WAIT_START, now_ms, "server lost");
            return out_;
        }
        if (cfg_.require_start && !in.start_authorized) {
            setState(CASE_STATE_WAIT_START, now_ms, "start revoked");
            return out_;
        }
        out_.block_arm = false;
        out_.case_blocked = false;
        out_.reason = "ready";
        if (cfg_.arm_on_ready) {
            const bool due = !arm_sent_ ||
                (uint32_t)(now_ms - last_arm_ms_) >= cfg_.arm_period_ms;
            if (due) {
                out_.request_arm = true;
                last_arm_ms_ = now_ms;
                arm_sent_ = true;
                ++arm_requests_;
                out_.arm_requests = arm_requests_;
            }
        }
        return out_;
    }

    setState(CASE_STATE_DISABLED, now_ms, "invalid state");
    return out_;
}

const char *CaseAutostart::stateName(uint8_t state) {
    switch (state) {
    case CASE_STATE_DISABLED: return "DISABLED";
    case CASE_STATE_STOWED: return "STOWED";
    case CASE_STATE_PREFLIGHT: return "PREFLIGHT";
    case CASE_STATE_WAIT_START: return "WAIT_START";
    case CASE_STATE_READY: return "READY";
    case CASE_STATE_BLOCKED: return "BLOCKED";
    case CASE_STATE_ESTOP: return "ESTOP";
    default: return "UNKNOWN";
    }
}
