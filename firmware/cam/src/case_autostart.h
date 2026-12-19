#pragma once

#include <stdint.h>

#include "preflight.h"

/* Case / transport auto-start sequence.
 *
 * The CAM powers up inside the transport case (or pouch).  While stowed or
 * with the case closed the state machine stays in STOWED and never arms.
 * Once the case opens it waits for PREFLIGHT PASS, then waits for the
 * server/start condition, and finally becomes READY and requests periodic
 * idle ARM ControlPackets until the FC reports armed.
 *
 * Pure logic module (no Arduino dependencies) so it is host-testable.
 */

enum CaseState : uint8_t {
    CASE_STATE_DISABLED = 0,
    CASE_STATE_STOWED = 1,
    CASE_STATE_PREFLIGHT = 2,
    CASE_STATE_WAIT_START = 3,
    CASE_STATE_READY = 4,
    CASE_STATE_BLOCKED = 5,
    CASE_STATE_ESTOP = 6,
};

struct CaseAutostartConfig {
    bool enabled = false;
    bool require_server = true;
    bool require_start = false;
    bool arm_on_ready = true;
    uint32_t start_delay_ms = 0;
    uint32_t arm_period_ms = 100;
};

struct CaseAutostartInput {
    bool stowed = false;
    bool case_open = true;
    bool estop_latched = false;
    uint8_t preflight_status = PREFLIGHT_NOT_RUN;
    bool server_link_ok = false;
    bool start_authorized = true;
};

struct CaseAutostartOutput {
    uint8_t state = CASE_STATE_DISABLED;
    bool request_arm = false;
    bool block_arm = true;
    bool case_blocked = true;
    uint32_t state_since_ms = 0;
    uint32_t arm_requests = 0;
    const char *reason = "disabled";
};

class CaseAutostart {
public:
    void begin(const CaseAutostartConfig &cfg);
    /* Configure the `now_ms` anchor used for the case-open settle delay. */
    void begin(const CaseAutostartConfig &cfg, uint32_t now_ms);
    CaseAutostartOutput update(const CaseAutostartInput &in, uint32_t now_ms);
    CaseAutostartOutput current() const { return out_; }
    uint8_t state() const { return out_.state; }
    bool ready() const { return out_.state == CASE_STATE_READY; }
    const CaseAutostartConfig &config() const { return cfg_; }
    static const char *stateName(uint8_t state);

private:
    void setState(uint8_t state, uint32_t now_ms, const char *reason);

    CaseAutostartConfig cfg_{};
    CaseAutostartOutput out_{};
    uint32_t last_arm_ms_ = 0;
    uint32_t arm_requests_ = 0;
    bool arm_sent_ = false;
    bool begun_ = false;
};
