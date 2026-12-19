#pragma once

#include <stdint.h>

/* Solo mode: single drone without mothership/server and without swarm peers.
 *
 * The CAM continues target detection, radar intercept forwarding and local
 * guidance using the existing UART packet types (CONTROL / MISSION_TARGET /
 * SWARM_MISSION / RADAR_INTERCEPT).  It never bypasses safety rules:
 *   - red-button E-STOP, transport pouch/stow and emergency telemetry block
 *     guidance and arm requests;
 *   - preflight PASS is required before any ARM request;
 *   - a returning server link (or a fresh neighbour) exits solo mode and
 *     restores server-guided control;
 *   - while solo is active non-ESTOP server-guided commands are suppressed to
 *     prevent conflicting control.
 *
 * Published over existing protocol fields (no shared/protocol change):
 *   beacon flags = BEACON_FLAG_AUTONOMOUS | BEACON_FLAG_DEAD_HAND
 *   role         = SWARM_ROLE_AUTONOMOUS_SEARCH / SWARM_ROLE_AUTONOMOUS_TRACK
 *   mission mode = SWARM_MISSION_MODE_AUTONOMOUS (+ MISSION_FLAG_TARGET_FOUND)
 */

enum SoloModeSetting : uint8_t {
    SOLO_MODE_OFF = 0,
    SOLO_MODE_AUTO = 1,
    SOLO_MODE_FORCED = 2,
};

enum SoloState : uint8_t {
    SOLO_STATE_OFF = 0,
    SOLO_STATE_PENDING = 1,
    SOLO_STATE_ACTIVE = 2,
    SOLO_STATE_EXITING = 3,
};

enum SoloPriority : uint8_t {
    SOLO_PRIORITY_SEARCH = 0,
    SOLO_PRIORITY_RADAR = 1,
    SOLO_PRIORITY_TARGET = 2,
};

struct SoloConfig {
    uint8_t mode = SOLO_MODE_AUTO;
    uint32_t enter_grace_ms = 1500;
    uint32_t exit_grace_ms = 500;
    uint32_t radar_ttl_ms = 3000;
    bool auto_arm = false;
};

struct SoloInput {
    bool server_linked = false;
    int fresh_neighbors = 0;
    bool preflight_passed = false;
    bool red_estop_latched = false;
    bool stowed = false;
    bool emergency = false;
    bool telemetry_armed = false;
    bool target_found = false;
    bool radar_intercept_valid = false;
};

struct SoloOutput {
    uint8_t state = SOLO_STATE_OFF;
    bool active = false;
    bool pending = false;
    bool local_guidance = false;
    bool radar_priority = false;
    bool target_priority = false;
    uint8_t priority = SOLO_PRIORITY_SEARCH;
    bool suppress_server_control = false;
    bool arm_requested = false;
    bool exit_to_server = false;
    uint8_t role = 0;
    uint8_t beacon_flags = 0;
    uint8_t mission_mode_flags = 0;
    uint32_t state_since_ms = 0;
    const char *reason = "off";
};

class SoloMode {
public:
    void begin(const SoloConfig &cfg);
    SoloOutput update(const SoloInput &in, uint32_t now_ms);
    SoloOutput current() const { return out_; }
    SoloOutput reset(uint32_t now_ms);
    const SoloConfig &config() const { return cfg_; }
    uint8_t state() const { return state_; }
    bool active() const { return state_ == SOLO_STATE_ACTIVE; }
    static const char *stateName(uint8_t state);

private:
    SoloConfig cfg_{};
    SoloState state_ = SOLO_STATE_OFF;
    SoloState prev_state_ = SOLO_STATE_OFF;
    uint32_t state_since_ms_ = 0;
    SoloOutput out_{};
    bool begun_ = false;
};
