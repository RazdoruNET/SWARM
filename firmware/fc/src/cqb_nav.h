#pragma once

#include <stdint.h>

/* CQB (close-quarters battle) waypoint / role state machine for the FC.
 *
 * Pure C++ (no Arduino/FreeRTOS dependencies) so it can be compiled into a
 * host unit-test harness (tests/test_cqb_nav.py).  It mirrors the tactical
 * roles and waypoint conventions of sim/cqb_tactics.py:
 *   - pair roles: lead (point) / wing, selected per drone id;
 *   - room entry: snake/column corridor, slice-the-pie arc, stack, breach
 *     hold, entry and per-role room sector;
 *   - carousel alternation between bound/cover positions for a pair;
 *   - snake/column movement on approach corridors.
 *
 * Inputs are the real FC sources: a target/anchor (radar intercept or shared
 * vision vector), mission sector/role, ToF distances and yaw.  There is no
 * local metric odometry on the current FC: when pos_valid is false the module
 * follows each waypoint leg by bearing (yaw) and advances by dead-reckoned
 * travel time at the nominal cruise speed until the leg distance is covered.
 * A local pose provider can be injected through CqbNavInput (pos_valid/x/y)
 * when optical flow / UWB becomes available.
 *
 * When no target/waypoint exists, the data is stale, or the route times out
 * the module outputs a safe hover hold (zero roll/pitch/yaw, altitude hold)
 * and never an uncontrolled motor stop.
 */

#define CQB_TOF_NONE                 0xFFFFu

#define CQB_ROLE_LEAD                0u
#define CQB_ROLE_WING                1u

/* Geometry/timing aligned with sim/cqb_tactics.py (cell size 1.7 m). */
#define CQB_SLICE_FAR_LAT_M          0.56f
#define CQB_SLICE_NEAR_LAT_M         0.20f
#define CQB_SLICE_BACK_M             0.10f
#define CQB_STACK_LAT_M              0.32f
#define CQB_WING_STACK_BACK_M        0.22f
#define CQB_WING_STACK_LAT_M         0.28f
#define CQB_SLICE_RADIUS_M           0.24f
#define CQB_STACK_RADIUS_M           0.26f
#define CQB_ENTRY_RADIUS_M           0.20f
#define CQB_ROOM_RADIUS_M            0.28f
#define CQB_BREACH_HOLD_MS           550u
#define CQB_CAROUSEL_HOLD_MS         300u
#define CQB_SNAKE_AMP_M              0.20f
#define CQB_FORMATION_AMP_M          0.14f
#define CQB_SNAKE_SPACING_M          0.70f
#define CQB_SNAKE_MIN_DIST_M         2.20f
#define CQB_ROOM_STANDOFF_M          0.90f
#define CQB_ENTRY_BACK_M             0.35f
#define CQB_SECTOR_LAT_M             0.45f

/* Speed scales relative to CQB_CRUISE_SPEED_MPS (1.52/1.25/0.86 in SITL). */
#define CQB_SPEED_FULL               1.0f
#define CQB_SPEED_ROOM               0.82f
#define CQB_SPEED_SLOW               0.57f
#define CQB_CRUISE_SPEED_MPS         1.0f

/* Control/guard constants. */
#define CQB_FORWARD_TILT_DEG         8.0f
#define CQB_MAX_YAW_RATE_DPS         80.0f
#define CQB_YAW_KP                   1.5f
#define CQB_HEADING_TOL_DEG          20.0f
#define CQB_FRONT_SLOW_MM            700.0f
#define CQB_FRONT_STOP_MM            250.0f
#define CQB_SIDE_WALL_MM             450.0f
#define CQB_CENTER_GAIN_DEG_MM       0.02f
#define CQB_MAX_ROLL_DEG             8.0f
#define CQB_HOVER_THROTTLE           500.0f
#define CQB_ALT_KP                   0.5f
#define CQB_THROTTLE_MIN             280.0f
#define CQB_THROTTLE_MAX             820.0f
#define CQB_DEFAULT_ALTITUDE_MM      400u
#define CQB_COMMAND_TIMEOUT_MS       2500u
#define CQB_WAYPOINT_TIMEOUT_MS      12000u
#define CQB_MISSION_TIMEOUT_MS       60000u
#define CQB_MAX_WAYPOINTS            48

enum CqbTactic : uint8_t {
    CQB_TACTIC_MOVE = 0,
    CQB_TACTIC_SLICE = 1,
    CQB_TACTIC_STACK = 2,
    CQB_TACTIC_BREACH = 3,
    CQB_TACTIC_ENTRY = 4,
    CQB_TACTIC_CAROUSEL = 5,
    CQB_TACTIC_SNAKE = 6,
    CQB_TACTIC_HOLD = 7,
};

enum CqbState : uint8_t {
    CQB_STATE_IDLE = 0,
    CQB_STATE_NAVIGATING = 1,
    CQB_STATE_COMPLETE = 2,
    CQB_STATE_SAFE_HOLD = 3,
    CQB_STATE_TIMEOUT = 4,
};

enum CqbPhase : uint8_t {
    CQB_PHASE_IDLE = 0,
    CQB_PHASE_MOVE = 1,
    CQB_PHASE_SNAKE = 2,
    CQB_PHASE_SLICE = 3,
    CQB_PHASE_STACK = 4,
    CQB_PHASE_BREACH = 5,
    CQB_PHASE_ENTRY = 6,
    CQB_PHASE_CAROUSEL = 7,
    CQB_PHASE_HOLD = 8,
    CQB_PHASE_COMPLETE = 9,
    CQB_PHASE_SAFE_HOLD = 10,
    CQB_PHASE_TIMEOUT = 11,
};

struct CqbWaypoint {
    float x_m = 0.0f;
    float y_m = 0.0f;
    uint8_t tactic = CQB_TACTIC_MOVE;
    float radius_m = 0.30f;
    uint16_t hold_ms = 0;
    bool face_valid = false;
    float face_x_m = 0.0f;
    float face_y_m = 0.0f;
    float speed_scale = 1.0f;
};

struct CqbTarget {
    bool valid = false;
    uint32_t rx_ms = 0;       /* 0 = treated as "now" on first ingest */
    float x_m = 0.0f;
    float y_m = 0.0f;
    float z_m = 0.0f;
    float range_m = 0.0f;
    uint8_t sector_id = 0;
    uint8_t task_type = 0;
    uint8_t contacts_in_room = 0;
};

struct CqbNavInput {
    uint32_t now_ms = 0;
    float dt = 0.001f;
    float yaw_deg = 0.0f;
    uint16_t tof_front_mm = CQB_TOF_NONE;
    uint16_t tof_left_mm = CQB_TOF_NONE;
    uint16_t tof_right_mm = CQB_TOF_NONE;
    uint16_t tof_down_mm = CQB_TOF_NONE;
    bool tof_fresh = false;
    /* Optional local horizontal odometry relative to the launch origin. */
    bool pos_valid = false;
    float pos_x_m = 0.0f;
    float pos_y_m = 0.0f;
    uint16_t altitude_layer_mm = 0;
};

struct CqbNavOutput {
    float roll_deg = 0.0f;
    float pitch_deg = 0.0f;
    float yaw_rate_dps = 0.0f;
    uint16_t throttle = 0;
    bool active = false;
    bool safe_hold = false;
    bool holding = false;
    bool complete = false;
    bool timed_out = false;
    bool no_target = false;
    bool stale_target = false;
    bool stale_tof = false;
    bool obstacle_stop = false;
    uint8_t state = CQB_STATE_IDLE;
    uint8_t phase = CQB_PHASE_IDLE;
    uint8_t role = CQB_ROLE_LEAD;
    uint8_t sector_id = 0;
    uint8_t waypoint_tactic = CQB_TACTIC_MOVE;
    int waypoint_index = 0;
    int waypoint_count = 0;
};

class CqbNav {
public:
    void reset();

    void setRole(uint8_t role, uint8_t pair_size);
    uint8_t role() const { return role_; }
    uint8_t pairSize() const { return pair_size_; }
    void setSector(uint8_t sector_id) { sector_id_ = sector_id; }
    uint8_t sector() const { return sector_id_; }

    void setCommandTimeoutMs(uint32_t ms) { command_timeout_ms_ = ms; }
    void setWaypointTimeoutMs(uint32_t ms) { waypoint_timeout_ms_ = ms; }
    void setMissionTimeoutMs(uint32_t ms) { mission_timeout_ms_ = ms; }
    void setAutoPlanEnabled(bool enable) { auto_plan_enabled_ = enable; }

    void setTarget(const CqbTarget &target);
    void clearTarget();

    /* Synthesize a room-entry route from the target/anchor position. */
    bool planRoomEntry(const CqbTarget &target, float origin_x_m,
                       float origin_y_m, uint8_t contacts_in_room,
                       bool urgent = false);
    /* Snake/column corridor movement between two points. */
    void planSnakeCorridor(float from_x_m, float from_y_m,
                           float to_x_m, float to_y_m);
    /* Carousel bound/cover alternation around a point for the pair role. */
    void planCarousel(float center_x_m, float center_y_m, float radius_m,
                      uint8_t cycles = 1);
    /* Explicit waypoint list (no target freshness requirement). */
    void setWaypoints(const CqbWaypoint *wps, int count);

    int routeCount() const { return route_count_; }
    const CqbWaypoint *waypoints() const { return waypoints_; }
    const CqbWaypoint &waypointAt(int i) const { return waypoints_[i]; }

    CqbNavOutput update(const CqbNavInput &in,
                        const CqbTarget *target = nullptr);

    CqbState state() const { return state_; }
    CqbPhase phase() const { return phase_; }
    int waypointIndex() const { return wp_index_; }
    bool routeDone() const { return route_done_; }

    const char *stateName() const { return stateName(state_); }
    const char *phaseName() const { return phaseName(phase_); }
    static const char *stateName(CqbState state);
    static const char *phaseName(CqbPhase phase);
    static const char *tacticName(uint8_t tactic);

private:
    void clearRoute();
    bool addWaypoint(const CqbWaypoint &wp);
    void beginRoute(uint32_t now_ms, const CqbNavInput &in);
    void advanceWaypoint(uint32_t now_ms, const CqbWaypoint &prev_wp);
    void shiftTimers(uint32_t delta_ms);
    uint16_t altitudeThrottle(const CqbNavInput &in);
    float centeringRoll(const CqbNavInput &in) const;
    static float wrapAngleDeg(float a);
    static CqbPhase phaseForTactic(uint8_t tactic);

    uint8_t role_ = CQB_ROLE_LEAD;
    uint8_t pair_size_ = 1;
    uint8_t sector_id_ = 0;

    uint32_t command_timeout_ms_ = CQB_COMMAND_TIMEOUT_MS;
    uint32_t waypoint_timeout_ms_ = CQB_WAYPOINT_TIMEOUT_MS;
    uint32_t mission_timeout_ms_ = CQB_MISSION_TIMEOUT_MS;
    bool auto_plan_enabled_ = true;

    CqbWaypoint waypoints_[CQB_MAX_WAYPOINTS];
    int route_count_ = 0;
    int wp_index_ = 0;
    bool auto_route_ = false;
    bool route_active_ = false;
    bool route_done_ = false;

    CqbState state_ = CQB_STATE_IDLE;
    CqbPhase phase_ = CQB_PHASE_IDLE;

    CqbTarget last_target_{};
    bool have_target_ = false;
    uint32_t target_rx_ms_ = 0;

    uint32_t route_start_ms_ = 0;
    uint32_t waypoint_start_ms_ = 0;
    uint32_t hold_until_ms_ = 0;
    uint32_t last_update_ms_ = 0;
    bool have_last_ms_ = false;

    float leg_start_x_ = 0.0f;
    float leg_start_y_ = 0.0f;
    float leg_progress_m_ = 0.0f;

    float last_throttle_ = CQB_HOVER_THROTTLE;
    uint16_t target_altitude_mm_ = CQB_DEFAULT_ALTITUDE_MM;
};
