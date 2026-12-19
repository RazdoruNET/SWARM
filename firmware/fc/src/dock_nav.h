#pragma once

#include <stdint.h>

#include "protocol.h"

/* Dock homing, landing and charging state machine (firmware/fc + host tests).
 *
 * Pure C++ (no Arduino/FreeRTOS dependencies) so it can be compiled into a
 * host unit-test harness.  Hardware inputs are injected:
 *  - Dock beacons/coordinates arrive as DockNavPacket (UART/CAM or server);
 *  - optional local horizontal position provider (optical flow/UWB/beacon
 *    triangulation) for coordinate-based homing;
 *  - optional charge current/voltage sensor hook.
 * When a hook or a fresh dock packet is absent the module falls back to the
 * legacy safe behaviour: controlled descent at the current point, then
 * disarming after a timeout (never an uncontrolled motor stop in flight).
 */

#define DOCK_NAV_DEFAULT_PAD_RADIUS_CM  35u
#define DOCK_NAV_APPROACH_ALT_MM        450.0f
#define DOCK_NAV_APPROACH_TILT_DEG      8.0f
#define DOCK_NAV_MAX_YAW_RATE_DPS       60.0f
#define DOCK_NAV_FRONT_SLOW_MM          450.0f
#define DOCK_NAV_FRONT_STOP_MM          260.0f
#define DOCK_NAV_LAND_THRESHOLD_MM      80u
#define DOCK_NAV_HOVER_THROTTLE         500.0f
#define DOCK_NAV_THROTTLE_MIN           280.0f
#define DOCK_NAV_THROTTLE_MAX           820.0f
#define DOCK_NAV_ALT_KP                 0.5f
#define DOCK_NAV_DESCEND_RATE           180.0f  /* motor units / s */
#define DOCK_NAV_MOTOR_IDLE             50.0f
#define DOCK_NAV_HOMING_TIMEOUT_MS      30000u  /* give up homing -> fallback */
#define DOCK_NAV_LAND_TIMEOUT_MS        3500u   /* descend timeout -> disarm */
#define DOCK_NAV_PACKET_LOSS_MS         1000u   /* stale dock link tolerance */
#define DOCK_NAV_CHARGE_CONFIRM_MS      1000u   /* voltage-rise confirmation */
#define DOCK_NAV_CHARGE_MIN_MA          50      /* current above = charging */
#define DOCK_NAV_CHARGE_RISE_MV         30u     /* fallback charge detection */
/* Recovered pack voltage needed before undocking: return threshold + this
 * margin so motor-current sag under hover does not re-trigger return. */
#define DOCK_NAV_UNDOCK_HYSTERESIS_MV   400u

struct DockNavInput {
    uint32_t now_ms = 0;
    float dt = 0.001f;
    uint16_t tof_down_mm = SWARM_TOF_NONE;
    uint16_t tof_front_mm = SWARM_TOF_NONE;
    uint16_t tof_left_mm = SWARM_TOF_NONE;
    uint16_t tof_right_mm = SWARM_TOF_NONE;
    float yaw_deg = 0.0f;
    uint16_t battery_mv = 0;
    bool dock_fresh = false;
    DockNavPacket dock{};
};

struct DockNavOutput {
    float roll_deg = 0.0f;
    float pitch_deg = 0.0f;
    float yaw_rate_dps = 0.0f;
    uint16_t throttle = 0;
    uint8_t phase = 0;
    bool landed = false;
    bool on_dock = false;
    bool charging = false;
    bool battery_full = false;
    bool fallback = false;
    bool timeout = false;
};

class DockNav {
public:
    enum Phase : uint8_t {
        PHASE_IDLE = 0,
        PHASE_HOMING = 1,
        PHASE_DESCEND = 2,
        PHASE_LANDED = 3,
        PHASE_CHARGING = 4,
        PHASE_FALLBACK_DESCEND = 5,
        PHASE_TIMEOUT = 6,
    };

    /* Optional local horizontal position relative to the launch origin (cm).
     * Returns false when no horizontal odometry source is fitted. */
    using PoseProviderFn = bool (*)(void *ctx, int16_t *rel_x_cm,
                                    int16_t *rel_y_cm);
    /* Optional charge sensor hook.  Returns true when the reading is fresh;
     * current_ma > 0 while the charger is delivering current. */
    using ChargeSenseFn = bool (*)(void *ctx, uint16_t *voltage_mv,
                                   int16_t *current_ma);

    void reset();
    void begin(uint32_t now_ms, float entry_throttle);

    void setPoseProvider(PoseProviderFn fn, void *ctx = nullptr) {
        pose_fn_ = fn;
        pose_ctx_ = ctx;
    }
    void setChargeSensor(ChargeSenseFn fn, void *ctx = nullptr) {
        charge_fn_ = fn;
        charge_ctx_ = ctx;
    }

    DockNavOutput update(const DockNavInput &in);
    DockNavOutput updateCharging(uint32_t now_ms, uint16_t battery_mv,
                                 uint16_t tof_down_mm,
                                 const DockNavPacket *pkt, bool dock_fresh);

    uint8_t phase() const { return phase_; }
    const char *phaseName() const;
    bool active() const { return phase_ != PHASE_IDLE; }
    bool onDock() const { return on_dock_; }
    bool charging() const { return charging_; }

private:
    bool resolveRelative(const DockNavPacket &pkt, float *range_cm,
                         float *bearing_deg) const;
    void enterFallback(uint32_t now_ms);
    void updateChargingDetection(uint32_t now_ms, uint16_t battery_mv,
                                 const DockNavPacket *pkt, bool dock_fresh);
    float altitudeThrottle(const DockNavInput &in, float target_mm);

    uint8_t phase_ = PHASE_IDLE;
    uint32_t start_ms_ = 0;
    uint32_t phase_ms_ = 0;
    uint32_t last_fresh_ms_ = 0;
    bool have_fresh_ = false;
    DockNavPacket last_pkt_{};
    float throttle_ = DOCK_NAV_MOTOR_IDLE;
    bool on_dock_ = false;
    bool charging_ = false;
    bool battery_full_ = false;
    uint16_t landed_mv_ = 0;
    uint32_t landed_ms_ = 0;
    PoseProviderFn pose_fn_ = nullptr;
    void *pose_ctx_ = nullptr;
    ChargeSenseFn charge_fn_ = nullptr;
    void *charge_ctx_ = nullptr;
};
