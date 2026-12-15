#pragma once

#include <Arduino.h>

#include "protocol.h"

#define NAV_FRONT_SLOW_MM          700.0f
#define NAV_FRONT_TURN_MM          450.0f
#define NAV_SIDE_WALL_MM           450.0f
#define NAV_CENTER_GAIN_DEG_MM     0.02f
#define NAV_CENTER_MAX_ROLL_DEG    12.0f
#define NAV_FORWARD_TILT_DEG       8.0f
#define NAV_TURN_RATE_DPS          60.0f
#define NAV_TURN_ANGLE_DEG         75.0f
#define NAV_TURN_TIMEOUT_MS        1400u
#define NAV_HOVER_THROTTLE         500.0f
#define NAV_ALT_KP                 0.5f
#define NAV_THROTTLE_MIN           280.0f
#define NAV_THROTTLE_MAX           820.0f
#define NAV_DEFAULT_ALTITUDE_MM    400u

struct NavOutput {
    float roll_deg = 0.0f;
    float pitch_deg = 0.0f;
    float yaw_rate_dps = 0.0f;
    uint16_t throttle = 0;
    bool active = false;
};

class AutonomousNav {
public:
    enum State : uint8_t {
        NAV_STOP = 0,
        NAV_FORWARD = 1,
        NAV_TURN_LEFT = 2,
        NAV_TURN_RIGHT = 3,
    };

    void reset();
    void setTargetAltitude(uint16_t mm) { target_altitude_mm_ = mm; }
    uint16_t targetAltitude() const { return target_altitude_mm_; }

    NavOutput update(float dt, uint32_t now_ms,
                     const uint16_t dist_mm[SWARM_TOF_COUNT],
                     bool tof_fresh, float yaw_deg,
                     uint16_t altitude_layer_mm = 0);

    State state() const { return state_; }
    const char *stateName() const;

private:
    uint16_t altitudeThrottle(const uint16_t dist_mm[SWARM_TOF_COUNT],
                              uint16_t altitude_layer_mm, float dt);
    float centeringRoll(const uint16_t dist_mm[SWARM_TOF_COUNT]) const;
    static float wrapAngleDeg(float a);

    State state_ = NAV_STOP;
    uint16_t target_altitude_mm_ = NAV_DEFAULT_ALTITUDE_MM;
    float turn_start_yaw_ = 0.0f;
    uint32_t turn_start_ms_ = 0;
    float last_throttle_ = NAV_HOVER_THROTTLE;
};
