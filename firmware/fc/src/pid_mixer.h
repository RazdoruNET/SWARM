#pragma once

#include <Arduino.h>

#define MOTOR_COUNT             4
#define MOTOR_IDLE              50
#define MOTOR_MAX               1000
#define MOTOR_PWM_FREQ_HZ       20000
#define MOTOR_PWM_RES_BITS      11

#define MOTOR1_PIN              25   /* FR, CW */
#define MOTOR2_PIN              26   /* FL, CCW */
#define MOTOR3_PIN              27   /* RR, CCW */
#define MOTOR4_PIN              32   /* RL, CW */

#define MAX_ANGLE_SETPOINT_DEG  45.0f
#define MAX_RATE_SETPOINT_DPS   250.0f

struct AttitudeInput {
    float roll_deg = 0.0f;
    float pitch_deg = 0.0f;
    float roll_rate_dps = 0.0f;
    float pitch_rate_dps = 0.0f;
    float yaw_rate_dps = 0.0f;
};

struct PidGains {
    float kp;
    float ki;
    float kd;
    float integral_limit;
    float output_limit;
    PidGains() : kp(0.0f), ki(0.0f), kd(0.0f), integral_limit(0.0f), output_limit(0.0f) {}
    PidGains(float p, float i, float d, float il, float ol)
        : kp(p), ki(i), kd(d), integral_limit(il), output_limit(ol) {}
};

class PidController {
public:
    void configure(const PidGains &gains);
    void reset();
    float update(float setpoint, float measurement, float dt);

private:
    PidGains gains_{};
    float integral_ = 0.0f;
    float prev_measurement_ = 0.0f;
    bool has_prev_ = false;
};

class PidMixer {
public:
    void begin();
    void reset();

    /* angle_mode=true: roll_cmd/pitch_cmd are degrees; false: rate dps.
     * yaw_cmd is always a rate in deg/s (+ = right). */
    void update(float dt,
                bool motors_active,
                bool angle_mode,
                uint16_t throttle_cmd,
                float roll_cmd,
                float pitch_cmd,
                float yaw_cmd,
                const AttitudeInput &att,
                uint16_t motor_out[MOTOR_COUNT]);

    void mix(uint16_t throttle, float roll, float pitch, float yaw,
             bool motors_active, uint16_t motor_out[MOTOR_COUNT]);

    void writeMotors(const uint16_t motor_out[MOTOR_COUNT]);
    void stopAll();

    /* Damage-accommodation mixer: failed motors are zeroed and the remaining
     * motors are capped at 720. The FC must still obey ToF/attitude limits.
     * 0..MOTOR_COUNT-1 are motor indices. */
    void setFailedMotors(const uint8_t failed[MOTOR_COUNT]);
    void getFailedMotors(uint8_t out[MOTOR_COUNT]) const;

private:
    PidController angle_roll_;
    PidController angle_pitch_;
    PidController rate_roll_;
    PidController rate_pitch_;
    PidController rate_yaw_;
    bool initialized_ = false;
    bool failed_motor_[MOTOR_COUNT] = {false, false, false, false};
};
