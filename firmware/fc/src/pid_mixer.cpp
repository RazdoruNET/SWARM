#include "pid_mixer.h"

namespace {
inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

const uint8_t kMotorPins[MOTOR_COUNT] = {
    MOTOR1_PIN, MOTOR2_PIN, MOTOR3_PIN, MOTOR4_PIN,
};

constexpr uint32_t kPwmMaxDuty = (1u << MOTOR_PWM_RES_BITS) - 1u;
} // namespace

void PidController::configure(const PidGains &gains) {
    gains_ = gains;
    reset();
}

void PidController::reset() {
    integral_ = 0.0f;
    prev_measurement_ = 0.0f;
    has_prev_ = false;
}

float PidController::update(float setpoint, float measurement, float dt) {
    if (dt <= 0.0f) {
        return 0.0f;
    }

    const float error = setpoint - measurement;
    const float derivative = has_prev_ ? (measurement - prev_measurement_) / dt : 0.0f;

    const float integral_candidate = integral_ + error * dt;
    const float clamped_integral = clampf(integral_candidate,
                                          -gains_.integral_limit, gains_.integral_limit);
    float output = gains_.kp * error + gains_.ki * clamped_integral
                 - gains_.kd * derivative;

    /* Conditional integration: do not wind up while output is saturated */
    const bool saturated_high = output >= gains_.output_limit && error > 0.0f;
    const bool saturated_low = output <= -gains_.output_limit && error < 0.0f;
    if (!saturated_high && !saturated_low) {
        integral_ = clamped_integral;
    }
    output = gains_.kp * error + gains_.ki * integral_ - gains_.kd * derivative;
    output = clampf(output, -gains_.output_limit, gains_.output_limit);

    prev_measurement_ = measurement;
    has_prev_ = true;
    return output;
}

void PidMixer::begin() {
    for (int i = 0; i < MOTOR_COUNT; ++i) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
        ledcAttach(kMotorPins[i], MOTOR_PWM_FREQ_HZ, MOTOR_PWM_RES_BITS);
        ledcWrite(kMotorPins[i], 0);
#else
        ledcSetup(i, MOTOR_PWM_FREQ_HZ, MOTOR_PWM_RES_BITS);
        ledcAttachPin(kMotorPins[i], i);
        ledcWrite(i, 0);
#endif
    }

    /* Angle P -> rate setpoint (deg/s per deg). Tune on the bench. */
    angle_roll_.configure(PidGains{6.0f, 0.0f, 0.0f, 0.0f, MAX_RATE_SETPOINT_DPS});
    angle_pitch_.configure(PidGains{6.0f, 0.0f, 0.0f, 0.0f, MAX_RATE_SETPOINT_DPS});

    /* Rate PIDs: output is motor command units. */
    rate_roll_.configure(PidGains{1.4f, 0.04f, 0.006f, 100.0f, 400.0f});
    rate_pitch_.configure(PidGains{1.4f, 0.04f, 0.006f, 100.0f, 400.0f});
    rate_yaw_.configure(PidGains{2.0f, 0.05f, 0.0f, 100.0f, 400.0f});

    initialized_ = true;
    reset();
}

void PidMixer::reset() {
    angle_roll_.reset();
    angle_pitch_.reset();
    rate_roll_.reset();
    rate_pitch_.reset();
    rate_yaw_.reset();
    for (int i = 0; i < MOTOR_COUNT; ++i) failed_motor_[i] = false;
}

void PidMixer::update(float dt,
                      bool motors_active,
                      bool angle_mode,
                      uint16_t throttle_cmd,
                      float roll_cmd,
                      float pitch_cmd,
                      float yaw_cmd,
                      const AttitudeInput &att,
                      uint16_t motor_out[MOTOR_COUNT]) {
    if (!motors_active) {
        reset();
        for (int i = 0; i < MOTOR_COUNT; ++i) {
            motor_out[i] = 0;
        }
        writeMotors(motor_out);
        return;
    }

    float roll_rate_sp = 0.0f;
    float pitch_rate_sp = 0.0f;
    if (angle_mode) {
        const float roll_angle_sp = clampf(roll_cmd, -MAX_ANGLE_SETPOINT_DEG,
                                           MAX_ANGLE_SETPOINT_DEG);
        const float pitch_angle_sp = clampf(pitch_cmd, -MAX_ANGLE_SETPOINT_DEG,
                                            MAX_ANGLE_SETPOINT_DEG);
        roll_rate_sp = angle_roll_.update(roll_angle_sp, att.roll_deg, dt);
        pitch_rate_sp = angle_pitch_.update(pitch_angle_sp, att.pitch_deg, dt);
    } else {
        angle_roll_.reset();
        angle_pitch_.reset();
        roll_rate_sp = clampf(roll_cmd, -MAX_RATE_SETPOINT_DPS, MAX_RATE_SETPOINT_DPS);
        pitch_rate_sp = clampf(pitch_cmd, -MAX_RATE_SETPOINT_DPS, MAX_RATE_SETPOINT_DPS);
    }

    const float roll_out = rate_roll_.update(roll_rate_sp, att.roll_rate_dps, dt);
    const float pitch_out = rate_pitch_.update(pitch_rate_sp, att.pitch_rate_dps, dt);
    const float yaw_out = rate_yaw_.update(
        clampf(yaw_cmd, -MAX_RATE_SETPOINT_DPS, MAX_RATE_SETPOINT_DPS),
        att.yaw_rate_dps, dt);

    mix(throttle_cmd, roll_out, pitch_out, yaw_out, true, motor_out);
    writeMotors(motor_out);
}

void PidMixer::mix(uint16_t throttle, float roll, float pitch, float yaw,
                   bool motors_active, uint16_t motor_out[MOTOR_COUNT]) {
    if (!motors_active) {
        for (int i = 0; i < MOTOR_COUNT; ++i) {
            motor_out[i] = 0;
        }
        return;
    }

    float t = (float)throttle;
    int failed_count = 0;
    for (int i = 0; i < MOTOR_COUNT; ++i) {
        if (failed_motor_[i]) ++failed_count;
    }
    if (failed_count > 0) {
        t = clampf(t, (float)MOTOR_IDLE, 720.0f);
    }
    if (t < (float)MOTOR_IDLE) {
        t = (float)MOTOR_IDLE;
    }
    if (t > (float)MOTOR_MAX) {
        t = (float)MOTOR_MAX;
    }

    /* X quad per README.md section 3.6 (pitch + = nose up: raise front motors) */
    float m1 = t - roll + pitch - yaw; /* FR CW  */
    float m2 = t + roll + pitch + yaw; /* FL CCW */
    float m3 = t - roll - pitch + yaw; /* RR CCW */
    float m4 = t + roll - pitch - yaw; /* RL CW  */

    const float raw[MOTOR_COUNT] = {m1, m2, m3, m4};
    for (int i = 0; i < MOTOR_COUNT; ++i) {
        float v = clampf(raw[i], 0.0f, (float)MOTOR_MAX);
        if (v < (float)MOTOR_IDLE) {
            v = (float)MOTOR_IDLE;
        }
        motor_out[i] = (uint16_t)(v + 0.5f);
    }
}

void PidMixer::setFailedMotors(const uint8_t failed[MOTOR_COUNT]) {
    int failed_count = 0;
    for (int i = 0; i < MOTOR_COUNT; ++i) {
        failed_motor_[i] = failed[i] != 0;
        if (failed_motor_[i]) ++failed_count;
    }
    if (failed_count >= MOTOR_COUNT - 1) {
        for (int i = 0; i < MOTOR_COUNT; ++i) failed_motor_[i] = true;
    }
}

void PidMixer::getFailedMotors(uint8_t out[MOTOR_COUNT]) const {
    for (int i = 0; i < MOTOR_COUNT; ++i) {
        out[i] = failed_motor_[i] ? 1u : 0u;
    }
}

void PidMixer::writeMotors(const uint16_t motor_out[MOTOR_COUNT]) {
    for (int i = 0; i < MOTOR_COUNT; ++i) {
        uint32_t v = motor_out[i];
        if (failed_motor_[i]) v = 0;
        if (v > MOTOR_MAX) {
            v = MOTOR_MAX;
        }
        const uint32_t duty = (v * kPwmMaxDuty + MOTOR_MAX / 2u) / MOTOR_MAX;
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
        ledcWrite(kMotorPins[i], duty);
#else
        ledcWrite(i, duty);
#endif
    }
}

void PidMixer::stopAll() {
    uint16_t zeros[MOTOR_COUNT] = {0, 0, 0, 0};
    writeMotors(zeros);
}
