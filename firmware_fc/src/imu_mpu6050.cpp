#include "imu_mpu6050.h"

#include <esp_timer.h>
#include <math.h>

#include "i2c_bus.h"

Mpu6050 *Mpu6050::s_isr_instance = nullptr;

namespace {
constexpr uint8_t REG_SMPLRT_DIV   = 0x19;
constexpr uint8_t REG_CONFIG       = 0x1A;
constexpr uint8_t REG_GYRO_CONFIG  = 0x1B;
constexpr uint8_t REG_ACCEL_CONFIG = 0x1C;
constexpr uint8_t REG_ACCEL_XOUT_H = 0x3B;
constexpr uint8_t REG_INT_PIN_CFG  = 0x37;
constexpr uint8_t REG_INT_ENABLE   = 0x38;
constexpr uint8_t REG_PWR_MGMT_1   = 0x6B;

constexpr float kDegToRad = 0.017453292519943295f;
constexpr float kRadToDeg = 57.29577951308232f;
} // namespace

bool Mpu6050::writeReg(uint8_t reg, uint8_t value) {
    if (!i2cBusTake()) {
        ++i2c_errors_;
        return false;
    }
    wire_->beginTransmission(IMU_I2C_ADDRESS);
    wire_->write(reg);
    wire_->write(value);
    bool ok = (wire_->endTransmission() == 0);
    i2cBusGive();
    if (!ok) {
        ++i2c_errors_;
    }
    return ok;
}

bool Mpu6050::readRegs(uint8_t reg, uint8_t *buf, size_t len) {
    if (!i2cBusTake()) {
        ++i2c_errors_;
        return false;
    }
    wire_->beginTransmission(IMU_I2C_ADDRESS);
    wire_->write(reg);
    bool ok = (wire_->endTransmission(false) == 0);
    if (ok) {
        size_t got = wire_->requestFrom((int)IMU_I2C_ADDRESS, (int)len);
        if (got != len) {
            ok = false;
        } else {
            for (size_t i = 0; i < len; ++i) {
                buf[i] = (uint8_t)wire_->read();
            }
        }
    }
    i2cBusGive();
    if (!ok) {
        ++i2c_errors_;
    }
    return ok;
}

bool Mpu6050::begin(TwoWire *wire) {
    wire_ = wire;
    s_isr_instance = this;
    initialized_ = false;
    calibrated_ = false;

    uint8_t who = 0;
    if (!readRegs(IMU_WHO_AM_I_REG, &who, 1)) {
        Serial.println("[IMU] WHO_AM_I read failed");
        return false;
    }
    if (!(who == 0x68 || who == 0x70 || who == 0x71)) {
        Serial.printf("[IMU] unexpected WHO_AM_I=0x%02X\n", who);
        return false;
    }

    if (!writeReg(REG_PWR_MGMT_1, 0x80)) {
        return false;
    }
    vTaskDelay(pdMS_TO_TICKS(100));

    if (!writeReg(REG_PWR_MGMT_1, 0x01)) return false;   /* PLL gyro X */
    vTaskDelay(pdMS_TO_TICKS(10));
    if (!writeReg(REG_SMPLRT_DIV, 0x00)) return false;   /* 1 kHz */
    if (!writeReg(REG_CONFIG, 0x03)) return false;       /* DLPF 42 Hz */
    if (!writeReg(REG_GYRO_CONFIG, 0x18)) return false;  /* +/-2000 deg/s */
    if (!writeReg(REG_ACCEL_CONFIG, 0x10)) return false; /* +/-8 g */
    if (!writeReg(REG_INT_PIN_CFG, 0x30)) return false;  /* latch + clear read */
    if (!writeReg(REG_INT_ENABLE, 0x01)) return false;   /* data ready */

    pinMode(IMU_INT_PIN, INPUT);
    attachInterrupt(digitalPinToInterrupt(IMU_INT_PIN), &Mpu6050::isrThunk, RISING);
    initialized_ = true;
    resetOrientation();
    return true;
}

bool Mpu6050::readRaw(ImuRawSample &out) {
    uint8_t buf[14];
    if (!readRegs(REG_ACCEL_XOUT_H, buf, sizeof(buf))) {
        return false;
    }
    out.accel[0] = (int16_t)((buf[0] << 8) | buf[1]);
    out.accel[1] = (int16_t)((buf[2] << 8) | buf[3]);
    out.accel[2] = (int16_t)((buf[4] << 8) | buf[5]);
    out.temp = (int16_t)((buf[6] << 8) | buf[7]);
    out.gyro[0] = (int16_t)((buf[8] << 8) | buf[9]);
    out.gyro[1] = (int16_t)((buf[10] << 8) | buf[11]);
    out.gyro[2] = (int16_t)((buf[12] << 8) | buf[13]);
    return true;
}

bool Mpu6050::calibrate(uint32_t duration_ms, uint8_t attempts) {
    if (!initialized_) {
        return false;
    }
    calibrated_ = false;

    for (uint8_t attempt = 0; attempt < attempts; ++attempt) {
        double gyro_sum[3] = {0.0, 0.0, 0.0};
        double accel_sum[3] = {0.0, 0.0, 0.0};
        double gyro_sq[3] = {0.0, 0.0, 0.0};
        double accel_sq[3] = {0.0, 0.0, 0.0};
        uint32_t n = 0;

        const int64_t deadline_us = esp_timer_get_time() + (int64_t)duration_ms * 1000LL;
        while (esp_timer_get_time() < deadline_us) {
            ImuRawSample raw;
            if (readRaw(raw)) {
                for (int i = 0; i < 3; ++i) {
                    const double a = (double)raw.accel[i];
                    const double g = (double)raw.gyro[i];
                    accel_sum[i] += a;
                    accel_sq[i] += a * a;
                    gyro_sum[i] += g;
                    gyro_sq[i] += g * g;
                }
                ++n;
            }
            vTaskDelay(1);
        }

        if (n < 100) {
            Serial.printf("[IMU] calibration attempt %u: too few samples (%lu)\n",
                          attempt + 1, (unsigned long)n);
            continue;
        }

        float accel_mean_g[3];
        float accel_std_g[3];
        float gyro_mean_dps[3];
        float gyro_std_dps[3];
        for (int i = 0; i < 3; ++i) {
            double am = accel_sum[i] / n;
            double gm = gyro_sum[i] / n;
            double av = accel_sq[i] / n - am * am;
            double gv = gyro_sq[i] / n - gm * gm;
            if (av < 0.0) av = 0.0;
            if (gv < 0.0) gv = 0.0;
            accel_mean_g[i] = (float)(am / IMU_ACCEL_LSB_PER_G);
            accel_std_g[i] = (float)(sqrt(av) / IMU_ACCEL_LSB_PER_G);
            gyro_mean_dps[i] = (float)(gm / IMU_GYRO_LSB_PER_DPS);
            gyro_std_dps[i] = (float)(sqrt(gv) / IMU_GYRO_LSB_PER_DPS);
            gyro_bias_raw_[i] = (float)gm;
            accel_bias_raw_[i] = (float)(am - (i == 2 ? IMU_ACCEL_LSB_PER_G : 0.0));
        }

        const float accel_norm = sqrtf(accel_mean_g[0] * accel_mean_g[0] +
                                       accel_mean_g[1] * accel_mean_g[1] +
                                       accel_mean_g[2] * accel_mean_g[2]);
        const float gyro_norm = sqrtf(gyro_mean_dps[0] * gyro_mean_dps[0] +
                                      gyro_mean_dps[1] * gyro_mean_dps[1] +
                                      gyro_mean_dps[2] * gyro_mean_dps[2]);
        bool ok = fabsf(accel_norm - 1.0f) <= 0.25f && gyro_norm <= 30.0f;
        for (int i = 0; i < 3 && ok; ++i) {
            if (accel_std_g[i] > 0.15f || gyro_std_dps[i] > 5.0f) {
                ok = false;
            }
        }

        Serial.printf("[IMU] calib %u: n=%lu |a|=%.3fg |g_bias|=%.2fdps "
                      "stdA=(%.3f,%.3f,%.3f) stdG=(%.2f,%.2f,%.2f) %s\n",
                      attempt + 1, (unsigned long)n, accel_norm, gyro_norm,
                      accel_std_g[0], accel_std_g[1], accel_std_g[2],
                      gyro_std_dps[0], gyro_std_dps[1], gyro_std_dps[2],
                      ok ? "OK" : "RETRY");

        if (ok) {
            calibrated_ = true;
            resetOrientation();
            return true;
        }
    }
    Serial.println("[IMU] calibration FAILED");
    return false;
}

void Mpu6050::resetOrientation() {
    q_[0] = 1.0f;
    q_[1] = 0.0f;
    q_[2] = 0.0f;
    q_[3] = 0.0f;
    est_ = ImuEstimate{};
    est_.accel_g[2] = 1.0f;
}

void Mpu6050::madgwickUpdate(float ax, float ay, float az,
                             float gx_dps, float gy_dps, float gz_dps, float dt) {
    const float gx = gx_dps * kDegToRad;
    const float gy = gy_dps * kDegToRad;
    const float gz = gz_dps * kDegToRad;

    float q0 = q_[0], q1 = q_[1], q2 = q_[2], q3 = q_[3];
    float qDot0 = 0.5f * (-q1 * gx - q2 * gy - q3 * gz);
    float qDot1 = 0.5f * ( q0 * gx + q2 * gz - q3 * gy);
    float qDot2 = 0.5f * ( q0 * gy - q1 * gz + q3 * gx);
    float qDot3 = 0.5f * ( q0 * gz + q1 * gy - q2 * gx);

    const float a_norm = sqrtf(ax * ax + ay * ay + az * az);
    if (a_norm > 0.001f) {
        ax /= a_norm;
        ay /= a_norm;
        az /= a_norm;

        /* f = estimated gravity - measured acceleration */
        const float f1 = 2.0f * (q1 * q3 - q0 * q2) - ax;
        const float f2 = 2.0f * (q0 * q1 + q2 * q3) - ay;
        const float f3 = 2.0f * (0.5f - q1 * q1 - q2 * q2) - az;

        /* gradient = J^T * f */
        float g0 = -2.0f * q2 * f1 + 2.0f * q1 * f2;
        float g1 =  2.0f * q3 * f1 + 2.0f * q0 * f2 - 4.0f * q1 * f3;
        float g2 = -2.0f * q0 * f1 + 2.0f * q3 * f2 - 4.0f * q2 * f3;
        float g3 =  2.0f * q1 * f1 + 2.0f * q2 * f2;
        const float g_norm = sqrtf(g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3);
        if (g_norm > 0.0001f) {
            g0 /= g_norm;
            g1 /= g_norm;
            g2 /= g_norm;
            g3 /= g_norm;
            qDot0 -= kBeta * g0;
            qDot1 -= kBeta * g1;
            qDot2 -= kBeta * g2;
            qDot3 -= kBeta * g3;
        }
    }

    q0 += qDot0 * dt;
    q1 += qDot1 * dt;
    q2 += qDot2 * dt;
    q3 += qDot3 * dt;

    const float q_norm = sqrtf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    if (q_norm > 0.0001f) {
        q0 /= q_norm;
        q1 /= q_norm;
        q2 /= q_norm;
        q3 /= q_norm;
    } else {
        q0 = 1.0f;
        q1 = q2 = q3 = 0.0f;
    }
    q_[0] = q0;
    q_[1] = q1;
    q_[2] = q2;
    q_[3] = q3;
}

void Mpu6050::updateEuler() {
    const float q0 = q_[0], q1 = q_[1], q2 = q_[2], q3 = q_[3];
    float roll = atan2f(2.0f * (q0 * q1 + q2 * q3),
                        1.0f - 2.0f * (q1 * q1 + q2 * q2));
    float sinp = 2.0f * (q0 * q2 - q3 * q1);
    if (sinp > 1.0f) sinp = 1.0f;
    if (sinp < -1.0f) sinp = -1.0f;
    float pitch = asinf(sinp);
    float yaw = atan2f(2.0f * (q0 * q3 + q1 * q2),
                       1.0f - 2.0f * (q2 * q2 + q3 * q3));

    /* Mapping to README conventions: roll+ right down, pitch+ nose up, yaw+ right */
    est_.roll_deg = roll * kRadToDeg;
    est_.pitch_deg = -pitch * kRadToDeg;
    est_.yaw_deg = -yaw * kRadToDeg;
}

bool Mpu6050::update(float dt) {
    ImuRawSample raw;
    if (!readRaw(raw)) {
        return false;
    }

    const float ax = (raw.accel[0] - accel_bias_raw_[0]) / IMU_ACCEL_LSB_PER_G;
    const float ay = (raw.accel[1] - accel_bias_raw_[1]) / IMU_ACCEL_LSB_PER_G;
    const float az = (raw.accel[2] - accel_bias_raw_[2]) / IMU_ACCEL_LSB_PER_G;
    const float gx = (raw.gyro[0] - gyro_bias_raw_[0]) / IMU_GYRO_LSB_PER_DPS;
    const float gy = (raw.gyro[1] - gyro_bias_raw_[1]) / IMU_GYRO_LSB_PER_DPS;
    const float gz = (raw.gyro[2] - gyro_bias_raw_[2]) / IMU_GYRO_LSB_PER_DPS;

    est_.accel_g[0] = ax;
    est_.accel_g[1] = ay;
    est_.accel_g[2] = az;
    est_.gyro_raw_dps[0] = gx;
    est_.gyro_raw_dps[1] = gy;
    est_.gyro_raw_dps[2] = gz;

    /* Control rates per README: roll=+gx, pitch=-gy, yaw=-gz */
    est_.roll_rate_dps = gx;
    est_.pitch_rate_dps = -gy;
    est_.yaw_rate_dps = -gz;

    madgwickUpdate(ax, ay, az, gx, gy, gz, dt);
    updateEuler();
    return true;
}

void Mpu6050::handleDrdyIsr() {
    BaseType_t woken = pdFALSE;
    if (drdy_task_ != nullptr) {
        vTaskNotifyGiveFromISR(drdy_task_, &woken);
    }
    if (woken == pdTRUE) {
        portYIELD_FROM_ISR(woken);
    }
}

void IRAM_ATTR Mpu6050::isrThunk() {
    if (s_isr_instance != nullptr) {
        s_isr_instance->handleDrdyIsr();
    }
}
