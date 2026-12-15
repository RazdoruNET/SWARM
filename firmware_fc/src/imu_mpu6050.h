#pragma once

#include <Arduino.h>
#include <Wire.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include "protocol.h"

#define IMU_I2C_SDA_PIN         21
#define IMU_I2C_SCL_PIN         22
#define IMU_INT_PIN             23
#define IMU_I2C_ADDRESS         0x68
#define IMU_WHO_AM_I_REG        0x75

#define IMU_GYRO_LSB_PER_DPS    16.4f   /* +/-2000 deg/s */
#define IMU_ACCEL_LSB_PER_G     4096.0f /* +/-8 g */
#define IMU_DLPF_HZ             42.0f

struct ImuRawSample {
    int16_t accel[3];
    int16_t temp;
    int16_t gyro[3];
};

struct ImuSample {
    float accel_g[3];       /* x forward, y left, z up */
    float gyro_dps[3];      /* roll rate, pitch rate, yaw rate (+right) */
};

struct ImuEstimate {
    float roll_deg;
    float pitch_deg;
    float yaw_deg;
    float roll_rate_dps;
    float pitch_rate_dps;
    float yaw_rate_dps;
    float accel_g[3];
    float gyro_raw_dps[3];
};

class Mpu6050 {
public:
    bool begin(TwoWire *wire = &Wire);
    bool calibrate(uint32_t duration_ms = 2000, uint8_t attempts = 3);
    bool update(float dt);                  /* burst read + Madgwick update */
    bool readRaw(ImuRawSample &out);        /* direct burst 0x3B..0x48 */

    void attachDataReadyTask(TaskHandle_t task) { drdy_task_ = task; }
    void resetOrientation();

    bool calibrated() const { return calibrated_; }
    uint32_t errorCount() const { return i2c_errors_; }
    const ImuEstimate &estimate() const { return est_; }

    static constexpr float kBeta = 0.05f;

private:
    bool writeReg(uint8_t reg, uint8_t value);
    bool readRegs(uint8_t reg, uint8_t *buf, size_t len);
    void madgwickUpdate(float ax, float ay, float az,
                        float gx_dps, float gy_dps, float gz_dps, float dt);
    void updateEuler();

    static void IRAM_ATTR isrThunk();
    void handleDrdyIsr();

    static Mpu6050 *s_isr_instance;
    TwoWire *wire_ = &Wire;
    TaskHandle_t drdy_task_ = nullptr;

    bool initialized_ = false;
    bool calibrated_ = false;
    uint32_t i2c_errors_ = 0;

    float gyro_bias_raw_[3] = {0.0f, 0.0f, 0.0f};
    float accel_bias_raw_[3] = {0.0f, 0.0f, 0.0f};

    float q_[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    ImuEstimate est_{};
};
