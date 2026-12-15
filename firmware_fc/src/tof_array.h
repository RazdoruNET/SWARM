#pragma once

#include <Arduino.h>
#include <VL53L1X.h>

#include "protocol.h"

#define TOF_XSHUT_DOWN_PIN     18
#define TOF_XSHUT_FRONT_PIN    19
#define TOF_XSHUT_LEFT_PIN     4
#define TOF_XSHUT_RIGHT_PIN    13
#define TOF_XSHUT_REAR_PIN     33

#define TOF_DEFAULT_ADDR       0x29
#define TOF_ADDR_BASE          0x30
#define TOF_TIMING_BUDGET_MS   20
#define TOF_MAX_AGE_MS         100u
#define TOF_POLL_PERIOD_MS     10u

/* Virtual bumper parameters, mm / centideg */
#define BUMPER_D0_MM           450.0f
#define BUMPER_D_MIN_MM        30.0f
#define BUMPER_MAX_DEG         15.0f
#define BUMPER_K_DEG_MM        3375.0f
#define BUMPER_EMERGENCY_MM    150.0f
#define BUMPER_FLOOR_GUARD_MM  100.0f

struct AvoidanceVector {
    float roll_cdeg = 0.0f;   /* + = command roll right */
    float pitch_cdeg = 0.0f;  /* + = command pitch nose up / move back */
    bool emergency = false;
    bool floor_guard = false;
    bool stale = false;
};

class TofArray {
public:
    bool begin();
    bool poll();
    void retryFailed();

    bool present(int index) const;
    int presentCount() const;
    uint16_t lastDistanceMm(int index) const;
    uint32_t lastUpdateMs(int index) const;
    bool fresh(int index, uint32_t now_ms) const;
    bool allFresh(uint32_t now_ms) const;
    bool anyFresh(uint32_t now_ms) const;
    uint32_t snapshotAgeMs(uint32_t now_ms) const;
    void snapshot(uint16_t out[5], uint32_t now_ms) const;

    AvoidanceVector computeBumper(const uint16_t dist_mm[5], uint32_t snapshot_age_ms) const;

private:
    struct SensorState {
        VL53L1X dev;
        uint8_t xshut_pin = 0;
        uint8_t address = 0;
        bool present = false;
        bool valid = false;
        uint16_t last_mm = SWARM_TOF_NONE;
        uint32_t last_update_ms = 0;
    };

    bool initOne(int index);
    SensorState sensors_[SWARM_TOF_COUNT];
    bool begun_ = false;
};
