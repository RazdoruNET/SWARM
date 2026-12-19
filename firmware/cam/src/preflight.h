#pragma once

#include <stdint.h>

/* Preflight self-test for the ESP32-CAM node.
 *
 * The module is deliberately free of Arduino/ESP-IDF dependencies so the
 * exact same check logic can be compiled and exercised on the host
 * (tests/test_case_launch.py).  Hardware snapshot collection lives in
 * firmware/cam/src/main.cpp.
 *
 * Checks (bit positions):
 *   0 CAMERA  - camera driver initialised and at least one frame captured
 *   1 IMU     - fresh FC telemetry with TELEM_FLAG_IMU_OK
 *   2 TOF     - fresh telemetry, TELEM_FLAG_TOF_OK and enough valid ranges
 *   3 BATTERY - telemetry voltage >= configured minimum
 *   4 UART    - UART driver initialised and FC telemetry fresh
 *   5 WIFI    - station connected (configurable)
 *   6 SERVER  - fresh authenticated server control link (configurable)
 *   7 ESPNOW  - ESP-NOW initialised and peer count >= threshold (configurable)
 */

enum PreflightCheck : uint8_t {
    PREFLIGHT_CHECK_CAMERA = 0,
    PREFLIGHT_CHECK_IMU = 1,
    PREFLIGHT_CHECK_TOF = 2,
    PREFLIGHT_CHECK_BATTERY = 3,
    PREFLIGHT_CHECK_UART = 4,
    PREFLIGHT_CHECK_WIFI = 5,
    PREFLIGHT_CHECK_SERVER = 6,
    PREFLIGHT_CHECK_ESPNOW = 7,
    PREFLIGHT_CHECK_COUNT = 8,
};

#define PREFLIGHT_CHECK_BIT(chk) ((uint8_t)(1u << (chk)))

enum PreflightStatus : uint8_t {
    PREFLIGHT_NOT_RUN = 0,
    PREFLIGHT_RUNNING = 1,
    PREFLIGHT_PASS = 2,
    PREFLIGHT_FAIL = 3,
};

struct PreflightConfig {
    uint16_t min_battery_mv = 14000;
    uint32_t telemetry_timeout_ms = 1500;
    uint32_t server_timeout_ms = 5000;
    uint32_t boot_timeout_ms = 12000;
    uint8_t min_tof_count = 2;
    uint8_t min_espnow_peers = 0;
    bool require_wifi = true;
    bool require_server = true;
    bool require_espnow = true;
};

struct PreflightInput {
    bool camera_ok = false;
    uint32_t camera_frames = 0;
    bool telemetry_valid = false;
    uint32_t telemetry_age_ms = 0xFFFFFFFFu;
    uint8_t telemetry_flags = 0;
    uint16_t battery_mv = 0;
    uint8_t tof_valid_count = 0;
    bool uart_initialized = false;
    bool wifi_connected = false;
    bool server_link_ok = false;
    uint32_t server_age_ms = 0xFFFFFFFFu;
    bool espnow_ready = false;
    int espnow_peers = 0;
};

struct PreflightResult {
    uint8_t status = PREFLIGHT_NOT_RUN;
    uint8_t failed_checks = 0xFFu;
    uint8_t passed_checks = 0;
    uint16_t battery_mv = 0;
    uint8_t tof_valid_count = 0;
    int espnow_peers = 0;
    uint32_t updated_ms = 0;
};

class CamPreflight {
public:
    void begin(const PreflightConfig &cfg, uint32_t now_ms);
    PreflightResult evaluate(const PreflightInput &in, uint32_t now_ms) const;

    /* Boot sequence: evaluates every call until all checks pass or the boot
     * timeout expires, then latches PASS/FAIL.  Before the timeout the
     * returned status is PREFLIGHT_RUNNING while failed_checks shows what is
     * still missing. */
    PreflightResult pollBoot(const PreflightInput &in, uint32_t now_ms);

    /* Fresh check before every ARM/autostart attempt.  Updates the latched
     * result; callers must block ARM unless status == PREFLIGHT_PASS. */
    PreflightResult armCheck(const PreflightInput &in, uint32_t now_ms);

    PreflightResult result() const { return last_; }
    const PreflightConfig &config() const { return cfg_; }
    bool begun() const { return begun_; }
    bool bootLatched() const { return boot_latched_; }
    bool bootTimedOut() const { return boot_timed_out_; }
    bool passed() const { return last_.status == PREFLIGHT_PASS; }
    bool canArm() const { return passed(); }
    uint32_t bootStartedMs() const { return boot_started_ms_; }

    void reset(uint32_t now_ms);

    static const char *checkName(uint8_t check_index);
    static const char *statusName(uint8_t status);

private:
    PreflightConfig cfg_{};
    PreflightResult last_{};
    uint32_t boot_started_ms_ = 0;
    bool begun_ = false;
    bool boot_latched_ = false;
    bool boot_timed_out_ = false;
};
