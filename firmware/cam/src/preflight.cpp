#include "preflight.h"

#include <string.h>

#include "protocol.h"

namespace {

bool telemetryFresh(const PreflightInput &in, const PreflightConfig &cfg) {
    return in.telemetry_valid &&
           in.telemetry_age_ms <= cfg.telemetry_timeout_ms;
}

bool checkCamera(const PreflightInput &in, const PreflightConfig &) {
    return in.camera_ok && in.camera_frames > 0u;
}

bool checkImu(const PreflightInput &in, const PreflightConfig &cfg) {
    return telemetryFresh(in, cfg) &&
           (in.telemetry_flags & TELEM_FLAG_IMU_OK) != 0u;
}

bool checkTof(const PreflightInput &in, const PreflightConfig &cfg) {
    return telemetryFresh(in, cfg) &&
           (in.telemetry_flags & TELEM_FLAG_TOF_OK) != 0u &&
           in.tof_valid_count >= cfg.min_tof_count;
}

bool checkBattery(const PreflightInput &in, const PreflightConfig &cfg) {
    return telemetryFresh(in, cfg) &&
           in.battery_mv >= cfg.min_battery_mv;
}

bool checkUart(const PreflightInput &in, const PreflightConfig &cfg) {
    return in.uart_initialized && telemetryFresh(in, cfg);
}

bool checkWifi(const PreflightInput &in, const PreflightConfig &cfg) {
    if (!cfg.require_wifi) {
        return true;
    }
    return in.wifi_connected;
}

bool checkServer(const PreflightInput &in, const PreflightConfig &cfg) {
    if (!cfg.require_server) {
        return true;
    }
    return in.server_link_ok && in.server_age_ms <= cfg.server_timeout_ms;
}

bool checkEspNow(const PreflightInput &in, const PreflightConfig &cfg) {
    if (!cfg.require_espnow) {
        return true;
    }
    return in.espnow_ready && in.espnow_peers >= (int)cfg.min_espnow_peers;
}

} // namespace

void CamPreflight::begin(const PreflightConfig &cfg, uint32_t now_ms) {
    cfg_ = cfg;
    memset(&last_, 0, sizeof(last_));
    last_.status = PREFLIGHT_NOT_RUN;
    last_.failed_checks = 0xFFu;
    last_.passed_checks = 0;
    last_.updated_ms = now_ms;
    boot_started_ms_ = now_ms;
    begun_ = true;
    boot_latched_ = false;
    boot_timed_out_ = false;
}

PreflightResult CamPreflight::evaluate(const PreflightInput &in,
                                       uint32_t now_ms) const {
    PreflightResult r;
    r.battery_mv = in.battery_mv;
    r.tof_valid_count = in.tof_valid_count;
    r.espnow_peers = in.espnow_peers;
    r.updated_ms = now_ms;
    r.failed_checks = 0;
    r.passed_checks = 0;

    const bool ok[PREFLIGHT_CHECK_COUNT] = {
        checkCamera(in, cfg_),
        checkImu(in, cfg_),
        checkTof(in, cfg_),
        checkBattery(in, cfg_),
        checkUart(in, cfg_),
        checkWifi(in, cfg_),
        checkServer(in, cfg_),
        checkEspNow(in, cfg_),
    };
    for (uint8_t i = 0; i < (uint8_t)PREFLIGHT_CHECK_COUNT; ++i) {
        if (ok[i]) {
            r.passed_checks |= PREFLIGHT_CHECK_BIT(i);
        } else {
            r.failed_checks |= PREFLIGHT_CHECK_BIT(i);
        }
    }
    r.status = (r.failed_checks == 0u) ? PREFLIGHT_PASS : PREFLIGHT_FAIL;
    return r;
}

PreflightResult CamPreflight::pollBoot(const PreflightInput &in,
                                       uint32_t now_ms) {
    if (!begun_) {
        begin(cfg_, now_ms);
    }
    if (boot_latched_) {
        return last_;
    }
    PreflightResult r = evaluate(in, now_ms);
    const uint32_t elapsed = (uint32_t)(now_ms - boot_started_ms_);
    if (r.failed_checks == 0u) {
        r.status = PREFLIGHT_PASS;
        boot_latched_ = true;
        last_ = r;
        return last_;
    }
    if (cfg_.boot_timeout_ms > 0u && elapsed >= cfg_.boot_timeout_ms) {
        r.status = PREFLIGHT_FAIL;
        boot_latched_ = true;
        boot_timed_out_ = true;
        last_ = r;
        return last_;
    }
    r.status = PREFLIGHT_RUNNING;
    last_ = r;
    return last_;
}

PreflightResult CamPreflight::armCheck(const PreflightInput &in,
                                       uint32_t now_ms) {
    if (!begun_) {
        begin(cfg_, now_ms);
    }
    PreflightResult r = evaluate(in, now_ms);
    boot_latched_ = true;
    if (r.status == PREFLIGHT_PASS) {
        boot_timed_out_ = false;
    }
    last_ = r;
    return last_;
}

void CamPreflight::reset(uint32_t now_ms) {
    last_.status = PREFLIGHT_NOT_RUN;
    last_.failed_checks = 0xFFu;
    last_.passed_checks = 0;
    last_.updated_ms = now_ms;
    boot_started_ms_ = now_ms;
    boot_latched_ = false;
    boot_timed_out_ = false;
    begun_ = true;
}

const char *CamPreflight::checkName(uint8_t check_index) {
    switch (check_index) {
    case PREFLIGHT_CHECK_CAMERA: return "CAMERA";
    case PREFLIGHT_CHECK_IMU: return "IMU";
    case PREFLIGHT_CHECK_TOF: return "TOF";
    case PREFLIGHT_CHECK_BATTERY: return "BATTERY";
    case PREFLIGHT_CHECK_UART: return "UART";
    case PREFLIGHT_CHECK_WIFI: return "WIFI";
    case PREFLIGHT_CHECK_SERVER: return "SERVER";
    case PREFLIGHT_CHECK_ESPNOW: return "ESPNOW";
    default: return "UNKNOWN";
    }
}

const char *CamPreflight::statusName(uint8_t status) {
    switch (status) {
    case PREFLIGHT_NOT_RUN: return "NOT_RUN";
    case PREFLIGHT_RUNNING: return "RUNNING";
    case PREFLIGHT_PASS: return "PASS";
    case PREFLIGHT_FAIL: return "FAIL";
    default: return "UNKNOWN";
    }
}
