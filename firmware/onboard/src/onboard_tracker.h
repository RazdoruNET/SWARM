#pragma once

#include <stdint.h>

#include "onboard_dsp.h"

struct OnboardTrackOutput {
    bool alert;
    bool track_valid;
    uint8_t trend;
    uint8_t confidence;
    uint16_t freq_hz;
    float snr_db;
    float amp_db;
    float noise_floor_db;
    uint16_t peak_raw;
    bool harmonic;
    bool saturated;
    bool rpm_cancelled;
    uint16_t rpm_hz_x10;
    bool matched;
    uint32_t timestamp_ms;
};

void onboardTrackerInit();
OnboardTrackOutput onboardTrackerUpdate(const OnboardDetection &det,
                                        float threshold_db,
                                        uint32_t timestamp_ms);
