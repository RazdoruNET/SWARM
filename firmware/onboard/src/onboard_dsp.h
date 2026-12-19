#pragma once

#include <stdint.h>

#include "onboard_rpm.h"

struct OnboardDetection {
    bool valid;
    float freq_hz;
    float snr_db;
    float amp_db;
    float noise_floor_db;
    uint16_t peak_raw;     /* normalized 0..65535 full-scale sine */
    bool harmonic;
    bool saturated;
    bool rpm_cancelled;
    uint16_t rpm_hz_x10;
};

void onboardDspInit(float sample_rate_hz);
void onboardDspResetBaseline();
OnboardDetection onboardAnalyze(const int16_t *samples, int count,
                                const OnboardRpmSnapshot &rpm);
