#pragma once

#include <stdint.h>

struct MagDetection {
    bool valid;
    float freq_hz;
    float peak_power;
    float noise_floor_power;
    float snr_db;
    float amp_db;
    float noise_floor_db;
    uint16_t peak_raw;
    bool harmonic;
    bool saturated;
};

void magDspInit(float sample_rate_hz);
MagDetection magAnalyzeWindow(const int16_t *samples, int count);
