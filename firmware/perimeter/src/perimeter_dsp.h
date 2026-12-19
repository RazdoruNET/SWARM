#pragma once

#include <stdint.h>

struct PerimeterDetection {
    bool valid;
    float freq_hz;
    float snr_db;
    float amp_db;
    float noise_floor_db;
    uint16_t peak_raw;     /* normalized 0..65535 full-scale sine */
    bool harmonic;
    bool saturated;
};

void perimeterDspInit(float sample_rate_hz, float full_scale_amplitude);
PerimeterDetection perimeterAnalyze(const int32_t *samples, int count);
void perimeterDspResetAverage();
