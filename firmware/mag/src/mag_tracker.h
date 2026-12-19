#pragma once

#include <stdint.h>

#include "mag_dsp.h"

struct MagTrackOutput {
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
    uint32_t timestamp_ms;
    bool matched;
};

void magTrackerInit();
MagTrackOutput magTrackerUpdate(const MagDetection &det, float threshold_db,
                                uint32_t timestamp_ms);
