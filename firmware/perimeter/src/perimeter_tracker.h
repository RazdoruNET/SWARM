#pragma once

#include <stdint.h>

#include "perimeter_dsp.h"

struct PerimeterTrackOutput {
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
    bool matched;
    uint32_t timestamp_ms;
};

void perimeterTrackerInit();
PerimeterTrackOutput perimeterTrackerUpdate(const PerimeterDetection &det,
                                            float threshold_db,
                                            uint32_t timestamp_ms);
