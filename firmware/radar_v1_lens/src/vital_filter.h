#pragma once

#include <stdint.h>

#include "radar_uart_parser.h"

struct VitalResult {
    bool valid = false;
    bool wind_reject = false;
    bool motion_target = false;
    float breath_bpm = 0.0f;
    float heart_bpm = 0.0f;
    uint8_t confidence = 0;
    float spectral_ratio = 0.0f;
    float breath_band_ratio = 0.0f;
    float peak_freq_hz = 0.0f;
    float phase_amp_rad = 0.0f;
    float motion_score = 0.0f;
};

class VitalFilter {
public:
    VitalFilter();

    void reset();
    void update(const RadarSample &s, uint32_t now_ms);
    VitalResult evaluate(uint32_t now_ms);

private:
    static constexpr size_t kRingSize = 256;
    static constexpr size_t kHistSize = 8;

    float phase_[kRingSize] = {};
    uint32_t phase_ts_[kRingSize] = {};
    size_t phase_n_ = 0;
    size_t phase_head_ = 0;
    uint32_t last_phase_seq_ = 0;

    float breath_hist_[kHistSize] = {};
    float heart_hist_[kHistSize] = {};
    float dist_hist_[kHistSize] = {};
    size_t breath_n_ = 0;
    size_t heart_n_ = 0;
    size_t dist_n_ = 0;
    size_t breath_head_ = 0;
    size_t heart_head_ = 0;
    size_t dist_head_ = 0;

    uint32_t last_sample_frame_ = 0;
    uint32_t last_frame_ms_ = 0;
    uint32_t moving_since_ms_ = 0;
    bool moving_active_ = false;
    uint32_t valid_hold_until_ms_ = 0;
    uint32_t wind_until_ms_ = 0;
    uint32_t last_spectrum_ms_ = 0;

    float spectral_ratio_ = 0.0f;
    float breath_band_ratio_ = 0.0f;
    float heart_band_ratio_ = 0.0f;
    float peak_freq_hz_ = 0.0f;
    float phase_amp_rad_ = 0.0f;
    float last_confidence_ = 0.0f;
    float ema_breath_ = 0.0f;
    float ema_heart_ = 0.0f;

    bool presence_ = false;
    bool stationary_ = false;
    bool distance_valid_ = false;
    float distance_m_ = 0.0f;

    void pushPhase(float v, uint32_t ts);
    void pushHistory(float *buf, size_t &head, size_t &count, float v);
    void computeSpectrum(uint32_t now_ms);
    static void stats(const float *buf, size_t head, size_t count, float *mean, float *std);
};
