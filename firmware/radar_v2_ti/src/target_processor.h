#pragma once

#include <stdint.h>

#include "iwr6843_tlv.h"

struct VitalSummary {
    bool valid = false;
    float breath_bpm = 0.0f;
    float heart_bpm = 0.0f;
    uint8_t confidence = 0;
    float phase_mm = 0.0f;
    uint32_t last_ms = 0;
};

class VitalTracker {
public:
    void reset();
    void update(const RadarFrame &frame, uint32_t now_ms);
    const VitalSummary &summary() const { return summary_; }

private:
    VitalSummary summary_;
    float ema_breath_ = 0.0f;
    float ema_heart_ = 0.0f;
};

struct ProcessedTarget {
    uint16_t id = 0;
    uint8_t class_id = 0;  /* SWARM_RADAR_CLASS_* */
    uint8_t flags = 0;     /* SWARM_RADAR_TRACK_FLAG_* */
    uint8_t confidence = 0;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float range_m = 0.0f;
    float azimuth_deg = 0.0f;
    float elevation_deg = 0.0f;
    float velocity_mps = 0.0f;
    float snr_db = 0.0f;
    float doppler_spread_mps = 0.0f;
    uint16_t point_count = 0;
};

class TargetProcessor {
public:
    void begin();
    void reset();
    void update(const RadarFrame &frame, uint32_t now_ms, const VitalSummary &vital);
    const ProcessedTarget *targets() const { return out_; }
    size_t targetCount() const { return out_count_; }

private:
    static constexpr size_t kMaxClusters = 8;
    static constexpr size_t kMaxStored = 16;
    static constexpr size_t kMaxOut = 8;

    struct Cluster {
        uint16_t n = 0;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        float sdop = 0.0f;
        float min_dop = 0.0f, max_dop = 0.0f;
        float sum_snr = 0.0f, max_snr = 0.0f;
        uint32_t snr_n = 0;
        float sum_range = 0.0f;
        float sum_az = 0.0f, sum_el = 0.0f;
    };

    struct Stored {
        bool used = false;
        uint16_t id = 0;
        float x = 0.0f, y = 0.0f, z = 0.0f;
        float vx = 0.0f, vy = 0.0f, vz = 0.0f;
        float range_m = 0.0f, azimuth_deg = 0.0f, elevation_deg = 0.0f;
        float velocity_mps = 0.0f, snr_db = 0.0f, spread_mps = 0.0f;
        uint8_t class_id = 0;
        uint8_t flags = 0;
        uint8_t confidence = 0;
        uint16_t point_count = 0;
        uint32_t last_ms = 0;
    };

    ProcessedTarget out_[kMaxOut];
    size_t out_count_ = 0;
    Stored stored_[kMaxStored];
    uint16_t next_id_ = 1;

    void processTracks(const RadarFrame &frame, uint32_t now_ms, const VitalSummary &vital);
    void processPoints(const RadarFrame &frame, uint32_t now_ms, const VitalSummary &vital);
    Stored &allocateStored();
    void emit(const Stored &s);
    static void classify(Stored &s, const VitalSummary &vital, uint32_t now_ms);
};
