#pragma once

#include <stddef.h>
#include <stdint.h>

#include "radar_v2_config.h"

struct RadarPoint {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float doppler = 0.0f; /* m/s, + = receding */
    float snr_db = 0.0f;
    float noise_db = 0.0f;
    float range_m = 0.0f;
    float azimuth_deg = 0.0f;
    float elevation_deg = 0.0f;
};

struct RadarTrack {
    uint32_t id = 0;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
    float vz = 0.0f;
    float confidence = 0.0f; /* 0..1 */
};

struct RadarVital {
    bool valid = false;
    uint16_t id = 0;
    uint16_t range_bin = 0;
    float heart_bpm = 0.0f;
    float breath_bpm = 0.0f;
    float breath_deviation = 0.0f;
    float phase_mm = 0.0f;
    float confidence = 0.0f; /* 0..1 */
    bool motion = false;
    uint8_t n_wave = 0;
    float heart_wave[15] = {};
    float breath_wave[15] = {};
};

struct RadarFrame {
    uint32_t frame_number = 0;
    uint32_t time_cpu_cycles = 0;
    uint32_t num_detected = 0;
    uint32_t num_tlvs = 0;
    uint32_t timestamp_ms = 0;
    bool legacy_header = false;
    bool has_points = false;
    bool has_tracks = false;
    bool has_vitals = false;
    bool has_range_doppler = false;
    uint16_t point_count = 0;
    uint16_t track_count = 0;
    uint16_t vital_count = 0;
    uint32_t range_doppler_bytes = 0;
    RadarPoint points[RADAR_V2_MAX_POINTS];
    RadarTrack tracks[RADAR_V2_MAX_TRACKS];
    RadarVital vitals[RADAR_V2_MAX_VITALS];
};

/* Streaming parser for TI mmWave SDK 3.x UART TLV frames.
 *
 * Frame header (little-endian):
 *   magic 02 01 04 03 06 05 08 07 (8 B)
 *   standard (40 B): version, totalPacketLen, platform, frameNumber,
 *                    timeCpuCycles, numDetectedObj, numTLVs, subFrameNumber
 *   legacy   (32 B): totalPacketLen, platform, frameNumber, timeCpuCycles,
 *                    numDetectedObj, numTLVs
 * TLV: type(u32), length(u32), payload[length] (length excludes the 8 B TLV header).
 */
class Iwr6843Parser {
public:
    using FrameCallback = void (*)(const RadarFrame &frame, void *ctx);

    Iwr6843Parser();

    void reset();
    void feed(const uint8_t *data, size_t len);
    void setCallback(FrameCallback cb, void *ctx);

    const RadarFrame &lastFrame() const { return frame_; }
    uint32_t frameCount() const { return frames_; }
    uint32_t parseErrors() const { return parse_errors_; }
    uint32_t overflowCount() const { return overflow_; }
    uint32_t resyncCount() const { return resyncs_; }

private:
    uint8_t buf_[RADAR_V2_MAX_FRAME_BYTES];
    size_t len_ = 0;

    RadarFrame frame_;
    FrameCallback cb_ = nullptr;
    void *cb_ctx_ = nullptr;

    uint32_t frames_ = 0;
    uint32_t parse_errors_ = 0;
    uint32_t overflow_ = 0;
    uint32_t resyncs_ = 0;

    void processBuffer();
    bool parseFrame(const uint8_t *p, size_t total, size_t header_size);
    void handleTlv(uint32_t type, const uint8_t *payload, uint32_t length);
    void finalizePoints();
};
