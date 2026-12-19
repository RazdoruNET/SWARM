#pragma once

#include <Arduino.h>
#include <stdint.h>

enum class RadarSource : uint8_t {
    Unknown = 0,
    Ld6002 = 1,
    Mr60bha1 = 2,
};

struct RadarSample {
    uint32_t frame_count = 0;
    uint32_t last_frame_ms = 0;
    RadarSource source = RadarSource::Unknown;

    bool presence = false;
    bool motion = false;
    bool stationary = false;
    bool moving = false;

    bool has_breath = false;
    bool has_heart = false;
    float breath_bpm = 0.0f;   /* breaths per minute */
    float heart_bpm = 0.0f;    /* beats per minute */
    float distance_m = 0.0f;
    bool distance_valid = false;

    bool has_direction = false;
    float dir_x_m = 0.0f;
    float dir_y_m = 0.0f;
    float dir_z_m = 0.0f;

    /* LD6002 TinyFrame 0x0A13: three slow-time phase channels (radians). */
    bool has_phase = false;
    float phase_total = 0.0f;
    float phase_breath = 0.0f;
    float phase_heart = 0.0f;
    uint32_t phase_count = 0;

    uint32_t frames_ld6002 = 0;
    uint32_t frames_mr60bha1 = 0;
    uint32_t checksum_errors = 0;
    uint32_t frame_errors = 0;
};

/* Parses both HLK-LD6002 (TinyFrame, 0x01 SOF) and Seeed MR60BHA1
 * (0x53 0x59 ... 0x54 0x43) streams. Both state machines are fed in parallel;
 * the last valid source wins, so a module swap needs no recompilation.
 */
class RadarUartParser {
public:
    explicit RadarUartParser(Stream &stream);

    void reset();
    void update(uint32_t now_ms);
    const RadarSample &sample() const { return sample_; }

private:
    static constexpr size_t kLdMaxPayload = 64;
    static constexpr size_t kLdMaxFrame = 8 + kLdMaxPayload + 1;
    static constexpr size_t kMrMaxFrame = 32;

    Stream &stream_;
    RadarSample sample_;

    /* --- HLK-LD6002 TinyFrame state --- */
    uint8_t ld_buf_[kLdMaxFrame] = {};
    uint16_t ld_len_ = 0;
    uint16_t ld_expected_ = 0;
    uint16_t ld_payload_len_ = 0;
    uint16_t ld_type_ = 0;
    bool ld_in_frame_ = false;

    void feedLd6002(uint8_t b, uint32_t now_ms);
    void parseLd6002Frame(uint32_t now_ms);

    /* --- MR60BHA1 state --- */
    uint8_t mr_buf_[kMrMaxFrame] = {};
    uint8_t mr_len_ = 0;
    uint8_t mr_state_ = 0; /* 0 wait 0x53, 1 wait 0x59, 2 body */
    void feedMr60bha1(uint8_t b, uint32_t now_ms);
    void parseMr60bha1Frame(uint32_t now_ms);
};
