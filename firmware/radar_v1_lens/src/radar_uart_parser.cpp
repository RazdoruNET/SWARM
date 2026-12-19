#include "radar_uart_parser.h"

#include <math.h>
#include <string.h>

namespace {

inline uint16_t readU16BE(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

inline uint32_t readU32LE(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

inline float readF32LE(const uint8_t *p) {
    float f = 0.0f;
    memcpy(&f, p, sizeof(f));
    return f;
}

inline uint8_t xorInverse(const uint8_t *p, size_t len) {
    uint8_t v = 0;
    for (size_t i = 0; i < len; ++i) v ^= p[i];
    return (uint8_t)~v;
}

inline float clampFloat(float v, float lo, float hi) {
    if (!isfinite(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

} // namespace

RadarUartParser::RadarUartParser(Stream &stream) : stream_(stream) {}

void RadarUartParser::reset() {
    ld_len_ = 0;
    ld_expected_ = 0;
    ld_in_frame_ = false;
    mr_len_ = 0;
    mr_state_ = 0;
}

void RadarUartParser::update(uint32_t now_ms) {
    /* Cap per call so the radar task stays responsive, while still draining
     * the 1.38 Mbaud stream at the 50 ms LD6002 frame rate. */
    size_t budget = 2048;
    while (budget-- > 0 && stream_.available() > 0) {
        const int c = stream_.read();
        if (c < 0) break;
        const uint8_t b = (uint8_t)c;
        feedLd6002(b, now_ms);
        feedMr60bha1(b, now_ms);
    }
}

/* -------------------------------------------------------------------------- */
/*  HLK-LD6002 TinyFrame                                                      */
/*  SOF 0x01 | ID(2) | LEN(2) | TYPE(2) | HDR_CKSUM | DATA(LEN) | DATA_CKSUM  */
/*  Header fields are big-endian, DATA is little-endian.                      */
/* -------------------------------------------------------------------------- */

void RadarUartParser::feedLd6002(uint8_t b, uint32_t now_ms) {
    if (!ld_in_frame_) {
        if (b != 0x01) return;
        ld_buf_[0] = b;
        ld_len_ = 1;
        ld_in_frame_ = true;
        ld_expected_ = 0;
        return;
    }

    if (ld_len_ >= kLdMaxFrame) {
        sample_.frame_errors++;
        ld_in_frame_ = false;
        ld_len_ = 0;
        return;
    }
    ld_buf_[ld_len_++] = b;

    if (ld_len_ == 7) {
        ld_payload_len_ = readU16BE(&ld_buf_[3]);
        ld_type_ = readU16BE(&ld_buf_[5]);
        if (ld_payload_len_ > kLdMaxPayload) {
            sample_.frame_errors++;
            ld_in_frame_ = false;
            ld_len_ = 0;
            return;
        }
        ld_expected_ = (uint16_t)(8u + ld_payload_len_ + 1u);
        return;
    }

    if (ld_len_ == 8) {
        if (xorInverse(ld_buf_, 7) != ld_buf_[7]) {
            sample_.checksum_errors++;
            ld_in_frame_ = false;
            ld_len_ = 0;
            return;
        }
    }

    if (ld_expected_ > 0 && ld_len_ >= ld_expected_) {
        parseLd6002Frame(now_ms);
        ld_in_frame_ = false;
        ld_len_ = 0;
        ld_expected_ = 0;
    }
}

void RadarUartParser::parseLd6002Frame(uint32_t now_ms) {
    const uint8_t *payload = &ld_buf_[8];
    const uint8_t *data_ck = payload + ld_payload_len_;
    if (xorInverse(payload, ld_payload_len_) != *data_ck) {
        sample_.checksum_errors++;
        return;
    }

    switch (ld_type_) {
    case 0x0A13: /* total / breathing / heartbeat phase */
        if (ld_payload_len_ >= 12) {
            sample_.phase_total = readF32LE(payload + 0);
            sample_.phase_breath = readF32LE(payload + 4);
            sample_.phase_heart = readF32LE(payload + 8);
            sample_.has_phase = true;
            sample_.phase_count++;
        }
        break;

    case 0x0A14: /* respiratory rate, bpm */
        if (ld_payload_len_ >= 4) {
            const float bpm = readF32LE(payload);
            if (isfinite(bpm) && bpm >= 0.0f && bpm <= 80.0f) {
                sample_.breath_bpm = bpm;
                sample_.has_breath = bpm > 0.0f;
            }
        }
        break;

    case 0x0A15: /* heart rate, bpm */
        if (ld_payload_len_ >= 4) {
            const float bpm = readF32LE(payload);
            if (isfinite(bpm) && bpm >= 0.0f && bpm <= 250.0f) {
                sample_.heart_bpm = bpm;
                sample_.has_heart = bpm > 0.0f;
            }
        }
        break;

    case 0x0A16: /* flag(u32) + distance(float, cm) */
        if (ld_payload_len_ >= 8) {
            const uint32_t flag = readU32LE(payload);
            if (flag == 1u) {
                const float cm = readF32LE(payload + 4);
                if (isfinite(cm) && cm >= 0.0f && cm < 100000.0f) {
                    sample_.distance_m = cm * 0.01f;
                    sample_.distance_valid = true;
                    sample_.presence = true;
                }
            } else {
                sample_.distance_valid = false;
            }
        }
        break;

    default:
        break;
    }

    sample_.source = RadarSource::Ld6002;
    sample_.frame_count++;
    sample_.frames_ld6002++;
    sample_.last_frame_ms = now_ms;
}

/* -------------------------------------------------------------------------- */
/*  Seeed MR60BHA1                                                           */
/*  53 59 | TYPE | SUBTYPE | LEN(2 BE) | DATA(LEN) | 54 43                    */
/* -------------------------------------------------------------------------- */

void RadarUartParser::feedMr60bha1(uint8_t b, uint32_t now_ms) {
    if (mr_state_ == 0) {
        if (b == 0x53) mr_state_ = 1;
        return;
    }
    if (mr_state_ == 1) {
        if (b == 0x59) {
            mr_state_ = 2;
            mr_len_ = 0;
        } else if (b != 0x53) {
            mr_state_ = 0;
        }
        return;
    }

    if (mr_len_ >= kMrMaxFrame) {
        sample_.frame_errors++;
        mr_state_ = 0;
        mr_len_ = 0;
        return;
    }
    mr_buf_[mr_len_++] = b;

    if (mr_len_ >= 4) {
        const uint16_t data_len = readU16BE(&mr_buf_[2]);
        const uint16_t total = (uint16_t)(4u + data_len + 2u);
        if (total > kMrMaxFrame) {
            sample_.frame_errors++;
            mr_state_ = 0;
            mr_len_ = 0;
            return;
        }
        if (mr_len_ == total) {
            if (mr_buf_[total - 2] == 0x54 && mr_buf_[total - 1] == 0x43) {
                parseMr60bha1Frame(now_ms);
            } else {
                sample_.frame_errors++;
            }
            mr_state_ = 0;
            mr_len_ = 0;
        }
    }
}

void RadarUartParser::parseMr60bha1Frame(uint32_t now_ms) {
    const uint8_t type = mr_buf_[0];
    const uint8_t subtype = mr_buf_[1];
    const uint16_t len = readU16BE(&mr_buf_[2]);
    const uint8_t *data = &mr_buf_[4];
    if (len < 1) return;

    switch (type) {
    case 0x80: /* human presence / motion / distance / direction */
        switch (subtype) {
        case 0x01:
            sample_.presence = (data[0] != 0);
            break;
        case 0x02:
            sample_.stationary = (data[0] == 0x01);
            sample_.moving = (data[0] == 0x02);
            sample_.motion = sample_.moving || sample_.stationary;
            break;
        case 0x03:
            if (data[0] > 0) sample_.moving = true;
            break;
        case 0x04:
            if (len >= 2) {
                sample_.distance_m = (float)readU16BE(data) * 0.01f;
                sample_.distance_valid = true;
                sample_.presence = true;
            }
            break;
        case 0x05:
            if (len >= 6) {
                /* MR60BHA1 direction: sign-magnitude 16-bit, value / 100 m. */
                auto signMag = [](const uint8_t *p) {
                    const uint16_t raw = readU16BE(p);
                    const float v = (float)(raw & 0x7FFFu) * 0.01f;
                    return (raw & 0x8000u) ? -v : v;
                };
                sample_.dir_x_m = signMag(data + 0);
                sample_.dir_y_m = signMag(data + 2);
                sample_.dir_z_m = signMag(data + 4);
                sample_.has_direction = true;
            }
            break;
        default:
            break;
        }
        break;

    case 0x85: /* heart rate */
        if (subtype == 0x02) {
            sample_.heart_bpm = clampFloat((float)data[0], 0.0f, 250.0f);
            sample_.has_heart = sample_.heart_bpm > 0.0f;
        }
        break;

    case 0x81: /* breathing rate */
        if (subtype == 0x02) {
            sample_.breath_bpm = clampFloat((float)data[0], 0.0f, 80.0f);
            sample_.has_breath = sample_.breath_bpm > 0.0f;
        }
        break;

    default:
        break;
    }

    sample_.source = RadarSource::Mr60bha1;
    sample_.frame_count++;
    sample_.frames_mr60bha1++;
    sample_.last_frame_ms = now_ms;
}
