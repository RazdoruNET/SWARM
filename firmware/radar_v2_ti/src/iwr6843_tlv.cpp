#include "iwr6843_tlv.h"

#include <math.h>
#include <string.h>

namespace {

const uint8_t kMagic[8] = {0x02, 0x01, 0x04, 0x03, 0x06, 0x05, 0x08, 0x07};
constexpr float kPi = 3.14159265358979323846f;

inline uint16_t rdU16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

inline int16_t rdI16(const uint8_t *p) { return (int16_t)rdU16(p); }

inline uint32_t rdU32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

inline float rdF32(const uint8_t *p) {
    float f = 0.0f;
    memcpy(&f, p, sizeof(f));
    return f;
}

inline bool validPacketLen(uint32_t len) {
    return len >= 40u && len <= RADAR_V2_MAX_FRAME_BYTES && (len % 32u) == 0u;
}

inline bool validLegacyLen(uint32_t len) {
    return len >= 32u && len <= RADAR_V2_MAX_FRAME_BYTES && (len % 32u) == 0u;
}

inline float scaleRate(float v, float hz_threshold) {
    if (!isfinite(v) || v <= 0.0f) return 0.0f;
    return (v < hz_threshold) ? (v * 60.0f) : v;
}

inline float clamp01(float v) {
    if (!isfinite(v)) return 0.0f;
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

} // namespace

Iwr6843Parser::Iwr6843Parser() { reset(); }

void Iwr6843Parser::reset() {
    len_ = 0;
    frame_ = RadarFrame{};
}

void Iwr6843Parser::setCallback(FrameCallback cb, void *ctx) {
    cb_ = cb;
    cb_ctx_ = ctx;
}

void Iwr6843Parser::feed(const uint8_t *data, size_t len) {
    if (data == nullptr || len == 0) return;
    if (len_ + len > sizeof(buf_)) {
        overflow_++;
        len_ = 0; /* drop the corrupt/oversized tail, resync on next magic */
    }
    const size_t room = sizeof(buf_) - len_;
    const size_t take = len < room ? len : room;
    memcpy(&buf_[len_], data, take);
    len_ += take;
    processBuffer();
}

void Iwr6843Parser::processBuffer() {
    size_t pos = 0;
    while (len_ - pos >= 8) {
        /* Search for the 8-byte magic word. */
        size_t found = SIZE_MAX;
        for (size_t i = 0; i + 8 <= len_ - pos; ++i) {
            if (memcmp(&buf_[pos + i], kMagic, 8) == 0) {
                found = i;
                break;
            }
        }
        if (found == SIZE_MAX) {
            /* Keep the last 7 bytes: a magic word may span chunk boundaries. */
            if (len_ - pos > 7) {
                resyncs_++;
                pos = len_ - 7;
            }
            break;
        }
        if (found > 0) {
            resyncs_++;
            pos += found;
        }

        const size_t avail = len_ - pos;
        if (avail < 20) break; /* magic + enough header fields */

        const uint32_t field_a = rdU32(&buf_[pos + 8]);
        const uint32_t field_b = rdU32(&buf_[pos + 12]);
        size_t header_size = 0;
        uint32_t total = 0;
        if (validPacketLen(field_b)) {
            header_size = 40;
            total = field_b;
        } else if (validLegacyLen(field_a)) {
            header_size = 32;
            total = field_a;
        } else {
            pos += 1;
            continue;
        }
        if (total > RADAR_V2_MAX_FRAME_BYTES) {
            parse_errors_++;
            pos += 1;
            continue;
        }
        if (avail < total) break; /* wait for the rest of the frame */

        if (parseFrame(&buf_[pos], total, header_size)) {
            frames_++;
            if (cb_ != nullptr) cb_(frame_, cb_ctx_);
        } else {
            parse_errors_++;
            pos += 1;
            continue;
        }
        pos += total;
    }

    if (pos > 0) {
        const size_t remain = len_ - pos;
        if (remain > 0) memmove(buf_, &buf_[pos], remain);
        len_ = remain;
    }
}

bool Iwr6843Parser::parseFrame(const uint8_t *p, size_t total, size_t header_size) {
    frame_ = RadarFrame{};
    frame_.legacy_header = (header_size == 32);

    uint32_t offset = 0;
    if (header_size == 40) {
        frame_.frame_number = rdU32(p + 20);
        frame_.time_cpu_cycles = rdU32(p + 24);
        frame_.num_detected = rdU32(p + 28);
        frame_.num_tlvs = rdU32(p + 32);
        offset = 40;
    } else {
        frame_.frame_number = rdU32(p + 16);
        frame_.time_cpu_cycles = rdU32(p + 20);
        frame_.num_detected = rdU32(p + 24);
        frame_.num_tlvs = rdU32(p + 28);
        offset = 32;
    }

    for (uint32_t i = 0; i < frame_.num_tlvs; ++i) {
        if (offset > total || total - offset < 8u) {
            parse_errors_++;
            break;
        }
        const uint32_t type = rdU32(p + offset);
        const uint32_t length = rdU32(p + offset + 4);
        offset += 8;
        if (offset > total || (size_t)length > total - offset) {
            parse_errors_++;
            break;
        }
        handleTlv(type, p + offset, length);
        offset += length;
    }

    finalizePoints();
    return true;
}

void Iwr6843Parser::handleTlv(uint32_t type, const uint8_t *payload, uint32_t length) {
    switch (type) {
    case 1: { /* Detected points: x, y, z, doppler (4 x f32) */
        if (length < 16) break;
        uint32_t count = length / 16u;
        if (count > RADAR_V2_MAX_POINTS) count = RADAR_V2_MAX_POINTS;
        for (uint32_t i = 0; i < count; ++i) {
            const uint8_t *q = payload + i * 16u;
            RadarPoint &pt = frame_.points[i];
            pt.x = rdF32(q + 0);
            pt.y = rdF32(q + 4);
            pt.z = rdF32(q + 8);
            pt.doppler = rdF32(q + 12);
        }
        frame_.point_count = (uint16_t)count;
        frame_.has_points = true;
        break;
    }

    case 7: { /* Detected points side info: snr, noise (int16, 0.1 dB) */
        if (length < 4) break;
        uint32_t count = length / 4u;
        if (count > frame_.point_count) count = frame_.point_count;
        for (uint32_t i = 0; i < count; ++i) {
            const uint8_t *q = payload + i * 4u;
            frame_.points[i].snr_db = (float)rdI16(q + 0) * 0.1f;
            frame_.points[i].noise_db = (float)rdI16(q + 2) * 0.1f;
        }
        break;
    }

    case 301: { /* Extended point cloud (int16 + units) */
        if (length < 20) break;
        const float pos_unit = rdF32(payload + 0);
        const float dop_unit = rdF32(payload + 4);
        const float snr_unit = rdF32(payload + 8);
        const float noise_unit = rdF32(payload + 12);
        uint32_t count = (length - 20u) / 10u;
        if (count > RADAR_V2_MAX_POINTS) count = RADAR_V2_MAX_POINTS;
        for (uint32_t i = 0; i < count; ++i) {
            const uint8_t *q = payload + 20u + i * 10u;
            RadarPoint &pt = frame_.points[i];
            pt.x = (float)rdI16(q + 0) * pos_unit;
            pt.y = (float)rdI16(q + 2) * pos_unit;
            pt.z = (float)rdI16(q + 4) * pos_unit;
            pt.doppler = (float)rdI16(q + 6) * dop_unit;
            pt.snr_db = (float)q[8] * snr_unit;
            pt.noise_db = (float)q[9] * noise_unit;
        }
        frame_.point_count = (uint16_t)count;
        frame_.has_points = true;
        break;
    }

    case 1010:
    case 308: { /* Tracker output: id + pos[3] + vel[3] + acc[3] + cov[16] + g + conf */
        constexpr uint32_t kTrackBytes = 112u;
        uint32_t count = length / kTrackBytes;
        if (count > RADAR_V2_MAX_TRACKS) count = RADAR_V2_MAX_TRACKS;
        for (uint32_t i = 0; i < count; ++i) {
            const uint8_t *q = payload + i * kTrackBytes;
            RadarTrack &tr = frame_.tracks[i];
            tr.id = rdU32(q + 0);
            tr.x = rdF32(q + 4);
            tr.y = rdF32(q + 8);
            tr.z = rdF32(q + 12);
            tr.vx = rdF32(q + 16);
            tr.vy = rdF32(q + 20);
            tr.vz = rdF32(q + 24);
            tr.confidence = clamp01(rdF32(q + 108));
        }
        frame_.track_count = (uint16_t)count;
        frame_.has_tracks = (count > 0);
        break;
    }

    case 1020: { /* Compressed spherical point cloud (units + 8 B/point) */
        if (length < 20) break;
        const float elev_unit = rdF32(payload + 0);
        const float azim_unit = rdF32(payload + 4);
        const float dop_unit = rdF32(payload + 8);
        const float range_unit = rdF32(payload + 12);
        const float snr_unit = rdF32(payload + 16);
        uint32_t count = (length - 20u) / 8u;
        if (count > RADAR_V2_MAX_POINTS) count = RADAR_V2_MAX_POINTS;
        for (uint32_t i = 0; i < count; ++i) {
            const uint8_t *q = payload + 20u + i * 8u;
            const float el = (float)(int8_t)q[0] * elev_unit;
            const float az = (float)(int8_t)q[1] * azim_unit;
            const float dop = (float)rdI16(q + 2) * dop_unit;
            const float rng = (float)rdU16(q + 4) * range_unit;
            const float snr_lin = (float)rdU16(q + 6) * snr_unit;
            RadarPoint &pt = frame_.points[i];
            pt.x = rng * cosf(el) * cosf(az);
            pt.y = rng * cosf(el) * sinf(az);
            pt.z = rng * sinf(el);
            pt.doppler = dop;
            pt.snr_db = 10.0f * log10f(snr_lin > 1e-9f ? snr_lin : 1e-9f);
        }
        frame_.point_count = (uint16_t)count;
        frame_.has_points = (count > 0);
        break;
    }

    case 1040: { /* Vital signs (heart/breath rate + waveforms) */
        constexpr uint32_t kVitalBytes = 136u;
        uint32_t count = length / kVitalBytes;
        if (count > RADAR_V2_MAX_VITALS) count = RADAR_V2_MAX_VITALS;
        for (uint32_t i = 0; i < count; ++i) {
            const uint8_t *q = payload + i * kVitalBytes;
            RadarVital &v = frame_.vitals[i];
            v.id = rdU16(q + 0);
            v.range_bin = rdU16(q + 2);
            v.breath_deviation = rdF32(q + 4);
            v.heart_bpm = scaleRate(rdF32(q + 8), 10.0f);
            v.breath_bpm = scaleRate(rdF32(q + 12), 1.5f);
            for (int k = 0; k < 15; ++k) {
                v.heart_wave[k] = rdF32(q + 16 + k * 4);
                v.breath_wave[k] = rdF32(q + 76 + k * 4);
            }
            v.n_wave = 15;
            v.confidence = 0.7f;
            v.valid = (v.heart_bpm > 0.0f || v.breath_bpm > 0.0f);
        }
        if (count > 0) {
            frame_.vital_count = (uint16_t)count;
            frame_.has_vitals = true;
        }
        break;
    }

    case 10: { /* Vital Signs with People Tracking: 20 floats = 2 x 10 fields */
        if (length < 40) break;
        uint32_t persons = length / 40u;
        if (persons > 2) persons = 2;
        for (uint32_t i = 0; i < persons; ++i) {
            const uint8_t *q = payload + i * 40u;
            RadarVital &v = frame_.vitals[i];
            v.id = (uint16_t)i;
            v.heart_bpm = scaleRate(rdF32(q + 3 * 4), 10.0f);
            v.breath_bpm = scaleRate(rdF32(q + 4 * 4), 1.5f);
            v.confidence = 0.6f;
            v.valid = (v.heart_bpm > 0.0f || v.breath_bpm > 0.0f);
        }
        frame_.vital_count = (uint16_t)persons;
        frame_.has_vitals = (persons > 0);
        break;
    }

    case 9: { /* Legacy VitalSignsDemo_OutputStats (packed, 128 bytes) */
        if (length < 96) break;
        const uint8_t *q = payload;
        RadarVital &v = frame_.vitals[0];
        v.id = 0;
        v.range_bin = rdU16(q + 12);
        v.phase_mm = rdF32(q + 16);          /* unwrapPhasePeak_mm */
        v.heart_bpm = scaleRate(rdF32(q + 28), 10.0f);  /* heartRateEst_FFT */
        v.breath_bpm = scaleRate(rdF32(q + 44), 1.5f);  /* breathingRateEst_FFT */
        const float c_breath = rdF32(q + 56);
        const float c_heart = rdF32(q + 64);
        float conf = 0.5f * (c_breath + c_heart);
        if (conf > 1.5f) conf *= 0.01f;
        v.confidence = clamp01(conf);
        v.motion = rdF32(q + 84) > 0.5f;     /* motionDetectedFlag */
        v.valid = (v.heart_bpm > 0.0f || v.breath_bpm > 0.0f);
        frame_.vital_count = 1;
        frame_.has_vitals = v.valid;
        break;
    }

    case 5: /* Range/Doppler heat map */
        frame_.has_range_doppler = true;
        frame_.range_doppler_bytes = length;
        break;

    default:
        break;
    }
}

void Iwr6843Parser::finalizePoints() {
    const uint16_t n = frame_.point_count;
    for (uint16_t i = 0; i < n; ++i) {
        RadarPoint &pt = frame_.points[i];
        const float r = sqrtf(pt.x * pt.x + pt.y * pt.y + pt.z * pt.z);
        pt.range_m = r;
        if (r > 1e-4f) {
            pt.azimuth_deg = atan2f(pt.x, pt.y) * 180.0f / kPi;
            pt.elevation_deg = atan2f(pt.z, sqrtf(pt.x * pt.x + pt.y * pt.y)) * 180.0f / kPi;
        }
    }
}
