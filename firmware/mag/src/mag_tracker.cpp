#include "mag_tracker.h"

#include <math.h>
#include <stdint.h>

#include "mag_config.h"
#include "protocol.h"

namespace {

struct TrackerState {
    bool valid = false;
    bool alert = false;
    float freq_hz = 0.0f;
    float snr_db = 0.0f;
    float amp_ema_db = 0.0f;
    float amp_ref_db = 0.0f;
    float noise_floor_db = 0.0f;
    uint16_t peak_raw = 0;
    uint16_t hits = 0;
    uint16_t misses = 0;
    bool harmonic = false;
    bool saturated = false;

    bool cand_valid = false;
    float cand_freq_hz = 0.0f;
    uint16_t cand_hits = 0;
};

TrackerState g_state;

float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

float frequencyTolerance(float freq_hz) {
    return fmaxf(MAG_TRACK_MIN_TOL_HZ, freq_hz * MAG_TRACK_TOL_FRAC);
}

bool isNear(float a, float b, float reference) {
    return fabsf(a - b) <= frequencyTolerance(reference);
}

void startTrack(const MagDetection &det, uint16_t hits) {
    g_state.valid = true;
    g_state.alert = false;
    g_state.freq_hz = det.freq_hz;
    g_state.snr_db = det.snr_db;
    g_state.amp_ema_db = det.amp_db;
    g_state.amp_ref_db = det.amp_db;
    g_state.noise_floor_db = det.noise_floor_db;
    g_state.peak_raw = det.peak_raw;
    g_state.hits = hits;
    g_state.misses = 0;
    g_state.harmonic = det.harmonic;
    g_state.saturated = det.saturated;
    g_state.cand_valid = false;
    g_state.cand_hits = 0;
}

void updateTrackValues(const MagDetection &det) {
    g_state.hits = (g_state.hits < 60000u) ? (uint16_t)(g_state.hits + 1u) : g_state.hits;
    g_state.misses = 0;
    g_state.freq_hz = 0.7f * g_state.freq_hz + 0.3f * det.freq_hz;
    g_state.snr_db = det.snr_db;
    g_state.amp_ema_db = MAG_TREND_EMA_ALPHA * det.amp_db +
                         (1.0f - MAG_TREND_EMA_ALPHA) * g_state.amp_ema_db;
    g_state.amp_ref_db = (1.0f - MAG_TREND_REF_ALPHA) * g_state.amp_ref_db +
                         MAG_TREND_REF_ALPHA * det.amp_db;
    g_state.noise_floor_db = det.noise_floor_db;
    g_state.peak_raw = det.peak_raw;
    g_state.harmonic = det.harmonic;
    g_state.saturated = det.saturated;
}

uint8_t trendFromAmplitude(float trend_db) {
    if (fabsf(trend_db) < MAG_TREND_THRESHOLD_DB) {
        return SWARM_MAG_DETECT_TREND_STABLE;
    }
    return (trend_db > 0.0f) ? SWARM_MAG_DETECT_TREND_APPROACHING
                             : SWARM_MAG_DETECT_TREND_RECEDING;
}

} // namespace

void magTrackerInit() {
    g_state = TrackerState{};
}

MagTrackOutput magTrackerUpdate(const MagDetection &det, float threshold_db,
                                uint32_t timestamp_ms) {
    MagTrackOutput out{};
    out.timestamp_ms = timestamp_ms;

    const bool det_ok = det.valid && det.snr_db >= threshold_db && det.peak_raw > 0;
    bool matched = false;

    if (!g_state.valid) {
        g_state.cand_valid = false;
        g_state.cand_hits = 0;
        g_state.alert = false;
        if (det_ok) {
            startTrack(det, 1u);
            matched = true;
        }
    } else if (det_ok && isNear(det.freq_hz, g_state.freq_hz, g_state.freq_hz)) {
        updateTrackValues(det);
        matched = true;
        g_state.cand_valid = false;
        g_state.cand_hits = 0;
    } else {
        if (det_ok) {
            if (g_state.cand_valid &&
                isNear(det.freq_hz, g_state.cand_freq_hz, g_state.cand_freq_hz)) {
                if (g_state.cand_hits < 60000u) {
                    ++g_state.cand_hits;
                }
                g_state.cand_freq_hz =
                    0.7f * g_state.cand_freq_hz + 0.3f * det.freq_hz;
            } else {
                g_state.cand_valid = true;
                g_state.cand_freq_hz = det.freq_hz;
                g_state.cand_hits = 1u;
            }
            if (g_state.cand_hits >= MAG_CONFIRM_WINDOWS) {
                const uint16_t hits = g_state.cand_hits;
                startTrack(det, hits);
                matched = true;
            }
        } else {
            g_state.cand_valid = false;
            g_state.cand_hits = 0;
        }

        if (!matched) {
            ++g_state.misses;
            if (g_state.misses > MAG_RELEASE_WINDOWS) {
                g_state = TrackerState{};
            }
        }
    }

    const bool confirmed =
        g_state.valid && g_state.hits >= MAG_CONFIRM_WINDOWS;
    const float trend_db = g_state.amp_ema_db - g_state.amp_ref_db;
    uint8_t trend = SWARM_MAG_DETECT_TREND_UNKNOWN;
    float confidence = 0.0f;

    if (g_state.valid) {
        trend = trendFromAmplitude(trend_db);
        const float snr_margin = clampf((g_state.snr_db - threshold_db) / 12.0f, 0.0f, 1.0f);
        const float persist =
            clampf((float)g_state.hits / (float)MAG_CONFIRM_WINDOWS, 0.0f, 1.0f);
        const float trend_score = clampf(fabsf(trend_db) / 5.0f, 0.0f, 1.0f);
        confidence = 40.0f * snr_margin + 40.0f * persist + 20.0f * trend_score;
        if (g_state.harmonic) {
            confidence += 10.0f;
        }
        if (!confirmed) {
            confidence = fminf(confidence, 35.0f);
        }
        if (g_state.misses > 0) {
            confidence *= fmaxf(0.0f, 1.0f - 0.12f * (float)g_state.misses);
        }
        confidence = clampf(confidence, 0.0f, 100.0f);

        if (matched && confirmed && confidence >= MAG_ALERT_MIN_CONFIDENCE) {
            g_state.alert = true;
        }
        if (!confirmed) {
            g_state.alert = false;
        }
    } else {
        g_state.alert = false;
    }

    out.matched = matched;
    out.track_valid = confirmed;
    out.alert = g_state.valid && confirmed && g_state.alert;
    out.trend = g_state.valid ? trend : SWARM_MAG_DETECT_TREND_UNKNOWN;
    out.confidence = (g_state.valid) ? (uint8_t)lroundf(confidence) : 0u;
    if (g_state.valid) {
        out.freq_hz = (g_state.freq_hz <= 0.0f) ? 0u
                      : (g_state.freq_hz >= 65535.0f) ? 65535u
                      : (uint16_t)lroundf(g_state.freq_hz);
        out.snr_db = g_state.snr_db;
        out.amp_db = g_state.amp_ema_db;
        out.noise_floor_db = g_state.noise_floor_db;
        out.peak_raw = g_state.peak_raw;
        out.harmonic = g_state.harmonic;
        out.saturated = g_state.saturated;
    }
    return out;
}
