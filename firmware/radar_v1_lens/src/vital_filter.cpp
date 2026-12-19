#include "vital_filter.h"

#include <math.h>
#include <string.h>

#include "radar_v1_config.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float clampPct(float v) { return clampf(v, 0.0f, 100.0f); }

} // namespace

VitalFilter::VitalFilter() { reset(); }

void VitalFilter::reset() {
    phase_n_ = 0;
    phase_head_ = 0;
    last_phase_seq_ = 0;
    breath_n_ = heart_n_ = dist_n_ = 0;
    breath_head_ = heart_head_ = dist_head_ = 0;
    last_sample_frame_ = 0;
    last_frame_ms_ = 0;
    moving_since_ms_ = 0;
    moving_active_ = false;
    valid_hold_until_ms_ = 0;
    wind_until_ms_ = 0;
    last_spectrum_ms_ = 0;
    spectral_ratio_ = 0.0f;
    breath_band_ratio_ = 0.0f;
    heart_band_ratio_ = 0.0f;
    peak_freq_hz_ = 0.0f;
    phase_amp_rad_ = 0.0f;
    last_confidence_ = 0.0f;
    ema_breath_ = 0.0f;
    ema_heart_ = 0.0f;
    presence_ = false;
    stationary_ = false;
    distance_valid_ = false;
    distance_m_ = 0.0f;
}

void VitalFilter::pushPhase(float v, uint32_t ts) {
    if (!isfinite(v)) return;
    phase_[phase_head_] = v;
    phase_ts_[phase_head_] = ts;
    phase_head_ = (phase_head_ + 1u) % kRingSize;
    if (phase_n_ < kRingSize) phase_n_++;
}

void VitalFilter::pushHistory(float *buf, size_t &head, size_t &count, float v) {
    if (!isfinite(v) || v <= 0.0f) return;
    buf[head] = v;
    head = (head + 1u) % kHistSize;
    if (count < kHistSize) count++;
}

void VitalFilter::stats(const float *buf, size_t head, size_t count,
                        float *mean, float *std) {
    if (count == 0) {
        *mean = 0.0f;
        *std = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (size_t i = 0; i < count; ++i) sum += buf[i];
    const float m = sum / (float)count;
    float var = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        const float d = buf[i] - m;
        var += d * d;
    }
    (void)head;
    *mean = m;
    *std = sqrtf(var / (float)count);
}

void VitalFilter::update(const RadarSample &s, uint32_t now_ms) {
    if (s.frame_count == 0) return;
    const bool new_frame = (s.frame_count != last_sample_frame_);
    if (!new_frame) return;
    last_sample_frame_ = s.frame_count;
    last_frame_ms_ = now_ms;

    presence_ = s.presence;
    stationary_ = s.stationary;
    distance_valid_ = s.distance_valid;
    distance_m_ = s.distance_m;

    if (s.has_phase && s.phase_count != last_phase_seq_) {
        last_phase_seq_ = s.phase_count;
        /* Reject duplicate / burst updates closer than 20 ms. */
        if (phase_n_ == 0 || (uint32_t)(now_ms - phase_ts_[(phase_head_ + kRingSize - 1u) % kRingSize]) >= 20u) {
            pushPhase(s.phase_total, now_ms);
        }
    }

    if (s.has_breath) {
        pushHistory(breath_hist_, breath_head_, breath_n_, s.breath_bpm);
    }
    if (s.has_heart) {
        pushHistory(heart_hist_, heart_head_, heart_n_, s.heart_bpm);
    }
    if (s.distance_valid) {
        pushHistory(dist_hist_, dist_head_, dist_n_, s.distance_m);
    }

    /* Radar-reported gross motion: wind sway or a walking person generates it,
     * a resting chest does not. */
    const bool moving = s.moving || s.motion;
    if (moving && !s.stationary) {
        if (!moving_active_) {
            moving_active_ = true;
            moving_since_ms_ = now_ms;
        }
    } else {
        moving_active_ = false;
    }

    if ((uint32_t)(now_ms - last_spectrum_ms_) >= 500u) {
        last_spectrum_ms_ = now_ms;
        computeSpectrum(now_ms);
    }

    if (s.has_breath && s.has_heart && moving_active_ &&
        (uint32_t)(now_ms - moving_since_ms_) > 1500u) {
        wind_until_ms_ = now_ms + RADAR_V1_WIND_HOLD_MS;
    }
}

void VitalFilter::computeSpectrum(uint32_t now_ms) {
    if (phase_n_ < RADAR_V1_PHASE_MIN_SAMPLES) {
        spectral_ratio_ = 0.0f;
        breath_band_ratio_ = 0.0f;
        heart_band_ratio_ = 0.0f;
        phase_amp_rad_ = 0.0f;
        return;
    }

    float samples[kRingSize];
    const size_t n = phase_n_;
    const size_t start = (phase_head_ + kRingSize - n) % kRingSize;
    const uint32_t t0 = phase_ts_[start];
    const uint32_t t1 = phase_ts_[(start + n - 1u) % kRingSize];
    const float span_s = (float)(t1 - t0) * 0.001f;
    if (span_s < 0.5f) return;
    const float fs = (float)(n - 1u) / span_s;

    float mean = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        samples[i] = phase_[(start + i) % kRingSize];
        mean += samples[i];
    }
    mean /= (float)n;
    float var = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        samples[i] -= mean;
        var += samples[i] * samples[i];
    }
    phase_amp_rad_ = sqrtf(var / (float)n);

    /* Hann-windowed DFT on a 0.05 Hz grid, 0.10..4.00 Hz. */
    constexpr float kFMin = 0.10f;
    constexpr float kFMax = 4.00f;
    constexpr float kFStep = 0.05f;
    float total_power = 0.0f;
    float peak_power = 0.0f;
    float breath_power = 0.0f;
    float heart_power = 0.0f;
    float best_f = 0.0f;

    for (float f = kFMin; f <= kFMax + 1e-4f; f += kFStep) {
        const float w = 2.0f * kPi * f / fs;
        const float c = cosf(w);
        const float s = sinf(w);
        float cr = 1.0f, si = 0.0f;
        float re = 0.0f, im = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float hann = 0.5f - 0.5f * cosf(2.0f * kPi * (float)i / (float)(n - 1u));
            const float v = samples[i] * hann;
            re += v * cr;
            im -= v * si;
            const float ncr = cr * c - si * s;
            const float nsi = si * c + cr * s;
            cr = ncr;
            si = nsi;
        }
        const float p = re * re + im * im;
        total_power += p;
        if (p > peak_power) {
            peak_power = p;
            best_f = f;
        }
        if (f >= 0.15f && f <= 0.60f) breath_power += p;
        if (f >= 0.80f && f <= 3.00f) heart_power += p;
    }

    if (total_power > 1e-12f) {
        spectral_ratio_ = peak_power / total_power;
        breath_band_ratio_ = breath_power / total_power;
        heart_band_ratio_ = heart_power / total_power;
    } else {
        spectral_ratio_ = 0.0f;
        breath_band_ratio_ = 0.0f;
        heart_band_ratio_ = 0.0f;
    }
    peak_freq_hz_ = best_f;
    (void)now_ms;
}

VitalResult VitalFilter::evaluate(uint32_t now_ms) {
    VitalResult out;
    out.spectral_ratio = spectral_ratio_;
    out.breath_band_ratio = breath_band_ratio_;
    out.peak_freq_hz = peak_freq_hz_;
    out.phase_amp_rad = phase_amp_rad_;

    float b_mean = 0.0f, b_std = 0.0f;
    float h_mean = 0.0f, h_std = 0.0f;
    float d_mean = 0.0f, d_std = 0.0f;
    stats(breath_hist_, breath_head_, breath_n_, &b_mean, &b_std);
    stats(heart_hist_, heart_head_, heart_n_, &h_mean, &h_std);
    stats(dist_hist_, dist_head_, dist_n_, &d_mean, &d_std);

    const bool recent = (last_frame_ms_ != 0u) &&
                        ((uint32_t)(now_ms - last_frame_ms_) < 1200u);

    const bool breath_range =
        recent && breath_n_ > 0 && b_mean >= RADAR_V1_BREATH_MIN_BPM &&
        b_mean <= RADAR_V1_BREATH_MAX_BPM;
    const bool heart_range =
        recent && heart_n_ > 0 && h_mean >= RADAR_V1_HEART_MIN_BPM &&
        h_mean <= RADAR_V1_HEART_MAX_BPM;

    const bool breath_stable =
        breath_n_ < 3 || (b_mean > 0.0f && b_std / b_mean * 100.0f <= RADAR_V1_BPM_STABILITY_PCT);
    const bool heart_stable =
        heart_n_ < 3 || (h_mean > 0.0f && h_std / h_mean * 100.0f <= RADAR_V1_BPM_STABILITY_PCT);

    const bool have_spectrum = phase_n_ >= RADAR_V1_PHASE_MIN_SAMPLES;
    const bool spectrum_ok =
        !have_spectrum ||
        (spectral_ratio_ >= RADAR_V1_SPECTRAL_MIN_RATIO && breath_band_ratio_ >= 0.20f);

    const bool dist_ok =
        dist_n_ < 3 || d_std <= RADAR_V1_DISTANCE_STD_MAX_M;

    const bool moving_long =
        moving_active_ && ((uint32_t)(now_ms - moving_since_ms_) > 1500u);
    const bool motion_ok = !moving_long;

    /* Wind/branch sway rejection: no stable periodic breathing/heart signature
     * or non-stationary distance / radar gross motion. */
    bool wind = false;
    if (recent && (presence_ || distance_valid_) && !motion_ok) wind = true;
    if (recent && have_spectrum && spectral_ratio_ < RADAR_V1_SPECTRAL_MIN_RATIO &&
        breath_band_ratio_ < 0.20f) {
        wind = true;
    }
    if (recent && !dist_ok) wind = true;
    if (wind) wind_until_ms_ = now_ms + RADAR_V1_WIND_HOLD_MS;
    out.wind_reject = ((int32_t)(wind_until_ms_ - now_ms) > 0);

    float confidence = 0.0f;
    if (recent && (presence_ || stationary_)) confidence += 10.0f;
    if (breath_range) confidence += 25.0f;
    if (heart_range) confidence += 25.0f;
    if (breath_stable && heart_stable) confidence += 15.0f;
    if (spectrum_ok) confidence += 20.0f;
    if (dist_ok) confidence += 5.0f;
    if (wind) confidence -= 40.0f;
    confidence = clampPct(confidence);
    last_confidence_ = confidence;
    out.confidence = (uint8_t)lroundf(confidence);

    const bool fresh_valid =
        recent && breath_range && heart_range && breath_stable && heart_stable &&
        spectrum_ok && motion_ok && dist_ok && !wind &&
        confidence >= RADAR_V1_VITAL_MIN_CONF;

    if (fresh_valid) {
        valid_hold_until_ms_ = now_ms + 2000u;
        if (ema_breath_ <= 0.0f) ema_breath_ = b_mean;
        else ema_breath_ += 0.25f * (b_mean - ema_breath_);
        if (ema_heart_ <= 0.0f) ema_heart_ = h_mean;
        else ema_heart_ += 0.25f * (h_mean - ema_heart_);
    }

    const bool held = (int32_t)(valid_hold_until_ms_ - now_ms) > 0;
    if ((fresh_valid || held) && !wind && ema_breath_ > 0.0f && ema_heart_ > 0.0f) {
        out.valid = true;
        out.breath_bpm = ema_breath_;
        out.heart_bpm = ema_heart_;
    }

    /* Moving non-vital target (walking person / UAV candidate). */
    if (recent && !out.valid && distance_valid_ && distance_m_ > 2.0f &&
        (moving_active_ || (!stationary_ && presence_))) {
        out.motion_target = true;
    }

    return out;
}
