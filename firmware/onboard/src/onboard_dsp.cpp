#include "onboard_dsp.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "onboard_config.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int kN = ONBOARD_FFT_SIZE;
constexpr int kHalf = kN / 2;
constexpr int kMaxBins = ONBOARD_MAX_BAND_BINS;

float g_fs = ONBOARD_SAMPLE_RATE_HZ;
constexpr float kFullScale = 2048.0f;
int16_t g_window_q16[kN];
float g_tw_re[kHalf];
float g_tw_im[kHalf];
float g_re[kN];
float g_im[kN];
float g_work[kMaxBins];
float g_orig[kMaxBins];
float g_power[kMaxBins];
float g_noise[kMaxBins];
float g_baseline[kMaxBins];
bool g_baseline_init = false;
uint16_t g_baseline_warmup = 0;
float g_window_sum = 1.0f;
int g_bin_min = 0;
int g_bin_max = 0;
int g_band_bins = 0;

int cmpFloat(const void *a, const void *b) {
    const float fa = *static_cast<const float *>(a);
    const float fb = *static_cast<const float *>(b);
    return (fa > fb) - (fa < fb);
}

void fftComplex(float *re, float *im, int n) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            const float tr = re[i]; re[i] = re[j]; re[j] = tr;
            const float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1;
        const int step = kN / len;
        for (int base = 0; base < n; base += len) {
            for (int j = 0; j < half; ++j) {
                const float wr = g_tw_re[j * step];
                const float wi = g_tw_im[j * step];
                const int u = base + j;
                const int v = u + half;
                const float tr = re[v] * wr - im[v] * wi;
                const float ti = re[v] * wi + im[v] * wr;
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
        }
    }
}

float bandPowerNear(float freq_hz) {
    const int center = (int)lroundf(freq_hz * (float)kN / g_fs);
    float best = 0.0f;
    for (int d = -2; d <= 2; ++d) {
        const int bin = center + d;
        if (bin < g_bin_min || bin > g_bin_max) continue;
        const float p = g_power[bin - g_bin_min];
        if (p > best) best = p;
    }
    return best;
}

} // namespace

void onboardDspInit(float sample_rate_hz) {
    g_fs = sample_rate_hz;

    for (int k = 0; k < kHalf; ++k) {
        const float angle = -2.0f * kPi * (float)k / (float)kN;
        g_tw_re[k] = cosf(angle);
        g_tw_im[k] = sinf(angle);
    }

    const float a0 = 0.35875f, a1 = 0.48829f, a2 = 0.14128f, a3 = 0.01168f;
    g_window_sum = 0.0f;
    for (int i = 0; i < kN; ++i) {
        const float p = 2.0f * kPi * (float)i / (float)(kN - 1);
        const float w = a0 - a1 * cosf(p) + a2 * cosf(2.0f * p) - a3 * cosf(3.0f * p);
        const float clamped = (w < 0.0f) ? 0.0f : (w > 1.0f) ? 1.0f : w;
        g_window_q16[i] = (int16_t)lroundf(clamped * 32767.0f);
        g_window_sum += w;
    }

    g_bin_min = (int)ceilf(ONBOARD_FREQ_MIN_HZ * (float)kN / g_fs);
    g_bin_max = (int)floorf(ONBOARD_FREQ_MAX_HZ * (float)kN / g_fs);
    if (g_bin_min < 1) g_bin_min = 1;
    if (g_bin_max >= kHalf) g_bin_max = kHalf - 1;
    g_band_bins = g_bin_max - g_bin_min + 1;
    if (g_band_bins > kMaxBins) g_band_bins = kMaxBins;
    onboardDspResetBaseline();
}

void onboardDspResetBaseline() {
    g_baseline_init = false;
    g_baseline_warmup = 0;
    memset(g_baseline, 0, sizeof(g_baseline));
}

OnboardDetection onboardAnalyze(const int16_t *samples, int count,
                                const OnboardRpmSnapshot &rpm) {
    OnboardDetection out{};
    out.rpm_hz_x10 = rpm.max_electrical_hz_x10;
    if (samples == nullptr || count < kN || g_band_bins <= 0) return out;

    double dc = 0.0;
    uint32_t sat_count = 0;
    const int scan = (count > kN) ? kN : count;
    for (int i = 0; i < scan; ++i) {
        dc += (double)samples[i];
        if (samples[i] <= 4 || samples[i] >= 4091) ++sat_count;
    }
    dc /= (double)scan;

    for (int i = 0; i < kN; ++i) {
        const float w = (float)g_window_q16[i] * (1.0f / 32767.0f);
        g_re[i] = ((float)samples[i] - (float)dc) * w;
        g_im[i] = 0.0f;
    }
    fftComplex(g_re, g_im, kN);

    bool masked[kMaxBins] = {};
    bool rpm_mask = false;
    bool rpm_active = false;
    if (rpm.valid) {
        for (int m = 0; m < 4; ++m) {
            const float rpm_m = (float)rpm.rpm[m];
            if (rpm_m <= 0.0f) continue;
            rpm_active = true;
            const uint8_t pp = (rpm.pole_pairs == 0) ? (uint8_t)ONBOARD_MOTOR_POLE_PAIRS : rpm.pole_pairs;
            const float elec_hz = (rpm_m / 60.0f) * (float)pp;
            for (int h = 1; h <= (int)ONBOARD_RPM_MAX_HARMONICS; ++h) {
                const float f = elec_hz * (float)h;
                if (f < ONBOARD_FREQ_MIN_HZ || f > ONBOARD_FREQ_MAX_HZ) continue;
                const int center = (int)lroundf(f * (float)kN / g_fs) - g_bin_min;
                int half = (int)ceilf(ONBOARD_RPM_TOL_FRAC * f * (float)kN / g_fs);
                if (half < (int)ONBOARD_RPM_MASK_MIN_BINS) half = (int)ONBOARD_RPM_MASK_MIN_BINS;
                const int lo = (center - half < 0) ? 0 : center - half;
                const int hi = (center + half >= g_band_bins) ? g_band_bins - 1
                                                              : center + half;
                if (lo > hi) continue;
                for (int i = lo; i <= hi; ++i) masked[i] = true;
                rpm_mask = true;
            }
        }
    }

    if (!g_baseline_init) {
        for (int i = 0; i < g_band_bins; ++i) {
            const int bin = g_bin_min + i;
            const float p = g_re[bin] * g_re[bin] + g_im[bin] * g_im[bin];
            g_orig[i] = p;
            g_baseline[i] = p;
            g_work[i] = p;
        }
        g_baseline_init = true;
        g_baseline_warmup = 0;
    } else {
        const bool warmup = !rpm_active && (g_baseline_warmup < 40u);
        for (int i = 0; i < g_band_bins; ++i) {
            const int bin = g_bin_min + i;
            const float p = g_re[bin] * g_re[bin] + g_im[bin] * g_im[bin];
            g_orig[i] = p;
            const float base = g_baseline[i];
            if (rpm_active) {
                /* RPM telemetry is available: mask own harmonics directly in
                 * the linear power spectrum, no whitening needed. */
                g_work[i] = p;
                g_baseline[i] = (1.0f - ONBOARD_SELF_BASELINE_ALPHA) * base +
                                ONBOARD_SELF_BASELINE_ALPHA * p;
            } else if (warmup) {
                g_work[i] = 1.0f;
                g_baseline[i] = (1.0f - ONBOARD_SELF_BASELINE_ALPHA) * base +
                                ONBOARD_SELF_BASELINE_ALPHA * p;
            } else {
                /* Blind fallback: whiten against slow persistent baseline.
                 * Do not learn a strong newly appeared line (foreign target). */
                const float ratio = p / (base + 1e-12f);
                g_work[i] = ratio;
                if (ratio < 1.5f) {
                    g_baseline[i] = (1.0f - ONBOARD_SELF_BASELINE_ALPHA) * base +
                                    ONBOARD_SELF_BASELINE_ALPHA * p;
                }
            }
        }
        if (!rpm_active && g_baseline_warmup < 60000u) ++g_baseline_warmup;
    }

    const bool use_ratio = !rpm_active && !(g_baseline_warmup < 40u);

    if (rpm_mask) {
        int i = 0;
        while (i < g_band_bins) {
            if (!masked[i]) {
                ++i;
                continue;
            }
            int j = i;
            while (j + 1 < g_band_bins && masked[j + 1]) ++j;
            float fill = 1.0f;
            bool have_left = (i > 0);
            bool have_right = (j + 1 < g_band_bins);
            if (have_left && have_right) {
                fill = 0.5f * (g_work[i - 1] + g_work[j + 1]);
            } else if (have_left) {
                fill = g_work[i - 1];
            } else if (have_right) {
                fill = g_work[j + 1];
            }
            for (int k = i; k <= j; ++k) g_work[k] = fill;
            i = j + 1;
        }
    }

    int peak_idx = 0;
    float peak_ratio = -1.0f;
    for (int i = 0; i < g_band_bins; ++i) {
        const float p = g_work[i];
        g_power[i] = p;
        g_noise[i] = p;
        if (p > peak_ratio) {
            peak_ratio = p;
            peak_idx = i;
        }
    }
    if (peak_ratio <= 0.0f) return out;

    qsort(g_noise, (size_t)g_band_bins, sizeof(float), cmpFloat);
    float noise_ratio = g_noise[g_band_bins / 2];
    if ((g_band_bins & 1) == 0) {
        noise_ratio = 0.5f * (noise_ratio + g_noise[g_band_bins / 2 - 1]);
    }
    if (noise_ratio < 1e-12f) noise_ratio = 1e-12f;

    /* Amplitude comes from the current (not whitened) power at the peak. */
    float peak_power = g_orig[peak_idx];
    if (peak_power < 1e-12f) peak_power = 1e-12f;

    const int peak_bin = g_bin_min + peak_idx;
    float delta = 0.0f;
    if (peak_idx > 0 && peak_idx < g_band_bins - 1) {
        const float a = logf(g_power[peak_idx - 1] + 1e-20f);
        const float b = logf(g_power[peak_idx] + 1e-20f);
        const float c = logf(g_power[peak_idx + 1] + 1e-20f);
        const float denom = a - 2.0f * b + c;
        if (fabsf(denom) > 1e-9f) delta = 0.5f * (a - c) / denom;
        if (delta > 0.5f) delta = 0.5f;
        if (delta < -0.5f) delta = -0.5f;
    }

    const float freq_hz = ((float)peak_bin + delta) * g_fs / (float)kN;
    const float snr_db = 10.0f * log10f(peak_ratio / noise_ratio);
    const float amp_linear = 2.0f * sqrtf(peak_power) / g_window_sum;
    const float amp_db = 20.0f * log10f(fmaxf(amp_linear, 1e-6f) / kFullScale);
    const float noise_db = amp_db - snr_db;

    bool harmonic = false;
    for (int h = 2; h <= 3; ++h) {
        const float hf = freq_hz * (float)h;
        if (hf < ONBOARD_FREQ_MIN_HZ || hf > ONBOARD_FREQ_MAX_HZ) continue;
        const float hp = bandPowerNear(hf);
        if (hp > 0.0f && 10.0f * log10f(hp / noise_ratio) >= ONBOARD_HARMONIC_MIN_SNR_DB) {
            harmonic = true;
            break;
        }
    }

    const float norm = (amp_linear / kFullScale) * 65535.0f;
    out.valid = true;
    out.freq_hz = freq_hz;
    out.snr_db = snr_db;
    out.amp_db = amp_db;
    out.noise_floor_db = noise_db;
    out.peak_raw = (norm <= 0.0f) ? 0u : (norm >= 65535.0f) ? 65535u : (uint16_t)lroundf(norm);
    out.harmonic = harmonic;
    out.saturated = (sat_count * 100u) > (uint32_t)scan;
    out.rpm_cancelled = rpm_mask;
    return out;
}
