#include "perimeter_dsp.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "perimeter_config.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int kN = PERIMETER_FFT_SIZE;       /* real samples, 4096 */
constexpr int kM = kN / 2;                   /* complex FFT size, 2048 */
constexpr int kMaxBins = PERIMETER_MAX_BAND_BINS;

float g_fs = PERIMETER_SAMPLE_RATE_HZ;
float g_full_scale = 8388608.0f;
int16_t g_window_q16[kN];                    /* window * 32767 */
float g_tw_re[kM / 2];
float g_tw_im[kM / 2];
float g_re[kM];
float g_im[kM];
float g_power[kMaxBins];
float g_noise[kMaxBins];
float g_avg_power[kMaxBins];
bool g_avg_init = false;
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
        const int step = (kM / len);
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
        const float p = g_avg_power[bin - g_bin_min];
        if (p > best) best = p;
    }
    return best;
}

} // namespace

void perimeterDspInit(float sample_rate_hz, float full_scale_amplitude) {
    g_fs = sample_rate_hz;
    g_full_scale = full_scale_amplitude;

    for (int k = 0; k < kM / 2; ++k) {
        const float angle = -2.0f * kPi * (float)k / (float)kM;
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

    g_bin_min = (int)ceilf(PERIMETER_FREQ_MIN_HZ * (float)kN / g_fs);
    g_bin_max = (int)floorf(PERIMETER_FREQ_MAX_HZ * (float)kN / g_fs);
    if (g_bin_min < 1) g_bin_min = 1;
    if (g_bin_max >= kM) g_bin_max = kM - 1;
    g_band_bins = g_bin_max - g_bin_min + 1;
    if (g_band_bins > kMaxBins) g_band_bins = kMaxBins;
    perimeterDspResetAverage();
}

void perimeterDspResetAverage() {
    g_avg_init = false;
    memset(g_avg_power, 0, sizeof(g_avg_power));
}

PerimeterDetection perimeterAnalyze(const int32_t *samples, int count) {
    PerimeterDetection out{};
    if (samples == nullptr || count < kN || g_band_bins <= 0) return out;

    double dc = 0.0;
    uint32_t sat_count = 0;
    const int scan = (count > kN) ? kN : count;
    const int32_t sat_threshold = (int32_t)(g_full_scale * 0.98f);
    for (int i = 0; i < scan; ++i) {
        dc += (double)samples[i];
        if (samples[i] >= sat_threshold || samples[i] <= -sat_threshold) ++sat_count;
    }
    dc /= (double)scan;

    /* Pack real samples into kM complex values and run a half-size complex FFT. */
    for (int n = 0; n < kM; ++n) {
        const float w0 = (float)g_window_q16[2 * n] * (1.0f / 32767.0f);
        const float w1 = (float)g_window_q16[2 * n + 1] * (1.0f / 32767.0f);
        g_re[n] = ((float)samples[2 * n] - (float)dc) * w0;
        g_im[n] = ((float)samples[2 * n + 1] - (float)dc) * w1;
    }
    fftComplex(g_re, g_im, kM);

    /* Unpack the real FFT bins of interest (k in [bin_min..bin_max], < kM). */
    for (int i = 0; i < g_band_bins; ++i) {
        const int k = g_bin_min + i;
        const int mk = (kM - k) & (kM - 1);
        const float ar = g_re[k];
        const float ai = g_im[k];
        const float br = g_re[mk];
        const float bi = -g_im[mk];

        const float er = 0.5f * (ar + br);
        const float ei = 0.5f * (ai + bi);
        const float dr = ar - br;
        const float di = ai - bi;
        const float orr = 0.5f * di;
        const float oi = -0.5f * dr;

        const float ang = -2.0f * kPi * (float)k / (float)kN;
        const float wr = cosf(ang);
        const float wi = sinf(ang);
        const float xr = er + wr * orr - wi * oi;
        const float xi = ei + wr * oi + wi * orr;
        g_power[i] = xr * xr + xi * xi;
    }

    if (!g_avg_init) {
        for (int i = 0; i < g_band_bins; ++i) g_avg_power[i] = g_power[i];
        g_avg_init = true;
    } else {
        for (int i = 0; i < g_band_bins; ++i) {
            g_avg_power[i] = PERIMETER_AVG_ALPHA * g_power[i] +
                             (1.0f - PERIMETER_AVG_ALPHA) * g_avg_power[i];
        }
    }

    int peak_idx = 0;
    float peak_power = -1.0f;
    for (int i = 0; i < g_band_bins; ++i) {
        const float p = g_avg_power[i];
        g_noise[i] = p;
        if (p > peak_power) {
            peak_power = p;
            peak_idx = i;
        }
    }
    if (peak_power <= 0.0f) return out;

    qsort(g_noise, (size_t)g_band_bins, sizeof(float), cmpFloat);
    float noise_floor = g_noise[g_band_bins / 2];
    if ((g_band_bins & 1) == 0) {
        noise_floor = 0.5f * (noise_floor + g_noise[g_band_bins / 2 - 1]);
    }
    if (noise_floor < 1e-20f) noise_floor = 1e-20f;

    const int peak_bin = g_bin_min + peak_idx;
    float delta = 0.0f;
    if (peak_idx > 0 && peak_idx < g_band_bins - 1) {
        const float a = logf(g_avg_power[peak_idx - 1] + 1e-30f);
        const float b = logf(g_avg_power[peak_idx] + 1e-30f);
        const float c = logf(g_avg_power[peak_idx + 1] + 1e-30f);
        const float denom = a - 2.0f * b + c;
        if (fabsf(denom) > 1e-9f) delta = 0.5f * (a - c) / denom;
        if (delta > 0.5f) delta = 0.5f;
        if (delta < -0.5f) delta = -0.5f;
    }

    const float freq_hz = ((float)peak_bin + delta) * g_fs / (float)kN;
    const float snr_db = 10.0f * log10f(peak_power / noise_floor);
    const float amp_linear = 2.0f * sqrtf(peak_power) / g_window_sum;
    const float amp_db = 20.0f * log10f(fmaxf(amp_linear, 1e-9f) / g_full_scale);
    const float noise_db = 10.0f * log10f(noise_floor / (g_full_scale * g_full_scale));

    bool harmonic = false;
    for (int h = 2; h <= 3; ++h) {
        const float hf = freq_hz * (float)h;
        if (hf < PERIMETER_FREQ_MIN_HZ || hf > PERIMETER_FREQ_MAX_HZ) continue;
        const float hp = bandPowerNear(hf);
        if (hp > 0.0f && 10.0f * log10f(hp / noise_floor) >= PERIMETER_HARMONIC_MIN_SNR_DB) {
            harmonic = true;
            break;
        }
    }

    const float norm = (amp_linear / g_full_scale) * 65535.0f;
    out.valid = true;
    out.freq_hz = freq_hz;
    out.snr_db = snr_db;
    out.amp_db = amp_db;
    out.noise_floor_db = noise_db;
    out.peak_raw = (norm <= 0.0f) ? 0u : (norm >= 65535.0f) ? 65535u : (uint16_t)lroundf(norm);
    out.harmonic = harmonic;
    out.saturated = (sat_count * 100u) > (uint32_t)scan;
    return out;
}
