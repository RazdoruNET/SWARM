#include "mag_dsp.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "mag_config.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;

float g_fs = MAG_SAMPLE_RATE_HZ;
float g_window[MAG_FFT_SIZE];
float g_tw_re[MAG_FFT_SIZE / 2];
float g_tw_im[MAG_FFT_SIZE / 2];
uint16_t g_bitrev[MAG_FFT_SIZE];
float g_re[MAG_FFT_SIZE];
float g_im[MAG_FFT_SIZE];
float g_power[MAG_FFT_SIZE / 2];
float g_noise[MAG_FFT_SIZE / 2];
float g_window_sum = 1.0f;
int g_bin_min = 0;
int g_bin_max = 0;
int g_band_bins = 0;

int cmpFloat(const void *a, const void *b) {
    const float fa = *static_cast<const float *>(a);
    const float fb = *static_cast<const float *>(b);
    return (fa > fb) - (fa < fb);
}

void fftRun() {
    for (int i = 0; i < MAG_FFT_SIZE; ++i) {
        const int j = g_bitrev[i];
        if (j > i) {
            const float tr = g_re[i];
            g_re[i] = g_re[j];
            g_re[j] = tr;
            const float ti = g_im[i];
            g_im[i] = g_im[j];
            g_im[j] = ti;
        }
    }

    for (int len = 2; len <= MAG_FFT_SIZE; len <<= 1) {
        const int half = len >> 1;
        const int step = MAG_FFT_SIZE / len;
        for (int base = 0; base < MAG_FFT_SIZE; base += len) {
            for (int j = 0; j < half; ++j) {
                const float wr = g_tw_re[j * step];
                const float wi = g_tw_im[j * step];
                const int u = base + j;
                const int v = u + half;
                const float tr = g_re[v] * wr - g_im[v] * wi;
                const float ti = g_re[v] * wi + g_im[v] * wr;
                g_re[v] = g_re[u] - tr;
                g_im[v] = g_im[u] - ti;
                g_re[u] += tr;
                g_im[u] += ti;
            }
        }
    }
}

float findBandPowerNear(float freq_hz) {
    const int center = (int)lroundf(freq_hz * (float)MAG_FFT_SIZE / g_fs);
    float best = 0.0f;
    for (int d = -2; d <= 2; ++d) {
        const int bin = center + d;
        if (bin < g_bin_min || bin > g_bin_max) {
            continue;
        }
        const float p = g_power[bin - g_bin_min];
        if (p > best) {
            best = p;
        }
    }
    return best;
}

} // namespace

void magDspInit(float sample_rate_hz) {
    g_fs = sample_rate_hz;

    int bits = 0;
    while ((1 << bits) < MAG_FFT_SIZE) {
        ++bits;
    }
    for (int i = 0; i < MAG_FFT_SIZE; ++i) {
        uint32_t rev = 0;
        for (int b = 0; b < bits; ++b) {
            if (i & (1 << b)) {
                rev |= 1u << (bits - 1 - b);
            }
        }
        g_bitrev[i] = (uint16_t)rev;
    }

    for (int k = 0; k < MAG_FFT_SIZE / 2; ++k) {
        const float angle = -2.0f * kPi * (float)k / (float)MAG_FFT_SIZE;
        g_tw_re[k] = cosf(angle);
        g_tw_im[k] = sinf(angle);
    }

    /* 4-term Blackman-Harris window. */
    const float a0 = 0.35875f;
    const float a1 = 0.48829f;
    const float a2 = 0.14128f;
    const float a3 = 0.01168f;
    g_window_sum = 0.0f;
    for (int i = 0; i < MAG_FFT_SIZE; ++i) {
        const float p = 2.0f * kPi * (float)i / (float)(MAG_FFT_SIZE - 1);
        const float w = a0 - a1 * cosf(p) + a2 * cosf(2.0f * p) - a3 * cosf(3.0f * p);
        g_window[i] = w;
        g_window_sum += w;
    }

    g_bin_min = (int)ceilf(MAG_FREQ_MIN_HZ * (float)MAG_FFT_SIZE / g_fs);
    g_bin_max = (int)floorf(MAG_FREQ_MAX_HZ * (float)MAG_FFT_SIZE / g_fs);
    if (g_bin_min < 1) {
        g_bin_min = 1;
    }
    if (g_bin_max >= MAG_FFT_SIZE / 2) {
        g_bin_max = MAG_FFT_SIZE / 2 - 1;
    }
    g_band_bins = g_bin_max - g_bin_min + 1;
}

MagDetection magAnalyzeWindow(const int16_t *samples, int count) {
    MagDetection out{};
    if (samples == nullptr || count < MAG_FFT_SIZE || g_band_bins <= 0) {
        return out;
    }

    const int n = MAG_FFT_SIZE;
    float dc = 0.0f;
    uint32_t sat_count = 0;
    const int scan = (count > n) ? n : count;
    for (int i = 0; i < scan; ++i) {
        dc += (float)samples[i];
        if (samples[i] <= 4 || samples[i] >= 4091) {
            ++sat_count;
        }
    }
    dc /= (float)scan;

    for (int i = 0; i < n; ++i) {
        g_re[i] = ((float)samples[i] - dc) * g_window[i];
        g_im[i] = 0.0f;
    }
    fftRun();

    int peak_idx = 0;
    float peak_power = -1.0f;
    for (int i = 0; i < g_band_bins; ++i) {
        const int bin = g_bin_min + i;
        const float p = g_re[bin] * g_re[bin] + g_im[bin] * g_im[bin];
        g_power[i] = p;
        g_noise[i] = p;
        if (p > peak_power) {
            peak_power = p;
            peak_idx = i;
        }
    }
    if (peak_power <= 0.0f) {
        return out;
    }

    qsort(g_noise, (size_t)g_band_bins, sizeof(float), cmpFloat);
    float noise_floor = g_noise[g_band_bins / 2];
    if ((g_band_bins & 1) == 0) {
        noise_floor = 0.5f * (noise_floor + g_noise[g_band_bins / 2 - 1]);
    }
    if (noise_floor < 1e-12f) {
        noise_floor = 1e-12f;
    }

    const int peak_bin = g_bin_min + peak_idx;
    float delta = 0.0f;
    if (peak_idx > 0 && peak_idx < g_band_bins - 1) {
        const float a = logf(g_power[peak_idx - 1] + 1e-20f);
        const float b = logf(g_power[peak_idx] + 1e-20f);
        const float c = logf(g_power[peak_idx + 1] + 1e-20f);
        const float denom = a - 2.0f * b + c;
        if (fabsf(denom) > 1e-9f) {
            delta = 0.5f * (a - c) / denom;
        }
        if (delta > 0.5f) {
            delta = 0.5f;
        } else if (delta < -0.5f) {
            delta = -0.5f;
        }
    }

    const float freq_hz = ((float)peak_bin + delta) * g_fs / (float)n;
    const float snr_db = 10.0f * log10f(peak_power / noise_floor);
    const float amp_linear = 2.0f * sqrtf(peak_power) / g_window_sum;
    const float amp_db = 20.0f * log10f(fmaxf(amp_linear, 1e-6f) / 2048.0f);
    const float noise_db = 10.0f * log10f(noise_floor / (2048.0f * 2048.0f));

    bool harmonic = false;
    for (int h = 2; h <= 3; ++h) {
        const float hf = freq_hz * (float)h;
        if (hf < MAG_FREQ_MIN_HZ || hf > MAG_FREQ_MAX_HZ) {
            continue;
        }
        const float hp = findBandPowerNear(hf);
        if (hp > 0.0f) {
            const float hsnr = 10.0f * log10f(hp / noise_floor);
            if (hsnr >= MAG_HARMONIC_MIN_SNR_DB) {
                harmonic = true;
                break;
            }
        }
    }

    out.valid = true;
    out.freq_hz = freq_hz;
    out.peak_power = peak_power;
    out.noise_floor_power = noise_floor;
    out.snr_db = snr_db;
    out.amp_db = amp_db;
    out.noise_floor_db = noise_db;
    const float amp_counts = amp_linear;
    out.peak_raw = (amp_counts <= 0.0f) ? 0
                   : (amp_counts >= 65535.0f) ? 65535
                   : (uint16_t)lroundf(amp_counts);
    out.harmonic = harmonic;
    out.saturated = (sat_count * 100u) > (uint32_t)scan;
    return out;
}
