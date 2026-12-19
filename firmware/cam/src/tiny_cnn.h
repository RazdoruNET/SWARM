#pragma once

#include <math.h>
#include <stdint.h>

/* Shared int8 fixed-point inference core for the on-board 16x16 CNNs.
 *
 * Architecture (weights quantized by tools/export_cnn_to_firmware.py):
 *   input   16x16x1 grayscale, normalized by the caller, quantized to int8
 *   conv1   3x3 pad-1, 1 -> 8, ReLU, 2x2 maxpool   -> int8 [8][8][8]
 *   conv2   3x3 pad-1, 8 -> 16, ReLU, 2x2 maxpool  -> int8 [16][4][4]
 *   dense   flatten -> 1 int32 logit -> dequant -> sigmoid
 *
 * All weights and activations are int8; convolution accumulations and biases
 * are int32.  Requantization between layers uses a precomputed Q31 multiplier
 * and shift, so the hot path needs no floating-point multiplies.  The float
 * scales are used only at the input/output boundary.
 */
constexpr int kTinyCnnInput = 16;
constexpr int kTinyCnnHalf = kTinyCnnInput / 2;
constexpr int kTinyCnnQuarter = kTinyCnnInput / 4;
constexpr int kTinyCnnConv1Out = 8;
constexpr int kTinyCnnConv2Out = 16;
constexpr int kTinyCnnConv1Flat = kTinyCnnInput * kTinyCnnInput * kTinyCnnConv1Out;
constexpr int kTinyCnnPool1Flat = kTinyCnnHalf * kTinyCnnHalf * kTinyCnnConv1Out;
constexpr int kTinyCnnConv2Flat = kTinyCnnHalf * kTinyCnnHalf * kTinyCnnConv2Out;
constexpr int kTinyCnnPool2Flat = kTinyCnnQuarter * kTinyCnnQuarter * kTinyCnnConv2Out;
static_assert(kTinyCnnConv2Flat <= kTinyCnnConv1Flat, "conv2 buffer must fit in conv1");
static_assert(kTinyCnnPool2Flat <= kTinyCnnPool1Flat, "pool2 buffer must fit in pool1");
/* conv scratch [8][16][16] + pool1 [8][8][8] (reused for conv2/pool2). */
constexpr int kTinyCnnWorkBytes = kTinyCnnConv1Flat + kTinyCnnPool1Flat;

struct TinyCnnInt8Weights {
    const int8_t *conv1w;   /* [8][1][3][3] */
    const int32_t *conv1b;  /* [8] */
    const int8_t *conv2w;   /* [16][8][3][3] */
    const int32_t *conv2b;  /* [16] */
    const int8_t *dense_w;  /* [16*4*4] */
    int32_t dense_b;
    float input_scale;
    float output_scale;     /* output int32 -> logit */
    int32_t conv1_mult;
    uint8_t conv1_shift;
    int32_t conv2_mult;
    uint8_t conv2_shift;
};

/* Optional backend adapter (TFLite Micro / ESP-DL compatible shim).
 *
 * The in-tree fixed-point int8 core below is always available and is the
 * default.  A board build may select an external runtime at compile time with
 * ``SWARM_CNN_BACKEND=1`` (TFLite Micro) or ``2`` (ESP-DL) for telemetry, and
 * register a forward function via ``tinyCnnSetBackend()`` once the external
 * interpreter is ready.  Until a hook is registered (or when no external
 * library is linked) inference stays on the fixed-point reference path, so no
 * external dependency is required to build or test the firmware.
 */
#ifndef SWARM_CNN_BACKEND
#define SWARM_CNN_BACKEND 0
#endif
#define TINY_CNN_BACKEND_FIXED 0
#define TINY_CNN_BACKEND_TFLM_MICRO 1
#define TINY_CNN_BACKEND_ESP_DL 2

typedef float (*TinyCnnForwardFn)(const TinyCnnInt8Weights &,
                                  const float *, int8_t *);

struct TinyCnnBackendInfo {
    const char *name;
    int requested;
    bool hook_registered;
    bool external_runtime;
};

inline TinyCnnForwardFn &tinyCnnBackendSlot() {
    static TinyCnnForwardFn fn = nullptr;
    return fn;
}

inline bool tinyCnnSetBackend(TinyCnnForwardFn fn) {
    tinyCnnBackendSlot() = fn;
    return fn != nullptr;
}

inline void tinyCnnResetBackend() { tinyCnnBackendSlot() = nullptr; }

inline TinyCnnBackendInfo tinyCnnBackendInfo() {
    TinyCnnBackendInfo info;
#if SWARM_CNN_BACKEND == TINY_CNN_BACKEND_TFLM_MICRO
    info.name = "tflite-micro";
    info.requested = TINY_CNN_BACKEND_TFLM_MICRO;
    info.external_runtime = true;
#elif SWARM_CNN_BACKEND == TINY_CNN_BACKEND_ESP_DL
    info.name = "esp-dl";
    info.requested = TINY_CNN_BACKEND_ESP_DL;
    info.external_runtime = true;
#else
    info.name = "fixed-int8";
    info.requested = TINY_CNN_BACKEND_FIXED;
    info.external_runtime = false;
#endif
    info.hook_registered = tinyCnnBackendSlot() != nullptr;
    return info;
}

/* Valid 3x3 pad-1 MAC positions over an SxS map sum to (3*S - 2)^2. */
constexpr int kTinyCnnConvMacs =
    ((3 * kTinyCnnInput - 2) * (3 * kTinyCnnInput - 2)) * kTinyCnnConv1Out +
    ((3 * kTinyCnnHalf - 2) * (3 * kTinyCnnHalf - 2)) *
        kTinyCnnConv2Out * kTinyCnnConv1Out;
constexpr int kTinyCnnDenseMacs = kTinyCnnPool2Flat;
constexpr int kTinyCnnTotalMacs = kTinyCnnConvMacs + kTinyCnnDenseMacs;

inline int8_t tinyCnnClampI8(int32_t v) {
    if (v < -127) return (int8_t)-127;
    if (v > 127) return (int8_t)127;
    return (int8_t)v;
}

inline int32_t tinyCnnRequant(int32_t acc, int32_t mult, uint8_t shift) {
    if (mult <= 0 || shift == 0) {
        return acc;
    }
    const int64_t prod = (int64_t)acc * (int64_t)mult;
    const int64_t round = ((int64_t)1) << (shift - 1);
    int64_t q = (prod + round) >> shift;
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (int32_t)q;
}

inline int8_t tinyCnnQuantizeInput(float v, float scale) {
    if (scale <= 0.0f) {
        return 0;
    }
    const float x = v / scale;
    const int32_t q = (x >= 0.0f) ? (int32_t)(x + 0.5f) : (int32_t)(x - 0.5f);
    return tinyCnnClampI8(q);
}

inline float tinyCnnForwardInt8(const TinyCnnInt8Weights &w,
                                const float input[kTinyCnnInput * kTinyCnnInput],
                                int8_t *work) {
    if (work == nullptr) {
        return -1.0f;
    }
    int8_t qin[kTinyCnnInput * kTinyCnnInput];
    for (int i = 0; i < kTinyCnnInput * kTinyCnnInput; ++i) {
        qin[i] = tinyCnnQuantizeInput(input[i], w.input_scale);
    }
    int8_t *conv = work;
    int8_t *pool = work + kTinyCnnConv1Flat;

    /* conv1 + requant + ReLU -> conv[oc][y][x] (int8). */
    for (int oc = 0; oc < kTinyCnnConv1Out; ++oc) {
        for (int y = 0; y < kTinyCnnInput; ++y) {
            for (int x = 0; x < kTinyCnnInput; ++x) {
                int32_t acc = w.conv1b[oc];
                for (int ky = 0; ky < 3; ++ky) {
                    const int iy = y + ky - 1;
                    if (iy < 0 || iy >= kTinyCnnInput) continue;
                    for (int kx = 0; kx < 3; ++kx) {
                        const int ix = x + kx - 1;
                        if (ix < 0 || ix >= kTinyCnnInput) continue;
                        acc += (int32_t)qin[iy * kTinyCnnInput + ix] *
                               (int32_t)w.conv1w[oc * 9 + ky * 3 + kx];
                    }
                }
                int32_t q = tinyCnnRequant(acc, w.conv1_mult, w.conv1_shift);
                if (q < 0) q = 0;
                if (q > 127) q = 127;
                conv[(oc * kTinyCnnInput + y) * kTinyCnnInput + x] = (int8_t)q;
            }
        }
    }

    /* 2x2 maxpool -> pool[oc][y][x], 8x8 (int8). */
    for (int oc = 0; oc < kTinyCnnConv1Out; ++oc) {
        for (int y = 0; y < kTinyCnnHalf; ++y) {
            for (int x = 0; x < kTinyCnnHalf; ++x) {
                int best = -128;
                for (int j = 0; j < 2; ++j) {
                    for (int i = 0; i < 2; ++i) {
                        const int v =
                            conv[(oc * kTinyCnnInput + (y * 2 + j)) * kTinyCnnInput +
                                 (x * 2 + i)];
                        if (v > best) best = v;
                    }
                }
                pool[(oc * kTinyCnnHalf + y) * kTinyCnnHalf + x] = (int8_t)best;
            }
        }
    }

    /* conv2 + requant + ReLU -> conv[oc][y][x], 8x8 (reusing conv buffer). */
    for (int oc = 0; oc < kTinyCnnConv2Out; ++oc) {
        for (int y = 0; y < kTinyCnnHalf; ++y) {
            for (int x = 0; x < kTinyCnnHalf; ++x) {
                int32_t acc = w.conv2b[oc];
                for (int ic = 0; ic < kTinyCnnConv1Out; ++ic) {
                    const int8_t *kernel =
                        w.conv2w + (oc * kTinyCnnConv1Out + ic) * 9;
                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = y + ky - 1;
                        if (iy < 0 || iy >= kTinyCnnHalf) continue;
                        for (int kx = 0; kx < 3; ++kx) {
                            const int ix = x + kx - 1;
                            if (ix < 0 || ix >= kTinyCnnHalf) continue;
                            acc += (int32_t)pool[(ic * kTinyCnnHalf + iy) *
                                                 kTinyCnnHalf + ix] *
                                   (int32_t)kernel[ky * 3 + kx];
                        }
                    }
                }
                int32_t q = tinyCnnRequant(acc, w.conv2_mult, w.conv2_shift);
                if (q < 0) q = 0;
                if (q > 127) q = 127;
                conv[(oc * kTinyCnnHalf + y) * kTinyCnnHalf + x] = (int8_t)q;
            }
        }
    }

    /* 2x2 maxpool -> pool2[oc][y][x], 4x4 (int8). */
    for (int oc = 0; oc < kTinyCnnConv2Out; ++oc) {
        for (int y = 0; y < kTinyCnnQuarter; ++y) {
            for (int x = 0; x < kTinyCnnQuarter; ++x) {
                int best = -128;
                for (int j = 0; j < 2; ++j) {
                    for (int i = 0; i < 2; ++i) {
                        const int v =
                            conv[(oc * kTinyCnnHalf + (y * 2 + j)) *
                                     kTinyCnnHalf +
                                 (x * 2 + i)];
                        if (v > best) best = v;
                    }
                }
                pool[(oc * kTinyCnnQuarter + y) * kTinyCnnQuarter + x] =
                    (int8_t)best;
            }
        }
    }

    int32_t logit_q = w.dense_b;
    for (int i = 0; i < kTinyCnnPool2Flat; ++i) {
        logit_q += (int32_t)pool[i] * (int32_t)w.dense_w[i];
    }
    const float logit = (float)logit_q * w.output_scale;
    if (logit > 30.0f) return 1.0f;
    if (logit < -30.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-logit));
}

/* Dispatch to the registered backend hook, else the fixed-point core. */
inline float tinyCnnForward(const TinyCnnInt8Weights &w,
                            const float *input, int8_t *work) {
    TinyCnnForwardFn fn = tinyCnnBackendSlot();
    if (fn != nullptr) {
        return fn(w, input, work);
    }
    return tinyCnnForwardInt8(w, input, work);
}
