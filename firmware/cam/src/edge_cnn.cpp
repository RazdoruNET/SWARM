#include "edge_cnn.h"

#include <math.h>
#include <string.h>

#ifdef ESP_PLATFORM
#include <esp_heap_caps.h>
#else
#include <stdlib.h>
#endif

namespace {
constexpr int kIn = EDGE_CNN_INPUT_SIZE;
constexpr int kHalf = kIn / 2;
constexpr int kQuarter = kIn / 4;
constexpr int kC1 = EDGE_CNN_CONV1_OUT;
constexpr int kC2 = EDGE_CNN_CONV2_OUT;
constexpr int kConv1Flat = kIn * kIn * kC1;
constexpr int kPool1Flat = kHalf * kHalf * kC1;
constexpr int kConv2Flat = kHalf * kHalf * kC2;
constexpr int kPool2Flat = kQuarter * kQuarter * kC2;
static_assert(kConv2Flat <= kConv1Flat, "conv2 buffer must fit in conv1");
static_assert(kPool2Flat <= kPool1Flat, "pool2 buffer must fit in pool1");
constexpr int kWorkFloats = kConv1Flat + kPool1Flat;

inline int clampInt(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline void rgb565ToRgb(uint16_t px, int &r, int &g, int &b) {
    const int r5 = (px >> 11) & 0x1F;
    const int g6 = (px >> 5) & 0x3F;
    const int b5 = px & 0x1F;
    r = (r5 * 255 + 15) / 31;
    g = (g6 * 255 + 31) / 63;
    b = (b5 * 255 + 15) / 31;
}
} // namespace

bool EdgeCnn::begin() {
    if (work_ != nullptr) {
        return true;
    }
    const size_t bytes = (size_t)kWorkFloats * sizeof(float);
#ifdef ESP_PLATFORM
    work_ = (float *)heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (work_ == nullptr) {
        work_ = (float *)heap_caps_malloc(bytes, MALLOC_CAP_8BIT);
    }
#else
    work_ = (float *)malloc(bytes);
#endif
    return work_ != nullptr;
}

void EdgeCnn::end() {
    if (work_ == nullptr) {
        return;
    }
#ifdef ESP_PLATFORM
    heap_caps_free(work_);
#else
    free(work_);
#endif
    work_ = nullptr;
}

float EdgeCnn::scoreGray(const uint8_t *gray16x16) {
    if (work_ == nullptr || gray16x16 == nullptr) {
        return -1.0f;
    }
    float input[kIn * kIn];
    for (int i = 0; i < kIn * kIn; ++i) {
        input[i] = ((float)gray16x16[i] * (1.0f / 255.0f) - kEdgeCnnMean[i]) /
                   kEdgeCnnStd[i];
    }

    float *conv = work_;
    float *pool = work_ + kConv1Flat;

    /* conv1 + ReLU -> conv[c1][y][x] */
    for (int oc = 0; oc < kC1; ++oc) {
        for (int y = 0; y < kIn; ++y) {
            for (int x = 0; x < kIn; ++x) {
                float acc = kEdgeCnnConv1B[oc];
                for (int ky = 0; ky < 3; ++ky) {
                    const int iy = y + ky - 1;
                    if (iy < 0 || iy >= kIn) continue;
                    for (int kx = 0; kx < 3; ++kx) {
                        const int ix = x + kx - 1;
                        if (ix < 0 || ix >= kIn) continue;
                        acc += kEdgeCnnConv1W[oc][0][ky][kx] * input[iy * kIn + ix];
                    }
                }
                conv[(oc * kIn + y) * kIn + x] = acc > 0.0f ? acc : 0.0f;
            }
        }
    }

    /* 2x2 maxpool -> pool[c1][y][x], 8x8 */
    for (int oc = 0; oc < kC1; ++oc) {
        for (int y = 0; y < kHalf; ++y) {
            for (int x = 0; x < kHalf; ++x) {
                float best = -1e30f;
                for (int j = 0; j < 2; ++j) {
                    for (int i = 0; i < 2; ++i) {
                        const float v = conv[(oc * kIn + (y * 2 + j)) * kIn +
                                             (x * 2 + i)];
                        if (v > best) best = v;
                    }
                }
                pool[(oc * kHalf + y) * kHalf + x] = best;
            }
        }
    }

    /* conv2 + ReLU -> conv[c2][y][x], 8x8 (reusing conv buffer) */
    for (int oc = 0; oc < kC2; ++oc) {
        for (int y = 0; y < kHalf; ++y) {
            for (int x = 0; x < kHalf; ++x) {
                float acc = kEdgeCnnConv2B[oc];
                for (int ic = 0; ic < kC1; ++ic) {
                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = y + ky - 1;
                        if (iy < 0 || iy >= kHalf) continue;
                        for (int kx = 0; kx < 3; ++kx) {
                            const int ix = x + kx - 1;
                            if (ix < 0 || ix >= kHalf) continue;
                            acc += kEdgeCnnConv2W[oc][ic][ky][kx] *
                                   pool[(ic * kHalf + iy) * kHalf + ix];
                        }
                    }
                }
                conv[(oc * kHalf + y) * kHalf + x] = acc > 0.0f ? acc : 0.0f;
            }
        }
    }

    /* 2x2 maxpool -> pool[c2][y][x], 4x4 (reusing pool buffer) */
    for (int oc = 0; oc < kC2; ++oc) {
        for (int y = 0; y < kQuarter; ++y) {
            for (int x = 0; x < kQuarter; ++x) {
                float best = -1e30f;
                for (int j = 0; j < 2; ++j) {
                    for (int i = 0; i < 2; ++i) {
                        const float v = conv[(oc * kHalf + (y * 2 + j)) * kHalf +
                                             (x * 2 + i)];
                        if (v > best) best = v;
                    }
                }
                pool[(oc * kQuarter + y) * kQuarter + x] = best;
            }
        }
    }

    float logit = EDGE_CNN_DENSE_B;
    for (int i = 0; i < kPool2Flat; ++i) {
        logit += kEdgeCnnDenseW[i] * pool[i];
    }
    if (logit > 30.0f) return 1.0f;
    if (logit < -30.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-logit));
}

float EdgeCnn::scoreRgb565(const uint8_t *buf, uint16_t width, uint16_t height,
                           uint16_t bx, uint16_t by, uint16_t bw, uint16_t bh) {
    if (work_ == nullptr || buf == nullptr || width == 0 || height == 0 ||
        bw == 0 || bh == 0) {
        return -1.0f;
    }
    const int pad = (int)(0.25f * (float)(bw > bh ? bw : bh));
    const int pad_px = pad < 2 ? 2 : pad;
    const int x0 = clampInt((int)bx - pad_px, 0, (int)width - 1);
    const int y0 = clampInt((int)by - pad_px, 0, (int)height - 1);
    const int x1 = clampInt((int)bx + (int)bw + pad_px, 0, (int)width);
    const int y1 = clampInt((int)by + (int)bh + pad_px, 0, (int)height);
    if (x1 - x0 < 2 || y1 - y0 < 2) {
        return -1.0f;
    }

    const float scale_x = (float)(x1 - x0) / (float)kIn;
    const float scale_y = (float)(y1 - y0) / (float)kIn;
    uint8_t gray[kIn * kIn];

    for (int oy = 0; oy < kIn; ++oy) {
        float sy = (float)y0 + ((float)oy + 0.5f) * scale_y - 0.5f;
        if (sy < (float)y0) sy = (float)y0;
        if (sy > (float)(y1 - 1)) sy = (float)(y1 - 1);
        const int iy0 = (int)floorf(sy);
        const int iy1 = clampInt(iy0 + 1, 0, y1 - 1);
        const float fy = sy - (float)iy0;
        for (int ox = 0; ox < kIn; ++ox) {
            float sx = (float)x0 + ((float)ox + 0.5f) * scale_x - 0.5f;
            if (sx < (float)x0) sx = (float)x0;
            if (sx > (float)(x1 - 1)) sx = (float)(x1 - 1);
            const int ix0 = (int)floorf(sx);
            const int ix1 = clampInt(ix0 + 1, 0, x1 - 1);
            const float fx = sx - (float)ix0;

            const uint8_t *p00 = buf + ((size_t)iy0 * width + ix0) * 2u;
            const uint8_t *p01 = buf + ((size_t)iy0 * width + ix1) * 2u;
            const uint8_t *p10 = buf + ((size_t)iy1 * width + ix0) * 2u;
            const uint8_t *p11 = buf + ((size_t)iy1 * width + ix1) * 2u;

            int r00, g00, b00, r01, g01, b01, r10, g10, b10, r11, g11, b11;
            rgb565ToRgb((uint16_t)(((uint16_t)p00[0] << 8) | p00[1]), r00, g00, b00);
            rgb565ToRgb((uint16_t)(((uint16_t)p01[0] << 8) | p01[1]), r01, g01, b01);
            rgb565ToRgb((uint16_t)(((uint16_t)p10[0] << 8) | p10[1]), r10, g10, b10);
            rgb565ToRgb((uint16_t)(((uint16_t)p11[0] << 8) | p11[1]), r11, g11, b11);

            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w01 = fx * (1.0f - fy);
            const float w10 = (1.0f - fx) * fy;
            const float w11 = fx * fy;
            const float rr = w00 * r00 + w01 * r01 + w10 * r10 + w11 * r11;
            const float gg = w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11;
            const float bb = w00 * b00 + w01 * b01 + w10 * b10 + w11 * b11;
            const int r8 = clampInt((int)(rr + 0.5f), 0, 255);
            const int g8 = clampInt((int)(gg + 0.5f), 0, 255);
            const int b8 = clampInt((int)(bb + 0.5f), 0, 255);
            gray[oy * kIn + ox] = (uint8_t)((77 * r8 + 150 * g8 + 29 * b8) >> 8);
        }
    }
    return scoreGray(gray);
}
