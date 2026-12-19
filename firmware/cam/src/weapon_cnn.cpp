#include "weapon_cnn.h"

#include <math.h>

#include "tiny_cnn.h"

#ifdef ESP_PLATFORM
#include <esp_heap_caps.h>
#else
#include <stdlib.h>
#endif

static_assert(WEAPON_CNN_INPUT_SIZE == kTinyCnnInput, "exported input size mismatch");
static_assert(WEAPON_CNN_CONV1_OUT == kTinyCnnConv1Out, "exported conv1 width mismatch");
static_assert(WEAPON_CNN_CONV2_OUT == kTinyCnnConv2Out, "exported conv2 width mismatch");
static_assert(WEAPON_CNN_FEATURE_COUNT == kTinyCnnPool2Flat, "exported dense size mismatch");

bool WeaponCnn::begin() {
    if (work_ != nullptr) {
        return true;
    }
    const size_t bytes = (size_t)kTinyCnnWorkBytes;
#ifdef ESP_PLATFORM
    work_ = (int8_t *)heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (work_ == nullptr) {
        work_ = (int8_t *)heap_caps_malloc(bytes, MALLOC_CAP_8BIT);
    }
#else
    work_ = (int8_t *)malloc(bytes);
#endif
    return work_ != nullptr;
}

void WeaponCnn::end() {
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

TinyCnnInt8Weights WeaponCnn::weights() const {
    TinyCnnInt8Weights w;
    w.conv1w = &kWeaponCnnConv1W[0][0][0][0];
    w.conv1b = kWeaponCnnConv1B;
    w.conv2w = &kWeaponCnnConv2W[0][0][0][0];
    w.conv2b = kWeaponCnnConv2B;
    w.dense_w = kWeaponCnnDenseW;
    w.dense_b = WEAPON_CNN_DENSE_B;
    w.input_scale = WEAPON_CNN_INPUT_SCALE;
    w.output_scale = WEAPON_CNN_OUTPUT_SCALE;
    w.conv1_mult = WEAPON_CNN_CONV1_MULT;
    w.conv1_shift = WEAPON_CNN_CONV1_SHIFT;
    w.conv2_mult = WEAPON_CNN_CONV2_MULT;
    w.conv2_shift = WEAPON_CNN_CONV2_SHIFT;
    return w;
}

float WeaponCnn::scoreGray(const uint8_t *gray16x16) {
    if (work_ == nullptr || gray16x16 == nullptr) {
        return -1.0f;
    }
    const int n = kTinyCnnInput * kTinyCnnInput;
    float mean = 0.0f;
    for (int i = 0; i < n; ++i) {
        mean += (float)gray16x16[i];
    }
    mean /= (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float d = (float)gray16x16[i] - mean;
        var += d * d;
    }
    /* Matches (x/255 - mean') / (std' + 1e-6) from the server feature code. */
    const float denom = sqrtf(var / (float)n) + 1.0e-6f * 255.0f;
    float input[n];
    for (int i = 0; i < n; ++i) {
        input[i] = ((float)gray16x16[i] - mean) / denom;
    }
    return tinyCnnForwardInt8(weights(), input, work_);
}
