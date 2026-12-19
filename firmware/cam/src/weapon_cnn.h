#pragma once

#include <stdint.h>

#include "tiny_cnn.h"
#include "weapon_cnn_data.h"

/* Tiny convolutional weapon-silhouette classifier for the ESP32-CAM.
 *
 * Same architecture as EdgeCnn (see tiny_cnn.h), but the 16x16 grayscale
 * window is zero-mean / unit-variance normalized before inference so paint
 * colour and lighting brightness do not affect the prediction.  This mirrors
 * VisionEngine._detect_weapon_shape() on the server, which keeps the unit
 * able to flag weapons when it loses the server (autonomous mode).
 *
 * Weights and activations are int8 (int32 accumulation, fixed-point
 * requantization), workspace allocated from PSRAM when available.
 */
class WeaponCnn {
public:
    bool begin();
    void end();
    bool available() const { return work_ != nullptr; }

    /* Score an already-cropped 16x16 grayscale window (row-major, 0..255). */
    float scoreGray(const uint8_t *gray16x16);

private:
    TinyCnnInt8Weights weights() const;
    int8_t *work_ = nullptr;
};
