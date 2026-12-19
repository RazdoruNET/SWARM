#pragma once

#include <stdint.h>

#include "charge_cnn_data.h"
#include "tiny_cnn.h"

/* Tiny convolutional "drone with payload/charge" classifier for the ESP32-CAM.
 *
 * Same int8 topology as EdgeCnn/WeaponCnn (see tiny_cnn.h).  The 16x16
 * grayscale window is zero-mean / unit-variance normalized before inference so
 * the airframe's paint colour and lighting do not affect the prediction, and
 * matches VisionEngine's drone-charge sliding-window detector on the server.
 *
 * Weights and activations are int8 (int32 accumulation, fixed-point
 * requantization), workspace allocated from PSRAM when available.
 */
class ChargeCnn {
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
