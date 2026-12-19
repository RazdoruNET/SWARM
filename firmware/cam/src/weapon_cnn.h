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
 * Weights come from tools/export_cnn_to_firmware.py --kind weapon; ~90k MAC
 * per window on the single-precision FPU, workspace allocated from PSRAM.
 */
class WeaponCnn {
public:
    bool begin();
    void end();
    bool available() const { return work_ != nullptr; }

    /* Score an already-cropped 16x16 grayscale window (row-major, 0..255). */
    float scoreGray(const uint8_t *gray16x16);

private:
    TinyCnnWeights weights() const;
    float *work_ = nullptr;
};
