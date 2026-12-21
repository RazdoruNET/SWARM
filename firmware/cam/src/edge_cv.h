#pragma once

#include <Arduino.h>

#include "charge_cnn.h"
#include "edge_cnn.h"
#include "protocol.h"
#include "weapon_cnn.h"

/* Lightweight on-board target detector for QVGA RGB565 frames in PSRAM.
 *
 * HSV hue is scaled 0..179 (OpenCV convention), S and V are 0..255.
 * The detector works on a 2x downsampled grid (160x120 for QVGA), finds
 * connected components and returns the centroid, area, confidence and an
 * approximate distance based on the configured target physical width.
 *
 * TARGET_TYPE_WEAPON_SHAPE has no colour cue, so it runs the colour-invariant
 * 16x16 weapon CNN (weapon_cnn.h) over a sliding window instead, mirroring
 * VisionEngine._detect_weapon_shape().  A full sweep costs far more than one
 * camera frame, so the scan advances a few windows per call inside a time
 * budget and reports the last completed sweep (the CAM LED alarm and the FC
 * local guide only need a ~1 s reaction).
 */
struct EdgeCvParams {
    uint8_t target_type = TARGET_TYPE_HSV_COLOR;
    uint8_t flags = TARGET_CFG_FLAG_ENABLED;
    uint8_t h_min = 0;
    uint8_t h_max = 15;
    uint8_t s_min = 120;
    uint8_t s_max = 255;
    uint8_t v_min = 80;
    uint8_t v_max = 255;
    uint16_t min_area_px = 40;
    uint16_t max_area_px = 30720;
    uint16_t target_width_mm = 100;
    uint16_t target_height_mm = 100;
    uint8_t min_confidence = 30;
};

struct EdgeDetection {
    bool found = false;
    float cx = 0.0f;          /* normalized -1..+1, + = right */
    float cy = 0.0f;          /* normalized -1..+1, + = down */
    uint32_t area_px = 0;
    uint8_t confidence = 0;
    uint16_t dist_mm = 0;
    uint16_t bbox_x = 0;
    uint16_t bbox_y = 0;
    uint16_t bbox_w = 0;
    uint16_t bbox_h = 0;
};

class EdgeCv {
public:
    bool begin();
    void setParams(const MissionTargetPacket &pkt);
    void setParams(const EdgeCvParams &params) { params_ = params; }
    void setDefaults();
    void reset();

    const EdgeCvParams &params() const { return params_; }
    EdgeDetection detectRgb565(const uint8_t *buf, uint16_t width, uint16_t height);

    /* Weapon-scan diagnostics: windows scored and completed sweeps. */
    uint32_t weaponWindows() const { return weapon_windows_; }
    uint32_t weaponSweeps() const { return weapon_sweeps_; }
    uint32_t lastBuildMs() const { return last_build_ms_; }
    uint32_t lastCallWindows() const { return last_call_windows_; }

private:
    static constexpr uint16_t kMaxGridW = 160;
    static constexpr uint16_t kMaxGridH = 120;

    bool pixelMatches(uint8_t h, uint8_t s, uint8_t v) const;
    static void rgb565ToHsv(uint16_t px, uint8_t &h, uint8_t &s, uint8_t &v);

    EdgeDetection detectWeaponRgb565(const uint8_t *buf, uint16_t width,
                                     uint16_t height);
    void buildWeaponBase(const uint8_t *buf, uint16_t width, uint16_t height);
    void buildWeaponLevel(int level);
    void finishWeaponSweep(uint32_t now, uint16_t width, uint16_t height);
    void resetWeaponScan();

    EdgeCvParams params_{};
    uint8_t *grid_ = nullptr;      /* 0 = no, 1 = candidate, 2 = visited */
    uint16_t *queue_ = nullptr;    /* BFS queue of grid indices */
    EdgeCnn cnn_;

    /* Weapon sliding-window scan state. */
    uint8_t *weapon_gray_ = nullptr;  /* 160x120 base + scaled copies */
    uint8_t *weapon_scaled_[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t weapon_level_ = 0;
    uint16_t weapon_wx_ = 0;
    uint16_t weapon_wy_ = 0;
    uint8_t weapon_best_level_ = 0;
    uint16_t weapon_best_x_ = 0;
    uint16_t weapon_best_y_ = 0;
    float weapon_best_prob_ = 0.0f;
    float weapon_full_prob_ = 0.0f;
    bool weapon_need_base_ = true;
    bool weapon_need_level_ = true;
    uint32_t weapon_windows_ = 0;
    uint32_t weapon_sweeps_ = 0;
    uint32_t last_build_ms_ = 0;
    uint32_t last_call_windows_ = 0;
    EdgeDetection weapon_result_{};
    uint32_t weapon_result_ms_ = 0;
    bool weapon_have_result_ = false;
    WeaponCnn weapon_cnn_;
    ChargeCnn charge_cnn_;
    bool begun_ = false;
};
