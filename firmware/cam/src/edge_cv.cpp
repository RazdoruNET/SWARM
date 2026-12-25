#include "edge_cv.h"

#include <esp_heap_caps.h>
#include <math.h>
#include <string.h>

#include "cam_config.h"

namespace {
constexpr uint16_t kStride = 2;      /* each grid cell represents 2x2 pixels */
constexpr uint16_t kPixelsPerCell = kStride * kStride;
constexpr float kFocalLengthPx = 250.0f;

/* ---- weapon CNN sliding window ---------------------------------------- */
constexpr uint16_t kWeaponBaseW = 160;   /* QVGA / 2 grayscale base */
constexpr uint16_t kWeaponBaseH = 120;
constexpr uint16_t kWeaponWin = kTinyCnnInput;

struct WeaponLevel {
    uint16_t w;
    uint16_t h;
    uint16_t stride;
};

/* Window is 16 px, so the scanned weapon size is 16/w .. 16/w * 0.8 of the
 * frame width.  The 16x16 level classifies the whole-frame scene for the
 * armed/non-threat decision; the finer scales localize a weapon held close
 * (32) up to one at several metres (96). */
constexpr WeaponLevel kWeaponLevels[] = {
    {16, 16, 16},
    {32, 24, 8},
    {64, 48, 16},
    {96, 72, 24},
};
constexpr int kWeaponLevelCount =
    (int)(sizeof(kWeaponLevels) / sizeof(kWeaponLevels[0]));

inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline uint8_t clampU8(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

inline uint8_t rgb565ToGray(uint16_t px) {
    const int r5 = (px >> 11) & 0x1F;
    const int g6 = (px >> 5) & 0x3F;
    const int b5 = px & 0x1F;
    const int r = (r5 << 3) | (r5 >> 2);
    const int g = (g6 << 2) | (g6 >> 4);
    const int b = (b5 << 3) | (b5 >> 2);
    return (uint8_t)((77 * r + 150 * g + 29 * b) >> 8);
}
} // namespace

bool EdgeCv::begin() {
    const size_t grid_bytes = (size_t)kMaxGridW * kMaxGridH;
    const size_t queue_bytes = grid_bytes * sizeof(uint16_t);
    grid_ = (uint8_t *)heap_caps_malloc(grid_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    queue_ = (uint16_t *)heap_caps_malloc(queue_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (grid_ == nullptr || queue_ == nullptr) {
        if (grid_ != nullptr) heap_caps_free(grid_);
        if (queue_ != nullptr) heap_caps_free(queue_);
        grid_ = nullptr;
        queue_ = nullptr;
        /* Fallback to internal heap if PSRAM is unavailable (QEMU/small boards). */
        grid_ = (uint8_t *)heap_caps_malloc(grid_bytes, MALLOC_CAP_8BIT);
        queue_ = (uint16_t *)heap_caps_malloc(queue_bytes, MALLOC_CAP_8BIT);
    }
    if (grid_ == nullptr || queue_ == nullptr) {
        if (grid_ != nullptr) heap_caps_free(grid_);
        if (queue_ != nullptr) heap_caps_free(queue_);
        grid_ = nullptr;
        queue_ = nullptr;
        return false;
    }
    memset(grid_, 0, grid_bytes);

    size_t weapon_bytes = (size_t)kWeaponBaseW * kWeaponBaseH;
    for (int i = 0; i < kWeaponLevelCount; ++i) {
        weapon_bytes += (size_t)kWeaponLevels[i].w * kWeaponLevels[i].h;
    }
    weapon_gray_ = (uint8_t *)heap_caps_malloc(weapon_bytes,
                                               MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (weapon_gray_ == nullptr) {
        weapon_gray_ = (uint8_t *)heap_caps_malloc(weapon_bytes, MALLOC_CAP_8BIT);
    }
    if (weapon_gray_ != nullptr) {
        size_t off = (size_t)kWeaponBaseW * kWeaponBaseH;
        for (int i = 0; i < kWeaponLevelCount; ++i) {
            weapon_scaled_[i] = weapon_gray_ + off;
            off += (size_t)kWeaponLevels[i].w * kWeaponLevels[i].h;
        }
    }

    cnn_.begin();
    weapon_cnn_.begin();
    charge_cnn_.begin();
    resetWeaponScan();
    setDefaults();
    begun_ = true;
    return true;
}

void EdgeCv::setDefaults() {
    params_ = EdgeCvParams{};
}

void EdgeCv::setParams(const MissionTargetPacket &pkt) {
    const uint8_t prev_type = params_.target_type;
    params_.target_type = pkt.target_type;
    params_.flags = pkt.flags;
    params_.h_min = pkt.h_min;
    params_.h_max = pkt.h_max;
    params_.s_min = pkt.s_min;
    params_.s_max = pkt.s_max;
    params_.v_min = pkt.v_min;
    params_.v_max = pkt.v_max;
    params_.min_area_px = pkt.min_area_px;
    params_.max_area_px = pkt.max_area_px;
    params_.target_width_mm = pkt.target_width_mm;
    params_.target_height_mm = pkt.target_height_mm;
    params_.min_confidence = pkt.min_confidence;
    if (prev_type != params_.target_type) {
        resetWeaponScan();
    }
}

void EdgeCv::reset() {
    resetWeaponScan();
}

void EdgeCv::resetWeaponScan() {
    weapon_level_ = 0;
    weapon_wx_ = 0;
    weapon_wy_ = 0;
    weapon_need_base_ = true;
    weapon_need_level_ = true;
    weapon_best_prob_ = 0.0f;
    weapon_full_prob_ = 0.0f;
    weapon_best_x_ = 0;
    weapon_best_y_ = 0;
    weapon_best_level_ = 0;
    weapon_result_ = EdgeDetection{};
    weapon_result_ms_ = 0;
    weapon_have_result_ = false;
}

void EdgeCv::rgb565ToHsv(uint16_t px, uint8_t &h, uint8_t &s, uint8_t &v) {
    const int r5 = (px >> 11) & 0x1F;
    const int g6 = (px >> 5) & 0x3F;
    const int b5 = px & 0x1F;
    const int r = (r5 * 255 + 15) / 31;
    const int g = (g6 * 255 + 31) / 63;
    const int b = (b5 * 255 + 15) / 31;

    const int mx = (r > g) ? ((r > b) ? r : b) : ((g > b) ? g : b);
    const int mn = (r < g) ? ((r < b) ? r : b) : ((g < b) ? g : b);
    const int delta = mx - mn;

    v = (uint8_t)mx;
    s = (mx == 0) ? 0 : clampU8((delta * 255) / mx);

    int hue_deg = 0;
    if (delta == 0) {
        hue_deg = 0;
    } else if (mx == r) {
        hue_deg = (60 * (g - b)) / delta;
    } else if (mx == g) {
        hue_deg = 120 + (60 * (b - r)) / delta;
    } else {
        hue_deg = 240 + (60 * (r - g)) / delta;
    }
    if (hue_deg < 0) {
        hue_deg += 360;
    }
    /* OpenCV hue range 0..179 */
    h = (uint8_t)((hue_deg / 2) % 180);
}

bool EdgeCv::pixelMatches(uint8_t h, uint8_t s, uint8_t v) const {
    if (v < params_.v_min || v > params_.v_max) {
        return false;
    }
    switch (params_.target_type) {
    case TARGET_TYPE_HSV_COLOR:
    case TARGET_TYPE_CNN_FLAG: {
        if (s < params_.s_min || s > params_.s_max) {
            return false;
        }
        if (params_.h_min <= params_.h_max) {
            return h >= params_.h_min && h <= params_.h_max;
        }
        /* Hue wrap-around interval, e.g. red: 160..179 + 0..10 */
        return h >= params_.h_min || h <= params_.h_max;
    }
    case TARGET_TYPE_CONTRAST_BLOB:
    case TARGET_TYPE_ARUCO:
    case TARGET_TYPE_THERMAL_LIGHT:
    default:
        /* Brightness/contrast based patterns: only V range is enforced. */
        return true;
    case TARGET_TYPE_WEAPON_SHAPE:
    case TARGET_TYPE_DRONE_CHARGE:
        /* Colour-invariant silhouette CNNs are classified separately. */
        return false;
    }
}

EdgeDetection EdgeCv::detectRgb565(const uint8_t *buf, uint16_t width, uint16_t height) {
    EdgeDetection result{};
    if (!begun_ || buf == nullptr || width < 8 || height < 8) {
        return result;
    }
    if ((params_.flags & TARGET_CFG_FLAG_ENABLED) == 0) {
        return result;
    }
    if (params_.target_type == TARGET_TYPE_WEAPON_SHAPE ||
        params_.target_type == TARGET_TYPE_DRONE_CHARGE) {
        /* No colour cue: run the colour-invariant silhouette CNN. */
        return detectWeaponRgb565(buf, width, height);
    }
    const bool use_cnn = params_.target_type == TARGET_TYPE_CNN_FLAG &&
                         cnn_.available();

    uint16_t gw = (uint16_t)(width / kStride);
    uint16_t gh = (uint16_t)(height / kStride);
    if (gw > kMaxGridW) gw = kMaxGridW;
    if (gh > kMaxGridH) gh = kMaxGridH;

    const size_t grid_cells = (size_t)gw * gh;
    memset(grid_, 0, grid_cells);

    for (uint16_t gy = 0; gy < gh; ++gy) {
        const uint32_t row_off = (uint32_t)(gy * kStride) * (uint32_t)width;
        for (uint16_t gx = 0; gx < gw; ++gx) {
            const uint32_t pix_idx = row_off + (uint32_t)(gx * kStride);
            const uint8_t *p = buf + pix_idx * 2u;
            /* ESP32-CAM RGB565 is stored high byte first. */
            const uint16_t px = (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
            uint8_t h, s, v;
            rgb565ToHsv(px, h, s, v);
            if (pixelMatches(h, s, v)) {
                grid_[(size_t)gy * gw + gx] = 1;
            }
        }
    }

    uint32_t best_score = 0;
    uint16_t queue_head = 0;
    uint16_t queue_tail = 0;

    for (uint16_t gy = 0; gy < gh; ++gy) {
        for (uint16_t gx = 0; gx < gw; ++gx) {
            const uint16_t start = (uint16_t)(gy * gw + gx);
            if (grid_[start] != 1) {
                continue;
            }

            queue_head = 0;
            queue_tail = 0;
            queue_[queue_tail++] = start;
            grid_[start] = 2;

            uint32_t count = 0;
            uint32_t sum_x = 0;
            uint32_t sum_y = 0;
            uint16_t min_x = gx, max_x = gx;
            uint16_t min_y = gy, max_y = gy;

            while (queue_head < queue_tail) {
                const uint16_t idx = queue_[queue_head++];
                const uint16_t cy_cell = (uint16_t)(idx / gw);
                const uint16_t cx_cell = (uint16_t)(idx - (uint32_t)cy_cell * gw);
                ++count;
                sum_x += cx_cell;
                sum_y += cy_cell;
                if (cx_cell < min_x) min_x = cx_cell;
                if (cx_cell > max_x) max_x = cx_cell;
                if (cy_cell < min_y) min_y = cy_cell;
                if (cy_cell > max_y) max_y = cy_cell;

                if (cx_cell > 0) {
                    const uint16_t n = (uint16_t)(idx - 1);
                    if (grid_[n] == 1) { grid_[n] = 2; queue_[queue_tail++] = n; }
                }
                if (cx_cell + 1 < gw) {
                    const uint16_t n = (uint16_t)(idx + 1);
                    if (grid_[n] == 1) { grid_[n] = 2; queue_[queue_tail++] = n; }
                }
                if (cy_cell > 0) {
                    const uint16_t n = (uint16_t)(idx - gw);
                    if (grid_[n] == 1) { grid_[n] = 2; queue_[queue_tail++] = n; }
                }
                if (cy_cell + 1 < gh) {
                    const uint16_t n = (uint16_t)(idx + gw);
                    if (grid_[n] == 1) { grid_[n] = 2; queue_[queue_tail++] = n; }
                }
            }

            const uint32_t area_px = count * kPixelsPerCell;
            if (area_px < params_.min_area_px || area_px > params_.max_area_px) {
                continue;
            }
            const uint32_t bbox_cells = (uint32_t)(max_x - min_x + 1) *
                                        (uint32_t)(max_y - min_y + 1);
            const uint32_t fill_percent = bbox_cells == 0
                                              ? 0
                                              : (count * 100u) / bbox_cells;
            uint8_t confidence = (uint8_t)(fill_percent > 100u ? 100u : fill_percent);
            const uint16_t cand_bx = (uint16_t)(min_x * kStride);
            const uint16_t cand_by = (uint16_t)(min_y * kStride);
            const uint16_t cand_bw = (uint16_t)((max_x - min_x + 1) * kStride);
            const uint16_t cand_bh = (uint16_t)((max_y - min_y + 1) * kStride);

            uint32_t score;
            if (use_cnn) {
                const float prob = cnn_.scoreRgb565(buf, width, height,
                                                    cand_bx, cand_by,
                                                    cand_bw, cand_bh);
                if (prob < EDGE_CNN_THRESHOLD) {
                    continue;
                }
                confidence = (uint8_t)clampf(prob * 100.0f + 0.5f, 0.0f, 100.0f);
                if (confidence < params_.min_confidence) {
                    continue;
                }
                score = (uint32_t)(prob * 1000000.0f) + area_px;
            } else {
                if (confidence < params_.min_confidence) {
                    continue;
                }
                score = area_px * (uint32_t)(confidence + 1);
            }
            if (score <= best_score) {
                continue;
            }
            best_score = score;

            const float fx = ((float)sum_x / (float)count) * (float)kStride
                             + 0.5f * (float)kStride;
            const float fy = ((float)sum_y / (float)count) * (float)kStride
                             + 0.5f * (float)kStride;
            const float half_w = (float)width * 0.5f;
            const float half_h = (float)height * 0.5f;

            result.found = true;
            result.cx = clampf((fx - half_w) / half_w, -1.0f, 1.0f);
            result.cy = clampf((fy - half_h) / half_h, -1.0f, 1.0f);
            result.area_px = area_px;
            result.confidence = confidence;
            result.bbox_x = cand_bx;
            result.bbox_y = cand_by;
            result.bbox_w = cand_bw;
            result.bbox_h = cand_bh;

            if (params_.target_width_mm > 0 && result.bbox_w > 0) {
                float dist = ((float)params_.target_width_mm * kFocalLengthPx) /
                             (float)result.bbox_w;
                dist = clampf(dist, 100.0f, 10000.0f);
                result.dist_mm = (uint16_t)(dist + 0.5f);
            } else {
                result.dist_mm = 0;
            }
        }
    }

    return result;
}


/* -------------------------------------------------------------------------- */
/*  On-board weapon silhouette scan (colour-invariant CNN)                    */
/* -------------------------------------------------------------------------- */

void EdgeCv::buildWeaponBase(const uint8_t *buf, uint16_t width,
                             uint16_t height) {
    uint8_t *base = weapon_gray_;
    const uint16_t stepx = width >= kWeaponBaseW
                               ? (uint16_t)(width / kWeaponBaseW)
                               : 1;
    const uint16_t stepy = height >= kWeaponBaseH
                               ? (uint16_t)(height / kWeaponBaseH)
                               : 1;
    for (uint16_t y = 0; y < kWeaponBaseH; ++y) {
        uint32_t sy = (uint32_t)y * stepy;
        if (sy >= height) sy = height - 1;
        const uint8_t *row = buf + (size_t)sy * width * 2u;
        uint8_t *out = base + (size_t)y * kWeaponBaseW;
        for (uint16_t x = 0; x < kWeaponBaseW; ++x) {
            uint32_t sx = (uint32_t)x * stepx;
            if (sx >= width) sx = width - 1;
            const uint8_t *p = row + (size_t)sx * 2u;
            out[x] = rgb565ToGray((uint16_t)(((uint16_t)p[0] << 8) | p[1]));
        }
    }
}

void EdgeCv::buildWeaponLevel(int level) {
    const uint8_t *base = weapon_gray_;
    const uint16_t dw = kWeaponLevels[level].w;
    const uint16_t dh = kWeaponLevels[level].h;
    uint8_t *dst = weapon_scaled_[level];
    /* Fixed-point step avoids a division per cell (the ESP32 has no integer
     * divider, and this loop is the bulk of the pre-processing cost). */
    const uint32_t stepx_fp = ((uint32_t)kWeaponBaseW << 16) / dw;
    const uint32_t stepy_fp = ((uint32_t)kWeaponBaseH << 16) / dh;
    for (uint16_t y = 0; y < dh; ++y) {
        const uint16_t sy0 = (uint16_t)(((uint32_t)y * stepy_fp) >> 16);
        uint16_t sy1 = (uint16_t)(((uint32_t)(y + 1) * stepy_fp) >> 16);
        if (sy1 <= sy0) sy1 = (uint16_t)(sy0 + 1);
        const uint32_t invy = (1u << 16) / (uint32_t)(sy1 - sy0);
        for (uint16_t x = 0; x < dw; ++x) {
            const uint16_t sx0 = (uint16_t)(((uint32_t)x * stepx_fp) >> 16);
            uint16_t sx1 = (uint16_t)(((uint32_t)(x + 1) * stepx_fp) >> 16);
            if (sx1 <= sx0) sx1 = (uint16_t)(sx0 + 1);
            uint32_t sum = 0;
            for (uint16_t yy = sy0; yy < sy1; ++yy) {
                const uint8_t *row = base + (size_t)yy * kWeaponBaseW;
                for (uint16_t xx = sx0; xx < sx1; ++xx) {
                    sum += row[xx];
                }
            }
            const uint32_t invx = (1u << 16) / (uint32_t)(sx1 - sx0);
            const uint32_t avg = (sum * invx >> 16) * invy >> 16;
            dst[(size_t)y * dw + x] = (uint8_t)(avg > 255u ? 255u : avg);
        }
    }
}

void EdgeCv::finishWeaponSweep(uint32_t now, uint16_t width,
                               uint16_t height) {
    EdgeDetection result{};
    weapon_have_result_ = false;
    /* Same threshold rule as the server: the model's own threshold raised by
     * the mission's minimum confidence. */
    const bool charge = params_.target_type == TARGET_TYPE_DRONE_CHARGE;
    float thr = charge ? CHARGE_CNN_THRESHOLD : WEAPON_CNN_THRESHOLD;
    const float want = clampf((float)params_.min_confidence / 100.0f, 0.0f, 0.95f);
    if (want > thr) {
        thr = want;
    }
    if (weapon_best_prob_ >= thr && weapon_full_prob_ >= thr) {
        const WeaponLevel &lv = kWeaponLevels[weapon_best_level_];
        const uint16_t bx = (uint16_t)((uint32_t)weapon_best_x_ * width / lv.w);
        const uint16_t by = (uint16_t)((uint32_t)weapon_best_y_ * height / lv.h);
        uint16_t bw = (uint16_t)((uint32_t)kWeaponWin * width / lv.w);
        uint16_t bh = (uint16_t)((uint32_t)kWeaponWin * height / lv.h);
        if (bw < 1) bw = 1;
        if (bh < 1) bh = 1;
        result.found = true;
        result.confidence = (uint8_t)clampf(weapon_best_prob_ * 100.0f + 0.5f,
                                            0.0f, 100.0f);
        result.bbox_x = bx;
        result.bbox_y = by;
        result.bbox_w = bw;
        result.bbox_h = bh;
        result.area_px = (uint32_t)bw * (uint32_t)bh;
        const float cx = (float)bx + 0.5f * (float)bw;
        const float cy = (float)by + 0.5f * (float)bh;
        const float half_w = (float)width * 0.5f;
        const float half_h = (float)height * 0.5f;
        result.cx = clampf((cx - half_w) / half_w, -1.0f, 1.0f);
        result.cy = clampf((cy - half_h) / half_h, -1.0f, 1.0f);
        if (params_.target_width_mm > 0) {
            float dist = ((float)params_.target_width_mm * kFocalLengthPx) /
                         (float)bw;
            dist = clampf(dist, 100.0f, 10000.0f);
            result.dist_mm = (uint16_t)(dist + 0.5f);
        }
    }
    weapon_result_ = result;
    weapon_result_ms_ = now;
    weapon_have_result_ = true;
    ++weapon_sweeps_;
    weapon_level_ = 0;
    weapon_wx_ = 0;
    weapon_wy_ = 0;
    weapon_best_prob_ = 0.0f;
    weapon_full_prob_ = 0.0f;
    weapon_need_base_ = true;
    weapon_need_level_ = true;
}

EdgeDetection EdgeCv::detectWeaponRgb565(const uint8_t *buf, uint16_t width,
                                        uint16_t height) {
    EdgeDetection empty{};
    weapon_have_result_ = false;
    const bool charge = params_.target_type == TARGET_TYPE_DRONE_CHARGE;
    if (weapon_gray_ == nullptr ||
        !(charge ? charge_cnn_.available() : weapon_cnn_.available()) ||
        width < 8 || height < 8) {
        return empty;
    }

    const uint32_t start = millis();
    if (weapon_need_base_) {
        buildWeaponBase(buf, width, height);
        last_build_ms_ = (uint32_t)(millis() - start);
        weapon_need_base_ = false;
        weapon_need_level_ = true;
    }
    if (weapon_need_level_ && weapon_level_ < kWeaponLevelCount) {
        const uint32_t lv_start = millis();
        buildWeaponLevel(weapon_level_);
        last_build_ms_ += (uint32_t)(millis() - lv_start);
        weapon_need_level_ = false;
    }
    last_call_windows_ = 0;

    const uint32_t budget_start = millis();
    while (weapon_level_ < kWeaponLevelCount && !weapon_need_level_) {
        const WeaponLevel &lv = kWeaponLevels[weapon_level_];
        const uint8_t *src = weapon_scaled_[weapon_level_];
        uint8_t win[kWeaponWin * kWeaponWin];
        for (uint16_t y = 0; y < kWeaponWin; ++y) {
            memcpy(win + (size_t)y * kWeaponWin,
                   src + (size_t)(weapon_wy_ + y) * lv.w + weapon_wx_,
                   kWeaponWin);
        }
        /* A flat patch normalizes to all zeros, which the CNN scores as a
         * weapon; skip it instead of burning a 12 ms inference. */
        uint32_t wsum = 0;
        uint32_t wsq = 0;
        for (uint16_t i = 0; i < (uint16_t)(kWeaponWin * kWeaponWin); ++i) {
            wsum += win[i];
            wsq += (uint32_t)win[i] * win[i];
        }
        const float wmean = (float)wsum / 256.0f;
        const float wvar = (float)wsq / 256.0f - wmean * wmean;
        float prob = 0.0f;
        if (wvar >= 1.0f) {
            prob = charge ? charge_cnn_.scoreGray(win)
                          : weapon_cnn_.scoreGray(win);
            ++weapon_windows_;
            ++last_call_windows_;
        }
        if (weapon_level_ == 0 && prob > weapon_full_prob_) {
            weapon_full_prob_ = prob;
        }
        if (prob > weapon_best_prob_) {
            weapon_best_prob_ = prob;
            weapon_best_x_ = weapon_wx_;
            weapon_best_y_ = weapon_wy_;
            weapon_best_level_ = weapon_level_;
        }

        /* Stride is half a window (50 % overlap); the last step clamps to
         * the far edge so no frame border stays unscanned. */
        const uint16_t max_x = (uint16_t)(lv.w - kWeaponWin);
        const uint16_t max_y = (uint16_t)(lv.h - kWeaponWin);
        if (weapon_wx_ < max_x) {
            const uint16_t nx = (uint16_t)(weapon_wx_ + lv.stride);
            weapon_wx_ = nx > max_x ? max_x : nx;
        } else {
            weapon_wx_ = 0;
            if (weapon_wy_ < max_y) {
                const uint16_t ny = (uint16_t)(weapon_wy_ + lv.stride);
                weapon_wy_ = ny > max_y ? max_y : ny;
            } else {
                weapon_wy_ = 0;
                ++weapon_level_;
                if (weapon_level_ < kWeaponLevelCount) {
                    weapon_need_level_ = true;
                }
                break;
            }
        }
        if ((uint32_t)(millis() - budget_start) >= CAM_WEAPON_SCAN_BUDGET_MS) {
            break;
        }
    }

    const uint32_t now = millis();
    if (weapon_level_ >= kWeaponLevelCount) {
        finishWeaponSweep(now, width, height);
    }
    if (weapon_have_result_ &&
        (uint32_t)(now - weapon_result_ms_) <= CAM_WEAPON_RESULT_TTL_MS) {
        return weapon_result_;
    }
    return empty;
}
