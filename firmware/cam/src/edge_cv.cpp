#include "edge_cv.h"

#include <esp_heap_caps.h>
#include <math.h>
#include <string.h>

namespace {
constexpr uint16_t kStride = 2;      /* each grid cell represents 2x2 pixels */
constexpr uint16_t kPixelsPerCell = kStride * kStride;
constexpr float kFocalLengthPx = 250.0f;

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
    cnn_.begin();
    setDefaults();
    begun_ = true;
    return true;
}

void EdgeCv::setDefaults() {
    params_ = EdgeCvParams{};
}

void EdgeCv::setParams(const MissionTargetPacket &pkt) {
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
}

void EdgeCv::reset() {
    /* No temporal state is kept; retained for API symmetry on mode switch. */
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
        /* Colour-invariant weapon silhouettes are classified on the server. */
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
