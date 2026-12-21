#include "cam_streamer.h"

#include <esp_heap_caps.h>
#include <string.h>

namespace {
constexpr int kCamXclkHz = 20000000;

inline uint8_t clampU8(int v, int lo, int hi) {
    if (v < lo) return (uint8_t)lo;
    if (v > hi) return (uint8_t)hi;
    return (uint8_t)v;
}

void logCameraError(const char *what, esp_err_t err) {
    Serial.printf("[CAM] %s failed: 0x%04X\n", what, (unsigned)err);
}

framesize_t frameSizeEnum(uint8_t fs) {
    if (fs == CAM_FRAME_SIZE_VGA) return FRAMESIZE_VGA;
    if (fs == CAM_FRAME_SIZE_QQVGA) return FRAMESIZE_QQVGA;
    return FRAMESIZE_QVGA;
}

void frameDimensions(uint8_t fs, uint16_t &w, uint16_t &h) {
    if (fs == CAM_FRAME_SIZE_VGA) {
        w = 640; h = 480;
    } else if (fs == CAM_FRAME_SIZE_QQVGA) {
        w = 160; h = 120;
    } else {
        w = 320; h = 240;
    }
}
} // namespace

camera_config_t CamStreamer::buildConfig(CamMode mode) {
    camera_config_t config;
    memset(&config, 0, sizeof(config));

    /* AI-Thinker ESP32-CAM pinout (OV2640). */
    config.pin_pwdn = 32;
    config.pin_reset = -1;
    config.pin_xclk = 0;
    config.pin_sccb_sda = 26;
    config.pin_sccb_scl = 27;
    config.pin_d7 = 35;
    config.pin_d6 = 34;
    config.pin_d5 = 39;
    config.pin_d4 = 36;
    config.pin_d3 = 21;
    config.pin_d2 = 19;
    config.pin_d1 = 18;
    config.pin_d0 = 5;
    config.pin_vsync = 25;
    config.pin_href = 23;
    config.pin_pclk = 22;
    config.xclk_freq_hz = kCamXclkHz;
    config.ledc_timer = LEDC_TIMER_0;
    config.ledc_channel = LEDC_CHANNEL_0;

    if (mode == CAM_MODE_SERVER_GUIDED) {
        config.pixel_format = PIXFORMAT_JPEG;
        config.frame_size = frameSizeEnum(configured_frame_size_);
        config.jpeg_quality = configured_quality_;
    } else {
        config.pixel_format = PIXFORMAT_RGB565;
        config.frame_size = FRAMESIZE_QVGA;
        config.jpeg_quality = CAM_AUTONOMOUS_QUALITY;
    }
    config.fb_count = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode = CAMERA_GRAB_LATEST;
    return config;
}

bool CamStreamer::initCamera(CamMode mode) {
    camera_config_t config = buildConfig(mode);
    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        logCameraError("esp_camera_init", err);
        cam_ok_ = false;
        return false;
    }

    sensor_t *sensor = esp_camera_sensor_get();
    if (sensor != nullptr) {
        if (mode == CAM_MODE_SERVER_GUIDED) {
            sensor->set_framesize(sensor, frameSizeEnum(configured_frame_size_));
            sensor->set_quality(sensor, configured_quality_);
            uint16_t w = 320, h = 240;
            frameDimensions(configured_frame_size_, w, h);
            width_ = w;
            height_ = h;
            active_frame_size_ = configured_frame_size_;
            active_quality_ = configured_quality_;
            active_fps_ = CAM_SERVER_DEFAULT_FPS;
        } else {
            sensor->set_framesize(sensor, FRAMESIZE_QVGA);
            width_ = 320;
            height_ = 240;
            active_frame_size_ = CAM_FRAME_SIZE_QVGA;
            active_quality_ = CAM_AUTONOMOUS_QUALITY;
            active_fps_ = CAM_AUTONOMOUS_FPS;
        }
        active_drop_ratio_ = 0;
    }
    cam_ok_ = true;
    return true;
}

bool CamStreamer::begin() {
    video_queue_ = xQueueCreate(CAM_VIDEO_QUEUE_DEPTH, sizeof(CamFrameMeta));
    if (video_queue_ == nullptr) {
        Serial.println("[CAM] failed to create video queue");
        return false;
    }

    for (int i = 0; i < 2; ++i) {
        slot_buf_[i] = (uint8_t *)heap_caps_malloc(CAM_JPEG_COPY_MAX,
                                                    MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (slot_buf_[i] == nullptr) {
            Serial.printf("[CAM] PSRAM slot %d allocation failed (%u bytes)\n",
                          i, (unsigned)CAM_JPEG_COPY_MAX);
            return false;
        }
        slot_busy_[i] = false;
    }

    mode_ = CAM_MODE_SERVER_GUIDED;
    if (!initCamera(mode_)) {
        return false;
    }
    begun_ = true;
    return true;
}

bool CamStreamer::setMode(CamMode mode) {
    if (!begun_) {
        return false;
    }
    if (mode == mode_ && cam_ok_) {
        return true;
    }

    if (cam_ok_) {
        esp_camera_deinit();
        cam_ok_ = false;
    }
    mode_ = mode;
    const bool ok = initCamera(mode);
    if (ok) {
        Serial.printf("[CAM] mode=%s %ux%u\n",
                      (mode == CAM_MODE_SERVER_GUIDED) ? "SERVER_GUIDED(VGA/JPEG)"
                                                       : "AUTONOMOUS(QVGA/RGB565)",
                      (unsigned)width_, (unsigned)height_);
    }
    return ok;
}

void CamStreamer::suspendForOta() {
    if (!begun_) {
        return;
    }
    if (cam_ok_) {
        esp_camera_deinit();
        cam_ok_ = false;
    }
    CamFrameMeta meta;
    while (video_queue_ != nullptr &&
           xQueueReceive(video_queue_, &meta, 0) == pdTRUE) {
        releaseSlot(meta.slot);
    }
}

bool CamStreamer::resumeAfterOta() {
    if (!begun_ || cam_ok_) {
        return cam_ok_;
    }
    return initCamera(mode_);
}

bool CamStreamer::captureJpegToQueue(uint16_t frame_id, uint8_t flags, bool &dropped) {
    dropped = false;
    if (!begun_ || !cam_ok_) {
        dropped = true;
        return false;
    }

    const uint32_t capture_ms = millis();
    int slot = -1;
    portENTER_CRITICAL(&slot_mux_);
    for (int i = 0; i < 2; ++i) {
        if (!slot_busy_[i]) {
            slot_busy_[i] = true;
            slot = i;
            break;
        }
    }
    portEXIT_CRITICAL(&slot_mux_);

    if (slot < 0) {
        ++dropped_frames_;
        dropped = true;
        return false;
    }

    camera_fb_t *fb = esp_camera_fb_get();
    if (fb == nullptr) {
        releaseSlot((uint8_t)slot);
        ++dropped_frames_;
        dropped = true;
        return false;
    }
    if (fb->format != PIXFORMAT_JPEG || fb->len == 0 ||
        fb->len > CAM_JPEG_COPY_MAX) {
        esp_camera_fb_return(fb);
        releaseSlot((uint8_t)slot);
        ++dropped_frames_;
        dropped = true;
        return false;
    }

    memcpy(slot_buf_[slot], fb->buf, fb->len);
    const uint32_t len = (uint32_t)fb->len;
    esp_camera_fb_return(fb);

    CamFrameMeta meta;
    meta.slot = (uint8_t)slot;
    meta.len = len;
    meta.capture_ms = capture_ms;
    meta.frame_id = frame_id;
    meta.flags = flags;

    if (xQueueSend(video_queue_, &meta, 0) != pdTRUE) {
        releaseSlot((uint8_t)slot);
        ++dropped_frames_;
        dropped = true;
        return false;
    }
    ++captured_frames_;
    return true;
}

bool CamStreamer::receiveFrame(CamFrameMeta &meta, TickType_t wait) {
    if (video_queue_ == nullptr) {
        return false;
    }
    return xQueueReceive(video_queue_, &meta, wait) == pdTRUE;
}

const uint8_t *CamStreamer::slotData(uint8_t slot) const {
    return (slot < 2) ? slot_buf_[slot] : nullptr;
}

void CamStreamer::releaseSlot(uint8_t slot) {
    if (slot >= 2) {
        return;
    }
    portENTER_CRITICAL(&slot_mux_);
    slot_busy_[slot] = false;
    portEXIT_CRITICAL(&slot_mux_);
}

bool CamStreamer::captureRgb565(camera_fb_t **fb_out) {
    if (fb_out == nullptr) {
        return false;
    }
    *fb_out = nullptr;
    if (!begun_ || !cam_ok_) {
        return false;
    }
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb == nullptr) {
        return false;
    }
    if (fb->format != PIXFORMAT_RGB565) {
        esp_camera_fb_return(fb);
        return false;
    }
    *fb_out = fb;
    return true;
}

void CamStreamer::setAntiFlash(bool active) {
    sensor_t *sensor = esp_camera_sensor_get();
    if (sensor == nullptr) {
        return;
    }
    if (active) {
        sensor->set_exposure_ctrl(sensor, 0);
        sensor->set_gain_ctrl(sensor, 0);
    } else {
        sensor->set_exposure_ctrl(sensor, 1);
        sensor->set_gain_ctrl(sensor, 1);
    }
}

bool CamStreamer::applyServerConfig(const CamConfigPacket &cfg) {
    if (!begun_ || mode_ != CAM_MODE_SERVER_GUIDED) {
        return false;
    }

    const uint8_t fps = clampU8(cfg.target_fps == 0 ? 1 : cfg.target_fps, 1, 60);
    const uint8_t quality = clampU8(cfg.jpeg_quality, 0, 63);
    const uint8_t drop = clampU8(cfg.drop_ratio, 0, 100);
    const uint8_t frame_size = (cfg.frame_size == CAM_FRAME_SIZE_VGA)
        ? CAM_FRAME_SIZE_VGA
        : ((cfg.frame_size == CAM_FRAME_SIZE_QQVGA) ? CAM_FRAME_SIZE_QQVGA
                                                     : CAM_FRAME_SIZE_QVGA);

    bool changed = (fps != active_fps_) || (quality != active_quality_) ||
                   (frame_size != active_frame_size_) ||
                   (drop != active_drop_ratio_);
    if (!changed) {
        return false;
    }

    if (frame_size != active_frame_size_ ||
        quality != configured_quality_) {
        /* Changing sensor frame size/quality without reallocating the camera
         * DMA buffers leaves cam_hal with stale FB-SIZE expectations and
         * crashes the camera task (EV-EOF-OVF, stack canary). Do a clean
         * deinit/init instead of sensor->set_framesize() at runtime. */
        configured_frame_size_ = frame_size;
        configured_quality_ = quality;
        if (cam_ok_) {
            esp_camera_deinit();
            cam_ok_ = false;
        }
        if (!initCamera(CAM_MODE_SERVER_GUIDED)) {
            return false;
        }
    }

    active_fps_ = fps;
    active_quality_ = quality;
    active_drop_ratio_ = drop;
    active_frame_size_ = frame_size;
    uint16_t w = 320, h = 240;
    frameDimensions(frame_size, w, h);
    width_ = w;
    height_ = h;
    return true;
}

CamConfigPacket CamStreamer::activeConfig() const {
    CamConfigPacket cfg{};
    cfg.magic = SWARM_MAGIC_CAM_CFG;
    cfg.version = SWARM_VERSION;
    cfg.drone_id = SWARM_DRONE_ID_BROADCAST;
    cfg.target_fps = active_fps_;
    cfg.jpeg_quality = active_quality_;
    cfg.frame_size = active_frame_size_;
    cfg.drop_ratio = active_drop_ratio_;
    return cfg;
}
