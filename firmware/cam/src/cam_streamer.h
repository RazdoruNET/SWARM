#pragma once

#include <Arduino.h>
#include <esp_camera.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>

#include "cam_config.h"
#include "protocol.h"

enum CamMode : uint8_t {
    CAM_MODE_SERVER_GUIDED = 0,
    CAM_MODE_AUTONOMOUS = 1,
};

struct CamFrameMeta {
    uint8_t slot = 0;
    uint32_t len = 0;
    uint32_t capture_ms = 0;
    uint16_t frame_id = 0;
    uint8_t flags = 0;       /* VIDEO_FLAG_KEYFRAME */
};

class CamStreamer {
public:
    bool begin();
    bool setMode(CamMode mode);
    CamMode mode() const { return mode_; }

    /* Server-guided JPEG path: copy frame into a PSRAM slot and queue it for
     * the Core 0 UDP sender. Returns true if a frame was queued. */
    bool captureJpegToQueue(uint16_t frame_id, uint8_t flags, bool &dropped);
    bool receiveFrame(CamFrameMeta &meta, TickType_t wait);
    const uint8_t *slotData(uint8_t slot) const;
    void releaseSlot(uint8_t slot);

    /* Autonomous Edge CV path: caller must return the framebuffer. */
    bool captureRgb565(camera_fb_t **fb_out);
    void returnFrame(camera_fb_t *fb) { if (fb != nullptr) esp_camera_fb_return(fb); }

    bool applyServerConfig(const CamConfigPacket &cfg);
    CamConfigPacket activeConfig() const;

    /* Optical flash countermeasure: lock exposure/gain while a flashbang is
     * saturating the sensor, then restore automatic exposure. */
    void setAntiFlash(bool active);

    /* Stop camera DMA and flash/PSRAM traffic while an OTA update writes the
     * inactive app partition; resume restores the current mode. */
    void suspendForOta();
    bool resumeAfterOta();

    bool camOk() const { return cam_ok_; }
    uint16_t frameWidth() const { return width_; }
    uint16_t frameHeight() const { return height_; }
    uint32_t droppedFrames() const { return dropped_frames_; }
    uint32_t capturedFrames() const { return captured_frames_; }

private:
    bool initCamera(CamMode mode);
    camera_config_t buildConfig(CamMode mode);

    CamMode mode_ = CAM_MODE_SERVER_GUIDED;
    QueueHandle_t video_queue_ = nullptr;
    uint8_t *slot_buf_[2] = {nullptr, nullptr};
    volatile bool slot_busy_[2] = {false, false};
    portMUX_TYPE slot_mux_ = portMUX_INITIALIZER_UNLOCKED;

    volatile bool cam_ok_ = false;
    volatile uint16_t width_ = 0;
    volatile uint16_t height_ = 0;
    volatile uint8_t active_fps_ = CAM_SERVER_DEFAULT_FPS;
    volatile uint8_t active_quality_ = CAM_SERVER_DEFAULT_QUALITY;
    volatile uint8_t active_frame_size_ = CAM_FRAME_SIZE_VGA;
    volatile uint8_t active_drop_ratio_ = 0;
    volatile uint8_t configured_frame_size_ = CAM_FRAME_SIZE_QQVGA;
    volatile uint8_t configured_quality_ = CAM_SERVER_DEFAULT_QUALITY;
    volatile uint32_t dropped_frames_ = 0;
    volatile uint32_t captured_frames_ = 0;
    bool begun_ = false;
};
