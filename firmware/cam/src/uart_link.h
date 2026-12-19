#pragma once

#include <Arduino.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>
#include <freertos/task.h>

#include "cam_config.h"
#include "protocol.h"

class UartLink {
public:
    using FrameCallback = void (*)(void *user, uint8_t type,
                                   const uint8_t *payload, uint16_t len);

    bool begin();
    void setCallback(FrameCallback cb, void *user) {
        cb_ = cb;
        cb_user_ = user;
    }
    bool startRxTask(UBaseType_t priority = CAM_TASK_UART_PRIO,
                     BaseType_t core = CAM_CORE_NET);

    bool sendFrame(uint8_t type, const void *payload, uint16_t len);
    bool sendControl(const ControlPacket &pkt);
    bool sendCamConfig(const CamConfigPacket &pkt);
    bool sendCamStatus(const CamStatusPacket &pkt);
    bool sendMissionTarget(const MissionTargetPacket &pkt);
    bool sendRadarIntercept(const RadarInterceptPacket &pkt);
    bool sendMissionLease(const MissionLeasePacket &pkt);
    bool sendDockNav(const DockNavPacket &pkt);

    uint32_t crcErrors() const { return crc_errors_; }
    uint32_t framingErrors() const { return framing_errors_; }

private:
    enum ParserState : uint8_t {
        WAIT_SYNC0 = 0,
        WAIT_SYNC1,
        WAIT_TYPE,
        WAIT_LEN0,
        WAIT_LEN1,
        WAIT_PAYLOAD,
        WAIT_CRC0,
        WAIT_CRC1,
    };

    static void rxTaskThunk(void *arg);
    void rxTaskLoop();
    bool feedByte(uint8_t b, uint8_t &out_type, uint8_t *out_payload,
                  uint16_t &out_len);
    void resetParser();

    QueueHandle_t uart_queue_ = nullptr;
    SemaphoreHandle_t tx_mutex_ = nullptr;
    TaskHandle_t rx_task_ = nullptr;
    FrameCallback cb_ = nullptr;
    void *cb_user_ = nullptr;

    ParserState state_ = WAIT_SYNC0;
    uint8_t type_ = 0;
    uint16_t len_ = 0;
    uint16_t len_lo_ = 0;
    uint16_t idx_ = 0;
    uint8_t crc_lo_ = 0;
    uint8_t buffer_[SWARM_UART_MAX_PAYLOAD] = {};
    uint32_t last_byte_ms_ = 0;
    uint32_t crc_errors_ = 0;
    uint32_t framing_errors_ = 0;
    bool begun_ = false;
};
