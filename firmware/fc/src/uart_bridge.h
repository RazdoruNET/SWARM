#pragma once

#include <Arduino.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/task.h>

#include "protocol.h"

#define FC_UART_PORT            2       /* UART_NUM_2 */
#define FC_UART_BAUD            921600
#define FC_UART_TX_PIN          17      /* -> ESP32-CAM GPIO 15 (RX) */
#define FC_UART_RX_PIN          16      /* <- ESP32-CAM GPIO 14 (TX) */
#define FC_UART_RX_TIMEOUT_MS   50u

/* Dedicated link to the onboard magnetic detector (Project B). */
#define FC_ONBOARD_UART_PORT    1       /* UART_NUM_1 */
#define FC_ONBOARD_UART_BAUD    921600
#define FC_ONBOARD_UART_TX_PIN  14      /* -> ONBOARD GPIO 16 (RX) */
#define FC_ONBOARD_UART_RX_PIN  5       /* <- ONBOARD GPIO 17 (TX) */

class UartBridge {
public:
    using FrameCallback = void (*)(void *user, uint8_t type,
                                   const uint8_t *payload, uint16_t len);

    bool begin(uint8_t port = FC_UART_PORT, int tx_pin = FC_UART_TX_PIN,
               int rx_pin = FC_UART_RX_PIN, uint32_t baud = FC_UART_BAUD);
    void setCallback(FrameCallback cb, void *user) {
        cb_ = cb;
        cb_user_ = user;
    }
    bool startRxTask(UBaseType_t priority = 8, BaseType_t core = 0);

    bool sendFrame(uint8_t type, const void *payload, uint16_t len);
    bool sendTelemetry(const TelemetryPacket &pkt);
    bool sendRpmTelemetry(const TelemetryRpmPacket &pkt);

    /* Public for unit/stand tests; rx task calls this on every received byte. */
    bool feedByte(uint8_t b, uint8_t &out_type, uint8_t *out_payload, uint16_t &out_len);
    void resetParser();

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
    uint8_t port_ = FC_UART_PORT;
    bool begun_ = false;
};
