#include "uart_link.h"

#include <driver/uart.h>
#include <esp_idf_version.h>
#include <string.h>

namespace {
constexpr uart_port_t kUart = UART_NUM_1;
constexpr int kUartRxBufSize = 4096;
constexpr int kUartTxBufSize = 4096;
constexpr int kUartEventQueueLen = 16;
} // namespace

bool UartLink::begin() {
    tx_mutex_ = xSemaphoreCreateMutex();
    if (tx_mutex_ == nullptr) {
        return false;
    }

    uart_config_t cfg = {};
    cfg.baud_rate = CAM_UART_BAUD;
    cfg.data_bits = UART_DATA_8_BITS;
    cfg.parity = UART_PARITY_DISABLE;
    cfg.stop_bits = UART_STOP_BITS_1;
    cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
#if defined(ESP_IDF_VERSION) && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
    cfg.source_clk = UART_SCLK_DEFAULT;
#else
    cfg.source_clk = UART_SCLK_APB;
#endif

    esp_err_t err = uart_driver_install(kUart, kUartRxBufSize, kUartTxBufSize,
                                        kUartEventQueueLen, &uart_queue_, 0);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        Serial.printf("[UART] driver install failed: %d\n", (int)err);
        return false;
    }
    err = uart_param_config(kUart, &cfg);
    if (err != ESP_OK) {
        Serial.printf("[UART] param_config failed: %d\n", (int)err);
        return false;
    }
    err = uart_set_pin(kUart, CAM_UART_TX_PIN, CAM_UART_RX_PIN,
                       UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    if (err != ESP_OK) {
        Serial.printf("[UART] set_pin failed: %d\n", (int)err);
        return false;
    }
    uart_flush_input(kUart);
    resetParser();
    begun_ = true;
    return true;
}

bool UartLink::startRxTask(UBaseType_t priority, BaseType_t core) {
    if (!begun_) {
        return false;
    }
    BaseType_t ok = xTaskCreatePinnedToCore(&UartLink::rxTaskThunk, "cam_uart_rx",
                                             4096, this, priority, &rx_task_, core);
    return ok == pdPASS;
}

void UartLink::resetParser() {
    state_ = WAIT_SYNC0;
    type_ = 0;
    len_ = 0;
    len_lo_ = 0;
    idx_ = 0;
    crc_lo_ = 0;
}

bool UartLink::feedByte(uint8_t b, uint8_t &out_type,
                        uint8_t *out_payload, uint16_t &out_len) {
    switch (state_) {
    case WAIT_SYNC0:
        if (b == SWARM_UART_SYNC0) {
            state_ = WAIT_SYNC1;
        }
        return false;

    case WAIT_SYNC1:
        if (b == SWARM_UART_SYNC1) {
            state_ = WAIT_TYPE;
        } else if (b == SWARM_UART_SYNC0) {
            state_ = WAIT_SYNC1;
        } else {
            state_ = WAIT_SYNC0;
        }
        return false;

    case WAIT_TYPE:
        type_ = b;
        state_ = WAIT_LEN0;
        return false;

    case WAIT_LEN0:
        len_lo_ = b;
        state_ = WAIT_LEN1;
        return false;

    case WAIT_LEN1:
        len_ = (uint16_t)(len_lo_ | ((uint16_t)b << 8));
        if (len_ > SWARM_UART_MAX_PAYLOAD) {
            ++framing_errors_;
            state_ = WAIT_SYNC0;
            return false;
        }
        idx_ = 0;
        state_ = (len_ == 0) ? WAIT_CRC0 : WAIT_PAYLOAD;
        return false;

    case WAIT_PAYLOAD:
        buffer_[idx_++] = b;
        if (idx_ >= len_) {
            state_ = WAIT_CRC0;
        }
        return false;

    case WAIT_CRC0:
        crc_lo_ = b;
        state_ = WAIT_CRC1;
        return false;

    case WAIT_CRC1: {
        const uint16_t crc_rx = (uint16_t)(crc_lo_ | ((uint16_t)b << 8));
        const uint16_t crc_calc = swarm_uart_frame_crc16(type_, buffer_, len_);
        state_ = WAIT_SYNC0;
        if (crc_rx != crc_calc) {
            ++crc_errors_;
            return false;
        }
        out_type = type_;
        out_len = len_;
        if (out_payload != nullptr && len_ > 0) {
            memcpy(out_payload, buffer_, len_);
        }
        return true;
    }
    }
    state_ = WAIT_SYNC0;
    return false;
}

void UartLink::rxTaskThunk(void *arg) {
    static_cast<UartLink *>(arg)->rxTaskLoop();
}

void UartLink::rxTaskLoop() {
    uart_event_t event;
    uint8_t buf[128];
    for (;;) {
        if (xQueueReceive(uart_queue_, &event, portMAX_DELAY) != pdTRUE) {
            continue;
        }
        switch (event.type) {
        case UART_DATA: {
            size_t remaining = event.size;
            while (remaining > 0) {
                const size_t want = remaining > sizeof(buf) ? sizeof(buf) : remaining;
                const int n = uart_read_bytes(kUart, buf, want, pdMS_TO_TICKS(10));
                if (n <= 0) {
                    break;
                }
                for (int i = 0; i < n; ++i) {
                    const uint32_t now = millis();
                    if (state_ != WAIT_SYNC0 &&
                        (uint32_t)(now - last_byte_ms_) > CAM_UART_RX_TIMEOUT_MS) {
                        resetParser();
                    }
                    last_byte_ms_ = now;

                    uint8_t type = 0;
                    uint8_t payload[SWARM_UART_MAX_PAYLOAD];
                    uint16_t len = 0;
                    if (feedByte(buf[i], type, payload, len) && cb_ != nullptr) {
                        cb_(cb_user_, type, payload, len);
                    }
                }
                remaining -= (size_t)n;
            }
            break;
        }
        case UART_FIFO_OVF:
        case UART_BUFFER_FULL:
            ++framing_errors_;
            uart_flush_input(kUart);
            xQueueReset(uart_queue_);
            resetParser();
            break;
        default:
            break;
        }
    }
}

bool UartLink::sendFrame(uint8_t type, const void *payload, uint16_t len) {
    if (!begun_ || len > SWARM_UART_MAX_PAYLOAD) {
        return false;
    }
    if (tx_mutex_ != nullptr && xSemaphoreTake(tx_mutex_, pdMS_TO_TICKS(20)) != pdTRUE) {
        return false;
    }

    uint8_t frame[SWARM_UART_FRAME_MAX];
    const uint8_t *p = (const uint8_t *)payload;
    frame[0] = SWARM_UART_SYNC0;
    frame[1] = SWARM_UART_SYNC1;
    frame[2] = type;
    frame[3] = (uint8_t)(len & 0xFFu);
    frame[4] = (uint8_t)((len >> 8) & 0xFFu);
    if (len > 0 && p != nullptr) {
        memcpy(&frame[5], p, len);
    }
    const uint16_t crc = swarm_uart_frame_crc16(type, p, len);
    frame[5 + len] = (uint8_t)(crc & 0xFFu);
    frame[5 + len + 1] = (uint8_t)((crc >> 8) & 0xFFu);

    const size_t total = (size_t)5 + len + 2u;
    const int written = uart_write_bytes(kUart, (const char *)frame, total);
    bool ok = (written == (int)total);
    if (ok) {
        uart_wait_tx_done(kUart, pdMS_TO_TICKS(20));
    }

    if (tx_mutex_ != nullptr) {
        xSemaphoreGive(tx_mutex_);
    }
    return ok;
}

bool UartLink::sendControl(const ControlPacket &pkt) {
    ControlPacket copy = pkt;
    copy.magic = SWARM_MAGIC_CTRL;
    copy.version = SWARM_VERSION;
    copy.crc16 = swarm_crc16_prefix(&copy, offsetof(ControlPacket, crc16));
    return sendFrame(SWARM_UART_TYPE_CONTROL, &copy, (uint16_t)sizeof(copy));
}

bool UartLink::sendCamConfig(const CamConfigPacket &pkt) {
    CamConfigPacket copy = pkt;
    copy.magic = SWARM_MAGIC_CAM_CFG;
    copy.version = SWARM_VERSION;
    copy.crc16 = swarm_crc16_prefix(&copy, offsetof(CamConfigPacket, crc16));
    return sendFrame(SWARM_UART_TYPE_CAM_CONFIG, &copy, (uint16_t)sizeof(copy));
}

bool UartLink::sendCamStatus(const CamStatusPacket &pkt) {
    CamStatusPacket copy = pkt;
    copy.magic = SWARM_MAGIC_CAM_STATUS;
    copy.version = SWARM_VERSION;
    copy.crc16 = swarm_crc16_prefix(&copy, offsetof(CamStatusPacket, crc16));
    return sendFrame(SWARM_UART_TYPE_CAM_STATUS, &copy, (uint16_t)sizeof(copy));
}

bool UartLink::sendMissionTarget(const MissionTargetPacket &pkt) {
    MissionTargetPacket copy = pkt;
    copy.magic = SWARM_MAGIC_MISSION_TARGET;
    copy.version = SWARM_VERSION;
    copy.crc16 = swarm_crc16_prefix(&copy, offsetof(MissionTargetPacket, crc16));
    return sendFrame(SWARM_UART_TYPE_MISSION_TARGET, &copy, (uint16_t)sizeof(copy));
}

bool UartLink::sendRadarIntercept(const RadarInterceptPacket &pkt) {
    RadarInterceptPacket copy = pkt;
    copy.magic = SWARM_MAGIC_RADAR_INTERCEPT;
    copy.version = SWARM_VERSION;
    copy.crc16 = swarm_crc16_prefix(&copy, offsetof(RadarInterceptPacket, crc16));
    return sendFrame(SWARM_UART_TYPE_RADAR_INTERCEPT, &copy, (uint16_t)sizeof(copy));
}

bool UartLink::sendMissionLease(const MissionLeasePacket &pkt) {
    MissionLeasePacket copy = pkt;
    copy.magic = SWARM_MAGIC_MISSION_LEASE;
    copy.version = SWARM_VERSION;
    copy.crc16 = swarm_crc16_prefix(&copy, offsetof(MissionLeasePacket, crc16));
    return sendFrame(SWARM_UART_TYPE_MISSION_LEASE, &copy, (uint16_t)sizeof(copy));
}

bool UartLink::sendDockNav(const DockNavPacket &pkt) {
    DockNavPacket copy = pkt;
    copy.magic = SWARM_MAGIC_DOCK_NAV;
    copy.version = SWARM_VERSION;
    copy.crc16 = swarm_crc16_prefix(&copy, offsetof(DockNavPacket, crc16));
    return sendFrame(SWARM_UART_TYPE_DOCK_NAV, &copy, (uint16_t)sizeof(copy));
}
