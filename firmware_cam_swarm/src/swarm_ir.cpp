#include "swarm_ir.h"

#include <driver/uart.h>
#include <esp_idf_version.h>
#include <string.h>

#include "swarm_auth.h"

namespace {
constexpr uart_port_t kIrUart = (uart_port_t)CAM_IR_UART_NUM;
constexpr int kIrRxBufSize = 1024;
constexpr int kIrTxBufSize = 1024;
constexpr uint8_t kIrSync0 = SWARM_UART_SYNC0;
constexpr uint8_t kIrSync1 = SWARM_UART_SYNC1;
} // namespace

bool SwarmIr::begin(uint8_t drone_id) {
    drone_id_ = drone_id;
    seq_ = (uint16_t)(millis() & 0xFFFFu);

    uart_config_t cfg = {};
    cfg.baud_rate = SWARM_IR_UART_BAUD;
    cfg.data_bits = UART_DATA_8_BITS;
    cfg.parity = UART_PARITY_DISABLE;
    cfg.stop_bits = UART_STOP_BITS_1;
    cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
#if defined(ESP_IDF_VERSION) && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
    cfg.source_clk = UART_SCLK_DEFAULT;
#else
    cfg.source_clk = UART_SCLK_APB;
#endif

    esp_err_t err = uart_driver_install(kIrUart, kIrRxBufSize, kIrTxBufSize,
                                        0, nullptr, 0);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        Serial.printf("[IR] uart driver install failed: %d\n", (int)err);
        return false;
    }
    err = uart_param_config(kIrUart, &cfg);
    if (err != ESP_OK) {
        Serial.printf("[IR] uart param_config failed: %d\n", (int)err);
        return false;
    }
    err = uart_set_pin(kIrUart, CAM_IR_TX_GPIO, CAM_IR_RX_GPIO,
                       UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    if (err != ESP_OK) {
        Serial.printf("[IR] uart set_pin failed: %d\n", (int)err);
        return false;
    }
    uart_flush_input(kIrUart);
    resetParser();
    last_rx_ms_ = 0;
    active_ = false;
    begun_ = true;
    Serial.printf("[IR] transceiver ready, uart%u tx=%d rx=%d baud=%u\n",
                  (unsigned)CAM_IR_UART_NUM, (int)CAM_IR_TX_GPIO,
                  (int)CAM_IR_RX_GPIO, (unsigned)SWARM_IR_UART_BAUD);
    return true;
}

void SwarmIr::resetParser() {
    state_ = RX_SYNC0;
    len_ = 0;
    idx_ = 0;
    crc_lo_ = 0;
}

bool SwarmIr::sendRawFrame(const uint8_t *payload, uint16_t len) {
    if (!begun_ || payload == nullptr || len > 255u) {
        return false;
    }
    uint8_t frame[3u + 255u + 2u];
    if (len > sizeof(frame) - 5u) {
        return false;
    }
    const uint8_t len_byte = (uint8_t)len;
    uint16_t crc = swarm_crc16_update(0xFFFFu, &len_byte, 1u);
    if (len > 0u) {
        crc = swarm_crc16_update(crc, payload, len);
    }
    frame[0] = kIrSync0;
    frame[1] = kIrSync1;
    frame[2] = len_byte;
    memcpy(frame + 3, payload, len);
    frame[3 + len] = (uint8_t)(crc & 0xFFu);
    frame[4 + len] = (uint8_t)((crc >> 8) & 0xFFu);
    const int written = uart_write_bytes(kIrUart, (const char *)frame,
                                         (size_t)len + 5u);
    if (written == (int)(len + 5u)) {
        ++tx_frames_;
        return true;
    }
    return false;
}

bool SwarmIr::sendSigned(uint8_t type, const void *packet, uint16_t packet_len) {
    if (!begun_ || packet == nullptr ||
        (size_t)packet_len + SWARM_AUTH_TAG_LEN > SWARM_IR_PAYLOAD_MAX) {
        return false;
    }
    SwarmIrFrame f;
    memset(&f, 0, sizeof(f));
    f.magic = SWARM_MAGIC_IR_FRAME;
    f.version = SWARM_VERSION;
    f.type = type;
    f.src_id = drone_id_;
    f.seq = seq_++;
    f.payload_len = (uint16_t)(packet_len + SWARM_AUTH_TAG_LEN);
    memcpy(f.payload, packet, packet_len);
    if (!swarm_auth_tag((const uint8_t *)packet, packet_len,
                        f.payload + packet_len)) {
        return false;
    }
    f.crc16 = swarm_crc16_prefix(&f, offsetof(SwarmIrFrame, crc16));
    return sendRawFrame((const uint8_t *)&f, (uint16_t)sizeof(f));
}

bool SwarmIr::sendBeacon(const SwarmBeaconPacket &pkt) {
    if (!active_) {
        return false;
    }
    return sendSigned(SWARM_IR_TYPE_BEACON, &pkt, (uint16_t)sizeof(pkt));
}

bool SwarmIr::sendMission(const SwarmMissionPacket &pkt) {
    if (!active_) {
        return false;
    }
    return sendSigned(SWARM_IR_TYPE_MISSION, &pkt, (uint16_t)sizeof(pkt));
}

bool SwarmIr::feedByte(uint8_t b, SwarmIrFrame &out) {
    switch (state_) {
    case RX_SYNC0:
        if (b == kIrSync0) {
            state_ = RX_SYNC1;
        }
        return false;
    case RX_SYNC1:
        if (b == kIrSync1) {
            state_ = RX_LEN;
        } else if (b == kIrSync0) {
            state_ = RX_SYNC1;
        } else {
            state_ = RX_SYNC0;
        }
        return false;
    case RX_LEN:
        len_ = b;
        idx_ = 0;
        if (len_ != sizeof(SwarmIrFrame)) {
            /* Only full SwarmIrFrame payloads are accepted. */
            ++framing_errors_;
            state_ = RX_SYNC0;
            return false;
        }
        state_ = RX_PAYLOAD;
        return false;
    case RX_PAYLOAD:
        buffer_[idx_++] = b;
        if (idx_ >= len_) {
            state_ = RX_CRC0;
        }
        return false;
    case RX_CRC0:
        crc_lo_ = b;
        state_ = RX_CRC1;
        return false;
    case RX_CRC1: {
        const uint16_t crc_rx = (uint16_t)(crc_lo_ | ((uint16_t)b << 8));
        uint16_t crc = swarm_crc16_update(0xFFFFu, &len_, 1u);
        crc = swarm_crc16_update(crc, buffer_, len_);
        state_ = RX_SYNC0;
        if (crc != crc_rx) {
            ++crc_errors_;
            return false;
        }
        memcpy(&out, buffer_, sizeof(out));
        if (!swarm_validate_ir_frame(&out)) {
            ++crc_errors_;
            return false;
        }
        return true;
    }
    }
    state_ = RX_SYNC0;
    return false;
}

void SwarmIr::poll(uint32_t now) {
    if (!begun_) {
        return;
    }
    uint8_t buf[64];
    for (int guard = 0; guard < 8; ++guard) {
        const int n = uart_read_bytes(kIrUart, buf, sizeof(buf), 0);
        if (n <= 0) {
            break;
        }
        for (int i = 0; i < n; ++i) {
            if (state_ != RX_SYNC0 &&
                (uint32_t)(now - last_byte_ms_) > CAM_IR_RX_TIMEOUT_MS) {
                resetParser();
            }
            last_byte_ms_ = now;
            SwarmIrFrame frame;
            if (feedByte(buf[i], frame)) {
                ++rx_frames_;
                last_rx_ms_ = now;
                if (frame.src_id != drone_id_ && cb_ != nullptr) {
                    cb_(cb_user_, &frame);
                }
            }
        }
        if (n < (int)sizeof(buf)) {
            break;
        }
    }
}
