#include "rs485_link.h"

#include <Arduino.h>
#include <string.h>

#include <driver/uart.h>
#include <esp_idf_version.h>

#include "radar_v2_config.h"

bool Rs485Link::begin() {
    uart_config_t cfg = {};
    cfg.baud_rate = RADAR_V2_RS485_BAUD;
    cfg.data_bits = UART_DATA_8_BITS;
    cfg.parity = UART_PARITY_DISABLE;
    cfg.stop_bits = UART_STOP_BITS_1;
    cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
#if defined(ESP_IDF_VERSION) && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
    cfg.source_clk = UART_SCLK_DEFAULT;
#else
    cfg.source_clk = UART_SCLK_APB;
#endif

    esp_err_t err = uart_driver_install((uart_port_t)RADAR_V2_RS485_UART_PORT,
                                        1024, 4096, 0, nullptr, 0);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) return false;
    if (uart_param_config((uart_port_t)RADAR_V2_RS485_UART_PORT, &cfg) != ESP_OK) return false;
    if (uart_set_pin((uart_port_t)RADAR_V2_RS485_UART_PORT, RADAR_V2_RS485_TX_PIN,
                     RADAR_V2_RS485_RX_PIN, UART_PIN_NO_CHANGE,
                     UART_PIN_NO_CHANGE) != ESP_OK) {
        return false;
    }
    pinMode(RADAR_V2_RS485_DE_PIN, OUTPUT);
    digitalWrite(RADAR_V2_RS485_DE_PIN, LOW);
    return true;
}

bool Rs485Link::send(uint8_t type, const void *payload, uint16_t len) {
    if (len > SWARM_UART_MAX_PAYLOAD) {
        tx_errors_++;
        return false;
    }
    uint8_t frame[SWARM_UART_FRAME_MAX];
    frame[0] = SWARM_UART_SYNC0;
    frame[1] = SWARM_UART_SYNC1;
    frame[2] = type;
    frame[3] = (uint8_t)(len & 0xFFu);
    frame[4] = (uint8_t)((len >> 8) & 0xFFu);
    if (len > 0) memcpy(&frame[5], payload, len);
    const uint16_t crc = swarm_uart_frame_crc16(type, (const uint8_t *)payload, len);
    frame[5 + len] = (uint8_t)(crc & 0xFFu);
    frame[5 + len + 1] = (uint8_t)((crc >> 8) & 0xFFu);

    const size_t total = (size_t)5u + len + 2u;
    digitalWrite(RADAR_V2_RS485_DE_PIN, HIGH);
    const int written = uart_write_bytes((uart_port_t)RADAR_V2_RS485_UART_PORT, frame, total);
    const esp_err_t wait = uart_wait_tx_done((uart_port_t)RADAR_V2_RS485_UART_PORT,
                                             pdMS_TO_TICKS(25));
    delayMicroseconds(80);
    digitalWrite(RADAR_V2_RS485_DE_PIN, LOW);
    if (written != (int)total || wait != ESP_OK) {
        tx_errors_++;
        return false;
    }
    tx_count_++;
    return true;
}

bool Rs485Link::sendTrack(const RadarTrackPacket &pkt) {
    return send(SWARM_UART_TYPE_RADAR_TRACK, &pkt, (uint16_t)sizeof(pkt));
}

bool Rs485Link::sendStatus(const RadarStatusPacket &pkt) {
    return send(SWARM_UART_TYPE_RADAR_STATUS, &pkt, (uint16_t)sizeof(pkt));
}
