/*
 * Main-controller test parser for the magnetic detector link.
 *
 * Wiring (3.3 V logic, common GND):
 *   detector GPIO17 TX -> this ESP32 GPIO16 RX
 *   detector GPIO16 RX <- this ESP32 GPIO17 TX
 *   detector GPIO26 ALERT -> this ESP32 GPIO27 (INPUT_PULLDOWN)
 */

#include <Arduino.h>
#include <esp_idf_version.h>
#include <driver/uart.h>
#include <string.h>

#include "protocol.h"

#define RX_UART_PORT          UART_NUM_2
#define RX_UART_RX_PIN        16
#define RX_UART_TX_PIN        17
#define RX_UART_BAUD          921600
#define RX_UART_BUF           4096
#define RX_ALERT_PIN          27
#define RX_LED_PIN            2

static uint32_t g_crc_errors = 0;
static uint32_t g_frame_errors = 0;
static uint32_t g_valid_packets = 0;
static uint32_t g_last_print_ms = 0;
static bool g_last_alert = false;

static const char *trendName(uint8_t trend) {
    switch (trend) {
    case SWARM_MAG_DETECT_TREND_STABLE: return "STABLE";
    case SWARM_MAG_DETECT_TREND_APPROACHING: return "APPROACHING";
    case SWARM_MAG_DETECT_TREND_RECEDING: return "RECEDING";
    default: return "UNKNOWN";
    }
}

static void printPacket(const MagDetectPacket &p, bool force) {
    const uint32_t now = millis();
    const bool alert_now = (p.flags & SWARM_MAG_DETECT_FLAG_ALERT) != 0;
    const bool alert_pin = digitalRead(RX_ALERT_PIN) == HIGH;
    if (!force && (uint32_t)(now - g_last_print_ms) < 500u) {
        return;
    }
    g_last_print_ms = now;
    Serial.printf("[RX] seq=%u ts=%lu freq=%u Hz snr=%.1f dB amp=%.1f dB noise=%.1f dB "
                  "conf=%u%% trend=%s flags=0x%02X alert_pin=%d crc_err=%lu ok=%lu\n",
                  (unsigned)p.seq, (unsigned long)p.timestamp_ms,
                  (unsigned)p.peak_freq_hz, p.snr_db_x10 / 10.0f,
                  p.amplitude_db_x10 / 10.0f, p.noise_floor_db_x10 / 10.0f,
                  (unsigned)p.confidence, trendName(p.trend),
                  (unsigned)p.flags, alert_pin ? 1 : 0,
                  (unsigned long)g_crc_errors, (unsigned long)g_valid_packets);
    digitalWrite(RX_LED_PIN, alert_now ? HIGH : LOW);
}

static void handleFrame(uint8_t type, const uint8_t *payload, uint16_t len) {
    if (type != SWARM_UART_TYPE_MAG_DETECT) {
        return;
    }
    if (len != sizeof(MagDetectPacket)) {
        ++g_frame_errors;
        return;
    }
    MagDetectPacket pkt{};
    memcpy(&pkt, payload, sizeof(pkt));
    if (!swarm_validate_mag_detect(&pkt)) {
        ++g_crc_errors;
        return;
    }
    ++g_valid_packets;
    const bool alert_now = (pkt.flags & SWARM_MAG_DETECT_FLAG_ALERT) != 0;
    printPacket(pkt, alert_now != g_last_alert);
    g_last_alert = alert_now;
}

static void parserTask(void *arg) {
    (void)arg;
    uint8_t buf[128];
    enum State : uint8_t {
        SYNC0, SYNC1, TYPE, LEN0, LEN1, PAYLOAD, CRC0, CRC1
    };
    State state = SYNC0;
    uint8_t frame_type = 0;
    uint16_t frame_len = 0;
    uint16_t frame_idx = 0;
    uint8_t len_lo = 0;
    uint8_t crc_lo = 0;
    uint8_t payload[SWARM_UART_MAX_PAYLOAD];

    for (;;) {
        int n = uart_read_bytes(RX_UART_PORT, buf, sizeof(buf), pdMS_TO_TICKS(50));
        if (n <= 0) {
            continue;
        }
        for (int i = 0; i < n; ++i) {
            const uint8_t b = buf[i];
            switch (state) {
            case SYNC0:
                if (b == SWARM_UART_SYNC0) state = SYNC1;
                break;
            case SYNC1:
                if (b == SWARM_UART_SYNC1) state = TYPE;
                else if (b == SWARM_UART_SYNC0) state = SYNC1;
                else state = SYNC0;
                break;
            case TYPE:
                frame_type = b;
                state = LEN0;
                break;
            case LEN0:
                len_lo = b;
                state = LEN1;
                break;
            case LEN1:
                frame_len = (uint16_t)(len_lo | ((uint16_t)b << 8));
                if (frame_len > SWARM_UART_MAX_PAYLOAD) {
                    ++g_frame_errors;
                    state = SYNC0;
                } else {
                    frame_idx = 0;
                    state = (frame_len == 0) ? CRC0 : PAYLOAD;
                }
                break;
            case PAYLOAD:
                payload[frame_idx++] = b;
                if (frame_idx >= frame_len) state = CRC0;
                break;
            case CRC0:
                crc_lo = b;
                state = CRC1;
                break;
            case CRC1: {
                const uint16_t rx_crc = (uint16_t)(crc_lo | ((uint16_t)b << 8));
                const uint16_t calc_crc = swarm_uart_frame_crc16(frame_type, payload, frame_len);
                state = SYNC0;
                if (rx_crc != calc_crc) {
                    ++g_crc_errors;
                } else {
                    handleFrame(frame_type, payload, frame_len);
                }
                break;
            }
            }
        }
    }
}

void setup() {
    Serial.begin(115200);
    delay(150);
    pinMode(RX_ALERT_PIN, INPUT_PULLDOWN);
    pinMode(RX_LED_PIN, OUTPUT);
    digitalWrite(RX_LED_PIN, LOW);

    uart_config_t cfg = {};
    cfg.baud_rate = RX_UART_BAUD;
    cfg.data_bits = UART_DATA_8_BITS;
    cfg.parity = UART_PARITY_DISABLE;
    cfg.stop_bits = UART_STOP_BITS_1;
    cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
#if defined(ESP_IDF_VERSION) && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
    cfg.source_clk = UART_SCLK_DEFAULT;
#else
    cfg.source_clk = UART_SCLK_APB;
#endif

    esp_err_t err = uart_driver_install(RX_UART_PORT, RX_UART_BUF, 1024, 0, nullptr, 0);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        Serial.printf("[RX] uart_driver_install failed: %d\n", (int)err);
    }
    err = uart_param_config(RX_UART_PORT, &cfg);
    if (err != ESP_OK) {
        Serial.printf("[RX] uart_param_config failed: %d\n", (int)err);
    }
    err = uart_set_pin(RX_UART_PORT, RX_UART_TX_PIN, RX_UART_RX_PIN,
                       UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    if (err != ESP_OK) {
        Serial.printf("[RX] uart_set_pin failed: %d\n", (int)err);
    }
    Serial.println("[RX] magnetic detector parser ready (UART2 921600, RX16/TX17, ALERT27)");
    xTaskCreatePinnedToCore(parserTask, "mag_parser", 4096, nullptr, 5, nullptr, 1);
}

void loop() {
    vTaskDelay(pdMS_TO_TICKS(100));
}
