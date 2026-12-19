/*
 * Main-controller / FC test tool for the magnetic detector links.
 *
 * Parses both:
 *   - SWARM_UART_TYPE_MAG_UNIFIED (0x09)  MagUnifiedPacket / ThreatAlertPacket
 *   - SWARM_UART_TYPE_MAG_DETECT  (0x08)  legacy MagDetectPacket
 * Also can simulate the flight controller RPM telemetry stream on UART2 TX
 * with TelemetryRpmPacket (type 0x0A) so an onboard detector can be tested
 * without a real FC.
 *
 * Wiring (3.3 V logic, common GND):
 *   detector GPIO17 TX -> this ESP32 GPIO16 RX
 *   detector GPIO16 RX <- this ESP32 GPIO17 TX
 *   detector ALERT/TARGET_LOCK -> this ESP32 GPIO27 (INPUT_PULLDOWN)
 */

#include <Arduino.h>
#include <esp_idf_version.h>
#include <driver/uart.h>
#include <string.h>
#include <strings.h>
#include <stdlib.h>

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

/* Optional FC RPM simulator. */
static bool g_rpm_sim = false;
static uint16_t g_rpm_sim_values[4] = {0, 0, 0, 0};
static uint16_t g_rpm_sim_seq = 0;
static uint32_t g_rpm_sim_last_us = 0;

static const char *trendName(uint8_t trend) {
    switch (trend) {
    case SWARM_MAG_DETECT_TREND_STABLE: return "STABLE";
    case SWARM_MAG_DETECT_TREND_APPROACHING: return "APPROACHING";
    case SWARM_MAG_DETECT_TREND_RECEDING: return "RECEDING";
    default: return "UNKNOWN";
    }
}

static void sendRpmFrame() {
    TelemetryRpmPacket pkt{};
    pkt.magic = SWARM_MAGIC_RPM_TELEMETRY;
    pkt.version = SWARM_VERSION;
    pkt.flags = SWARM_RPM_FLAG_VALID;
    pkt.pole_pairs = 7;
    pkt.motor_count = 4;
    pkt.seq = g_rpm_sim_seq++;
    pkt.timestamp_ms = (uint32_t)(esp_timer_get_time() / 1000);
    for (int i = 0; i < 4; ++i) pkt.motor[i] = g_rpm_sim_values[i];
    pkt.crc16 = swarm_crc16_prefix(&pkt, offsetof(TelemetryRpmPacket, crc16));

    uint8_t frame[SWARM_UART_FRAME_MAX];
    const uint16_t len = (uint16_t)sizeof(pkt);
    frame[0] = SWARM_UART_SYNC0;
    frame[1] = SWARM_UART_SYNC1;
    frame[2] = SWARM_UART_TYPE_RPM_TELEMETRY;
    frame[3] = (uint8_t)(len & 0xFFu);
    frame[4] = (uint8_t)((len >> 8) & 0xFFu);
    memcpy(&frame[5], &pkt, len);
    const uint16_t crc = swarm_uart_frame_crc16(SWARM_UART_TYPE_RPM_TELEMETRY,
                                                (const uint8_t *)&pkt, len);
    frame[5 + len] = (uint8_t)(crc & 0xFFu);
    frame[5 + len + 1] = (uint8_t)((crc >> 8) & 0xFFu);
    uart_write_bytes(RX_UART_PORT, frame, (size_t)5u + len + 2u);
}

static void printUnified(const MagUnifiedPacket &p, bool force) {
    const uint32_t now = millis();
    const bool alert_now = (p.flags & (SWARM_MAG_FLAG_ALERT | SWARM_MAG_FLAG_TARGET_LOCK)) != 0;
    const bool alert_pin = digitalRead(RX_ALERT_PIN) == HIGH;
    if (!force && (uint32_t)(now - g_last_print_ms) < 500u) return;
    g_last_print_ms = now;
    Serial.printf("[RX] src=%u node=%u seq=%u ts=%lu freq=%u Hz snr=%.1f dB amp=%.1f dB "
                  "conf=%u%% trend=%s flags=0x%02X axis=0x%02X rpm_hz=%.1f pps=%u "
                  "alert_pin=%d crc_err=%lu ok=%lu\n",
                  (unsigned)p.source, (unsigned)p.node_id, (unsigned)p.seq,
                  (unsigned long)p.timestamp_ms, (unsigned)p.peak_freq_hz,
                  p.snr_db_x10 / 10.0f, p.amplitude_db_x10 / 10.0f,
                  (unsigned)p.confidence, trendName(p.trend), (unsigned)p.flags,
                  (unsigned)p.axis_mask, p.rpm_hz_x10 / 10.0f,
                  (unsigned)p.clock_pps, alert_pin ? 1 : 0,
                  (unsigned long)g_crc_errors, (unsigned long)g_valid_packets);
    digitalWrite(RX_LED_PIN, alert_now ? HIGH : LOW);
}

static void printLegacy(const MagDetectPacket &p, bool force) {
    const uint32_t now = millis();
    const bool alert_now = (p.flags & SWARM_MAG_DETECT_FLAG_ALERT) != 0;
    const bool alert_pin = digitalRead(RX_ALERT_PIN) == HIGH;
    if (!force && (uint32_t)(now - g_last_print_ms) < 500u) return;
    g_last_print_ms = now;
    Serial.printf("[RX] legacy seq=%u ts=%lu freq=%u Hz snr=%.1f dB amp=%.1f dB "
                  "conf=%u%% trend=%s flags=0x%02X alert_pin=%d crc_err=%lu ok=%lu\n",
                  (unsigned)p.seq, (unsigned long)p.timestamp_ms,
                  (unsigned)p.peak_freq_hz, p.snr_db_x10 / 10.0f,
                  p.amplitude_db_x10 / 10.0f, (unsigned)p.confidence,
                  trendName(p.trend), (unsigned)p.flags, alert_pin ? 1 : 0,
                  (unsigned long)g_crc_errors, (unsigned long)g_valid_packets);
    digitalWrite(RX_LED_PIN, alert_now ? HIGH : LOW);
}

static void handleFrame(uint8_t type, const uint8_t *payload, uint16_t len) {
    if (type == SWARM_UART_TYPE_MAG_UNIFIED) {
        if (len != sizeof(MagUnifiedPacket)) {
            ++g_frame_errors;
            return;
        }
        MagUnifiedPacket pkt{};
        memcpy(&pkt, payload, sizeof(pkt));
        if (!swarm_validate_mag_unified(&pkt)) {
            ++g_crc_errors;
            return;
        }
        ++g_valid_packets;
        const bool alert_now =
            (pkt.flags & (SWARM_MAG_FLAG_ALERT | SWARM_MAG_FLAG_TARGET_LOCK)) != 0;
        printUnified(pkt, alert_now != g_last_alert);
        g_last_alert = alert_now;
        return;
    }
    if (type == SWARM_UART_TYPE_MAG_DETECT) {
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
        printLegacy(pkt, alert_now != g_last_alert);
        g_last_alert = alert_now;
    }
}

static void parserTask(void *arg) {
    (void)arg;
    uint8_t buf[128];
    enum State : uint8_t { SYNC0, SYNC1, TYPE, LEN0, LEN1, PAYLOAD, CRC0, CRC1 };
    State state = SYNC0;
    uint8_t frame_type = 0;
    uint16_t frame_len = 0;
    uint16_t frame_idx = 0;
    uint8_t len_lo = 0;
    uint8_t crc_lo = 0;
    uint8_t payload[SWARM_UART_MAX_PAYLOAD];

    for (;;) {
        int n = uart_read_bytes(RX_UART_PORT, buf, sizeof(buf), pdMS_TO_TICKS(50));
        if (n <= 0) continue;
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
                } else if (frame_type != SWARM_UART_TYPE_RPM_TELEMETRY) {
                    handleFrame(frame_type, payload, frame_len);
                }
                break;
            }
            }
        }
    }
}

static void handleCommand(char *line) {
    while (*line == ' ' || *line == '\t') ++line;
    if (*line == '\0') return;
    if (strncasecmp(line, "RPM ", 4) == 0) {
        unsigned m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        const int n = sscanf(line + 4, "%u %u %u %u", &m0, &m1, &m2, &m3);
        if (n >= 1) {
            g_rpm_sim_values[0] = (uint16_t)m0;
            g_rpm_sim_values[1] = (uint16_t)m1;
            g_rpm_sim_values[2] = (uint16_t)m2;
            g_rpm_sim_values[3] = (uint16_t)m3;
            g_rpm_sim = true;
            Serial.printf("RPM simulator ON: %u %u %u %u (250 Hz TelemetryRpmPacket)\n",
                          m0, m1, m2, m3);
        } else {
            Serial.println("usage: RPM <rpm0> [rpm1 rpm2 rpm3] | RPMOFF");
        }
        return;
    }
    if (strcasecmp(line, "RPMOFF") == 0) {
        g_rpm_sim = false;
        Serial.println("RPM simulator OFF");
        return;
    }
    if (strcasecmp(line, "HELP") == 0) {
        Serial.println("commands: RPM <r0> [r1 r2 r3] | RPMOFF | HELP");
        return;
    }
    Serial.println("unknown command; try HELP");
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

    esp_err_t err = uart_driver_install(RX_UART_PORT, RX_UART_BUF, 2048, 0, nullptr, 0);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        Serial.printf("[RX] uart_driver_install failed: %d\n", (int)err);
    }
    err = uart_param_config(RX_UART_PORT, &cfg);
    if (err != ESP_OK) Serial.printf("[RX] uart_param_config failed: %d\n", (int)err);
    err = uart_set_pin(RX_UART_PORT, RX_UART_TX_PIN, RX_UART_RX_PIN,
                       UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    if (err != ESP_OK) Serial.printf("[RX] uart_set_pin failed: %d\n", (int)err);
    Serial.println("[RX] parser ready: UART2 921600 RX16/TX17 ALERT27; USB commands RPM/RPMOFF");
    xTaskCreatePinnedToCore(parserTask, "mag_parser", 4096, nullptr, 5, nullptr, 1);
}

void loop() {
    static char line[96];
    static size_t line_len = 0;
    while (Serial.available() > 0) {
        const int c = Serial.read();
        if (c < 0) break;
        if (c == '\r' || c == '\n') {
            if (line_len > 0) {
                line[line_len] = '\0';
                handleCommand(line);
                line_len = 0;
            }
        } else if (line_len + 1 < sizeof(line)) {
            line[line_len++] = (char)c;
        }
    }

    if (g_rpm_sim) {
        const uint32_t now_us = (uint32_t)esp_timer_get_time();
        if ((uint32_t)(now_us - g_rpm_sim_last_us) >= 4000u) { /* 250 Hz */
            g_rpm_sim_last_us = now_us;
            sendRpmFrame();
        }
    }
    vTaskDelay(pdMS_TO_TICKS(1));
}
