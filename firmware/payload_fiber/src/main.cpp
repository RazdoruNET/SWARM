#include <Arduino.h>
#include <esp_camera.h>
#include <driver/uart.h>
#include <mbedtls/md.h>
#include <string.h>

#include "payload_config.h"
#include "protocol.h"

namespace {
static constexpr uint32_t kHelloPeriodMs = 500;
static constexpr uint32_t kTrackPeriodMs = 100;
static constexpr uint32_t kServoHz = 50;
static constexpr uint32_t kPairTimeoutMs = 3000;

enum RxState : uint8_t {
    RX_SYNC0,
    RX_SYNC1,
    RX_TYPE,
    RX_LEN0,
    RX_LEN1,
    RX_PAYLOAD,
    RX_CRC0,
    RX_CRC1,
};

uint8_t g_payload_id = 0;
uint8_t g_drone_id = 0;
uint8_t g_pair_state = SWARM_FIBER_PAIR_STATE_HELLO;
uint32_t g_last_pair_tx = 0;
uint32_t g_last_track_tx = 0;
uint32_t g_last_pair_rx = 0;
uint16_t g_pair_seq = 0;
uint16_t g_track_seq = 0;
uint8_t g_challenge[8] = {};
uint8_t g_pair_response[16] = {};
RxState g_rx_state = RX_SYNC0;
uint8_t g_rx_type = 0;
uint16_t g_rx_len = 0;
uint16_t g_rx_len_lo = 0;
uint16_t g_rx_idx = 0;
uint8_t g_rx_payload[SWARM_UART_MAX_PAYLOAD] = {};
uint8_t g_rx_crc_lo = 0;

bool hmacResponse(const uint8_t *challenge, size_t challenge_len,
                  uint8_t payload_id, uint8_t drone_id,
                  uint16_t firmware_version, uint8_t *out16) {
    const char *key = FIBER_AUTH_KEY;
    if (key == nullptr || strcmp(key, "CHANGE_ME_FIBER_PAYLOAD_KEY") == 0) {
        return false;
    }
    uint8_t data[14];
    memcpy(data, challenge, challenge_len);
    data[8] = payload_id;
    data[9] = drone_id;
    data[10] = (uint8_t)(firmware_version & 0xFF);
    data[11] = (uint8_t)(firmware_version >> 8);
    data[12] = 0;
    data[13] = 0;
    uint8_t mac[32];
    const mbedtls_md_info_t *md =
        mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
    if (md == nullptr) {
        return false;
    }
    if (mbedtls_md_hmac(md, (const uint8_t *)key, strlen(key),
                        data, sizeof(data), mac) != 0) {
        return false;
    }
    memcpy(out16, mac, 16);
    return true;
}

bool sendFrame(uint8_t type, const void *packet, uint16_t len) {
    if (packet == nullptr || len > SWARM_UART_MAX_PAYLOAD) {
        return false;
    }
    uint8_t frame[5u + SWARM_UART_MAX_PAYLOAD + 2u];
    frame[0] = SWARM_UART_SYNC0;
    frame[1] = SWARM_UART_SYNC1;
    frame[2] = type;
    frame[3] = (uint8_t)(len & 0xff);
    frame[4] = (uint8_t)(len >> 8);
    memcpy(frame + 5, packet, len);
    const uint16_t crc =
        swarm_uart_frame_crc16(type, (const uint8_t *)packet, len);
    frame[5 + len] = (uint8_t)(crc & 0xff);
    frame[6 + len] = (uint8_t)(crc >> 8);
    return uart_write_bytes((uart_port_t)FIBER_UART_PORT,
                            (const char *)frame,
                            (size_t)7u + len) == (int)(7u + len);
}

bool initCamera() {
    camera_config_t cfg = {};
    cfg.pin_pwdn = 32;
    cfg.pin_reset = -1;
    cfg.pin_xclk = 0;
    cfg.pin_sccb_sda = 26;
    cfg.pin_sccb_scl = 27;
    cfg.pin_d7 = 35;
    cfg.pin_d6 = 34;
    cfg.pin_d5 = 39;
    cfg.pin_d4 = 36;
    cfg.pin_d3 = 21;
    cfg.pin_d2 = 19;
    cfg.pin_d1 = 18;
    cfg.pin_d0 = 5;
    cfg.pin_vsync = 25;
    cfg.pin_href = 23;
    cfg.pin_pclk = 22;
    cfg.xclk_freq_hz = 20000000;
    cfg.ledc_timer = LEDC_TIMER_0;
    cfg.ledc_channel = LEDC_CHANNEL_0;
    cfg.pixel_format = PIXFORMAT_RGB565;
    cfg.frame_size = FRAMESIZE_QQVGA;
    cfg.jpeg_quality = 12;
    cfg.fb_count = 2;
    cfg.fb_location = CAMERA_FB_IN_PSRAM;
    cfg.grab_mode = CAMERA_GRAB_LATEST;
    return esp_camera_init(&cfg) == ESP_OK;
}

void setServo(uint8_t channel, int angle) {
    angle = angle < 0 ? 0 : (angle > 180 ? 180 : angle);
    const uint32_t duty =
        (uint32_t)(819 + (uint32_t)angle * 819 / 180);
    ledcWrite(channel, duty);
}

struct FiberObservation {
    bool valid = false;
    uint8_t confidence = 0;
    int16_t line_x_cm = 0;
    int16_t line_y_cm = 0;
    int16_t angle_mdeg = 0;
    uint16_t range_mm = 0;
    int16_t ir_db_x10 = -1000;
};

FiberObservation analyzeFiber() {
    FiberObservation out;
    const int ir_adc = analogRead(FIBER_IR_ADC_PIN);
    const int tension_adc = analogRead(FIBER_TENSION_ADC_PIN);
    out.ir_db_x10 = (int16_t)(ir_adc > 4095 ? 4095 : ir_adc);
    const int tension_milli =
        tension_adc * FIBER_TENSION_MAX_MILLI / 4095;

    camera_fb_t *fb = esp_camera_fb_get();
    if (fb == nullptr || fb->len < 8) {
        return out;
    }

    uint64_t sx = 0, sy = 0, sn = 0;
    const uint16_t w = fb->width;
    const uint16_t h = fb->height;
    const uint8_t *px = fb->buf;
    for (uint16_t y = 0; y < h; y += 2) {
        for (uint16_t x = 0; x < w; x += 2) {
            const uint16_t raw = (uint16_t)(((uint16_t)px[0] << 8) | px[1]);
            px += 2;
            const uint8_t r = (uint8_t)((raw >> 11) & 0x1F) << 3;
            const uint8_t g = (uint8_t)((raw >> 5) & 0x3F) << 2;
            const uint8_t b = (uint8_t)(raw & 0x1F) << 3;
            const uint16_t lum = (uint16_t)((uint32_t)r * 77u +
                                             (uint32_t)g * 150u +
                                             (uint32_t)b * 29u >> 8);
            if (lum >= 190) {
                sx += x;
                sy += y;
                ++sn;
            }
        }
    }
    esp_camera_fb_return(fb);

    if (sn > 8 && ir_adc >= FIBER_IR_VALID_ADC) {
        const int cx = (int)(sx / sn);
        const int cy = (int)(sy / sn);
        out.valid = true;
        out.line_x_cm = (int16_t)((cx - (int)(w / 2)) * 100 / (int)w);
        out.line_y_cm = (int16_t)((cy - (int)(h / 2)) * 100 / (int)h);
        out.angle_mdeg = (int16_t)(out.line_x_cm * 450);
        out.range_mm = (uint16_t)(800 + tension_milli / 4);
        out.confidence = (uint8_t)(sn > (w * h / 40) ? 90 :
                                   50 + sn * 40 / (w * h / 40));
    }
    return out;
}

void sendHello(uint32_t now) {
    FiberPairPacket pkt{};
    pkt.magic = SWARM_MAGIC_FIBER_PAIR;
    pkt.version = SWARM_VERSION;
    pkt.payload_id = g_payload_id;
    pkt.drone_id = g_drone_id;
    pkt.state = SWARM_FIBER_PAIR_STATE_HELLO;
    pkt.flags = SWARM_FIBER_PAIR_FLAG_CAPTURE_READY;
    pkt.seq = g_pair_seq++;
    pkt.timestamp_ms = now;
    pkt.firmware_version = 0x0001;
    pkt.battery_mv = 5000;
    pkt.crc16 = swarm_crc16_prefix(&pkt, offsetof(FiberPairPacket, crc16));
    sendFrame(SWARM_UART_TYPE_FIBER_PAIR, &pkt, sizeof(pkt));
}

void handlePairPacket(const uint8_t *payload, uint16_t len) {
    if (len != sizeof(FiberPairPacket)) {
        return;
    }
    FiberPairPacket pkt;
    memcpy(&pkt, payload, sizeof(pkt));
    if (!swarm_validate_fiber_pair(&pkt)) {
        return;
    }
    g_last_pair_rx = millis();
    if (pkt.state == SWARM_FIBER_PAIR_STATE_CHALLENGE &&
        pkt.payload_id == g_payload_id) {
        memcpy(g_challenge, pkt.challenge, sizeof(g_challenge));
        if (hmacResponse(g_challenge, sizeof(g_challenge),
                         g_payload_id, pkt.drone_id,
                         0x0001, g_pair_response)) {
            FiberPairPacket reply{};
            reply.magic = SWARM_MAGIC_FIBER_PAIR;
            reply.version = SWARM_VERSION;
            reply.payload_id = g_payload_id;
            reply.drone_id = pkt.drone_id;
            reply.state = SWARM_FIBER_PAIR_STATE_RESPONSE;
            reply.seq = g_pair_seq++;
            reply.timestamp_ms = millis();
            memcpy(reply.challenge, g_challenge, sizeof(g_challenge));
            memcpy(reply.response, g_pair_response, sizeof(g_pair_response));
            reply.firmware_version = 0x0001;
            reply.battery_mv = 5000;
            reply.crc16 =
                swarm_crc16_prefix(&reply, offsetof(FiberPairPacket, crc16));
            sendFrame(SWARM_UART_TYPE_FIBER_PAIR, &reply, sizeof(reply));
        }
    }
    if (pkt.state == SWARM_FIBER_PAIR_STATE_PAIRED &&
        pkt.payload_id == g_payload_id) {
        g_drone_id = pkt.drone_id;
        g_pair_state = SWARM_FIBER_PAIR_STATE_PAIRED;
    }
}

void handleUartByte(uint8_t b) {
    if (g_rx_state == RX_SYNC0) {
        if (b == SWARM_UART_SYNC0) g_rx_state = RX_SYNC1;
    } else if (g_rx_state == RX_SYNC1) {
        g_rx_state = (b == SWARM_UART_SYNC1) ? RX_TYPE :
                     (b == SWARM_UART_SYNC0 ? RX_SYNC1 : RX_SYNC0);
    } else if (g_rx_state == RX_TYPE) {
        g_rx_type = b;
        g_rx_state = RX_LEN0;
    } else if (g_rx_state == RX_LEN0) {
        g_rx_len_lo = b;
        g_rx_state = RX_LEN1;
    } else if (g_rx_state == RX_LEN1) {
        g_rx_len = (uint16_t)(g_rx_len_lo | ((uint16_t)b << 8));
        if (g_rx_len > SWARM_UART_MAX_PAYLOAD) {
            g_rx_state = RX_SYNC0;
        } else {
            g_rx_idx = 0;
            g_rx_state = g_rx_len == 0 ? RX_CRC0 : RX_PAYLOAD;
        }
    } else if (g_rx_state == RX_PAYLOAD) {
        g_rx_payload[g_rx_idx++] = b;
        if (g_rx_idx >= g_rx_len) g_rx_state = RX_CRC0;
    } else if (g_rx_state == RX_CRC0) {
        g_rx_crc_lo = b;
        g_rx_state = RX_CRC1;
    } else if (g_rx_state == RX_CRC1) {
        const uint16_t rx_crc =
            (uint16_t)(g_rx_crc_lo | ((uint16_t)b << 8));
        const uint16_t calc =
            swarm_uart_frame_crc16(g_rx_type, g_rx_payload, g_rx_len);
        g_rx_state = RX_SYNC0;
        if (rx_crc == calc &&
            g_rx_type == SWARM_UART_TYPE_FIBER_PAIR) {
            handlePairPacket(g_rx_payload, g_rx_len);
        }
    }
}
} // namespace

void setup() {
    Serial.begin(115200);
    const uint64_t mac = ESP.getEfuseMac();
    g_payload_id = (uint8_t)(mac & 0xFF);
    if (g_payload_id == 0 || g_payload_id == 0xFF) g_payload_id = 1;

    uart_config_t cfg = {};
    cfg.baud_rate = FIBER_UART_BAUD;
    cfg.data_bits = UART_DATA_8_BITS;
    cfg.parity = UART_PARITY_DISABLE;
    cfg.stop_bits = UART_STOP_BITS_1;
    cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
    uart_driver_install((uart_port_t)FIBER_UART_PORT, 4096, 4096, 0, nullptr, 0);
    uart_param_config((uart_port_t)FIBER_UART_PORT, &cfg);
    uart_set_pin((uart_port_t)FIBER_UART_PORT, FIBER_UART_TX_PIN,
                 FIBER_UART_RX_PIN, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);

    ledcSetup(0, kServoHz, 14);
    ledcAttachPin(FIBER_SERVO_PAN_PIN, 0);
    ledcSetup(1, kServoHz, 14);
    ledcAttachPin(FIBER_SERVO_TILT_PIN, 1);
    ledcSetup(2, kServoHz, 14);
    ledcAttachPin(FIBER_GRIPPER_PIN, 2);
    setServo(0, 90);
    setServo(1, 90);
    setServo(2, 90);

    analogReadResolution(12);
    analogSetPinAttenuation(FIBER_IR_ADC_PIN, ADC_11db);
    analogSetPinAttenuation(FIBER_TENSION_ADC_PIN, ADC_11db);

    if (!initCamera()) {
        Serial.println("[FIBER] camera init failed");
    } else {
        Serial.println("[FIBER] camera ready");
    }
    Serial.printf("[FIBER] payload_id=%u UART TX=%d RX=%d\n",
                  g_payload_id, FIBER_UART_TX_PIN, FIBER_UART_RX_PIN);
}

void loop() {
    uint8_t buf[128];
    const int n = uart_read_bytes((uart_port_t)FIBER_UART_PORT,
                                  buf, sizeof(buf), 0);
    for (int i = 0; i < n; ++i) {
        handleUartByte(buf[i]);
    }

    const uint32_t now = millis();
    if ((uint32_t)(now - g_last_pair_tx) >= kHelloPeriodMs &&
        g_pair_state != SWARM_FIBER_PAIR_STATE_PAIRED) {
        g_last_pair_tx = now;
        sendHello(now);
    }
    if (g_pair_state == SWARM_FIBER_PAIR_STATE_PAIRED &&
        (uint32_t)(now - g_last_pair_rx) > kPairTimeoutMs) {
        g_pair_state = SWARM_FIBER_PAIR_STATE_LOST;
    }
    if ((uint32_t)(now - g_last_track_tx) >= kTrackPeriodMs &&
        g_pair_state == SWARM_FIBER_PAIR_STATE_PAIRED) {
        g_last_track_tx = now;
        FiberObservation obs = analyzeFiber();
        FiberTrackPacket pkt{};
        pkt.magic = SWARM_MAGIC_FIBER_TRACK;
        pkt.version = SWARM_VERSION;
        pkt.payload_id = g_payload_id;
        pkt.drone_id = g_drone_id;
        pkt.state = obs.valid ? SWARM_FIBER_TRACK_STATE_LOCKED :
                               SWARM_FIBER_TRACK_STATE_SEARCH;
        pkt.flags = SWARM_FIBER_TRACK_FLAG_VALID |
                    (obs.valid ? SWARM_FIBER_TRACK_FLAG_LINE_VALID |
                                 SWARM_FIBER_TRACK_FLAG_IR_VALID : 0);
        pkt.seq = g_track_seq++;
        pkt.timestamp_ms = now;
        pkt.confidence = obs.confidence;
        pkt.fiber_kind = SWARM_FIBER_KIND_GLASS;
        pkt.line_x_cm = obs.line_x_cm;
        pkt.line_y_cm = obs.line_y_cm;
        pkt.angle_mdeg = obs.angle_mdeg;
        pkt.tension_milli = (int16_t)analogRead(FIBER_TENSION_ADC_PIN) *
                            FIBER_TENSION_MAX_MILLI / 4095;
        pkt.ir_power_db_x10 = obs.ir_db_x10;
        pkt.range_mm = obs.range_mm;
        pkt.bearing_mdeg = 0;
        pkt.crc16 =
            swarm_crc16_prefix(&pkt, offsetof(FiberTrackPacket, crc16));
        sendFrame(SWARM_UART_TYPE_FIBER_TRACK, &pkt, sizeof(pkt));

        const int pan = 90 - obs.line_x_cm * 2;
        setServo(0, pan);
    }
}
