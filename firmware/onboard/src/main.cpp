#include <Arduino.h>
#include <atomic>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <driver/adc.h>
#include <driver/i2s.h>
#include <driver/uart.h>
#include <esp_bt.h>
#include <esp_idf_version.h>
#include <esp_timer.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include "onboard_config.h"
#include "onboard_dsp.h"
#include "onboard_rpm.h"
#include "onboard_tracker.h"
#include "protocol.h"

/* -------------------------------------------------------------------------- */
/*  Lock-free ring: Core 0 (internal I2S ADC) -> Core 1 (DSP)                */
/* -------------------------------------------------------------------------- */

static int16_t g_ring[ONBOARD_RING_SIZE];
static std::atomic<uint32_t> g_ring_head{0};
static std::atomic<uint32_t> g_ring_tail{0};
static std::atomic<uint32_t> g_ring_overruns{0};

static inline void ringPush(int16_t sample) {
    const uint32_t head = g_ring_head.load(std::memory_order_relaxed);
    const uint32_t tail = g_ring_tail.load(std::memory_order_acquire);
    if ((uint32_t)(head - tail) >= (uint32_t)ONBOARD_RING_SIZE) {
        g_ring_overruns.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_ring[head & (ONBOARD_RING_SIZE - 1)] = sample;
    g_ring_head.store(head + 1u, std::memory_order_release);
}

static inline uint32_t ringAvailable() {
    const uint32_t head = g_ring_head.load(std::memory_order_acquire);
    const uint32_t tail = g_ring_tail.load(std::memory_order_relaxed);
    return (uint32_t)(head - tail);
}

static inline int16_t ringPeek(uint32_t index) {
    return g_ring[index & (ONBOARD_RING_SIZE - 1)];
}

static inline void ringConsume(uint32_t count) {
    const uint32_t tail = g_ring_tail.load(std::memory_order_relaxed);
    g_ring_tail.store(tail + count, std::memory_order_release);
}

/* -------------------------------------------------------------------------- */
/*  Shared state                                                              */
/* -------------------------------------------------------------------------- */

static std::atomic<float> g_snr_threshold{ONBOARD_SNR_THRESHOLD_DB};
static int g_decim = 1;
static int g_adc_slot = 0;
static float g_measured_word_rate = 0.0f;
static uint32_t g_word_parity = 0;
static uint16_t g_packet_seq = 0;

struct StatsSnapshot {
    uint16_t freq_hz = 0;
    int16_t snr_x10 = 0;
    int16_t amp_x10 = 0;
    int16_t noise_x10 = 0;
    uint8_t confidence = 0;
    uint8_t trend = SWARM_MAG_DETECT_TREND_UNKNOWN;
    uint8_t flags = 0;
    uint16_t seq = 0;
    uint16_t rpm_hz_x10 = 0;
    uint32_t timestamp_ms = 0;
};
static StatsSnapshot g_stats;
static portMUX_TYPE g_stats_mux = portMUX_INITIALIZER_UNLOCKED;

static inline int16_t clampI16(float v, int16_t lo, int16_t hi) {
    if (v < (float)lo) return lo;
    if (v > (float)hi) return hi;
    return (int16_t)lroundf(v);
}

/* -------------------------------------------------------------------------- */
/*  Hardware init                                                             */
/* -------------------------------------------------------------------------- */

static bool initI2sAdc() {
    i2s_config_t cfg = {};
    cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX | I2S_MODE_ADC_BUILT_IN);
    cfg.sample_rate = (int)ONBOARD_SAMPLE_RATE_HZ;
    cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
    cfg.channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT;
    cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
    cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
    cfg.dma_buf_count = ONBOARD_I2S_DMA_BUF_COUNT;
    cfg.dma_buf_len = ONBOARD_I2S_DMA_BUF_LEN;
    cfg.use_apll = false;
    cfg.tx_desc_auto_clear = false;
    cfg.fixed_mclk = 0;

    esp_err_t err = i2s_driver_install(ONBOARD_I2S_PORT, &cfg, 0, nullptr);
    if (err != ESP_OK) {
        Serial.printf("[ONB] i2s_driver_install failed: %d\n", (int)err);
        return false;
    }
    err = i2s_set_adc_mode(ADC_UNIT_1, ONBOARD_ADC_CHANNEL);
    if (err != ESP_OK) {
        Serial.printf("[ONB] i2s_set_adc_mode failed: %d\n", (int)err);
        return false;
    }
    err = adc1_config_width(ADC_WIDTH_BIT_12);
    if (err != ESP_OK) {
        Serial.printf("[ONB] adc1_config_width failed: %d\n", (int)err);
        return false;
    }
    err = adc1_config_channel_atten(ONBOARD_ADC_CHANNEL, ONBOARD_ADC_ATTEN);
    if (err != ESP_OK) {
        Serial.printf("[ONB] adc1_config_channel_atten failed: %d\n", (int)err);
        return false;
    }
    err = i2s_adc_enable(ONBOARD_I2S_PORT);
    if (err != ESP_OK) {
        Serial.printf("[ONB] i2s_adc_enable failed: %d\n", (int)err);
        return false;
    }
    return true;
}

static bool initOutputUart() {
    uart_config_t cfg = {};
    cfg.baud_rate = ONBOARD_UART_BAUD;
    cfg.data_bits = UART_DATA_8_BITS;
    cfg.parity = UART_PARITY_DISABLE;
    cfg.stop_bits = UART_STOP_BITS_1;
    cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
#if defined(ESP_IDF_VERSION) && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
    cfg.source_clk = UART_SCLK_DEFAULT;
#else
    cfg.source_clk = UART_SCLK_APB;
#endif
    esp_err_t err = uart_driver_install(ONBOARD_UART_PORT, ONBOARD_UART_RX_BUF,
                                        ONBOARD_UART_TX_BUF, 0, nullptr, 0);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        Serial.printf("[ONB] uart_driver_install failed: %d\n", (int)err);
        return false;
    }
    err = uart_param_config(ONBOARD_UART_PORT, &cfg);
    if (err != ESP_OK) {
        Serial.printf("[ONB] uart_param_config failed: %d\n", (int)err);
        return false;
    }
    err = uart_set_pin(ONBOARD_UART_PORT, ONBOARD_UART_TX_PIN, ONBOARD_UART_RX_PIN,
                       UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    if (err != ESP_OK) {
        Serial.printf("[ONB] uart_set_pin failed: %d\n", (int)err);
        return false;
    }
    return true;
}

static void disableRadios() {
    (void)esp_wifi_stop();
    (void)esp_bt_controller_disable();
}

/* -------------------------------------------------------------------------- */
/*  Internal ADC capture (Core 0)                                             */
/* -------------------------------------------------------------------------- */

static bool calibrateAdcStream() {
    uint16_t raw[ONBOARD_RAW_CHUNK_WORDS];
    double sum[2] = {0.0, 0.0};
    double sumsq[2] = {0.0, 0.0};
    uint64_t count[2] = {0, 0};
    uint64_t total_words = 0;
    uint32_t parity = g_word_parity;
    const int64_t t0 = esp_timer_get_time();

    while ((esp_timer_get_time() - t0) < 500000) {
        size_t bytes_read = 0;
        const esp_err_t err = i2s_read(ONBOARD_I2S_PORT, raw, sizeof(raw),
                                       &bytes_read, pdMS_TO_TICKS(100));
        if (err != ESP_OK || bytes_read == 0) continue;
        const int words = (int)(bytes_read / sizeof(uint16_t));
        for (int i = 0; i < words; ++i) {
            const double v = (double)(raw[i] & 0x0FFFu);
            sum[parity] += v;
            sumsq[parity] += v * v;
            ++count[parity];
            parity ^= 1u;
            ++total_words;
        }
    }
    g_word_parity = parity;
    const int64_t dt_us = esp_timer_get_time() - t0;
    if (total_words < 1000 || dt_us <= 0) {
        Serial.println("[ONB] ADC rate calibration failed");
        return false;
    }
    g_measured_word_rate = (float)((double)total_words * 1000000.0 / (double)dt_us);
    g_decim = (g_measured_word_rate > 22000.0f) ? 2 : 1;
    g_adc_slot = 0;
    if (g_decim == 2 && count[0] > 0 && count[1] > 0) {
        const double m0 = sum[0] / (double)count[0];
        const double m1 = sum[1] / (double)count[1];
        const double v0 = sumsq[0] / (double)count[0] - m0 * m0;
        const double v1 = sumsq[1] / (double)count[1] - m1 * m1;
        if (v1 > v0 * 1.5) g_adc_slot = 1;
    }
    Serial.printf("[ONB] ADC words/s=%.0f decim=%d slot=%d\n",
                  g_measured_word_rate, g_decim, g_adc_slot);
    return true;
}

static void adcTask(void *arg) {
    (void)arg;
    calibrateAdcStream();
    uint16_t raw[ONBOARD_RAW_CHUNK_WORDS];
    uint32_t parity = g_word_parity;
    for (;;) {
        size_t bytes_read = 0;
        const esp_err_t err = i2s_read(ONBOARD_I2S_PORT, raw, sizeof(raw),
                                       &bytes_read, pdMS_TO_TICKS(100));
        if (err != ESP_OK || bytes_read == 0) {
            vTaskDelay(1);
            continue;
        }
        const int words = (int)(bytes_read / sizeof(uint16_t));
        for (int i = 0; i < words; ++i) {
            const uint32_t slot = parity;
            parity ^= 1u;
            if (g_decim == 2 && slot != (uint32_t)g_adc_slot) continue;
            ringPush((int16_t)(raw[i] & 0x0FFFu));
        }
    }
}

/* -------------------------------------------------------------------------- */
/*  Unified UART packet TX (Core 1)                                           */
/* -------------------------------------------------------------------------- */

static void sendUnifiedPacket(const OnboardTrackOutput &t) {
    MagUnifiedPacket pkt{};
    pkt.magic = SWARM_MAGIC_MAG_UNIFIED;
    pkt.version = SWARM_VERSION;
    pkt.source = SWARM_MAG_SOURCE_ONBOARD;
    pkt.node_id = 0;
    pkt.flags = SWARM_MAG_FLAG_DIFF_MODE;
    if (t.alert) {
        pkt.flags |= SWARM_MAG_FLAG_ALERT | SWARM_MAG_FLAG_TARGET_LOCK;
    }
    if (t.track_valid) pkt.flags |= SWARM_MAG_FLAG_TRACK_VALID;
    if (t.harmonic) pkt.flags |= SWARM_MAG_FLAG_HARMONIC;
    if (t.saturated) pkt.flags |= SWARM_MAG_FLAG_SATURATED;
    if (t.rpm_cancelled) pkt.flags |= SWARM_MAG_FLAG_RPM_CANCELLED;
    pkt.trend = t.trend;
    pkt.confidence = t.confidence;
    pkt.axis_mask = 0x01u; /* gradiometer pair / X channel */
    pkt.seq = g_packet_seq++;
    pkt.timestamp_ms = t.timestamp_ms;
    pkt.peak_freq_hz = t.freq_hz;
    pkt.snr_db_x10 = clampI16(t.snr_db * 10.0f, -600, 1200);
    pkt.amplitude_db_x10 = clampI16(t.amp_db * 10.0f, -1200, 100);
    pkt.noise_floor_db_x10 = clampI16(t.noise_floor_db * 10.0f, -1200, 50);
    pkt.bearing_deg_x10 = -1;
    pkt.peak_raw = t.peak_raw;
    pkt.rpm_hz_x10 = t.rpm_hz_x10;
    pkt.clock_pps = 0;
    pkt.crc16 = swarm_crc16_prefix(&pkt, offsetof(MagUnifiedPacket, crc16));

    uint8_t frame[SWARM_UART_FRAME_MAX];
    const uint16_t len = (uint16_t)sizeof(pkt);
    frame[0] = SWARM_UART_SYNC0;
    frame[1] = SWARM_UART_SYNC1;
    frame[2] = SWARM_UART_TYPE_MAG_UNIFIED;
    frame[3] = (uint8_t)(len & 0xFFu);
    frame[4] = (uint8_t)((len >> 8) & 0xFFu);
    memcpy(&frame[5], &pkt, len);
    const uint16_t frame_crc = swarm_uart_frame_crc16(SWARM_UART_TYPE_MAG_UNIFIED,
                                                      (const uint8_t *)&pkt, len);
    frame[5 + len] = (uint8_t)(frame_crc & 0xFFu);
    frame[5 + len + 1] = (uint8_t)((frame_crc >> 8) & 0xFFu);
    uart_write_bytes(ONBOARD_UART_PORT, frame, (size_t)5u + len + 2u);

    StatsSnapshot snap;
    snap.freq_hz = t.freq_hz;
    snap.snr_x10 = pkt.snr_db_x10;
    snap.amp_x10 = pkt.amplitude_db_x10;
    snap.noise_x10 = pkt.noise_floor_db_x10;
    snap.confidence = t.confidence;
    snap.trend = t.trend;
    snap.flags = pkt.flags;
    snap.seq = pkt.seq;
    snap.rpm_hz_x10 = t.rpm_hz_x10;
    snap.timestamp_ms = t.timestamp_ms;
    taskENTER_CRITICAL(&g_stats_mux);
    g_stats = snap;
    taskEXIT_CRITICAL(&g_stats_mux);
}

/* -------------------------------------------------------------------------- */
/*  DSP task (Core 1)                                                          */
/* -------------------------------------------------------------------------- */

static void dspTask(void *arg) {
    (void)arg;
    static int16_t window[ONBOARD_FFT_SIZE];

    for (;;) {
        if (ringAvailable() < (uint32_t)ONBOARD_FFT_SIZE) {
            vTaskDelay(pdMS_TO_TICKS(2));
            continue;
        }
        const uint32_t tail = g_ring_tail.load(std::memory_order_relaxed);
        for (int i = 0; i < ONBOARD_FFT_SIZE; ++i) {
            window[i] = ringPeek(tail + (uint32_t)i);
        }
        ringConsume(ONBOARD_FFT_HOP);

        const uint32_t now_ms = (uint32_t)(esp_timer_get_time() / 1000);
        const OnboardRpmSnapshot rpm = onboardRpmSnapshot(now_ms);
        const OnboardDetection det = onboardAnalyze(window, ONBOARD_FFT_SIZE, rpm);
        const float threshold = g_snr_threshold.load(std::memory_order_relaxed);
        const OnboardTrackOutput out = onboardTrackerUpdate(det, threshold, now_ms);

        digitalWrite(ONBOARD_TARGET_LOCK_PIN, out.alert ? HIGH : LOW);
        digitalWrite(ONBOARD_STATUS_LED_PIN, out.alert ? HIGH : LOW);
        sendUnifiedPacket(out);
    }
}

/* -------------------------------------------------------------------------- */
/*  USB debug console                                                         */
/* -------------------------------------------------------------------------- */

static void printStats() {
    StatsSnapshot s;
    taskENTER_CRITICAL(&g_stats_mux);
    s = g_stats;
    taskEXIT_CRITICAL(&g_stats_mux);
    const char *tr = "UNKNOWN";
    if (s.trend == SWARM_MAG_DETECT_TREND_STABLE) tr = "STABLE";
    else if (s.trend == SWARM_MAG_DETECT_TREND_APPROACHING) tr = "APPROACHING";
    else if (s.trend == SWARM_MAG_DETECT_TREND_RECEDING) tr = "RECEDING";
    Serial.printf("[ONB] seq=%u ts=%lu freq=%u Hz snr=%.1f dB amp=%.1f dB noise=%.1f dB "
                  "conf=%u%% trend=%s flags=0x%02X rpm_hz=%.1f thr=%.1f dB overrun=%lu\n",
                  (unsigned)s.seq, (unsigned long)s.timestamp_ms,
                  (unsigned)s.freq_hz, s.snr_x10 / 10.0f, s.amp_x10 / 10.0f,
                  s.noise_x10 / 10.0f, (unsigned)s.confidence, tr,
                  (unsigned)s.flags, s.rpm_hz_x10 / 10.0f,
                  g_snr_threshold.load(std::memory_order_relaxed),
                  (unsigned long)g_ring_overruns.load(std::memory_order_relaxed));
}

static void handleCommand(char *line) {
    while (*line == ' ' || *line == '\t') ++line;
    if (*line == '\0') return;
    if (strcasecmp(line, "STAT") == 0) {
        printStats();
        return;
    }
    if (strncasecmp(line, "THR?", 4) == 0 || strcasecmp(line, "THR") == 0) {
        Serial.printf("THR=%.2f dB\n", g_snr_threshold.load(std::memory_order_relaxed));
        return;
    }
    if (strncasecmp(line, "THR ", 4) == 0) {
        char *end = nullptr;
        const float v = strtof(line + 4, &end);
        if (end != line + 4 && isfinite(v)) {
            const float c = (v < 3.0f) ? 3.0f : (v > 40.0f) ? 40.0f : v;
            g_snr_threshold.store(c, std::memory_order_relaxed);
            Serial.printf("THR=%.2f dB\n", c);
        } else {
            Serial.println("usage: THR <dB> (3..40)");
        }
        return;
    }
    if (strncasecmp(line, "RPM ", 4) == 0) {
        unsigned m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        const int n = sscanf(line + 4, "%u %u %u %u", &m0, &m1, &m2, &m3);
        if (n >= 1) {
            onboardRpmSetMotorRpm(0, m0);
            onboardRpmSetMotorRpm(1, m1);
            onboardRpmSetMotorRpm(2, m2);
            onboardRpmSetMotorRpm(3, m3);
            Serial.printf("RPM set: %u %u %u %u\n", m0, m1, m2, m3);
        } else {
            Serial.println("usage: RPM <rpm0> [rpm1 rpm2 rpm3]");
        }
        return;
    }
    if (strcasecmp(line, "RESETBASE") == 0) {
        onboardDspResetBaseline();
        Serial.println("self-noise baseline reset");
        return;
    }
    if (strcasecmp(line, "HELP") == 0) {
        Serial.println("commands: THR <dB> | THR? | STAT | RPM <r0> [r1 r2 r3] | RESETBASE | HELP");
        return;
    }
    Serial.println("unknown command; try HELP");
}

void setup() {
    Serial.begin(115200);
    delay(150);
    setCpuFrequencyMhz(240);
    disableRadios();

    pinMode(ONBOARD_TARGET_LOCK_PIN, OUTPUT);
    digitalWrite(ONBOARD_TARGET_LOCK_PIN, LOW);
    pinMode(ONBOARD_STATUS_LED_PIN, OUTPUT);
    digitalWrite(ONBOARD_STATUS_LED_PIN, LOW);

    Serial.println("[ONB] onboard gradiometric detector boot");
    onboardDspInit(ONBOARD_SAMPLE_RATE_HZ);
    onboardTrackerInit();
    onboardRpmInit();

    if (!initOutputUart()) Serial.println("[ONB] output UART init failed");
    onboardRpmStartParser();
    if (!initI2sAdc()) Serial.println("[ONB] I2S ADC init failed");

    xTaskCreatePinnedToCore(adcTask, "onb_adc", ONBOARD_ADC_TASK_STACK, nullptr,
                            ONBOARD_ADC_TASK_PRIO, nullptr, ONBOARD_ADC_TASK_CORE);
    xTaskCreatePinnedToCore(dspTask, "onb_dsp", ONBOARD_DSP_TASK_STACK, nullptr,
                            ONBOARD_DSP_TASK_PRIO, nullptr, ONBOARD_DSP_TASK_CORE);
    Serial.println("[ONB] tasks started (ADC core0, FFT/RPM-cancel core1)");
}

void loop() {
    static char line[96];
    static size_t line_len = 0;
    static uint32_t last_print = 0;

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

#if ONBOARD_DEBUG
    const uint32_t now = millis();
    if ((uint32_t)(now - last_print) >= 1000u) {
        last_print = now;
        printStats();
    }
#endif
    vTaskDelay(pdMS_TO_TICKS(5));
}
