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

#include "mag_config.h"
#include "mag_dsp.h"
#include "mag_tracker.h"
#include "protocol.h"

/* -------------------------------------------------------------------------- */
/*  Lock-free SPSC ring buffer between Core 0 (I2S ADC) and Core 1 (DSP)      */
/* -------------------------------------------------------------------------- */

static int16_t g_ring[MAG_RING_SIZE];
static std::atomic<uint32_t> g_ring_head{0};
static std::atomic<uint32_t> g_ring_tail{0};
static std::atomic<uint32_t> g_ring_overruns{0};

static inline void ringPush(int16_t sample) {
    const uint32_t head = g_ring_head.load(std::memory_order_relaxed);
    const uint32_t tail = g_ring_tail.load(std::memory_order_acquire);
    if ((uint32_t)(head - tail) >= (uint32_t)MAG_RING_SIZE) {
        g_ring_overruns.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_ring[head & (MAG_RING_SIZE - 1)] = sample;
    g_ring_head.store(head + 1u, std::memory_order_release);
}

static inline uint32_t ringAvailable() {
    const uint32_t head = g_ring_head.load(std::memory_order_acquire);
    const uint32_t tail = g_ring_tail.load(std::memory_order_relaxed);
    return (uint32_t)(head - tail);
}

static inline int16_t ringPeek(uint32_t absolute_index) {
    return g_ring[absolute_index & (MAG_RING_SIZE - 1)];
}

static inline void ringConsume(uint32_t count) {
    const uint32_t tail = g_ring_tail.load(std::memory_order_relaxed);
    g_ring_tail.store(tail + count, std::memory_order_release);
}

/* -------------------------------------------------------------------------- */
/*  Shared state                                                              */
/* -------------------------------------------------------------------------- */

static std::atomic<float> g_snr_threshold{MAG_SNR_THRESHOLD_DB};
static int g_decim = 1;
static int g_adc_slot = 0;
static float g_measured_word_rate = 0.0f;
static uint32_t g_word_parity = 0;
static uint16_t g_packet_seq = 0;

struct StatsSnapshot {
    bool valid = false;
    bool alert = false;
    uint16_t freq_hz = 0;
    int16_t snr_db_x10 = 0;
    int16_t amp_db_x10 = 0;
    int16_t noise_db_x10 = 0;
    uint8_t confidence = 0;
    uint8_t trend = SWARM_MAG_DETECT_TREND_UNKNOWN;
    uint8_t flags = 0;
    uint16_t seq = 0;
    uint32_t timestamp_ms = 0;
};
static StatsSnapshot g_stats;
static portMUX_TYPE g_stats_mux = portMUX_INITIALIZER_UNLOCKED;

static inline int16_t clampI16(float value, int16_t lo, int16_t hi) {
    if (value < (float)lo) return lo;
    if (value > (float)hi) return hi;
    return (int16_t)lroundf(value);
}

/* -------------------------------------------------------------------------- */
/*  Hardware init                                                             */
/* -------------------------------------------------------------------------- */

static bool initI2sAdc() {
    i2s_config_t cfg = {};
    cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX | I2S_MODE_ADC_BUILT_IN);
    cfg.sample_rate = (int)MAG_SAMPLE_RATE_HZ;
    cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
    cfg.channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT;
    cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
    cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
    cfg.dma_buf_count = MAG_I2S_DMA_BUF_COUNT;
    cfg.dma_buf_len = MAG_I2S_DMA_BUF_LEN;
    cfg.use_apll = false;
    cfg.tx_desc_auto_clear = false;
    cfg.fixed_mclk = 0;

    esp_err_t err = i2s_driver_install(MAG_I2S_PORT, &cfg, 0, nullptr);
    if (err != ESP_OK) {
        Serial.printf("[MAG] i2s_driver_install failed: %d\n", (int)err);
        return false;
    }
    err = i2s_set_adc_mode(ADC_UNIT_1, MAG_ADC_CHANNEL);
    if (err != ESP_OK) {
        Serial.printf("[MAG] i2s_set_adc_mode failed: %d\n", (int)err);
        return false;
    }
    err = adc1_config_width(ADC_WIDTH_BIT_12);
    if (err != ESP_OK) {
        Serial.printf("[MAG] adc1_config_width failed: %d\n", (int)err);
        return false;
    }
    err = adc1_config_channel_atten(MAG_ADC_CHANNEL, MAG_ADC_ATTEN);
    if (err != ESP_OK) {
        Serial.printf("[MAG] adc1_config_channel_atten failed: %d\n", (int)err);
        return false;
    }
    err = i2s_adc_enable(MAG_I2S_PORT);
    if (err != ESP_OK) {
        Serial.printf("[MAG] i2s_adc_enable failed: %d\n", (int)err);
        return false;
    }
    return true;
}

static bool initUart() {
    uart_config_t cfg = {};
    cfg.baud_rate = MAG_UART_BAUD;
    cfg.data_bits = UART_DATA_8_BITS;
    cfg.parity = UART_PARITY_DISABLE;
    cfg.stop_bits = UART_STOP_BITS_1;
    cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
#if defined(ESP_IDF_VERSION) && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
    cfg.source_clk = UART_SCLK_DEFAULT;
#else
    cfg.source_clk = UART_SCLK_APB;
#endif

    esp_err_t err = uart_driver_install(MAG_UART_PORT, MAG_UART_RX_BUF,
                                        MAG_UART_TX_BUF, 0, nullptr, 0);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        Serial.printf("[MAG] uart_driver_install failed: %d\n", (int)err);
        return false;
    }
    err = uart_param_config(MAG_UART_PORT, &cfg);
    if (err != ESP_OK) {
        Serial.printf("[MAG] uart_param_config failed: %d\n", (int)err);
        return false;
    }
    err = uart_set_pin(MAG_UART_PORT, MAG_UART_TX_PIN, MAG_UART_RX_PIN,
                       UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    if (err != ESP_OK) {
        Serial.printf("[MAG] uart_set_pin failed: %d\n", (int)err);
        return false;
    }
    return true;
}

static void disableRadios() {
    /* The application never starts Wi-Fi/BT; explicitly stop them in case a
     * bootloader/core left a controller state behind. */
    (void)esp_wifi_stop();
    (void)esp_bt_controller_disable();
}

/* -------------------------------------------------------------------------- */
/*  Sample acquisition (Core 0)                                               */
/* -------------------------------------------------------------------------- */

static bool calibrateAdcStream() {
    uint16_t raw[MAG_RAW_CHUNK_WORDS];
    double sum[2] = {0.0, 0.0};
    double sumsq[2] = {0.0, 0.0};
    uint64_t count[2] = {0, 0};
    uint64_t total_words = 0;
    uint32_t parity = g_word_parity;

    const int64_t t0 = esp_timer_get_time();
    while ((esp_timer_get_time() - t0) < 600000) {
        size_t bytes_read = 0;
        const esp_err_t err = i2s_read(MAG_I2S_PORT, raw, sizeof(raw),
                                       &bytes_read, pdMS_TO_TICKS(100));
        if (err != ESP_OK || bytes_read == 0) {
            continue;
        }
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
        Serial.println("[MAG] ADC rate calibration failed");
        return false;
    }
    g_measured_word_rate = (float)((double)total_words * 1000000.0 / (double)dt_us);

    /* The legacy I2S ADC stereo stream may deliver one or two 16-bit words per
     * conversion depending on core/driver path. Normalize to 16 kHz. */
    g_decim = (g_measured_word_rate > 22000.0f) ? 2 : 1;
    g_adc_slot = 0;
    if (g_decim == 2 && count[0] > 0 && count[1] > 0) {
        const double m0 = sum[0] / (double)count[0];
        const double m1 = sum[1] / (double)count[1];
        const double v0 = sumsq[0] / (double)count[0] - m0 * m0;
        const double v1 = sumsq[1] / (double)count[1] - m1 * m1;
        if (v1 > v0 * 1.5) {
            g_adc_slot = 1;
        }
    }
    Serial.printf("[MAG] ADC words/s=%.0f decim=%d slot=%d\n",
                  g_measured_word_rate, g_decim, g_adc_slot);
    return true;
}

static void adcTask(void *arg) {
    (void)arg;
    calibrateAdcStream();

    uint16_t raw[MAG_RAW_CHUNK_WORDS];
    uint32_t parity = g_word_parity;
    for (;;) {
        size_t bytes_read = 0;
        const esp_err_t err = i2s_read(MAG_I2S_PORT, raw, sizeof(raw),
                                       &bytes_read, pdMS_TO_TICKS(100));
        if (err != ESP_OK || bytes_read == 0) {
            vTaskDelay(1);
            continue;
        }
        const int words = (int)(bytes_read / sizeof(uint16_t));
        for (int i = 0; i < words; ++i) {
            const uint32_t current_slot = parity;
            parity ^= 1u;
            if (g_decim == 2 && current_slot != (uint32_t)g_adc_slot) {
                continue;
            }
            ringPush((int16_t)(raw[i] & 0x0FFFu));
        }
    }
}

/* -------------------------------------------------------------------------- */
/*  UART telemetry (Core 1)                                                    */
/* -------------------------------------------------------------------------- */

static void sendPacket(const MagTrackOutput &t) {
    MagDetectPacket pkt{};
    pkt.magic = SWARM_MAGIC_MAG_DETECT;
    pkt.version = SWARM_VERSION;
    pkt.flags = 0;
    if (t.alert) {
        pkt.flags |= SWARM_MAG_DETECT_FLAG_ALERT;
    }
    if (t.track_valid) {
        pkt.flags |= SWARM_MAG_DETECT_FLAG_TRACK_VALID;
    }
    if (t.harmonic) {
        pkt.flags |= SWARM_MAG_DETECT_FLAG_HARMONIC;
    }
    if (t.saturated) {
        pkt.flags |= SWARM_MAG_DETECT_FLAG_SATURATED;
    }
    pkt.trend = t.trend;
    pkt.confidence = t.confidence;
    pkt.seq = g_packet_seq++;
    pkt.timestamp_ms = t.timestamp_ms;
    pkt.peak_freq_hz = t.freq_hz;
    pkt.snr_db_x10 = clampI16(t.snr_db * 10.0f, -600, 1200);
    pkt.amplitude_db_x10 = clampI16(t.amp_db * 10.0f, -1200, 200);
    pkt.noise_floor_db_x10 = clampI16(t.noise_floor_db * 10.0f, -1500, 100);
    pkt.peak_raw = t.peak_raw;
    pkt.crc16 = swarm_crc16_prefix(&pkt, offsetof(MagDetectPacket, crc16));

    uint8_t frame[SWARM_UART_FRAME_MAX];
    const uint16_t len = (uint16_t)sizeof(pkt);
    frame[0] = SWARM_UART_SYNC0;
    frame[1] = SWARM_UART_SYNC1;
    frame[2] = SWARM_UART_TYPE_MAG_DETECT;
    frame[3] = (uint8_t)(len & 0xFFu);
    frame[4] = (uint8_t)((len >> 8) & 0xFFu);
    memcpy(&frame[5], &pkt, len);
    const uint16_t frame_crc = swarm_uart_frame_crc16(SWARM_UART_TYPE_MAG_DETECT,
                                                      (const uint8_t *)&pkt, len);
    frame[5 + len] = (uint8_t)(frame_crc & 0xFFu);
    frame[5 + len + 1] = (uint8_t)((frame_crc >> 8) & 0xFFu);
    uart_write_bytes(MAG_UART_PORT, frame, (size_t)5u + len + 2u);

    StatsSnapshot snap;
    snap.valid = t.track_valid || t.freq_hz > 0;
    snap.alert = t.alert;
    snap.freq_hz = t.freq_hz;
    snap.snr_db_x10 = clampI16(t.snr_db * 10.0f, -600, 1200);
    snap.amp_db_x10 = clampI16(t.amp_db * 10.0f, -1200, 200);
    snap.noise_db_x10 = clampI16(t.noise_floor_db * 10.0f, -1500, 100);
    snap.confidence = t.confidence;
    snap.trend = t.trend;
    snap.flags = pkt.flags;
    snap.seq = pkt.seq;
    snap.timestamp_ms = t.timestamp_ms;
    taskENTER_CRITICAL(&g_stats_mux);
    g_stats = snap;
    taskEXIT_CRITICAL(&g_stats_mux);
}

static void dspTask(void *arg) {
    (void)arg;
    static int16_t window[MAG_FFT_SIZE];

    for (;;) {
        if (ringAvailable() < (uint32_t)MAG_FFT_SIZE) {
            vTaskDelay(pdMS_TO_TICKS(4));
            continue;
        }
        const uint32_t tail = g_ring_tail.load(std::memory_order_relaxed);
        for (int i = 0; i < MAG_FFT_SIZE; ++i) {
            window[i] = ringPeek(tail + (uint32_t)i);
        }
        const MagDetection det = magAnalyzeWindow(window, MAG_FFT_SIZE);
        ringConsume(MAG_FFT_HOP);

        const float threshold = g_snr_threshold.load(std::memory_order_relaxed);
        const uint32_t timestamp_ms = (uint32_t)(esp_timer_get_time() / 1000);
        const MagTrackOutput out = magTrackerUpdate(det, threshold, timestamp_ms);

        digitalWrite(MAG_ALERT_PIN, out.alert ? HIGH : LOW);
        digitalWrite(MAG_STATUS_LED_PIN, out.alert ? HIGH : LOW);
        sendPacket(out);
    }
}

/* -------------------------------------------------------------------------- */
/*  Serial calibration console (USB UART0)                                    */
/* -------------------------------------------------------------------------- */

static void printStats() {
    StatsSnapshot s;
    taskENTER_CRITICAL(&g_stats_mux);
    s = g_stats;
    taskEXIT_CRITICAL(&g_stats_mux);
    const char *trend_str = "UNKNOWN";
    switch (s.trend) {
    case SWARM_MAG_DETECT_TREND_STABLE: trend_str = "STABLE"; break;
    case SWARM_MAG_DETECT_TREND_APPROACHING: trend_str = "APPROACHING"; break;
    case SWARM_MAG_DETECT_TREND_RECEDING: trend_str = "RECEDING"; break;
    default: break;
    }
    Serial.printf("[MAG] seq=%u ts=%lu freq=%u Hz snr=%.1f dB amp=%.1f dB noise=%.1f dB "
                  "conf=%u%% trend=%s flags=0x%02X thr=%.1f dB overrun=%lu\n",
                  (unsigned)s.seq, (unsigned long)s.timestamp_ms,
                  (unsigned)s.freq_hz, s.snr_db_x10 / 10.0f,
                  s.amp_db_x10 / 10.0f, s.noise_db_x10 / 10.0f,
                  (unsigned)s.confidence, trend_str, (unsigned)s.flags,
                  g_snr_threshold.load(std::memory_order_relaxed),
                  (unsigned long)g_ring_overruns.load(std::memory_order_relaxed));
}

static void handleCommand(char *line) {
    while (*line == ' ' || *line == '\t') {
        ++line;
    }
    if (*line == '\0') {
        return;
    }
    if (strncasecmp(line, "THR?", 4) == 0 || strcasecmp(line, "THR") == 0) {
        Serial.printf("THR=%.2f dB\n", g_snr_threshold.load(std::memory_order_relaxed));
        return;
    }
    if (strncasecmp(line, "THR ", 4) == 0) {
        char *end = nullptr;
        const float value = strtof(line + 4, &end);
        if (end != line + 4 && isfinite(value)) {
            const float clamped = (value < 3.0f) ? 3.0f : (value > 40.0f) ? 40.0f : value;
            g_snr_threshold.store(clamped, std::memory_order_relaxed);
            Serial.printf("THR=%.2f dB\n", clamped);
        } else {
            Serial.println("usage: THR <dB>  (3..40)");
        }
        return;
    }
    if (strcasecmp(line, "STAT") == 0) {
        printStats();
        return;
    }
    if (strcasecmp(line, "HELP") == 0) {
        Serial.println("commands: THR <dB> | THR? | STAT | HELP");
        return;
    }
    Serial.println("unknown command; try HELP");
}

/* -------------------------------------------------------------------------- */
/*  Arduino entry points                                                      */
/* -------------------------------------------------------------------------- */

void setup() {
    Serial.begin(115200);
    delay(150);
    setCpuFrequencyMhz(240);
    disableRadios();

    pinMode(MAG_ALERT_PIN, OUTPUT);
    digitalWrite(MAG_ALERT_PIN, LOW);
    pinMode(MAG_STATUS_LED_PIN, OUTPUT);
    digitalWrite(MAG_STATUS_LED_PIN, LOW);

    Serial.println("[MAG] inductive detector boot");
    magDspInit(MAG_SAMPLE_RATE_HZ);
    magTrackerInit();

    if (!initUart()) {
        Serial.println("[MAG] UART init failed");
    }
    if (!initI2sAdc()) {
        Serial.println("[MAG] I2S ADC init failed");
    }

    xTaskCreatePinnedToCore(adcTask, "mag_adc", MAG_ADC_TASK_STACK, nullptr,
                            MAG_ADC_TASK_PRIO, nullptr, MAG_ADC_TASK_CORE);
    xTaskCreatePinnedToCore(dspTask, "mag_dsp", MAG_DSP_TASK_STACK, nullptr,
                            MAG_DSP_TASK_PRIO, nullptr, MAG_DSP_TASK_CORE);
    Serial.println("[MAG] tasks started (ADC core0, DSP core1)");
}

void loop() {
    static char line[96];
    static size_t line_len = 0;
    static uint32_t last_print_ms = 0;

    while (Serial.available() > 0) {
        const int c = Serial.read();
        if (c < 0) {
            break;
        }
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

#if MAG_DEBUG
    const uint32_t now = millis();
    if ((uint32_t)(now - last_print_ms) >= 1000u) {
        last_print_ms = now;
        printStats();
    }
#endif
    vTaskDelay(pdMS_TO_TICKS(10));
}
