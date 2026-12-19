#include <Arduino.h>
#include <atomic>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <driver/i2s.h>
#include <driver/uart.h>
#include <esp_bt.h>
#include <esp_idf_version.h>
#include <esp_timer.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include "perimeter_config.h"
#include "perimeter_dsp.h"
#include "perimeter_tracker.h"
#include "protocol.h"

/* -------------------------------------------------------------------------- */
/*  Lock-free ring buffer: Core 0 (PCM1808) -> Core 1 (DSP)                   */
/* -------------------------------------------------------------------------- */

static int32_t g_ring[PERIMETER_RING_SIZE];
static std::atomic<uint32_t> g_ring_head{0};
static std::atomic<uint32_t> g_ring_tail{0};
static std::atomic<uint32_t> g_ring_overruns{0};

static inline void ringPush(int32_t sample) {
    const uint32_t head = g_ring_head.load(std::memory_order_relaxed);
    const uint32_t tail = g_ring_tail.load(std::memory_order_acquire);
    if ((uint32_t)(head - tail) >= (uint32_t)PERIMETER_RING_SIZE) {
        g_ring_overruns.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_ring[head & (PERIMETER_RING_SIZE - 1)] = sample;
    g_ring_head.store(head + 1u, std::memory_order_release);
}

static inline uint32_t ringAvailable() {
    const uint32_t head = g_ring_head.load(std::memory_order_acquire);
    const uint32_t tail = g_ring_tail.load(std::memory_order_relaxed);
    return (uint32_t)(head - tail);
}

static inline int32_t ringPeek(uint32_t index) {
    return g_ring[index & (PERIMETER_RING_SIZE - 1)];
}

static inline void ringConsume(uint32_t count) {
    const uint32_t tail = g_ring_tail.load(std::memory_order_relaxed);
    g_ring_tail.store(tail + count, std::memory_order_release);
}

/* -------------------------------------------------------------------------- */
/*  Shared state                                                              */
/* -------------------------------------------------------------------------- */

static std::atomic<float> g_snr_threshold{PERIMETER_SNR_THRESHOLD_DB};
static uint16_t g_packet_seq = 0;
static volatile uint32_t g_pps_isr_count = 0;

struct StatsSnapshot {
    uint16_t freq_hz = 0;
    int16_t snr_x10 = 0;
    int16_t amp_x10 = 0;
    int16_t noise_x10 = 0;
    uint8_t confidence = 0;
    uint8_t trend = SWARM_MAG_DETECT_TREND_UNKNOWN;
    uint8_t flags = 0;
    uint16_t seq = 0;
    uint32_t timestamp_ms = 0;
    uint16_t pps = 0;
};
static StatsSnapshot g_stats;
static portMUX_TYPE g_stats_mux = portMUX_INITIALIZER_UNLOCKED;

static inline int16_t clampI16(float v, int16_t lo, int16_t hi) {
    if (v < (float)lo) return lo;
    if (v > (float)hi) return hi;
    return (int16_t)lroundf(v);
}

static void IRAM_ATTR ppsIsr() {
    g_pps_isr_count++;
}

/* -------------------------------------------------------------------------- */
/*  Hardware init                                                             */
/* -------------------------------------------------------------------------- */

static bool initPcm1808() {
    i2s_config_t cfg = {};
    cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
    cfg.sample_rate = (int)PERIMETER_SAMPLE_RATE_HZ;
    cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT;
    cfg.channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT;
    cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
    cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
    cfg.dma_buf_count = PERIMETER_I2S_DMA_BUF_COUNT;
    cfg.dma_buf_len = PERIMETER_I2S_DMA_BUF_LEN;
    cfg.use_apll = false;
    cfg.tx_desc_auto_clear = false;
    cfg.fixed_mclk = 0;
    cfg.mclk_multiple = I2S_MCLK_MULTIPLE_256;

    esp_err_t err = i2s_driver_install(PERIMETER_I2S_PORT, &cfg, 0, nullptr);
    if (err != ESP_OK) {
        Serial.printf("[PERIM] i2s_driver_install failed: %d\n", (int)err);
        return false;
    }
    i2s_pin_config_t pins = {};
    pins.mck_io_num = PERIMETER_PCM_MCLK_PIN;
    pins.bck_io_num = PERIMETER_PCM_BCK_PIN;
    pins.ws_io_num = PERIMETER_PCM_LRCK_PIN;
    pins.data_out_num = I2S_PIN_NO_CHANGE;
    pins.data_in_num = PERIMETER_PCM_DOUT_PIN;
    err = i2s_set_pin(PERIMETER_I2S_PORT, &pins);
    if (err != ESP_OK) {
        Serial.printf("[PERIM] i2s_set_pin failed: %d\n", (int)err);
        return false;
    }
    return true;
}

static bool initRs485Uart() {
    uart_config_t cfg = {};
    cfg.baud_rate = PERIMETER_RS485_BAUD;
    cfg.data_bits = UART_DATA_8_BITS;
    cfg.parity = UART_PARITY_DISABLE;
    cfg.stop_bits = UART_STOP_BITS_1;
    cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
#if defined(ESP_IDF_VERSION) && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
    cfg.source_clk = UART_SCLK_DEFAULT;
#else
    cfg.source_clk = UART_SCLK_APB;
#endif

    esp_err_t err = uart_driver_install(PERIMETER_RS485_UART,
                                        PERIMETER_RS485_RX_BUF,
                                        PERIMETER_RS485_TX_BUF, 0, nullptr, 0);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        Serial.printf("[PERIM] uart_driver_install failed: %d\n", (int)err);
        return false;
    }
    err = uart_param_config(PERIMETER_RS485_UART, &cfg);
    if (err != ESP_OK) {
        Serial.printf("[PERIM] uart_param_config failed: %d\n", (int)err);
        return false;
    }
    err = uart_set_pin(PERIMETER_RS485_UART, PERIMETER_RS485_TX_PIN,
                       PERIMETER_RS485_RX_PIN, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    if (err != ESP_OK) {
        Serial.printf("[PERIM] uart_set_pin failed: %d\n", (int)err);
        return false;
    }
    pinMode(PERIMETER_RS485_DE_PIN, OUTPUT);
    digitalWrite(PERIMETER_RS485_DE_PIN, LOW);
    return true;
}

static void disableRadios() {
    (void)esp_wifi_stop();
    (void)esp_bt_controller_disable();
}

/* -------------------------------------------------------------------------- */
/*  PCM1808 acquisition (Core 0)                                               */
/* -------------------------------------------------------------------------- */

static void adcTask(void *arg) {
    (void)arg;
    static uint32_t raw[PERIMETER_RAW_FRAMES * 2u];
    for (;;) {
        size_t bytes_read = 0;
        const esp_err_t err = i2s_read(PERIMETER_I2S_PORT, raw, sizeof(raw),
                                       &bytes_read, pdMS_TO_TICKS(100));
        if (err != ESP_OK || bytes_read < 8) {
            vTaskDelay(1);
            continue;
        }
        const uint32_t frames = (uint32_t)(bytes_read / 8u); /* L + R, 32-bit each */
        for (uint32_t i = 0; i < frames; ++i) {
            /* PCM1808: 24-bit MSB-first, left-justified in a 32-bit I2S slot. */
            int32_t sample24 = (int32_t)raw[i * 2u] >> 8;
            if (sample24 > 8388607) sample24 = 8388607;
            if (sample24 < -8388608) sample24 = -8388608;
            ringPush(sample24);
        }
    }
}

/* -------------------------------------------------------------------------- */
/*  RS-485 unified packet TX (Core 1)                                           */
/* -------------------------------------------------------------------------- */

static void sendUnifiedPacket(const PerimeterTrackOutput &t, uint32_t timestamp_ms,
                              uint16_t pps_count, bool pps_sync) {
    MagUnifiedPacket pkt{};
    pkt.magic = SWARM_MAGIC_MAG_UNIFIED;
    pkt.version = SWARM_VERSION;
    pkt.source = SWARM_MAG_SOURCE_PERIMETER;
    pkt.node_id = (uint8_t)PERIMETER_NODE_ID;
    pkt.flags = SWARM_MAG_FLAG_DIFF_MODE;
    if (t.alert) pkt.flags |= SWARM_MAG_FLAG_ALERT;
    if (t.track_valid) pkt.flags |= SWARM_MAG_FLAG_TRACK_VALID;
    if (t.harmonic) pkt.flags |= SWARM_MAG_FLAG_HARMONIC;
    if (t.saturated) pkt.flags |= SWARM_MAG_FLAG_SATURATED;
    if (pps_sync) pkt.flags |= SWARM_MAG_FLAG_PPS_SYNC;
    pkt.trend = t.trend;
    pkt.confidence = t.confidence;
    pkt.axis_mask = 0x01u; /* large loop / gradiometer channel */
    pkt.seq = g_packet_seq++;
    pkt.timestamp_ms = timestamp_ms;
    pkt.peak_freq_hz = t.freq_hz;
    pkt.snr_db_x10 = clampI16(t.snr_db * 10.0f, -600, 1200);
    pkt.amplitude_db_x10 = clampI16(t.amp_db * 10.0f, -1500, 100);
    pkt.noise_floor_db_x10 = clampI16(t.noise_floor_db * 10.0f, -1800, 50);
    pkt.bearing_deg_x10 = -1;
    pkt.peak_raw = t.peak_raw;
    pkt.rpm_hz_x10 = 0;
    pkt.clock_pps = pps_count;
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

    digitalWrite(PERIMETER_RS485_DE_PIN, HIGH);
    uart_write_bytes(PERIMETER_RS485_UART, frame, (size_t)5u + len + 2u);
    uart_wait_tx_done(PERIMETER_RS485_UART, pdMS_TO_TICKS(20));
    delayMicroseconds(80);
    digitalWrite(PERIMETER_RS485_DE_PIN, LOW);

    StatsSnapshot snap;
    snap.freq_hz = t.freq_hz;
    snap.snr_x10 = pkt.snr_db_x10;
    snap.amp_x10 = pkt.amplitude_db_x10;
    snap.noise_x10 = pkt.noise_floor_db_x10;
    snap.confidence = t.confidence;
    snap.trend = t.trend;
    snap.flags = pkt.flags;
    snap.seq = pkt.seq;
    snap.timestamp_ms = timestamp_ms;
    snap.pps = pps_count;
    taskENTER_CRITICAL(&g_stats_mux);
    g_stats = snap;
    taskEXIT_CRITICAL(&g_stats_mux);
}

/* -------------------------------------------------------------------------- */
/*  DSP task (Core 1)                                                          */
/* -------------------------------------------------------------------------- */

static void dspTask(void *arg) {
    (void)arg;
    static int32_t window[PERIMETER_FFT_SIZE];
    uint32_t last_pps_isr = 0;
    uint32_t last_pps_ms = 0;
    bool pps_seen = false;

    for (;;) {
        if (ringAvailable() < (uint32_t)PERIMETER_FFT_SIZE) {
            vTaskDelay(pdMS_TO_TICKS(4));
            continue;
        }
        const uint32_t tail = g_ring_tail.load(std::memory_order_relaxed);
        for (int i = 0; i < PERIMETER_FFT_SIZE; ++i) {
            window[i] = ringPeek(tail + (uint32_t)i);
        }
        /* Free the hop immediately: ring holds exactly FFT_SIZE samples. */
        ringConsume(PERIMETER_FFT_HOP);
        const PerimeterDetection det = perimeterAnalyze(window, PERIMETER_FFT_SIZE);

        const uint32_t now_ms = (uint32_t)(esp_timer_get_time() / 1000);
        const uint32_t pps_count = g_pps_isr_count;
        if (pps_count != last_pps_isr) {
            last_pps_isr = pps_count;
            last_pps_ms = now_ms;
            pps_seen = true;
        }
        const bool pps_sync = pps_seen && ((uint32_t)(now_ms - last_pps_ms) <= 2500u);

        const float threshold = g_snr_threshold.load(std::memory_order_relaxed);
        const PerimeterTrackOutput out = perimeterTrackerUpdate(det, threshold, now_ms);

        digitalWrite(PERIMETER_ALERT_PIN, out.alert ? HIGH : LOW);
        digitalWrite(PERIMETER_STATUS_LED_PIN, out.alert ? HIGH : LOW);
        sendUnifiedPacket(out, now_ms, (uint16_t)(pps_count & 0xFFFFu), pps_sync);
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
    Serial.printf("[PERIM] node=%d seq=%u ts=%lu pps=%u freq=%u Hz snr=%.1f dB amp=%.1f dB "
                  "noise=%.1f dB conf=%u%% trend=%s flags=0x%02X thr=%.1f dB overrun=%lu\n",
                  PERIMETER_NODE_ID, (unsigned)s.seq, (unsigned long)s.timestamp_ms,
                  (unsigned)s.pps, (unsigned)s.freq_hz, s.snr_x10 / 10.0f,
                  s.amp_x10 / 10.0f, s.noise_x10 / 10.0f, (unsigned)s.confidence,
                  tr, (unsigned)s.flags,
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
    if (strcasecmp(line, "RESETAVG") == 0) {
        perimeterDspResetAverage();
        Serial.println("spectrum accumulator reset");
        return;
    }
    if (strcasecmp(line, "HELP") == 0) {
        Serial.println("commands: THR <dB> | THR? | STAT | RESETAVG | HELP");
        return;
    }
    Serial.println("unknown command; try HELP");
}

void setup() {
    Serial.begin(115200);
    delay(150);
    setCpuFrequencyMhz(240);
    disableRadios();

    pinMode(PERIMETER_ALERT_PIN, OUTPUT);
    digitalWrite(PERIMETER_ALERT_PIN, LOW);
    pinMode(PERIMETER_STATUS_LED_PIN, OUTPUT);
    digitalWrite(PERIMETER_STATUS_LED_PIN, LOW);
    pinMode(PERIMETER_PPS_PIN, INPUT_PULLDOWN);
    attachInterrupt(digitalPinToInterrupt(PERIMETER_PPS_PIN), ppsIsr, RISING);

    Serial.printf("[PERIM] stationary inductive detector boot node=%d\n", PERIMETER_NODE_ID);
    perimeterDspInit(PERIMETER_SAMPLE_RATE_HZ, 8388608.0f);
    perimeterTrackerInit();

    if (!initRs485Uart()) Serial.println("[PERIM] RS-485 UART init failed");
    if (!initPcm1808()) Serial.println("[PERIM] PCM1808 I2S init failed");

    xTaskCreatePinnedToCore(adcTask, "perim_adc", PERIMETER_ADC_TASK_STACK, nullptr,
                            PERIMETER_ADC_TASK_PRIO, nullptr, PERIMETER_ADC_TASK_CORE);
    xTaskCreatePinnedToCore(dspTask, "perim_dsp", PERIMETER_DSP_TASK_STACK, nullptr,
                            PERIMETER_DSP_TASK_PRIO, nullptr, PERIMETER_DSP_TASK_CORE);
    Serial.println("[PERIM] tasks started (PCM1808 core0, FFT/CFAR core1)");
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

#if PERIMETER_DEBUG
    const uint32_t now = millis();
    if ((uint32_t)(now - last_print) >= 1500u) {
        last_print = now;
        printStats();
    }
#endif
    vTaskDelay(pdMS_TO_TICKS(10));
}
