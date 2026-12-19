#include <Arduino.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include "iwr6843_cfg.h"
#include "iwr6843_tlv.h"
#include "protocol.h"
#include "radar_v2_config.h"
#include "rs485_link.h"
#include "target_processor.h"

/* -------------------------------------------------------------------------- */
/*  Globals                                                                   */
/* -------------------------------------------------------------------------- */

static Iwr6843Parser g_parser;
static VitalTracker g_vital;
static TargetProcessor g_processor;
static Rs485Link g_link;

static uint16_t g_track_seq = 0;
static uint16_t g_status_seq = 0;
static uint32_t g_last_status_ms = 0;
static uint32_t g_last_track_ms = 0;
static uint32_t g_last_frame_ms = 0;
static uint32_t g_radar_frames = 0;
static uint32_t g_last_points = 0;
static uint32_t g_last_tracks = 0;
static uint32_t g_last_targets = 0;
static volatile bool g_alert = false;
static volatile bool g_cfg_ok = false;

static inline int32_t clampI32(float v, int32_t lo, int32_t hi) {
    if (!isfinite(v)) return 0;
    if (v < (float)lo) return lo;
    if (v > (float)hi) return hi;
    return (int32_t)lroundf(v);
}

static inline int16_t clampI16(float v, int16_t lo, int16_t hi) {
    if (!isfinite(v)) return 0;
    if (v < (float)lo) return lo;
    if (v > (float)hi) return hi;
    return (int16_t)lroundf(v);
}

/* -------------------------------------------------------------------------- */
/*  TI CLI config upload (Config UART, 115200)                                */
/* -------------------------------------------------------------------------- */

static void drainCli() {
    while (Serial1.available() > 0) (void)Serial1.read();
}

enum class CliResult : uint8_t { Ok, Error, Timeout };

static CliResult waitCliDone(uint32_t timeout_ms, String *response = nullptr) {
    String resp;
    resp.reserve(192);
    const uint32_t start = millis();
    while ((uint32_t)(millis() - start) < timeout_ms) {
        while (Serial1.available() > 0) {
            const char c = (char)Serial1.read();
            resp += c;
            if (resp.indexOf("not recognized") >= 0 || resp.indexOf("Error") >= 0 ||
                resp.indexOf("error") >= 0) {
                if (response) *response = resp;
                return CliResult::Error;
            }
            if (resp.indexOf("Done") >= 0) {
                if (response) *response = resp;
                return CliResult::Ok;
            }
        }
        vTaskDelay(pdMS_TO_TICKS(1));
    }
    if (response) *response = resp;
    return CliResult::Timeout;
}

static bool sendCfgLine(const char *line, bool lenient) {
    Serial1.print(line);
    Serial1.print("\r\n");
    String resp;
    const CliResult r = waitCliDone(RADAR_V2_CFG_LINE_TIMEOUT_MS, &resp);
    if (r == CliResult::Ok) return true;
    if (lenient) return true;
    Serial.printf("[RADAR2] cfg failed: '%s' -> %s\n", line, resp.c_str());
    return false;
}

static bool uploadConfig() {
    const char *cfg = iwr6843SelectedCfg();
    for (int attempt = 1; attempt <= RADAR_V2_CFG_RETRIES; ++attempt) {
        drainCli();
        Serial.printf("[RADAR2] uploading cfg variant=%d attempt %d\n",
                      (int)RADAR_V2_CFG_VARIANT, attempt);

        char line[192];
        size_t pos = 0;
        bool ok = true;
        int line_no = 0;
        while (cfg[pos] != '\0' && ok) {
            size_t n = 0;
            while (cfg[pos] != '\0' && cfg[pos] != '\n' && cfg[pos] != '\r') {
                if (n + 1 < sizeof(line)) line[n++] = cfg[pos];
                ++pos;
            }
            while (cfg[pos] == '\r' || cfg[pos] == '\n') ++pos;
            line[n] = '\0';
            line_no++;

            char *p = line;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '\0' || *p == '%') continue;

            const bool lenient = (strncasecmp(p, "sensorStop", 10) == 0) ||
                                 (strncasecmp(p, "flushCfg", 8) == 0);
            if (!sendCfgLine(p, lenient)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            Serial.printf("[RADAR2] cfg uploaded (%d lines)\n", line_no);
            return true;
        }
        vTaskDelay(pdMS_TO_TICKS(500));
    }
    Serial.println("[RADAR2] cfg upload failed");
    return false;
}

/* -------------------------------------------------------------------------- */
/*  RS-485 packet builders                                                    */
/* -------------------------------------------------------------------------- */

static void sendTrackPacket(const ProcessedTarget &t, const VitalSummary &vital,
                            uint32_t now_ms) {
    RadarTrackPacket pkt{};
    pkt.magic = SWARM_MAGIC_RADAR_TRACK;
    pkt.version = SWARM_VERSION;
    pkt.source = SWARM_RADAR_SOURCE_IWR6843;
    pkt.node_id = (uint8_t)RADAR_V2_NODE_ID;
    pkt.flags = t.flags | SWARM_RADAR_TRACK_FLAG_VALID;
    pkt.target_class = t.class_id;
    pkt.target_id = (uint8_t)(t.id & 0xFFu);
    pkt.reserved0 = (uint8_t)((t.id >> 8) & 0xFFu);
    pkt.confidence = t.confidence;
    pkt.seq = g_track_seq++;
    pkt.timestamp_ms = now_ms;
    pkt.range_mm = (uint32_t)clampI32(t.range_m * 1000.0f, 0, INT32_MAX);
    pkt.azimuth_mdeg = clampI32(t.azimuth_deg * 1000.0f, -180000, 180000);
    pkt.elevation_mdeg = clampI32(t.elevation_deg * 1000.0f, -90000, 90000);
    pkt.velocity_mm_s = clampI32(t.velocity_mps * 1000.0f, -1000000, 1000000);
    pkt.snr_db_x10 = clampI16(t.snr_db * 10.0f, -600, 1200);
    pkt.rcs_dbsm_x10 = INT16_MIN;
    pkt.zone_mask = (uint16_t)(t.point_count > 65535u ? 65535u : t.point_count);

    if (t.class_id == SWARM_RADAR_CLASS_HUMAN && vital.valid) {
        pkt.extra_x10 = clampI32(vital.breath_bpm * 10.0f, 0, 100000);
        pkt.extra_y_x10 = clampI32(vital.heart_bpm * 10.0f, 0, 100000);
        pkt.flags |= SWARM_RADAR_TRACK_FLAG_VITAL;
    } else if (t.class_id == SWARM_RADAR_CLASS_UAV) {
        pkt.extra_x10 = clampI32(t.doppler_spread_mps * 1000.0f, 0, 1000000);
        pkt.extra_y_x10 = 0;
        pkt.flags |= SWARM_RADAR_TRACK_FLAG_UAV | SWARM_RADAR_TRACK_FLAG_MICRO_DOPPLER |
                     SWARM_RADAR_TRACK_FLAG_ALERT;
    }
    pkt.crc16 = swarm_crc16_prefix(&pkt, offsetof(RadarTrackPacket, crc16));
    g_link.sendTrack(pkt);
}

static void sendStatusPacket(const VitalSummary &vital, size_t target_count,
                             bool any_uav, uint32_t now_ms) {
    RadarStatusPacket pkt{};
    pkt.magic = SWARM_MAGIC_RADAR_STATUS;
    pkt.version = SWARM_VERSION;
    pkt.source = SWARM_RADAR_SOURCE_IWR6843;
    pkt.node_id = (uint8_t)RADAR_V2_NODE_ID;
    if (any_uav) pkt.state = SWARM_RADAR_STATE_TRACK;
    else if (vital.valid) pkt.state = SWARM_RADAR_STATE_LOCK;
    else if (target_count > 0) pkt.state = SWARM_RADAR_STATE_SCAN;
    else pkt.state = SWARM_RADAR_STATE_IDLE;
    pkt.flags = 0;
    if ((uint32_t)(now_ms - g_last_frame_ms) < 1500u && g_radar_frames > 0) {
        pkt.flags |= SWARM_RADAR_STATUS_FLAG_RADAR_OK;
    }
    if (vital.valid) pkt.flags |= SWARM_RADAR_STATUS_FLAG_VITAL_VALID;
    if (any_uav) pkt.flags |= SWARM_RADAR_STATUS_FLAG_UAV_ALERT;
    if (g_parser.overflowCount() > 0) pkt.flags |= SWARM_RADAR_STATUS_FLAG_OVERFLOW;
    pkt.target_count = (uint8_t)(target_count > 255 ? 255 : target_count);
    pkt.seq = g_status_seq++;
    pkt.timestamp_ms = now_ms;
    pkt.pan_mdeg = 0;
    pkt.tilt_mdeg = 0;
    pkt.breath_bpm_x10 = (uint16_t)clampI32(vital.breath_bpm * 10.0f, 0, 65535);
    pkt.heart_bpm_x10 = (uint16_t)clampI32(vital.heart_bpm * 10.0f, 0, 65535);
    pkt.vital_confidence = vital.confidence;
    pkt.noise_floor_db_x10 = 0;
    pkt.temperature_c_x10 = 0;
    pkt.uptime_ms = now_ms;
    pkt.crc16 = swarm_crc16_prefix(&pkt, offsetof(RadarStatusPacket, crc16));
    g_link.sendStatus(pkt);
}

/* -------------------------------------------------------------------------- */
/*  Frame callback (runs in the data task)                                    */
/* -------------------------------------------------------------------------- */

static void onRadarFrame(const RadarFrame &frame, void *ctx) {
    (void)ctx;
    const uint32_t now = millis();

    g_radar_frames++;
    g_last_frame_ms = now;
    g_last_points = frame.point_count;
    g_last_tracks = frame.track_count;

    g_vital.update(frame, now);
    const VitalSummary vs = g_vital.summary();
    g_processor.update(frame, now, vs);
    const size_t n = g_processor.targetCount();
    const ProcessedTarget *targets = g_processor.targets();
    g_last_targets = n;

    bool any_uav = false;
    for (size_t i = 0; i < n; ++i) {
        if (targets[i].class_id == SWARM_RADAR_CLASS_UAV) any_uav = true;
    }

    if (n > 0 && (uint32_t)(now - g_last_track_ms) >= RADAR_V2_TRACK_PERIOD_MS) {
        g_last_track_ms = now;
        for (size_t i = 0; i < n; ++i) {
            sendTrackPacket(targets[i], vs, now);
        }
    }

    if ((uint32_t)(now - g_last_status_ms) >= RADAR_V2_STATUS_PERIOD_MS) {
        g_last_status_ms = now;
        sendStatusPacket(vs, n, any_uav, now);
    }

    const bool alert = any_uav || (vs.valid && n > 0);
    g_alert = alert;
    digitalWrite(RADAR_V2_ALERT_PIN, alert ? HIGH : LOW);
    digitalWrite(RADAR_V2_STATUS_LED_PIN, alert ? HIGH : LOW);
}

/* -------------------------------------------------------------------------- */
/*  Data task (Core 1)                                                        */
/* -------------------------------------------------------------------------- */

static void dataTask(void *arg) {
    (void)arg;
    uint8_t chunk[512];
    for (;;) {
        const int avail = Serial2.available();
        if (avail > 0) {
            size_t want = (size_t)avail;
            if (want > sizeof(chunk)) want = sizeof(chunk);
            const size_t n = Serial2.readBytes(chunk, want);
            if (n > 0) g_parser.feed(chunk, n);
        } else {
            vTaskDelay(pdMS_TO_TICKS(RADAR_V2_DATA_PERIOD_MS));
        }
    }
}

/* -------------------------------------------------------------------------- */
/*  USB debug console (native USB CDC)                                        */
/* -------------------------------------------------------------------------- */

static void printStats() {
    const VitalSummary &v = g_vital.summary();
    const uint32_t now = millis();
    const bool fresh = (uint32_t)(now - g_last_frame_ms) < 1500u;
    Serial.printf("[RADAR2] node=%d cfg=%d frames=%lu fresh=%d err=%lu ovf=%lu resync=%lu "
                  "pts=%lu trk=%lu tgt=%lu vital=%d br=%.1f hr=%.1f vconf=%u alert=%d "
                  "rs485=%lu/%lu pan=%.1f tilt=%.1f\n",
                  RADAR_V2_NODE_ID, g_cfg_ok ? 1 : 0, (unsigned long)g_radar_frames,
                  fresh ? 1 : 0, (unsigned long)g_parser.parseErrors(),
                  (unsigned long)g_parser.overflowCount(),
                  (unsigned long)g_parser.resyncCount(),
                  (unsigned long)g_last_points, (unsigned long)g_last_tracks,
                  (unsigned long)g_last_targets, v.valid ? 1 : 0, v.breath_bpm,
                  v.heart_bpm, v.confidence, g_alert ? 1 : 0,
                  (unsigned long)g_link.tx_count(), (unsigned long)g_link.tx_errors(),
                  0.0f, 0.0f);
}

static void handleCommand(char *line) {
    while (*line == ' ' || *line == '\t') ++line;
    if (*line == '\0') return;
    if (strcasecmp(line, "STAT") == 0) {
        printStats();
        return;
    }
    if (strcasecmp(line, "RECFG") == 0) {
        Serial.println("re-sending radar configuration...");
        g_cfg_ok = uploadConfig();
        return;
    }
    if (strcasecmp(line, "HELP") == 0) {
        Serial.println("commands: STAT | RECFG | HELP");
        return;
    }
    Serial.println("unknown command; try HELP");
}

void setup() {
    Serial.begin(115200);
    delay(200);
    pinMode(RADAR_V2_ALERT_PIN, OUTPUT);
    digitalWrite(RADAR_V2_ALERT_PIN, LOW);
    pinMode(RADAR_V2_STATUS_LED_PIN, OUTPUT);
    digitalWrite(RADAR_V2_STATUS_LED_PIN, LOW);

    Serial.printf("[RADAR2] node=%d TI IWR6843ISK host, cfg variant=%d\n",
                  RADAR_V2_NODE_ID, (int)RADAR_V2_CFG_VARIANT);

    Serial2.setRxBufferSize(RADAR_V2_DATA_RX_BUF);
    Serial2.begin(RADAR_V2_DATA_BAUD, SERIAL_8N1, RADAR_V2_DATA_RX_PIN, RADAR_V2_DATA_TX_PIN);
    Serial1.begin(RADAR_V2_CFG_BAUD, SERIAL_8N1, RADAR_V2_CFG_RX_PIN, RADAR_V2_CFG_TX_PIN);

    if (!g_link.begin()) Serial.println("[RADAR2] RS-485 UART init failed");

    g_parser.setCallback(onRadarFrame, nullptr);
    g_parser.reset();
    g_vital.reset();
    g_processor.begin();

    Serial.printf("[RADAR2] waiting %u ms for IWR6843 boot...\n",
                  (unsigned)RADAR_V2_RADAR_BOOT_MS);
    vTaskDelay(pdMS_TO_TICKS(RADAR_V2_RADAR_BOOT_MS));
    g_cfg_ok = uploadConfig();

    xTaskCreatePinnedToCore(dataTask, "radar2_data", RADAR_V2_DATA_TASK_STACK, nullptr,
                            RADAR_V2_DATA_TASK_PRIO, nullptr, RADAR_V2_DATA_TASK_CORE);
    Serial.println("[RADAR2] data task started");
}

void loop() {
    static char line[128];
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

#if RADAR_V2_DEBUG
    static uint32_t last_print = 0;
    const uint32_t now = millis();
    if ((uint32_t)(now - last_print) >= 2000u) {
        last_print = now;
        printStats();
    }
#endif
    vTaskDelay(pdMS_TO_TICKS(20));
}
