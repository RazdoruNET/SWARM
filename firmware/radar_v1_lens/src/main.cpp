#include <Arduino.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <esp_bt.h>
#include <esp_timer.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include "protocol.h"
#include "radar_v1_config.h"
#include "radar_uart_parser.h"
#include "rs485_link.h"
#include "scanner.h"
#include "vital_filter.h"

/* -------------------------------------------------------------------------- */
/*  Globals                                                                   */
/* -------------------------------------------------------------------------- */

static RadarUartParser g_parser(Serial1);
static PanTilt g_panTilt;
static SectorScanner g_scanner(g_panTilt);
static VitalFilter g_vital;
static Rs485Link g_link;

static portMUX_TYPE g_sample_mux = portMUX_INITIALIZER_UNLOCKED;
static RadarSample g_sample_snapshot;

static uint16_t g_status_seq = 0;
static uint16_t g_track_seq = 0;

static volatile uint32_t g_rs485_ok = 0;
static volatile uint32_t g_rs485_err = 0;
static volatile uint8_t g_last_state = SWARM_RADAR_STATE_IDLE;
static volatile float g_last_pan = 0.0f;
static volatile float g_last_tilt = 0.0f;
static volatile float g_last_breath = 0.0f;
static volatile float g_last_heart = 0.0f;
static volatile uint8_t g_last_conf = 0;
static volatile bool g_last_wind = false;
static volatile uint32_t g_frames = 0;
static volatile uint32_t g_phase_samples = 0;

struct DebugSnapshot {
    RadarSource source = RadarSource::Unknown;
    bool presence = false;
    bool motion = false;
    bool has_breath = false;
    bool has_heart = false;
    float breath_bpm = 0.0f;
    float heart_bpm = 0.0f;
    float distance_m = 0.0f;
    uint32_t frames = 0;
    uint32_t errors = 0;
    uint32_t phase_count = 0;
};
static DebugSnapshot g_debug;
static portMUX_TYPE g_debug_mux = portMUX_INITIALIZER_UNLOCKED;

static inline int16_t clampI16(float v, int16_t lo, int16_t hi) {
    if (!isfinite(v)) return 0;
    if (v < (float)lo) return lo;
    if (v > (float)hi) return hi;
    return (int16_t)lroundf(v);
}

static inline int32_t clampI32(float v, int32_t lo, int32_t hi) {
    if (!isfinite(v)) return 0;
    if (v < (float)lo) return lo;
    if (v > (float)hi) return hi;
    return (int32_t)lroundf(v);
}

static uint8_t radarSourceCode(RadarSource src) {
    switch (src) {
    case RadarSource::Mr60bha1: return SWARM_RADAR_SOURCE_MR60BHA1;
    case RadarSource::Ld6002:
    default: return SWARM_RADAR_SOURCE_LD6002_LENS;
    }
}

static void disableRadios() {
    (void)esp_wifi_stop();
    (void)esp_bt_controller_disable();
}

static void configureRadarUart(uint32_t baud) {
    Serial1.end();
    Serial1.setRxBufferSize(4096);
    Serial1.begin(baud, SERIAL_8N1, RADAR_V1_UART_RX_PIN, RADAR_V1_UART_TX_PIN);
    g_parser.reset();
    Serial.printf("[RADAR1] UART1 %lu baud RX=%d TX=%d\n", (unsigned long)baud,
                  RADAR_V1_UART_RX_PIN, RADAR_V1_UART_TX_PIN);
}

/* -------------------------------------------------------------------------- */
/*  Radar UART task (Core 0)                                                  */
/* -------------------------------------------------------------------------- */

static void radarTask(void *arg) {
    (void)arg;
    uint32_t last_baud_check = millis();
    uint32_t last_frames = 0;
    bool alt_baud = false;

    for (;;) {
        const uint32_t now = millis();
        g_parser.update(now);
        const RadarSample &s = g_parser.sample();

        taskENTER_CRITICAL(&g_sample_mux);
        g_sample_snapshot = s;
        taskEXIT_CRITICAL(&g_sample_mux);

        /* Auto-baud: LD6002 defaults to 1382400, MR60BHA1 to 115200. */
        if ((uint32_t)(now - last_baud_check) >= RADAR_V1_BAUD_RETRY_MS) {
            last_baud_check = now;
            if (s.frame_count == last_frames) {
                alt_baud = !alt_baud;
                configureRadarUart(alt_baud ? RADAR_V1_RADAR_BAUD_ALT
                                            : RADAR_V1_RADAR_BAUD);
            }
            last_frames = s.frame_count;
        }
        vTaskDelay(pdMS_TO_TICKS(2));
    }
}

/* -------------------------------------------------------------------------- */
/*  Stepper tick task (Core 0)                                                */
/* -------------------------------------------------------------------------- */

#if RADAR_V1_SCANNER_TYPE == 1
static void stepperTask(void *arg) {
    (void)arg;
    for (;;) {
        g_panTilt.update();
        vTaskDelay(pdMS_TO_TICKS(1));
    }
}
#endif

/* -------------------------------------------------------------------------- */
/*  RS-485 output helpers                                                     */
/* -------------------------------------------------------------------------- */

static void sendStatus(uint32_t now_ms, const RadarSample &s, const ScanOutput &out,
                       const VitalResult &vr) {
    RadarStatusPacket pkt{};
    pkt.magic = SWARM_MAGIC_RADAR_STATUS;
    pkt.version = SWARM_VERSION;
    pkt.source = radarSourceCode(s.source);
    pkt.node_id = (uint8_t)RADAR_V1_NODE_ID;
    pkt.state = out.radar_state;
    pkt.flags = SWARM_RADAR_STATUS_FLAG_SCANNER_READY;
    if ((uint32_t)(now_ms - s.last_frame_ms) < 1500u && s.frame_count > 0) {
        pkt.flags |= SWARM_RADAR_STATUS_FLAG_RADAR_OK;
    }
    if (out.target_vital) pkt.flags |= SWARM_RADAR_STATUS_FLAG_VITAL_VALID;
    if (out.target_is_uav) pkt.flags |= SWARM_RADAR_STATUS_FLAG_UAV_ALERT;
    if (vr.wind_reject) pkt.flags |= SWARM_RADAR_STATUS_FLAG_WIND_REJECT;
    pkt.target_count = out.target_count;
    pkt.seq = g_status_seq++;
    pkt.timestamp_ms = now_ms;
    pkt.pan_mdeg = clampI32(out.pan_deg * 1000.0f, -180000, 180000);
    pkt.tilt_mdeg = clampI32(out.tilt_deg * 1000.0f, -90000, 90000);
    pkt.breath_bpm_x10 = (uint16_t)clampI32(out.breath_bpm * 10.0f, 0, 65535);
    pkt.heart_bpm_x10 = (uint16_t)clampI32(out.heart_bpm * 10.0f, 0, 65535);
    pkt.vital_confidence = out.confidence;
    pkt.noise_floor_db_x10 = 0;
    pkt.temperature_c_x10 = 0;
    pkt.uptime_ms = now_ms;
    pkt.crc16 = swarm_crc16_prefix(&pkt, offsetof(RadarStatusPacket, crc16));
    if (g_link.sendStatus(pkt)) g_rs485_ok++;
    else g_rs485_err++;
}

static void sendTrack(uint32_t now_ms, const RadarSample &s, const ScanOutput &out,
                      int32_t radial_velocity_mm_s) {
    RadarTrackPacket pkt{};
    pkt.magic = SWARM_MAGIC_RADAR_TRACK;
    pkt.version = SWARM_VERSION;
    pkt.source = radarSourceCode(s.source);
    pkt.node_id = (uint8_t)RADAR_V1_NODE_ID;
    pkt.target_id = 0;
    pkt.reserved0 = 0;
    pkt.confidence = out.confidence;
    pkt.seq = g_track_seq++;
    pkt.timestamp_ms = now_ms;
    pkt.range_mm = (uint32_t)clampI32(out.distance_m * 1000.0f, 0, INT32_MAX);
    pkt.azimuth_mdeg = clampI32(out.pan_deg * 1000.0f, -180000, 180000);
    pkt.elevation_mdeg = clampI32(out.tilt_deg * 1000.0f, -90000, 90000);
    pkt.velocity_mm_s = clampI32((float)radial_velocity_mm_s, -1000000, 1000000);
    pkt.snr_db_x10 = 0;
    pkt.rcs_dbsm_x10 = INT16_MIN;
    pkt.zone_mask = 0;

    if (out.target_vital) {
        pkt.flags = SWARM_RADAR_TRACK_FLAG_VALID | SWARM_RADAR_TRACK_FLAG_HUMAN |
                    SWARM_RADAR_TRACK_FLAG_VITAL | SWARM_RADAR_TRACK_FLAG_SCANNER |
                    SWARM_RADAR_TRACK_FLAG_LOCKED | SWARM_RADAR_TRACK_FLAG_ALERT;
        pkt.target_class = SWARM_RADAR_CLASS_HUMAN;
        pkt.extra_x10 = clampI32(out.breath_bpm * 10.0f, 0, 100000);
        pkt.extra_y_x10 = clampI32(out.heart_bpm * 10.0f, 0, 100000);
    } else {
        pkt.flags = SWARM_RADAR_TRACK_FLAG_VALID | SWARM_RADAR_TRACK_FLAG_UAV |
                    SWARM_RADAR_TRACK_FLAG_MICRO_DOPPLER |
                    SWARM_RADAR_TRACK_FLAG_SCANNER | SWARM_RADAR_TRACK_FLAG_ALERT;
        pkt.target_class = SWARM_RADAR_CLASS_UAV;
        pkt.extra_x10 = 0;
        pkt.extra_y_x10 = 0;
    }
    pkt.crc16 = swarm_crc16_prefix(&pkt, offsetof(RadarTrackPacket, crc16));
    if (g_link.sendTrack(pkt)) g_rs485_ok++;
    else g_rs485_err++;
}

/* -------------------------------------------------------------------------- */
/*  Scan / tracking task (Core 1)                                             */
/* -------------------------------------------------------------------------- */

static void scanTask(void *arg) {
    (void)arg;
    uint32_t last_status_ms = 0;
    uint32_t last_track_ms = 0;
    uint32_t last_distance_ms = 0;
    float last_distance_m = 0.0f;
    int32_t radial_velocity_mm_s = 0;

    TickType_t last_wake = xTaskGetTickCount();
    for (;;) {
        const uint32_t now = millis();

        RadarSample snap;
        taskENTER_CRITICAL(&g_sample_mux);
        snap = g_sample_snapshot;
        taskEXIT_CRITICAL(&g_sample_mux);

        g_vital.update(snap, now);
        const VitalResult vr = g_vital.evaluate(now);
        g_scanner.update(now, snap, vr);
        const ScanOutput &out = g_scanner.output();

        if (out.distance_m > 0.0f) {
            if (last_distance_ms > 0 && (uint32_t)(now - last_distance_ms) >= 100u) {
                const float dt = (float)(now - last_distance_ms) * 0.001f;
                radial_velocity_mm_s =
                    clampI32((out.distance_m - last_distance_m) / dt * 1000.0f,
                             -1000000, 1000000);
            }
            last_distance_m = out.distance_m;
            last_distance_ms = now;
        } else {
            radial_velocity_mm_s = 0;
            last_distance_ms = 0;
        }

        const bool alert = out.have_target &&
                           (out.state == ScannerState::LockedVital ||
                            out.state == ScannerState::LockedMotion);
        digitalWrite(RADAR_V1_ALERT_PIN, alert ? HIGH : LOW);
        digitalWrite(RADAR_V1_STATUS_LED_PIN, alert ? HIGH : LOW);

        if (out.have_target && (uint32_t)(now - last_track_ms) >= RADAR_V1_TRACK_PERIOD_MS) {
            last_track_ms = now;
            sendTrack(now, snap, out, radial_velocity_mm_s);
        }
        if ((uint32_t)(now - last_status_ms) >= RADAR_V1_STATUS_PERIOD_MS) {
            last_status_ms = now;
            sendStatus(now, snap, out, vr);
        }

        g_last_state = out.radar_state;
        g_last_pan = out.pan_deg;
        g_last_tilt = out.tilt_deg;
        g_last_breath = out.breath_bpm;
        g_last_heart = out.heart_bpm;
        g_last_conf = out.confidence;
        g_last_wind = vr.wind_reject;
        g_frames = snap.frame_count;
        g_phase_samples = snap.phase_count;

        taskENTER_CRITICAL(&g_debug_mux);
        g_debug.source = snap.source;
        g_debug.presence = snap.presence;
        g_debug.motion = snap.moving || snap.motion;
        g_debug.has_breath = snap.has_breath;
        g_debug.has_heart = snap.has_heart;
        g_debug.breath_bpm = snap.breath_bpm;
        g_debug.heart_bpm = snap.heart_bpm;
        g_debug.distance_m = snap.distance_m;
        g_debug.frames = snap.frame_count;
        g_debug.errors = snap.checksum_errors + snap.frame_errors;
        g_debug.phase_count = snap.phase_count;
        taskEXIT_CRITICAL(&g_debug_mux);

        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(RADAR_V1_SCAN_PERIOD_MS));
    }
}

/* -------------------------------------------------------------------------- */
/*  USB debug console                                                         */
/* -------------------------------------------------------------------------- */

static const char *stateName(uint8_t st) {
    switch (st) {
    case SWARM_RADAR_STATE_SCAN: return "SCAN";
    case SWARM_RADAR_STATE_TRACK: return "TRACK";
    case SWARM_RADAR_STATE_VITAL: return "VITAL";
    case SWARM_RADAR_STATE_LOCK: return "LOCK";
    case SWARM_RADAR_STATE_ERROR: return "ERROR";
    default: return "IDLE";
    }
}

static void printStats() {
    DebugSnapshot d;
    taskENTER_CRITICAL(&g_debug_mux);
    d = g_debug;
    taskEXIT_CRITICAL(&g_debug_mux);
    const char *src = d.source == RadarSource::Mr60bha1 ? "MR60BHA1" :
                      d.source == RadarSource::Ld6002 ? "LD6002" : "NONE";
    Serial.printf("[RADAR1] node=%d src=%s frames=%lu err=%lu phase=%lu "
                  "pres=%d mov=%d dist=%.2fm br=%0.1f/%d hr=%0.1f/%d "
                  "state=%s pan=%.1f tilt=%.1f breath=%.1f heart=%.1f conf=%u "
                  "wind=%d rs485=%lu/%lu\n",
                  RADAR_V1_NODE_ID, src, (unsigned long)d.frames,
                  (unsigned long)d.errors, (unsigned long)d.phase_count,
                  d.presence ? 1 : 0, d.motion ? 1 : 0, d.distance_m,
                  d.breath_bpm, d.has_breath ? 1 : 0, d.heart_bpm,
                  d.has_heart ? 1 : 0, stateName(g_last_state), g_last_pan,
                  g_last_tilt, g_last_breath, g_last_heart, g_last_conf,
                  g_last_wind ? 1 : 0, (unsigned long)g_rs485_ok,
                  (unsigned long)g_rs485_err);
}

static void handleCommand(char *line) {
    while (*line == ' ' || *line == '\t') ++line;
    if (*line == '\0') return;

    if (strcasecmp(line, "STAT") == 0) {
        printStats();
        return;
    }
    if (strcasecmp(line, "HOLD") == 0) {
        g_scanner.pause();
        Serial.println("scan paused");
        return;
    }
    if (strcasecmp(line, "RESUME") == 0) {
        g_scanner.resume();
        Serial.println("scan resumed");
        return;
    }
    if (strncasecmp(line, "SCAN ", 5) == 0) {
        float pmin = 0, pmax = 0, tmin = 0, tmax = 0, ps = 0, ts = 0;
        if (sscanf(line + 5, "%f %f %f %f %f %f", &pmin, &pmax, &tmin, &tmax, &ps, &ts) == 6) {
            g_scanner.setSector(pmin, pmax, tmin, tmax, ps, ts);
            Serial.printf("sector pan[%.1f..%.1f] tilt[%.1f..%.1f] step %.1f/%.1f\n",
                          pmin, pmax, tmin, tmax, ps, ts);
        } else {
            Serial.println("usage: SCAN <pan_min> <pan_max> <tilt_min> <tilt_max> <pan_step> <tilt_step>");
        }
        return;
    }
    if (strncasecmp(line, "PAN ", 4) == 0 || strncasecmp(line, "TILT ", 5) == 0) {
        const bool is_pan = (strncasecmp(line, "PAN ", 4) == 0);
        char *end = nullptr;
        const float v = strtof(line + (is_pan ? 4 : 5), &end);
        if (end != line + (is_pan ? 4 : 5) && isfinite(v)) {
            const float p = is_pan ? v : g_panTilt.panDeg();
            const float t = is_pan ? g_panTilt.tiltDeg() : v;
            g_scanner.manualMove(p, t);
            Serial.printf("move pan=%.1f tilt=%.1f\n", p, t);
        } else {
            Serial.println("usage: PAN <deg> | TILT <deg>");
        }
        return;
    }
    if (strcasecmp(line, "HELP") == 0) {
        Serial.println("commands: STAT | SCAN pmin pmax tmin tmax pstep tstep | "
                       "PAN deg | TILT deg | HOLD | RESUME | HELP");
        return;
    }
    Serial.println("unknown command; try HELP");
}

void setup() {
    Serial.begin(115200);
    delay(150);
    setCpuFrequencyMhz(240);
    disableRadios();

    pinMode(RADAR_V1_ALERT_PIN, OUTPUT);
    digitalWrite(RADAR_V1_ALERT_PIN, LOW);
    pinMode(RADAR_V1_STATUS_LED_PIN, OUTPUT);
    digitalWrite(RADAR_V1_STATUS_LED_PIN, LOW);
    pinMode(RADAR_V1_LINK_LED_PIN, OUTPUT);
    digitalWrite(RADAR_V1_LINK_LED_PIN, LOW);

    Serial.printf("[RADAR1] node=%d variant=1 (LD6002/MR60BHA1 + lens + pan/tilt)\n",
                  RADAR_V1_NODE_ID);
    configureRadarUart(RADAR_V1_RADAR_BAUD);
    if (!g_link.begin()) Serial.println("[RADAR1] RS-485 UART init failed");

    g_panTilt.begin();
    g_scanner.begin();
    g_vital.reset();

    xTaskCreatePinnedToCore(radarTask, "radar_rx", RADAR_V1_RADAR_TASK_STACK, nullptr,
                            RADAR_V1_RADAR_TASK_PRIO, nullptr, RADAR_V1_RADAR_TASK_CORE);
    xTaskCreatePinnedToCore(scanTask, "radar_scan", RADAR_V1_SCAN_TASK_STACK, nullptr,
                            RADAR_V1_SCAN_TASK_PRIO, nullptr, RADAR_V1_SCAN_TASK_CORE);
#if RADAR_V1_SCANNER_TYPE == 1
    xTaskCreatePinnedToCore(stepperTask, "radar_step", RADAR_V1_STEPPER_TASK_STACK, nullptr,
                            RADAR_V1_STEPPER_TASK_PRIO, nullptr, RADAR_V1_STEPPER_TASK_CORE);
#endif
    Serial.println("[RADAR1] tasks started");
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

    const uint32_t now = millis();
    digitalWrite(RADAR_V1_LINK_LED_PIN, ((now / 250u) & 1u) ? HIGH : LOW);

#if RADAR_V1_DEBUG
    static uint32_t last_print = 0;
    if ((uint32_t)(now - last_print) >= 1500u) {
        last_print = now;
        printStats();
    }
#endif
    vTaskDelay(pdMS_TO_TICKS(10));
}
