#include <Arduino.h>
#include <WiFi.h>
#include <esp_heap_caps.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/task.h>
#include <lwip/sockets.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <math.h>
#include <string.h>
#include <unistd.h>

#include "cam_config.h"
#include "protocol.h"
#include "swarm_auth.h"
#include "uart_link.h"
#include "cam_streamer.h"
#include "edge_cv.h"
#include "swarm_espnow.h"
#include "swarm_ir.h"
#include "wifi_csi.h"

/* -------------------------------------------------------------------------- */
/*  Shared state                                                              */
/* -------------------------------------------------------------------------- */

enum CamRunMode : uint8_t {
    RUN_SERVER_GUIDED = 0,
    RUN_AUTONOMOUS = 1,
};

static portMUX_TYPE g_state_mux = portMUX_INITIALIZER_UNLOCKED;
static portMUX_TYPE g_cfg_mux = portMUX_INITIALIZER_UNLOCKED;
static portMUX_TYPE g_target_mux = portMUX_INITIALIZER_UNLOCKED;
static portMUX_TYPE g_radar_mux = portMUX_INITIALIZER_UNLOCKED;
static portMUX_TYPE g_lease_mux = portMUX_INITIALIZER_UNLOCKED;

static volatile uint8_t g_cam_mode_request = RUN_SERVER_GUIDED;
static volatile uint8_t g_wifi_channel = (uint8_t)CAM_WIFI_CHANNEL;
static volatile uint32_t g_last_server_control_ms = 0;
static volatile uint32_t g_last_target_alert_ms = 0;
static volatile uint32_t g_dbg_rx_total = 0;
static volatile uint32_t g_dbg_tx_telem_ok = 0;
static volatile uint32_t g_dbg_tx_telem_fail = 0;
static volatile uint32_t g_dbg_tx_video_ok = 0;
static volatile uint32_t g_dbg_tx_video_fail = 0;
static volatile uint32_t g_dbg_tx_csi_ok = 0;
static volatile uint32_t g_dbg_tx_csi_fail = 0;
static volatile uint32_t g_dbg_video_len = 0;
static volatile uint32_t g_dbg_video_gap_ms = 0;

static CamConfigPacket g_cam_cfg;
static volatile uint32_t g_config_version = 1;

static MissionTargetPacket g_mission_target;
static volatile bool g_have_target = false;
static volatile uint32_t g_target_version = 1;

static RadarInterceptPacket g_radar_intercept;
static volatile bool g_have_radar_intercept = false;
static volatile uint32_t g_radar_intercept_ms = 0;

static MissionLeasePacket g_mission_lease;
static volatile bool g_have_mission_lease = false;
static volatile uint32_t g_mission_lease_ms = 0;

static DockNavPacket g_dock_nav;
static volatile bool g_have_dock_nav = false;
static volatile uint32_t g_dock_nav_ms = 0;

static TelemetryPacket g_telemetry;
static volatile bool g_have_telemetry = false;
static volatile uint32_t g_telemetry_ms = 0;

struct SharedDetection {
    bool found = false;
    float cx = 0.0f;
    float cy = 0.0f;
    uint32_t area_px = 0;
    uint8_t confidence = 0;
    uint16_t dist_mm = 0;
    uint32_t ms = 0;
};
static SharedDetection g_detection;

struct SharedAssessment {
    bool valid = false;
    bool found = false;
    uint8_t state = SWARM_ASSESS_STATE_UNKNOWN;
    uint8_t target_type = TARGET_TYPE_HSV_COLOR;
    uint8_t confidence = 0;
    float cx = 0.0f;
    float cy = 0.0f;
    uint16_t dist_mm = 0;
    uint16_t bbox_x = 0;
    uint16_t bbox_y = 0;
    uint16_t bbox_w = 0;
    uint16_t bbox_h = 0;
    uint32_t ms = 0;
};
static SharedAssessment g_assessment;

struct UartFrameMsg {
    uint8_t type = 0;
    uint16_t len = 0;
    uint8_t payload[SWARM_UART_MAX_PAYLOAD] = {};
};

struct ControlMsg {
    ControlPacket pkt{};
    uint32_t rx_ms = 0;
};

static QueueHandle_t g_uart_rx_queue = nullptr;
static QueueHandle_t g_relay_ctrl_queue = nullptr;

static volatile uint8_t g_drone_id = 1;
static volatile uint16_t g_altitude_layer_mm = 350;

/* Replay protection for authenticated ControlPackets. */
static bool g_have_ctrl_seq = false;
static uint16_t g_last_ctrl_seq = 0;

/* UDP socket to server; bound to 5602 so server replies (Control/CamConfig/
 * MissionTarget) arrive on the same socket. */
static int g_udp_sock = -1;
static struct sockaddr_in g_server_addr;
static volatile bool g_udp_ready = false;

static UartLink uart;
static CamStreamer cam;
static EdgeCv edge_cv;
static SwarmEspNow swarm;
static SwarmIr ir;
#if CAM_CSI_ENABLE
static WifiCsi wifi_csi;
#endif

/* -------------------------------------------------------------------------- */
/*  Helpers                                                                   */
/* -------------------------------------------------------------------------- */

template <typename T>
static inline T clampT(T v, T lo, T hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static void ledSet(bool on) {
    /* Built-in red LED on GPIO33 is active-low. */
    digitalWrite(CAM_LED_GPIO, on ? LOW : HIGH);
}

static volatile uint32_t g_dbg_flash_pulses = 0;

static void flashSet(bool on) {
    /* White flash LED on GPIO4 is active-high and draws a lot of current; it
     * is only strobed briefly on a weapon alarm. */
    static bool last = false;
    if (on == last) {
        return;
    }
    last = on;
    digitalWrite(CAM_FLASH_GPIO, on ? HIGH : LOW);
    if (on) {
        ++g_dbg_flash_pulses;
    }
}

static void updateLed(uint32_t now, bool server_fresh, bool wifi_connected,
                      bool autonomous, bool emergency, bool target_alert) {
    bool on;
    bool strobe = false;
    if (emergency) {
        on = ((now / 50u) & 1u) != 0;          /* ~10 Hz emergency blink */
    } else if (target_alert) {
        on = ((now / 125u) & 1u) != 0;         /* ~4 Hz weapon alarm blink */
        /* White strobe: visible from a distance in a dark room. */
        strobe = (now % CAM_FLASH_ALERT_PERIOD_MS) < CAM_FLASH_ALERT_STROBE_MS;
    } else if (!wifi_connected) {
        on = ((now / 100u) & 1u) != 0;         /* ~5 Hz Wi-Fi search blink */
    } else if (server_fresh) {
        on = true;                             /* solid: server link */
    } else if (autonomous) {
        on = ((now / 500u) & 1u) != 0;         /* 1 Hz: autonomous swarm */
    } else {
        on = false;
    }
    ledSet(on);
    flashSet(strobe);
}

static CamConfigPacket getCamConfig() {
    CamConfigPacket cfg;
    taskENTER_CRITICAL(&g_cfg_mux);
    cfg = g_cam_cfg;
    taskEXIT_CRITICAL(&g_cfg_mux);
    return cfg;
}

static bool getMissionTarget(MissionTargetPacket &out) {
    bool have;
    taskENTER_CRITICAL(&g_target_mux);
    out = g_mission_target;
    have = g_have_target;
    taskEXIT_CRITICAL(&g_target_mux);
    return have;
}

static bool getMissionLease(MissionLeasePacket &out, uint32_t now_ms) {
    bool have = false;
    MissionLeasePacket lease;
    uint32_t rx_ms = 0;
    taskENTER_CRITICAL(&g_lease_mux);
    lease = g_mission_lease;
    have = g_have_mission_lease;
    rx_ms = g_mission_lease_ms;
    taskEXIT_CRITICAL(&g_lease_mux);
    if (!have || lease.lease_ttl_s == 0) {
        out = lease;
        return have;
    }
    if ((uint32_t)(now_ms - rx_ms) > (uint32_t)lease.lease_ttl_s * 1000u) {
        return false;
    }
    out = lease;
    return true;
}

static TelemetryPacket getTelemetry(bool &have) {
    TelemetryPacket t;
    taskENTER_CRITICAL(&g_state_mux);
    t = g_telemetry;
    have = g_have_telemetry;
    taskEXIT_CRITICAL(&g_state_mux);
    return t;
}

static SharedDetection getDetection() {
    SharedDetection d;
    taskENTER_CRITICAL(&g_state_mux);
    d = g_detection;
    taskEXIT_CRITICAL(&g_state_mux);
    return d;
}

static void publishDetection(const EdgeDetection &det, uint32_t now) {
    SharedDetection d;
    d.found = det.found;
    d.cx = det.cx;
    d.cy = det.cy;
    d.area_px = det.area_px;
    d.confidence = det.confidence;
    d.dist_mm = det.dist_mm;
    d.ms = now;
    taskENTER_CRITICAL(&g_state_mux);
    g_detection = d;
    taskEXIT_CRITICAL(&g_state_mux);
}

static SharedAssessment getAssessment() {
    SharedAssessment a;
    taskENTER_CRITICAL(&g_state_mux);
    a = g_assessment;
    taskEXIT_CRITICAL(&g_state_mux);
    return a;
}

static void publishAssessment(const SharedAssessment &a) {
    taskENTER_CRITICAL(&g_state_mux);
    g_assessment = a;
    taskEXIT_CRITICAL(&g_state_mux);
}

static const char *assessStateName(uint8_t state) {
    switch (state) {
    case SWARM_ASSESS_STATE_ARMED: return "ARMED";
    case SWARM_ASSESS_STATE_WHITE_FLAG: return "WHITE_FLAG";
    case SWARM_ASSESS_STATE_DROPPED_WEAPON: return "DROPPED_WEAPON";
    case SWARM_ASSESS_STATE_CIVILIAN: return "CIVILIAN";
    default: return "UNKNOWN";
    }
}

static bool assessStateNonThreat(uint8_t state) {
    return state == SWARM_ASSESS_STATE_WHITE_FLAG ||
           state == SWARM_ASSESS_STATE_DROPPED_WEAPON ||
           state == SWARM_ASSESS_STATE_CIVILIAN;
}

static uint8_t classifyAssessmentState(const EdgeDetection &det,
                                       uint8_t target_type) {
    if (!det.found) {
        return SWARM_ASSESS_STATE_UNKNOWN;
    }
    if (target_type == TARGET_TYPE_CNN_FLAG) {
        /* Achromatic blob verified by the white-flag CNN = surrender. */
        return SWARM_ASSESS_STATE_WHITE_FLAG;
    }
    if (target_type == TARGET_TYPE_WEAPON_SHAPE ||
        target_type == TARGET_TYPE_DRONE_CHARGE) {
        /* Colour-invariant silhouette CNN = armed threat. */
        return SWARM_ASSESS_STATE_ARMED;
    }
    /* HSV/contrast/ArUco target: legacy behaviour, selectivity unknown. */
    return SWARM_ASSESS_STATE_UNKNOWN;
}

/* A target was sighted by the server, a swarm neighbour or our own EdgeCV:
 * the built-in LED blinks as a weapon alarm in every mode. */
static bool targetAlertActive(uint32_t now) {
    const SharedDetection det = getDetection();
    if (det.found && (uint32_t)(now - det.ms) <= CAM_TARGET_ALERT_HOLD_MS) {
        return true;
    }
    const uint32_t alert_ms = g_last_target_alert_ms;
    if (alert_ms != 0 && (uint32_t)(now - alert_ms) <= CAM_TARGET_ALERT_HOLD_MS) {
        return true;
    }
    return swarm.anyNeighborTargetFound();
}

/* -------------------------------------------------------------------------- */
/*  UDP transport                                                             */
/* -------------------------------------------------------------------------- */

static bool udpInit() {
    g_udp_sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (g_udp_sock < 0) {
        Serial.println("[NET] UDP socket failed");
        return false;
    }
    int opt = 1;
    setsockopt(g_udp_sock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in local;
    memset(&local, 0, sizeof(local));
    local.sin_family = AF_INET;
    local.sin_addr.s_addr = htonl(INADDR_ANY);
    local.sin_port = htons(SWARM_UDP_PORT_CTRL);
    if (bind(g_udp_sock, (struct sockaddr *)&local, sizeof(local)) < 0) {
        Serial.println("[NET] UDP bind 5602 failed");
        close(g_udp_sock);
        g_udp_sock = -1;
        return false;
    }

    const int flags = fcntl(g_udp_sock, F_GETFL, 0);
    fcntl(g_udp_sock, F_SETFL, flags | O_NONBLOCK);

    memset(&g_server_addr, 0, sizeof(g_server_addr));
    g_server_addr.sin_family = AF_INET;
    g_server_addr.sin_addr.s_addr = inet_addr(CAM_SERVER_IP);
    g_server_addr.sin_port = htons(SWARM_UDP_PORT_CTRL);
    g_udp_ready = true;
    return true;
}

static bool udpSendPort(uint16_t port, const void *data, size_t len) {
    if (!g_udp_ready || g_udp_sock < 0 || data == nullptr) {
        return false;
    }
    struct sockaddr_in dst = g_server_addr;
    dst.sin_port = htons(port);
    const int n = sendto(g_udp_sock, data, len, 0,
                         (struct sockaddr *)&dst, sizeof(dst));
    const bool ok = n == (int)len;
    if (port == SWARM_UDP_PORT_VIDEO) {
        if (ok) ++g_dbg_tx_video_ok; else ++g_dbg_tx_video_fail;
    } else if (port == SWARM_UDP_PORT_CSI) {
        if (ok) ++g_dbg_tx_csi_ok; else ++g_dbg_tx_csi_fail;
    } else if (port == SWARM_UDP_PORT_TELEM) {
        if (ok) ++g_dbg_tx_telem_ok; else ++g_dbg_tx_telem_fail;
    }
    return ok;
}

static int udpRecvAny(uint8_t *buf, size_t max_len) {
    if (!g_udp_ready || g_udp_sock < 0) {
        return -1;
    }
    for (int attempt = 0; attempt < 32; ++attempt) {
        struct sockaddr_in from;
        socklen_t from_len = sizeof(from);
        const int n = recvfrom(g_udp_sock, buf, max_len, 0,
                               (struct sockaddr *)&from, &from_len);
        if (n < 0) {
            return n;
        }
        if (from.sin_family == AF_INET &&
            from.sin_addr.s_addr == g_server_addr.sin_addr.s_addr) {
            return n;
        }
        /* Drop packets from any host other than the configured server. */
    }
    return 0;
}

/* -------------------------------------------------------------------------- */
/*  UART callback / relay callback                                            */
/* -------------------------------------------------------------------------- */

static void onUartFrame(void *user, uint8_t type,
                        const uint8_t *payload, uint16_t len) {
    (void)user;
    if (len > SWARM_UART_MAX_PAYLOAD || g_uart_rx_queue == nullptr) {
        return;
    }
    UartFrameMsg msg;
    msg.type = type;
    msg.len = len;
    if (len > 0 && payload != nullptr) {
        memcpy(msg.payload, payload, len);
    }
    xQueueSend(g_uart_rx_queue, &msg, 0);
}

static void onRelayPacket(void *user, const SwarmRelayPacket *pkt) {
    (void)user;
    if (pkt == nullptr || pkt->kind != SWARM_RELAY_KIND_CONTROL ||
        pkt->payload_len != sizeof(ControlPacket) + SWARM_AUTH_TAG_LEN) {
        return;
    }
    ControlPacket ctrl;
    memcpy(&ctrl, pkt->payload, sizeof(ctrl));
    if (!swarm_auth_verify((const uint8_t *)&ctrl, sizeof(ctrl),
                           pkt->payload + sizeof(ctrl))) {
        return;
    }
    if (!swarm_validate_control(&ctrl)) {
        return;
    }
    if (ctrl.drone_id != SWARM_DRONE_ID_BROADCAST &&
        ctrl.drone_id != (uint8_t)g_drone_id) {
        return;
    }
    if (g_relay_ctrl_queue == nullptr) {
        return;
    }
    ControlMsg msg;
    msg.pkt = ctrl;
    msg.rx_ms = millis();
    xQueueSend(g_relay_ctrl_queue, &msg, 0);
}

static void onIrFrame(void *user, const SwarmIrFrame *frame) {
    (void)user;
    if (frame == nullptr) {
        return;
    }
    if (frame->type == SWARM_IR_TYPE_BEACON &&
        frame->payload_len == sizeof(SwarmBeaconPacket) + SWARM_AUTH_TAG_LEN) {
        SwarmBeaconPacket pkt;
        memcpy(&pkt, frame->payload, sizeof(pkt));
        if (!swarm_auth_verify(frame->payload, sizeof(pkt),
                               frame->payload + sizeof(pkt))) {
            return;
        }
        if (swarm_validate_beacon(&pkt)) {
            swarm.noteIrBeacon(pkt);
        }
    } else if (frame->type == SWARM_IR_TYPE_MISSION &&
               frame->payload_len == sizeof(SwarmMissionPacket) + SWARM_AUTH_TAG_LEN) {
        SwarmMissionPacket pkt;
        memcpy(&pkt, frame->payload, sizeof(pkt));
        if (!swarm_auth_verify(frame->payload, sizeof(pkt),
                               frame->payload + sizeof(pkt))) {
            return;
        }
        if (swarm_validate_swarm_mission(&pkt)) {
            swarm.noteIrMission(pkt);
        }
    }
}

/* -------------------------------------------------------------------------- */
/*  Local guidance / control packet creation                                  */
/* -------------------------------------------------------------------------- */

static void buildLocalGuideControl(const EdgeDetection &det, uint16_t seq,
                                   ControlPacket &ctrl) {
    memset(&ctrl, 0, sizeof(ctrl));
    ctrl.magic = SWARM_MAGIC_CTRL;
    ctrl.version = SWARM_VERSION;
    ctrl.drone_id = g_drone_id;
    ctrl.flags = CTRL_FLAG_LOCAL_GUIDE | CTRL_FLAG_TARGET_FOUND | CTRL_FLAG_ANGLE_MODE;
    ctrl.seq = seq;
    ctrl.timestamp_ms = millis();

    /* X error -> yaw rate (0.1 deg/s, + = right). Y error -> pitch angle
     * (centidegrees, + nose up). Add a gentle forward bias when target is
     * centered and still far away. */
    const float cx = clampT(det.cx, -1.0f, 1.0f);
    const float cy = clampT(det.cy, -1.0f, 1.0f);
    const float yaw_dps = clampT(cx * 90.0f, -120.0f, 120.0f);
    float pitch_deg = clampT(-cy * 12.0f, -15.0f, 15.0f);
    if (fabsf(cx) < 0.25f && det.dist_mm > 800) {
        pitch_deg = clampT(pitch_deg - 4.0f, -15.0f, 15.0f);
    }

    ctrl.roll = 0;
    ctrl.pitch = (int16_t)(pitch_deg * 100.0f);
    ctrl.yaw_rate = (int16_t)(yaw_dps * 10.0f);
    ctrl.throttle = 500;
}

static void buildNoTargetLocalGuide(uint16_t seq, ControlPacket &ctrl) {
    memset(&ctrl, 0, sizeof(ctrl));
    ctrl.magic = SWARM_MAGIC_CTRL;
    ctrl.version = SWARM_VERSION;
    ctrl.drone_id = g_drone_id;
    ctrl.flags = CTRL_FLAG_LOCAL_GUIDE | CTRL_FLAG_ANGLE_MODE;
    ctrl.seq = seq;
    ctrl.timestamp_ms = millis();
    ctrl.roll = 0;
    ctrl.pitch = 0;
    ctrl.yaw_rate = 0;
    ctrl.throttle = 500;
}

/* -------------------------------------------------------------------------- */
/*  Camera task (Core 1, capture + Edge CV)                                   */
/* -------------------------------------------------------------------------- */

static void cameraTaskLoop(void *arg) {
    (void)arg;
    CamMode active_mode = (CamMode)0xFF;
    uint32_t last_cfg_ver = 0xFFFFFFFFu;
    uint32_t last_target_ver = 0xFFFFFFFFu;
    uint32_t last_capture_ms = 0;
    uint32_t last_guide_ms = 0;
    uint32_t drop_counter = 0;
    uint16_t frame_id = (uint16_t)(millis() & 0xFFFFu);
    uint16_t control_seq = 0;
    bool was_found = false;

    for (;;) {
        const uint8_t req = g_cam_mode_request;
        const CamMode want = (req == RUN_SERVER_GUIDED) ? CAM_MODE_SERVER_GUIDED
                                                        : CAM_MODE_AUTONOMOUS;

        if (active_mode != want) {
            if (!cam.setMode(want)) {
                vTaskDelay(pdMS_TO_TICKS(20));
                continue;
            }
            active_mode = want;
            edge_cv.reset();
            last_cfg_ver = 0xFFFFFFFFu;
            last_target_ver = 0xFFFFFFFFu;
            last_capture_ms = 0;
            last_guide_ms = 0;
            was_found = false;
            EdgeDetection empty{};
            publishDetection(empty, millis());
            SharedAssessment empty_assess;
            publishAssessment(empty_assess);
        }

        const uint32_t now = millis();

        if (want == CAM_MODE_SERVER_GUIDED) {
            const uint32_t cfg_ver = g_config_version;
            if (cfg_ver != last_cfg_ver) {
                const CamConfigPacket cfg = getCamConfig();
                cam.applyServerConfig(cfg);
                last_cfg_ver = cfg_ver;
            }

            const CamConfigPacket active = cam.activeConfig();
            const uint32_t fps = active.target_fps == 0 ? 1u : active.target_fps;
            uint32_t interval_ms = 1000u / fps;
            if (interval_ms < 5u) interval_ms = 5u;
            if ((uint32_t)(now - last_capture_ms) < interval_ms) {
                vTaskDelay(2);
                continue;
            }
            last_capture_ms = now;

            bool drop = false;
            if (active.drop_ratio > 0) {
                ++drop_counter;
                if ((drop_counter % 100u) < active.drop_ratio) {
                    drop = true;
                }
            }
            if (drop) {
                continue;
            }

            bool dropped = false;
            if (cam.captureJpegToQueue(frame_id, VIDEO_FLAG_KEYFRAME, dropped)) {
                ++frame_id;
            }
        } else {
            const uint32_t target_ver = g_target_version;
            if (target_ver != last_target_ver) {
                MissionTargetPacket target;
                if (getMissionTarget(target)) {
                    edge_cv.setParams(target);
                } else {
                    edge_cv.setDefaults();
                }
                last_target_ver = target_ver;
            }

            const uint32_t interval_ms = 1000u / CAM_AUTONOMOUS_FPS;
            if ((uint32_t)(now - last_capture_ms) < interval_ms) {
                vTaskDelay(2);
                continue;
            }
            last_capture_ms = now;

            camera_fb_t *fb = nullptr;
            if (!cam.captureRgb565(&fb)) {
                vTaskDelay(5);
                continue;
            }
            const uint32_t det_start = millis();
            const EdgeDetection det = edge_cv.detectRgb565(fb->buf, fb->width, fb->height);
            const uint32_t det_ms = (uint32_t)(millis() - det_start);
            cam.returnFrame(fb);

            const uint8_t target_type = edge_cv.params().target_type;
            const uint8_t assess_state = classifyAssessmentState(det, target_type);
            const bool non_threat = det.found && assessStateNonThreat(assess_state);
            {
                SharedAssessment a;
                a.valid = true;
                a.found = det.found;
                a.state = assess_state;
                a.target_type = target_type;
                a.confidence = det.confidence;
                a.cx = det.cx;
                a.cy = det.cy;
                a.dist_mm = det.dist_mm;
                a.bbox_x = det.bbox_x;
                a.bbox_y = det.bbox_y;
                a.bbox_w = det.bbox_w;
                a.bbox_h = det.bbox_h;
                a.ms = millis();
                publishAssessment(a);
            }
            /* Surrender/white flag must not keep local-guide attack targeting. */
            EdgeDetection threat_det = det;
            if (non_threat) {
                threat_det = EdgeDetection{};
            }
            publishDetection(threat_det, millis());

            {
                static uint32_t last_cv_log_ms = 0;
                static uint32_t det_sum_ms = 0;
                static uint32_t det_frames = 0;
                static uint32_t last_wins = 0;
                static uint32_t last_sweeps = 0;
                det_sum_ms += det_ms;
                ++det_frames;
                const uint32_t now_cv = millis();
                if ((uint32_t)(now_cv - last_cv_log_ms) >= 2000u) {
                    const uint32_t wins = edge_cv.weaponWindows();
                    const uint32_t sweeps = edge_cv.weaponSweeps();
                    Serial.printf("[CV] type=%u found=%d conf=%u cx=%.2f cy=%.2f "
                                  "dist=%u det=%lums avg=%lums frames=%lu heap=%lu "
                                  "wins=%lu sweeps=%lu build=%lums per_call=%lu\n",
                                  (unsigned)edge_cv.params().target_type,
                                  (int)det.found, (unsigned)det.confidence,
                                  (double)det.cx, (double)det.cy,
                                  (unsigned)det.dist_mm,
                                  (unsigned long)det_ms,
                                  (unsigned long)(det_frames ? det_sum_ms / det_frames : 0),
                                  (unsigned long)det_frames,
                                  (unsigned long)ESP.getFreeHeap(),
                                  (unsigned long)(wins - last_wins),
                                  (unsigned long)(sweeps - last_sweeps),
                                  (unsigned long)edge_cv.lastBuildMs(),
                                  (unsigned long)edge_cv.lastCallWindows());
                    last_cv_log_ms = now_cv;
                    det_sum_ms = 0;
                    det_frames = 0;
                    last_wins = wins;
                    last_sweeps = sweeps;
                }
            }

            if (det.found && !non_threat) {
                was_found = true;
                if ((uint32_t)(millis() - last_guide_ms) >= 50u) {
                    ControlPacket ctrl;
                    buildLocalGuideControl(det, control_seq++, ctrl);
                    uart.sendControl(ctrl);
                    last_guide_ms = millis();
                }
            } else if (was_found) {
                was_found = false;
                ControlPacket ctrl;
                buildNoTargetLocalGuide(control_seq++, ctrl);
                uart.sendControl(ctrl);
                last_guide_ms = millis();
                if (non_threat) {
                    Serial.printf("[GUIDE] local targeting cleared (%s)\n",
                                  assessStateName(assess_state));
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------- */
/*  Video UDP sender task (Core 0)                                            */
/* -------------------------------------------------------------------------- */

static void videoTxTaskLoop(void *arg) {
    (void)arg;
    static uint8_t pkt_buf[sizeof(VideoChunkHeader) + SWARM_VIDEO_CHUNK_MAX];
    /* Frame-level pacing keeps the weak uplink below saturation while always
     * sending the freshest queued frame (older ones are dropped) so the video
     * delay stays low. Adaptive: backs off on sendto() failures. */
    uint32_t frame_gap_ms = 300u;
    uint32_t next_send_ms = 0u;
    for (;;) {
        CamFrameMeta meta;
        if (!cam.receiveFrame(meta, pdMS_TO_TICKS(50))) {
            continue;
        }
        /* Drain the queue: send only the newest frame, release the rest. */
        CamFrameMeta newer;
        while (cam.receiveFrame(newer, 0)) {
            cam.releaseSlot(meta.slot);
            meta = newer;
        }
        if (g_cam_mode_request != RUN_SERVER_GUIDED) {
            cam.releaseSlot(meta.slot);
            continue;
        }
        const uint32_t now = millis();
        if ((int32_t)(next_send_ms - now) > 0) {
            /* Not enough uplink budget yet: drop this frame and wait for a
             * fresher one instead of queueing latency. */
            cam.releaseSlot(meta.slot);
            continue;
        }
        const uint8_t *frame = cam.slotData(meta.slot);
        if (frame == nullptr || meta.len == 0) {
            cam.releaseSlot(meta.slot);
            continue;
        }

        const uint32_t frame_len = meta.len;
        g_dbg_video_len = frame_len;
        uint16_t chunk_count = (uint16_t)((frame_len + SWARM_VIDEO_CHUNK_MAX - 1u) /
                                          SWARM_VIDEO_CHUNK_MAX);
        if (chunk_count == 0) {
            chunk_count = 1;
        }

        bool send_ok = true;
        uint16_t chunk_idx = 0;
        for (uint32_t off = 0; off < frame_len; off += SWARM_VIDEO_CHUNK_MAX) {
            uint16_t plen = (uint16_t)((frame_len - off) > SWARM_VIDEO_CHUNK_MAX
                                           ? SWARM_VIDEO_CHUNK_MAX
                                           : (frame_len - off));
            VideoChunkHeader hdr;
            memset(&hdr, 0, sizeof(hdr));
            hdr.magic = SWARM_MAGIC_VIDEO;
            hdr.version = SWARM_VERSION;
            hdr.drone_id = g_drone_id;
            /* Pack the CAM capture time (4 ms ticks, 15 bits, wraps ~131 s)
             * into flags[7:1] + reserved[7:0] so the server can show real
             * capture->receive->UI latency. flags[0] stays VIDEO_FLAG_KEYFRAME. */
            const uint32_t cap_tick = (meta.capture_ms >> 2) & 0x7FFFu;
            hdr.flags = (uint8_t)((meta.flags & 0x01u) | ((cap_tick & 0x7Fu) << 1));
            hdr.reserved = (uint8_t)((cap_tick >> 7) & 0xFFu);
            hdr.frame_id = meta.frame_id;
            hdr.chunk_idx = chunk_idx;
            hdr.chunk_count = chunk_count;
            hdr.payload_len = plen;
            hdr.frame_len = frame_len;
            hdr.crc16 = swarm_video_crc16(&hdr, frame + off);

            memcpy(pkt_buf, &hdr, sizeof(hdr));
            memcpy(pkt_buf + sizeof(hdr), frame + off, plen);
            if (!udpSendPort(SWARM_UDP_PORT_VIDEO, pkt_buf, sizeof(hdr) + plen)) {
                send_ok = false;
                frame_gap_ms = (frame_gap_ms * 3u) / 2u;
                if (frame_gap_ms > 1200u) {
                    frame_gap_ms = 1200u;
                }
                break;
            }
            ++chunk_idx;
            if (off + plen < frame_len) {
                vTaskDelay(pdMS_TO_TICKS(15));
            }
        }
        cam.releaseSlot(meta.slot);
        g_dbg_video_gap_ms = frame_gap_ms;
        if (!send_ok) {
            next_send_ms = millis() + frame_gap_ms;
        } else {
            next_send_ms = millis() + frame_gap_ms;
            if (frame_gap_ms > 120u) {
                frame_gap_ms = (frame_gap_ms * 95u) / 100u;
            }
        }
    }
}

/* -------------------------------------------------------------------------- */
/*  Network / swarm task (Core 0)                                             */
/* -------------------------------------------------------------------------- */

static bool controlSeqIsNew(uint16_t seq) {
    /* Accept a fresh sequence after server restart/silence: the new server
     * starts seq at 0, which could otherwise look older than the previous
     * session for a long time. */
    if (!g_have_ctrl_seq ||
        (uint32_t)(millis() - g_last_server_control_ms) > 1000u) {
        g_have_ctrl_seq = true;
        g_last_ctrl_seq = seq;
        return true;
    }
    if ((int16_t)(uint16_t)(seq - g_last_ctrl_seq) > 0) {
        g_last_ctrl_seq = seq;
        return true;
    }
    return false;
}

static void handleServerControl(const ControlPacket &ctrl,
                                const uint8_t *auth_tag, uint32_t rx_ms,
                                bool via_relay) {
    if (!controlSeqIsNew(ctrl.seq)) {
        return; /* duplicate or replayed control packet */
    }
    g_last_server_control_ms = rx_ms;
    if ((ctrl.flags & CTRL_FLAG_TARGET_FOUND) != 0) {
        g_last_target_alert_ms = rx_ms;
    }
    uart.sendControl(ctrl);

    if (!via_relay && auth_tag != nullptr &&
        ctrl.drone_id == SWARM_DRONE_ID_BROADCAST) {
        /* Broadcast server control is also distributed over ESP-NOW for drones
         * without a direct Wi-Fi path to the server. Carry the auth tag so
         * receiving drones can verify the original server signature. */
        uint8_t payload[sizeof(ControlPacket) + SWARM_AUTH_TAG_LEN];
        memcpy(payload, &ctrl, sizeof(ControlPacket));
        memcpy(payload + sizeof(ControlPacket), auth_tag, SWARM_AUTH_TAG_LEN);
        swarm.originateRelay(SWARM_RELAY_KIND_CONTROL, SWARM_DRONE_ID_BROADCAST,
                             ctrl.seq, payload, (uint16_t)sizeof(payload),
                             SWARM_RELAY_DEFAULT_TTL);
    }
}

static void handleServerDatagram(const uint8_t *buf, int len) {
    if (len <= 0) {
        return;
    }
    uint32_t magic = 0;
    if (len >= (int)sizeof(uint32_t)) {
        memcpy(&magic, buf, sizeof(magic));
    }

    if (len == (int)(sizeof(ControlPacket) + SWARM_AUTH_TAG_LEN)) {
        ControlPacket ctrl;
        memcpy(&ctrl, buf, sizeof(ctrl));
        const uint8_t *tag = buf + sizeof(ctrl);
        if (!swarm_auth_verify(buf, sizeof(ctrl), tag)) {
            return;
        }
        if (!swarm_validate_control(&ctrl)) {
            return;
        }
        if (ctrl.drone_id != SWARM_DRONE_ID_BROADCAST &&
            ctrl.drone_id != (uint8_t)g_drone_id) {
            return;
        }
        handleServerControl(ctrl, tag, millis(), false);
    } else if (len == (int)(sizeof(CamConfigPacket) + SWARM_AUTH_TAG_LEN) &&
               magic == SWARM_MAGIC_CAM_CFG) {
        CamConfigPacket cfg;
        memcpy(&cfg, buf, sizeof(cfg));
        if (!swarm_auth_verify(buf, sizeof(cfg), buf + sizeof(cfg))) {
            return;
        }
        if (!swarm_validate_cam_config(&cfg)) {
            return;
        }
        if (cfg.drone_id != SWARM_DRONE_ID_BROADCAST &&
            cfg.drone_id != (uint8_t)g_drone_id) {
            return;
        }
        taskENTER_CRITICAL(&g_cfg_mux);
        g_cam_cfg = cfg;
        taskEXIT_CRITICAL(&g_cfg_mux);
        ++g_config_version;
        uart.sendCamConfig(cfg);
    } else if (len == (int)(sizeof(MissionTargetPacket) + SWARM_AUTH_TAG_LEN) &&
               magic == SWARM_MAGIC_MISSION_TARGET) {
        MissionTargetPacket target;
        memcpy(&target, buf, sizeof(target));
        if (!swarm_auth_verify(buf, sizeof(target), buf + sizeof(target))) {
            return;
        }
        if (!swarm_validate_mission_target(&target)) {
            return;
        }
        if (target.drone_id != SWARM_DRONE_ID_BROADCAST &&
            target.drone_id != (uint8_t)g_drone_id) {
            return;
        }
        taskENTER_CRITICAL(&g_target_mux);
        g_mission_target = target;
        g_have_target = true;
        taskEXIT_CRITICAL(&g_target_mux);
        if ((target.flags & TARGET_CFG_FLAG_TARGET_ALERT) != 0) {
            g_last_target_alert_ms = millis();
        }
        ++g_target_version;
        uart.sendMissionTarget(target);
    } else if (len == (int)(sizeof(RadarInterceptPacket) + SWARM_AUTH_TAG_LEN) &&
               magic == SWARM_MAGIC_RADAR_INTERCEPT) {
        RadarInterceptPacket radar;
        memcpy(&radar, buf, sizeof(radar));
        if (!swarm_auth_verify(buf, sizeof(radar), buf + sizeof(radar))) {
            return;
        }
        if (!swarm_validate_radar_intercept(&radar)) {
            return;
        }
        if (radar.drone_id != SWARM_DRONE_ID_BROADCAST &&
            radar.drone_id != (uint8_t)g_drone_id) {
            return;
        }
        taskENTER_CRITICAL(&g_radar_mux);
        g_radar_intercept = radar;
        g_have_radar_intercept = true;
        g_radar_intercept_ms = millis();
        taskEXIT_CRITICAL(&g_radar_mux);
        if ((radar.flags & SWARM_RADAR_INTERCEPT_FLAG_ENGAGE) != 0) {
            g_last_target_alert_ms = millis();
        }
        /* The FC has its own MCU MAC/ID distinct from the CAM's network ID;
         * the UART link is point-to-point, so forward as broadcast for FC. */
        RadarInterceptPacket fwd = radar;
        fwd.drone_id = SWARM_DRONE_ID_BROADCAST;
        uart.sendRadarIntercept(fwd);
        {
            static uint32_t last_log_ms = 0;
            static uint32_t last_key = 0xFFFFFFFFu;
            const uint32_t now_ms = millis();
            const uint32_t key = ((uint32_t)radar.node_id << 8) |
                                 (uint32_t)radar.target_id;
            if ((uint32_t)(now_ms - last_log_ms) >= 2000u || key != last_key) {
                last_log_ms = now_ms;
                last_key = key;
                Serial.printf("[RADAR] intercept node=%u target=%u "
                              "x=%.2fm y=%.2fm z=%.2fm range=%.1fm conf=%u%%\n",
                              (unsigned)radar.node_id,
                              (unsigned)radar.target_id,
                              (double)radar.x_cm / 100.0,
                              (double)radar.y_cm / 100.0,
                              (double)radar.z_cm / 100.0,
                              (double)radar.range_cm / 100.0,
                              (unsigned)radar.confidence);
            }
        }
    } else if (len == (int)(sizeof(DockNavPacket) + SWARM_AUTH_TAG_LEN) &&
               magic == SWARM_MAGIC_DOCK_NAV) {
        DockNavPacket dock;
        memcpy(&dock, buf, sizeof(dock));
        if (!swarm_auth_verify(buf, sizeof(dock), buf + sizeof(dock))) {
            return;
        }
        if (!swarm_validate_dock_nav(&dock)) {
            return;
        }
        if (dock.drone_id != SWARM_DRONE_ID_BROADCAST &&
            dock.drone_id != (uint8_t)g_drone_id) {
            return;
        }
        taskENTER_CRITICAL(&g_lease_mux);
        g_dock_nav = dock;
        g_have_dock_nav = true;
        g_dock_nav_ms = millis();
        taskEXIT_CRITICAL(&g_lease_mux);
        DockNavPacket fwd = dock;
        fwd.drone_id = SWARM_DRONE_ID_BROADCAST;
        uart.sendDockNav(fwd);
        {
            static uint32_t last_log_ms = 0;
            static uint8_t last_flags = 0xFFu;
            const uint32_t now_ms = millis();
            if ((uint32_t)(now_ms - last_log_ms) >= 2000u ||
                dock.flags != last_flags) {
                last_log_ms = now_ms;
                last_flags = dock.flags;
                Serial.printf("[DOCK] id=%u flags=0x%02X x=%.2fm y=%.2fm "
                              "bearing=%.1f range=%.1fm V=%umV I=%umA\n",
                              (unsigned)dock.dock_id, (unsigned)dock.flags,
                              (double)(int16_t)dock.x_cm / 100.0,
                              (double)(int16_t)dock.y_cm / 100.0,
                              (double)(int16_t)dock.beacon_bearing_cdeg / 100.0,
                              (double)dock.beacon_range_cm / 100.0,
                              (unsigned)dock.charge_voltage_mv,
                              (unsigned)dock.charge_current_ma);
            }
        }
    } else if (len == (int)(sizeof(MissionLeasePacket) + SWARM_AUTH_TAG_LEN) &&
               magic == SWARM_MAGIC_MISSION_LEASE) {
        MissionLeasePacket lease;
        memcpy(&lease, buf, sizeof(lease));
        if (!swarm_auth_verify(buf, sizeof(lease), buf + sizeof(lease))) {
            return;
        }
        if (!swarm_validate_mission_lease(&lease)) {
            return;
        }
        if (lease.drone_id != SWARM_DRONE_ID_BROADCAST &&
            lease.drone_id != (uint8_t)g_drone_id) {
            return;
        }
        /* Epoch wins; same epoch is a periodic renewal when seq advances. */
        bool accept = false;
        taskENTER_CRITICAL(&g_lease_mux);
        if (!g_have_mission_lease || lease.epoch > g_mission_lease.epoch ||
            (lease.epoch == g_mission_lease.epoch &&
             (int16_t)(lease.seq - g_mission_lease.seq) > 0)) {
            g_mission_lease = lease;
            g_have_mission_lease = true;
            g_mission_lease_ms = millis();
            accept = true;
        }
        taskEXIT_CRITICAL(&g_lease_mux);
        if (!accept) {
            return;
        }
        if (lease.altitude_layer_mm > 0) {
            g_altitude_layer_mm = lease.altitude_layer_mm;
        }
        MissionLeasePacket fwd = lease;
        fwd.drone_id = SWARM_DRONE_ID_BROADCAST;
        uart.sendMissionLease(fwd);
        {
            static uint32_t last_log_ms = 0;
            static uint16_t last_epoch = 0xFFFFu;
            const uint32_t now_ms = millis();
            if ((uint32_t)(now_ms - last_log_ms) >= 2000u ||
                lease.epoch != last_epoch) {
                last_log_ms = now_ms;
                last_epoch = lease.epoch;
                Serial.printf("[LEASE] epoch=%u seq=%u sector=%u backup=%u "
                              "alt=%umm ttl=%us policy=%u mission=%lu\n",
                              (unsigned)lease.epoch, (unsigned)lease.seq,
                              (unsigned)lease.sector_id,
                              (unsigned)lease.backup_sector_id,
                              (unsigned)lease.altitude_layer_mm,
                              (unsigned)lease.lease_ttl_s,
                              (unsigned)lease.battery_policy,
                              (unsigned long)lease.mission_id);
            }
        }
    }
}

static SwarmLocalState buildSwarmLocalState(bool server_fresh, bool autonomous,
                                            bool emergency, uint32_t now) {
    SwarmLocalState s;
    TelemetryPacket telem;
    bool have_telem = false;
    {
        taskENTER_CRITICAL(&g_state_mux);
        telem = g_telemetry;
        have_telem = g_have_telemetry;
        taskEXIT_CRITICAL(&g_state_mux);
    }
    const SharedDetection det = getDetection();
    const bool det_fresh = det.found && (uint32_t)(now - det.ms) <= 300u;
    MissionTargetPacket mission_cfg;
    const bool have_mission_cfg = getMissionTarget(mission_cfg);
    const bool mapping_phase =
        have_mission_cfg && (mission_cfg.flags & TARGET_CFG_FLAG_MAPPING) != 0;
    const bool lost_neighbor = swarm.anyNeighborLost();

    s.role = SWARM_ROLE_SEARCH;
    if (emergency) {
        s.role = SWARM_ROLE_EMERGENCY_LAND;
        s.beacon_flags |= BEACON_FLAG_EMERGENCY_LAND;
    } else if (autonomous) {
        if (!det_fresh && mapping_phase) {
            s.role = SWARM_ROLE_AUTONOMOUS_MAPPING;
        } else if (!det_fresh && lost_neighbor) {
            s.role = SWARM_ROLE_AUTONOMOUS_RECON;
        } else {
            s.role = det_fresh ? SWARM_ROLE_AUTONOMOUS_TRACK
                               : SWARM_ROLE_AUTONOMOUS_SEARCH;
        }
        s.beacon_flags |= BEACON_FLAG_AUTONOMOUS;
    } else {
        s.role = det_fresh ? SWARM_ROLE_TRACK : SWARM_ROLE_SEARCH;
    }
    if (!emergency && have_telem &&
        (telem.state == SWARM_STATE_RETURN_TO_CHARGE ||
         telem.state == SWARM_STATE_CHARGING)) {
        s.role = SWARM_ROLE_RETURN;
    }
    if (det_fresh) {
        s.beacon_flags |= BEACON_FLAG_TARGET_FOUND;
    }
    if (server_fresh) {
        s.beacon_flags |= BEACON_FLAG_SERVER_LINK_OK;
    } else if (swarm.neighborCount() > 0) {
        s.beacon_flags |= BEACON_FLAG_RELAY_CHAIN;
    }

    s.yaw_cdeg = have_telem ? (int16_t)(telem.yaw_deg * 100.0f) : 0;
    s.battery_mv = have_telem ? telem.battery_mv : 0;
    s.altitude_layer_mm = g_altitude_layer_mm;
    if (have_telem && telem.altitude_m >= 0.0f) {
        const float alt_mm = telem.altitude_m * 1000.0f;
        s.altitude_mm = (uint16_t)clampT(alt_mm, 0.0f, 65535.0f);
    } else {
        s.altitude_mm = g_altitude_layer_mm;
    }
    if (have_telem) {
        s.vel_cms[0] = (int16_t)clampT(telem.flow_vx_mps * 100.0f, -32000.0f, 32000.0f);
        s.vel_cms[1] = (int16_t)clampT(telem.flow_vy_mps * 100.0f, -32000.0f, 32000.0f);
    }
    s.dist_to_target_mm = det_fresh ? det.dist_mm : SWARM_TARGET_NONE;
    s.confidence = det_fresh ? det.confidence : 0;
    s.rssi_dbm = swarm.bestRssi();

    uint8_t mode_bits = SWARM_MISSION_MODE_IDLE;
    if (emergency) {
        mode_bits = SWARM_MISSION_MODE_EMERGENCY;
    } else if (autonomous) {
        if (!det_fresh && mapping_phase) {
            mode_bits = SWARM_MISSION_MODE_MAPPING;
        } else if (!det_fresh && lost_neighbor) {
            mode_bits = SWARM_MISSION_MODE_RECON;
        } else {
            mode_bits = SWARM_MISSION_MODE_AUTONOMOUS;
        }
    }
    s.mission_mode_flags = mode_bits;
    if (det_fresh) {
        s.mission_mode_flags |= MISSION_FLAG_TARGET_FOUND;
    }
    if (server_fresh) {
        s.mission_mode_flags |= MISSION_FLAG_SERVER_LINK_OK;
    } else if (swarm.neighborCount() > 0) {
        s.mission_mode_flags |= MISSION_FLAG_RELAY_CHAIN;
    }

    if (det_fresh) {
        const float bearing_rad = det.cx * 0.5236f; /* half of ~60 deg HFOV */
        const float dist_cm = (float)det.dist_mm / 10.0f;
        s.target_rel_cm[0] = (int16_t)clampT(dist_cm * cosf(bearing_rad), -32000.0f, 32000.0f);
        s.target_rel_cm[1] = (int16_t)clampT(dist_cm * sinf(bearing_rad), -32000.0f, 32000.0f);
        s.target_rel_cm[2] = (int16_t)clampT(-det.cy * 50.0f, -32000.0f, 32000.0f);
    }

    /* If another drone already reports TARGET_FOUND, advertise the relay
     * chain so the swarm can pull together / form a relay chain. */
    if (!det_fresh && swarm.anyNeighborTargetFound()) {
        s.beacon_flags |= BEACON_FLAG_RELAY_CHAIN;
        s.mission_mode_flags |= MISSION_FLAG_RELAY_CHAIN;
    }

    /* Shared vision: fuse a neighbour's direct camera contact into our own
     * body frame so the swarm sees through each other's cameras.  Only direct
     * witnesses are used, and the vector is rotated by both yaws. */
    if (!det_fresh) {
        SharedTarget shared;
        if (swarm.bestNeighborSharedTarget(shared)) {
            const float src_yaw =
                (float)shared.source_yaw_cdeg * 0.01f * (float)M_PI / 180.0f;
            const float own_yaw =
                (float)s.yaw_cdeg * 0.01f * (float)M_PI / 180.0f;
            const float fwd = (float)shared.rel_cm[0] * 0.01f;
            const float left = (float)shared.rel_cm[1] * 0.01f;
            const float wx = fwd * cosf(src_yaw) + left * sinf(src_yaw);
            const float wy = -fwd * sinf(src_yaw) + left * cosf(src_yaw);
            const float own_fwd = wx * cosf(own_yaw) - wy * sinf(own_yaw);
            const float own_left = wx * sinf(own_yaw) + wy * cosf(own_yaw);
            s.target_rel_cm[0] =
                (int16_t)clampT(own_fwd * 100.0f, -32000.0f, 32000.0f);
            s.target_rel_cm[1] =
                (int16_t)clampT(own_left * 100.0f, -32000.0f, 32000.0f);
            s.target_rel_cm[2] = shared.rel_cm[2];
            s.dist_to_target_mm = shared.dist_mm;
            s.confidence = shared.confidence;
            s.beacon_flags |= BEACON_FLAG_SHARED_VISION;
            s.mission_mode_flags |= MISSION_FLAG_TARGET_FOUND |
                                    MISSION_FLAG_RELAY_CHAIN;
        }
    }
    return s;
}

static void netTaskLoop(void *arg) {
    (void)arg;
    TickType_t last_wake = xTaskGetTickCount();
    uint32_t last_beacon_ms = 0;
    uint32_t last_mission_ms = 0;
    uint32_t last_status_ms = 0;
    uint32_t last_neighbor_uart_ms = 0;
    uint32_t last_wifi_retry_ms = 0;
    int last_wifi_state = -1;
    uint32_t last_auto_telem_ms = 0;
    uint16_t cam_status_seq = 0;
    uint8_t last_mode = 0xFF;
    bool server_fresh = false;
    bool had_server = false;
    bool dead_hand_latched = false;
    bool ir_link_active = false;
    bool had_rf_peer = false;
    uint32_t rf_restore_since_ms = 0;
    uint32_t last_ir_beacon_ms = 0;
    uint32_t last_ir_mission_ms = 0;
    uint8_t dead_hand_leader = 0;
    uint8_t seen_peer_ids[8] = {0};
    uint32_t seen_peer_ms[8] = {0};
    uint32_t dead_hand_claim_ms = 0;
    uint32_t last_dead_hand_log_ms = 0;
    bool dead_hand_claim_active = false;
    bool dead_hand_yield = false;
    uint16_t assess_seq = 0;
    uint32_t last_assess_tx_ms = 0;
    uint32_t last_assess_log_ms = 0;
    uint8_t last_assess_state = SWARM_ASSESS_STATE_UNKNOWN;
    bool last_assess_found = false;
    uint8_t last_assess_logged_state = 0xFF;
    bool surrendered_latched = false;

    for (;;) {
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(CAM_NET_TICK_MS));
        uint32_t now = millis();

        /* ---- Receive server UDP datagrams ---- */
        uint8_t rxbuf[1600];
        for (int i = 0; i < 16; ++i) {
            const int n = udpRecvAny(rxbuf, sizeof(rxbuf));
            if (n <= 0) {
                break;
            }
            ++g_dbg_rx_total;
            handleServerDatagram(rxbuf, n);
        }

        /* ---- Relayed server control from ESP-NOW ---- */
        ControlMsg relay_msg;
        while (g_relay_ctrl_queue != nullptr &&
               xQueueReceive(g_relay_ctrl_queue, &relay_msg, 0) == pdTRUE) {
            handleServerControl(relay_msg.pkt, nullptr, relay_msg.rx_ms, true);
        }
        /* handleServerDatagram stamps g_last_server_control_ms with millis()
         * during the receive loop; refresh now so the unsigned age check
         * below never underflows (which caused SERVER_GUIDED/AUTONOMOUS
         * mode flapping and camera re-init, killing the video FPS). */
        now = millis();

        /* ---- UART frames from flight controller ---- */
        UartFrameMsg uart_msg;
        while (g_uart_rx_queue != nullptr &&
               xQueueReceive(g_uart_rx_queue, &uart_msg, 0) == pdTRUE) {
            if (uart_msg.type == SWARM_UART_TYPE_TELEMETRY &&
                uart_msg.len == sizeof(TelemetryPacket)) {
                TelemetryPacket telem;
                memcpy(&telem, uart_msg.payload, sizeof(telem));
                if (swarm_validate_telemetry(&telem)) {
                    /* The CAM is the network identity of the unit (its STA
                     * MAC gives Drone_ID); the FC has its own chip MAC, so
                     * stamp the unit's ID and refresh the CRC before the
                     * telemetry is stored or forwarded to the server. */
                    if (telem.drone_id != g_drone_id) {
                        telem.drone_id = g_drone_id;
                        telem.crc16 = swarm_crc16_prefix(
                            &telem, offsetof(TelemetryPacket, crc16));
                    }
                    taskENTER_CRITICAL(&g_state_mux);
                    g_telemetry = telem;
                    g_have_telemetry = true;
                    g_telemetry_ms = now;
                    taskEXIT_CRITICAL(&g_state_mux);

                    if (g_cam_mode_request == RUN_SERVER_GUIDED) {
                        /* FC sends telemetry at 50 Hz; over the weak uplink
                         * forward it at 10 Hz so video/CSI keep headroom. */
                        if ((uint32_t)(now - last_auto_telem_ms) >= 500u) {
                            last_auto_telem_ms = now;
                            udpSendPort(SWARM_UDP_PORT_TELEM, &telem, sizeof(telem));
                        }
                    } else if ((uint32_t)(now - last_auto_telem_ms) >= 1000u) {
                        /* In autonomous mode keep only rare server-search
                         * beacons, not the 50 Hz stream. */
                        udpSendPort(SWARM_UDP_PORT_TELEM, &telem, sizeof(telem));
                        last_auto_telem_ms = now;
                    }
                }
            } else if (uart_msg.type == SWARM_UART_TYPE_CAM_STATUS &&
                       uart_msg.len == sizeof(CamStatusPacket)) {
                CamStatusPacket st;
                memcpy(&st, uart_msg.payload, sizeof(st));
                if (swarm_validate_cam_status(&st) &&
                    g_cam_mode_request == RUN_SERVER_GUIDED) {
                    udpSendPort(SWARM_UDP_PORT_TELEM, uart_msg.payload, uart_msg.len);
                }
            }
        }

        /* ---- Server-loss mode selection (200 ms threshold) ---- */
        const bool server_ok =
            (g_last_server_control_ms != 0) &&
            ((uint32_t)(now - g_last_server_control_ms) <= CAM_SERVER_LOSS_TIMEOUT_MS);
        server_fresh = server_ok;
        if (server_ok) {
            had_server = true;
        } else if (had_server && !dead_hand_latched) {
            dead_hand_latched = true;
            Serial.println("[DEAD-HAND] mothership link lost -> latched");
        }
        const uint8_t req_mode = server_ok ? RUN_SERVER_GUIDED : RUN_AUTONOMOUS;
        if (req_mode != g_cam_mode_request) {
            g_cam_mode_request = req_mode;
            Serial.printf("[MODE] -> %s\n",
                          (req_mode == RUN_SERVER_GUIDED) ? "SERVER_GUIDED"
                                                          : "AUTONOMOUS_SWARM");
        }
        if (req_mode != last_mode) {
            last_mode = req_mode;
            if (req_mode == RUN_AUTONOMOUS) {
                MissionLeasePacket lease;
                if (getMissionLease(lease, millis()) && lease.altitude_layer_mm > 0) {
                    g_altitude_layer_mm = lease.altitude_layer_mm;
                } else {
                    g_altitude_layer_mm =
                        (uint16_t)(350u + ((uint32_t)g_drone_id % 3u) * 150u);
                }
                Serial.printf("[MODE] altitude layer=%u mm\n",
                              (unsigned)g_altitude_layer_mm);
            }
        }

        /* ---- Wi-Fi station reconnect (non-blocking) ---- */
        {
            const int wifi_state = (int)WiFi.status();
            if (wifi_state != last_wifi_state) {
                last_wifi_state = wifi_state;
                if (wifi_state == WL_CONNECTED) {
                    g_wifi_channel = (uint8_t)WiFi.channel();
                    Serial.printf("[WIFI] connected ip=%s ch=%u rssi=%d\n",
                                  WiFi.localIP().toString().c_str(),
                                  (unsigned)g_wifi_channel,
                                  (int)WiFi.RSSI());
                } else {
                    Serial.printf("[WIFI] status=%d rssi=%d\n", wifi_state,
                                  (int)WiFi.RSSI());
                }
            }
            /* Never call esp_wifi_set_channel() while associated: it drops
             * the STA link. The station follows the AP channel; ESP-NOW/CSI
             * are configured to the same channel at startup. */
            if (wifi_state != WL_CONNECTED &&
                (uint32_t)(now - last_wifi_retry_ms) >= CAM_WIFI_RETRY_MS) {
                last_wifi_retry_ms = now;
                WiFi.begin(CAM_STA_SSID, CAM_STA_PASS);
                esp_wifi_set_ps(WIFI_PS_NONE);
                WiFi.setTxPower(WIFI_POWER_19_5dBm);
            }
        }

        /* ---- Telemetry state for LED / emergency detection ---- */
        bool have_telem = false;
        TelemetryPacket telem;
        {
            taskENTER_CRITICAL(&g_state_mux);
            telem = g_telemetry;
            have_telem = g_have_telemetry;
            taskEXIT_CRITICAL(&g_state_mux);
        }
        const uint8_t telem_state = have_telem ? telem.state : SWARM_STATE_DISARMED;
        const bool emergency =
            (telem_state == SWARM_STATE_EMERGENCY_LAND) ||
            (telem_state == SWARM_STATE_FS_DESCEND) ||
            (telem_state == SWARM_STATE_FS_DISARM) ||
            (telem_state == SWARM_STATE_ERROR);
        const bool autonomous = (req_mode == RUN_AUTONOMOUS);

#if CAM_IR_ENABLE
        /* ---- IR fallback transceiver: auto-arm on RF suppression ---- */
        ir.poll(now);
        const uint32_t rf_last_rx = swarm.lastRxMs();
        if (rf_last_rx != 0) {
            had_rf_peer = true;
        }
        const bool rf_suppressed = (rf_last_rx == 0)
            ? (now > SWARM_RF_SUPPRESS_TIMEOUT_MS)
            : ((uint32_t)(now - rf_last_rx) > SWARM_RF_SUPPRESS_TIMEOUT_MS);
        const uint32_t ir_last_rx = swarm.lastIrRxMs();
        const bool ir_peer = (ir_last_rx != 0) &&
            ((uint32_t)(now - ir_last_rx) <= SWARM_RF_SUPPRESS_TIMEOUT_MS);
        if (!ir_link_active && rf_suppressed &&
            (autonomous || had_rf_peer || ir_peer)) {
            ir_link_active = true;
            ir.setActive(true);
            rf_restore_since_ms = 0;
            Serial.printf("[IR] fallback ACTIVE (rf_silent=%lu ms, ir_peer=%d)\n",
                          (unsigned long)(now - rf_last_rx), (int)ir_peer);
        } else if (ir_link_active && !rf_suppressed) {
            if (rf_restore_since_ms == 0) {
                rf_restore_since_ms = now;
            } else if ((uint32_t)(now - rf_restore_since_ms) >=
                       SWARM_RF_RESTORE_TIMEOUT_MS) {
                ir_link_active = false;
                ir.setActive(false);
                rf_restore_since_ms = 0;
                Serial.println("[IR] fallback OFF: ESP-NOW recovered");
            }
        } else if (ir_link_active) {
            rf_restore_since_ms = 0;
        }
#else
        (void)had_rf_peer;
        (void)rf_restore_since_ms;
        (void)last_ir_beacon_ms;
        (void)last_ir_mission_ms;
        (void)ir_link_active;
#endif

        /* ---- Dead-hand distributed coordination (leader / patrol / claim /
         * sector takeover) ---- */
        bool dead_hand_patrol = false;
        bool dead_hand_has_target = false;
        uint8_t dead_hand_sector = g_drone_id;
        uint16_t dead_hand_alt = g_altitude_layer_mm;
        if (dead_hand_latched && !server_ok) {
            MissionLeasePacket lease;
            if (getMissionLease(lease, now)) {
                if (lease.sector_id != 0) dead_hand_sector = lease.sector_id;
                if (lease.altitude_layer_mm > 0) {
                    dead_hand_alt = lease.altitude_layer_mm;
                }
            }
            uint8_t ids[8] = {0};
            const int peer_n = swarm.freshNeighborIds(ids, 8);
            uint8_t leader = g_drone_id;
            for (int i = 0; i < peer_n; ++i) {
                if (ids[i] != 0 && ids[i] < leader) leader = ids[i];
                bool known = false;
                for (int j = 0; j < 8; ++j) {
                    if (seen_peer_ids[j] == ids[i]) {
                        seen_peer_ms[j] = now;
                        known = true;
                        break;
                    }
                }
                if (!known) {
                    for (int j = 0; j < 8; ++j) {
                        if (seen_peer_ids[j] == 0) {
                            seen_peer_ids[j] = ids[i];
                            seen_peer_ms[j] = now;
                            break;
                        }
                    }
                }
            }
            /* Sector takeover: if a previously seen peer disappears, the next
             * active ID in the ring (wrap-around) takes its sector. */
            for (int j = 0; j < 8; ++j) {
                const uint8_t lost = seen_peer_ids[j];
                if (lost == 0) continue;
                const uint32_t age = (uint32_t)(now - seen_peer_ms[j]);
                if (age <= 2500u || age > 15000u) continue;
                uint8_t next_id = g_drone_id;
                bool found_next = false;
                for (int k = 0; k < peer_n; ++k) {
                    if (ids[k] > lost && (!found_next || ids[k] < next_id)) {
                        next_id = ids[k];
                        found_next = true;
                    }
                }
                if (!found_next) {
                    /* No higher active ID: wrap to the lowest active ID. */
                    next_id = g_drone_id;
                    for (int k = 0; k < peer_n; ++k) {
                        if (ids[k] < next_id) next_id = ids[k];
                    }
                }
                if (next_id == g_drone_id) {
                    Serial.printf("[DEAD-HAND] sector takeover from d%u "
                                  "(sector=%u)\n",
                                  (unsigned)lost, (unsigned)lost);
                }
                seen_peer_ids[j] = 0;
                seen_peer_ms[j] = 0;
            }
            if (leader != dead_hand_leader) {
                dead_hand_leader = leader;
                Serial.printf("[DEAD-HAND] leader=d%u peers=%d\n",
                              (unsigned)dead_hand_leader, peer_n);
            }

            const SharedDetection det = getDetection();
            const SharedAssessment assess = getAssessment();
            const bool assess_fresh = assess.valid &&
                (uint32_t)(now - assess.ms) <= 1000u;
            const bool assess_non_threat = assess_fresh && assess.found &&
                assessStateNonThreat(assess.state);
            const bool det_fresh = det.found && !assess_non_threat &&
                (uint32_t)(now - det.ms) <= 300u;
            if (assess_non_threat) {
                dead_hand_yield = false;
                dead_hand_has_target = false;
                if (dead_hand_claim_active) {
                    dead_hand_claim_active = false;
                    Serial.printf("[DEAD-HAND] claim released by d%u (%s)\n",
                                  (unsigned)g_drone_id,
                                  assessStateName(assess.state));
                }
                dead_hand_patrol = true;
            } else {
                dead_hand_yield = det_fresh &&
                    swarm.freshNeighborTargetLowerId((uint8_t)g_drone_id);
                if (det_fresh && !dead_hand_yield) {
                    dead_hand_has_target = true;
                    if (!dead_hand_claim_active) {
                        dead_hand_claim_active = true;
                        dead_hand_claim_ms = now;
                        Serial.printf("[DEAD-HAND] claim target by d%u "
                                      "sector=%u conf=%u%%\n",
                                      (unsigned)g_drone_id,
                                      (unsigned)dead_hand_sector,
                                      (unsigned)det.confidence);
                    }
                } else if (dead_hand_claim_active &&
                           (!det_fresh || dead_hand_yield) &&
                           (uint32_t)(now - dead_hand_claim_ms) > 700u) {
                    dead_hand_claim_active = false;
                    Serial.printf("[DEAD-HAND] claim released by d%u (%s)\n",
                                  (unsigned)g_drone_id,
                                  dead_hand_yield ? "higher-priority peer"
                                                  : "target lost");
                } else if (dead_hand_yield && !dead_hand_claim_active) {
                    /* Another interceptor with lower ID already claims a target. */
                    dead_hand_patrol = true;
                }
            }

            if (autonomous && !dead_hand_has_target) {
                dead_hand_patrol = true;
            }
            if ((uint32_t)(now - last_dead_hand_log_ms) >= 5000u) {
                last_dead_hand_log_ms = now;
                Serial.printf("[DEAD-HAND] leader=%u sector=%u alt=%umm "
                              "peers=%d role=%s\n",
                              (unsigned)dead_hand_leader,
                              (unsigned)dead_hand_sector,
                              (unsigned)dead_hand_alt, peer_n,
                              dead_hand_patrol ? "PATROL" : "ENGAGE");
            }
        }

        /* ---- Publish swarm local state + beacons (10-20 Hz) ---- */
        SwarmLocalState local =
            buildSwarmLocalState(server_ok, autonomous, emergency, now);
        if (dead_hand_latched) {
            local.beacon_flags |= BEACON_FLAG_DEAD_HAND;
            if (autonomous) {
                if (dead_hand_patrol) {
                    local.role = SWARM_ROLE_AUTONOMOUS_PATROL;
                } else if (dead_hand_has_target) {
                    local.role = SWARM_ROLE_AUTONOMOUS_TRACK;
                    local.mission_mode_flags |= MISSION_FLAG_TARGET_FOUND;
                }
            }
        }
        if (ir_link_active) {
            local.beacon_flags |= BEACON_FLAG_IR_LINK;
            local.mission_mode_flags |= MISSION_FLAG_IR_LINK;
        }
        swarm.setLocalState(local);

        if ((uint32_t)(now - last_beacon_ms) >= CAM_BEACON_PERIOD_MS) {
            last_beacon_ms = now;
            SwarmBeaconPacket beacon;
            if (swarm.buildBeacon(beacon)) {
                swarm.sendBeaconPacket(beacon);
#if CAM_IR_ENABLE
                if (ir_link_active &&
                    (uint32_t)(now - last_ir_beacon_ms) >= SWARM_IR_BEACON_PERIOD_MS) {
                    last_ir_beacon_ms = now;
                    ir.sendBeacon(beacon);
                }
#endif
            }
        }
        if (autonomous &&
            (uint32_t)(now - last_mission_ms) >= CAM_MISSION_TX_PERIOD_MS) {
            last_mission_ms = now;
            SwarmMissionPacket mission;
            if (swarm.buildMission(mission)) {
                swarm.sendMissionPacket(mission);
#if CAM_IR_ENABLE
                if (ir_link_active &&
                    (uint32_t)(now - last_ir_mission_ms) >= SWARM_IR_MISSION_PERIOD_MS) {
                    last_ir_mission_ms = now;
                    ir.sendMission(mission);
                }
#endif
            }
        }

        /* ---- CamStatus heartbeat to server + FC ---- */
        if ((uint32_t)(now - last_status_ms) >= CAM_CAM_STATUS_PERIOD_MS) {
            last_status_ms = now;
            const CamConfigPacket active = cam.activeConfig();
            CamStatusPacket st;
            memset(&st, 0, sizeof(st));
            st.magic = SWARM_MAGIC_CAM_STATUS;
            st.version = SWARM_VERSION;
            st.drone_id = g_drone_id;
            st.cam_ok = cam.camOk() ? 1 : 0;
            st.active_fps = active.target_fps;
            st.jpeg_quality = active.jpeg_quality;
            st.frame_size = active.frame_size;
            st.drop_ratio = active.drop_ratio;
            st.reserved = 0;
            st.seq = cam_status_seq++;
            st.width = cam.frameWidth();
            st.height = cam.frameHeight();
            st.timestamp_ms = now;
            st.crc16 = swarm_crc16_prefix(&st, offsetof(CamStatusPacket, crc16));
            udpSendPort(SWARM_UDP_PORT_TELEM, &st, sizeof(st));
            uart.sendCamStatus(st);
        }

        /* ---- Target selectivity / ASSESS assessment uplink ---- */
        {
            const SharedAssessment a = getAssessment();
            const bool fresh = a.valid &&
                (uint32_t)(now - a.ms) <= 1000u;
            const bool found = fresh && a.found;
            const uint8_t state = found ? a.state : SWARM_ASSESS_STATE_UNKNOWN;
            const bool state_changed = (state != last_assess_state) ||
                                       (found != last_assess_found);
            const bool periodic = found &&
                state != SWARM_ASSESS_STATE_UNKNOWN &&
                (uint32_t)(now - last_assess_tx_ms) >= 500u;
            if (state_changed || periodic) {
                const bool rearm = found &&
                    state == SWARM_ASSESS_STATE_ARMED && surrendered_latched;
                uint8_t flags = SWARM_ASSESS_FLAG_VALID;
                if (found) flags |= SWARM_ASSESS_FLAG_TARGET_FOUND;
                if (found && assessStateNonThreat(state)) {
                    flags |= SWARM_ASSESS_FLAG_SURRENDER;
                }
                if (rearm) flags |= SWARM_ASSESS_FLAG_RE_ARM;

                AssessmentPacket pkt;
                memset(&pkt, 0, sizeof(pkt));
                pkt.magic = SWARM_MAGIC_ASSESS;
                pkt.version = SWARM_VERSION;
                pkt.drone_id = g_drone_id;
                pkt.state = state;
                pkt.target_type = fresh ? a.target_type : TARGET_TYPE_HSV_COLOR;
                pkt.flags = flags;
                pkt.confidence = found ? a.confidence : 0;
                pkt.seq = assess_seq++;
                pkt.timestamp_ms = now;
                pkt.err_x_milli = (int16_t)clampT(lroundf(a.cx * 1000.0f),
                                                  -1000L, 1000L);
                pkt.err_y_milli = (int16_t)clampT(lroundf(a.cy * 1000.0f),
                                                  -1000L, 1000L);
                pkt.dist_mm = found ? a.dist_mm : 0;
                pkt.bbox_x = found ? a.bbox_x : 0;
                pkt.bbox_y = found ? a.bbox_y : 0;
                pkt.bbox_w = found ? a.bbox_w : 0;
                pkt.bbox_h = found ? a.bbox_h : 0;
                pkt.crc16 = swarm_crc16_prefix(
                    &pkt, offsetof(AssessmentPacket, crc16));
                const bool sent = udpSendPort(SWARM_UDP_PORT_ASSESS,
                                              &pkt, sizeof(pkt));
                last_assess_tx_ms = now;
                if (found && assessStateNonThreat(state)) {
                    surrendered_latched = true;
                } else if (rearm) {
                    surrendered_latched = false;
                }
                if (sent && (state != last_assess_logged_state ||
                             (uint32_t)(now - last_assess_log_ms) >= 2000u)) {
                    last_assess_logged_state = state;
                    last_assess_log_ms = now;
                    Serial.printf("[ASSESS] d%u state=%s conf=%u%% type=%u "
                                  "found=%d non_threat=%d rearm=%d seq=%u\n",
                                  (unsigned)g_drone_id,
                                  assessStateName(state),
                                  (unsigned)pkt.confidence,
                                  (unsigned)pkt.target_type,
                                  (int)found,
                                  (int)assessStateNonThreat(state),
                                  (int)rearm,
                                  (unsigned)pkt.seq);
                }
            }
            last_assess_state = state;
            last_assess_found = found;
        }

        /* ---- Nearest neighbor info forwarded to FC over UART ---- */
        if ((uint32_t)(now - last_neighbor_uart_ms) >= CAM_NEIGHBOR_UART_PERIOD_MS) {
            last_neighbor_uart_ms = now;
            SwarmNeighbor nb;
            if (swarm.nearestNeighbor(nb) && nb.has_beacon) {
                uart.sendFrame(CAM_UART_TYPE_SWARM_BEACON, &nb.beacon,
                               (uint16_t)sizeof(nb.beacon));
            }
            /* Forward the fused (own + shared) target vector to the FC. */
            SwarmMissionPacket shared_mission;
            if (swarm.buildMission(shared_mission) &&
                (shared_mission.mode_flags & MISSION_FLAG_TARGET_FOUND) != 0) {
                uart.sendFrame(SWARM_UART_TYPE_SWARM_MISSION, &shared_mission,
                               (uint16_t)sizeof(shared_mission));
            }
        }

        /* ---- Wi-Fi CSI sensing: excite peer links + ship captured CSI ---- */
#if CAM_CSI_ENABLE
        wifi_csi.poll(now);
        {
            static uint32_t last_csi_tx_ms = 0;
            if ((uint32_t)(now - last_csi_tx_ms) >= CAM_CSI_UPLOAD_PERIOD_MS) {
                WifiCsiPacket csi_pkt;
                WifiCsiPacket newest;
                bool have = false;
                while (wifi_csi.pop(csi_pkt)) {
                    newest = csi_pkt;
                    have = true;
                }
                if (have) {
                    last_csi_tx_ms = now;
                    udpSendPort(SWARM_UDP_PORT_CSI, &newest, sizeof(newest));
                }
            }
        }
        {
            static uint32_t last_csi_log_ms = 0;
            if ((uint32_t)(now - last_csi_log_ms) >= 5000u) {
                last_csi_log_ms = now;
                Serial.printf("[CSI] rx=%u probes=%u drop=%u\n",
                              (unsigned)wifi_csi.rxCount(),
                              (unsigned)wifi_csi.txProbes(),
                              (unsigned)wifi_csi.droppedCount());
            }
        }
#endif

        {
            static uint32_t last_dbg_ms = 0;
            static uint32_t last_rx_count = 0;
            if ((uint32_t)(now - last_dbg_ms) >= 5000u) {
                last_dbg_ms = now;
                Serial.printf("[LINK] ctrl_age=%lu rx=%lu/%lu mode=%s "
                              "telem=%lu/%lu video=%lu/%lu csi=%lu/%lu "
                              "cap=%lu drop=%lu alert=%d flashes=%lu\n",
                              (unsigned long)(now - g_last_server_control_ms),
                              (unsigned long)g_dbg_rx_total,
                              (unsigned long)(g_dbg_rx_total - last_rx_count),
                              server_ok ? "SERVER_GUIDED" : "AUTONOMOUS",
                              (unsigned long)g_dbg_tx_telem_ok,
                              (unsigned long)g_dbg_tx_telem_fail,
                              (unsigned long)g_dbg_tx_video_ok,
                              (unsigned long)g_dbg_tx_video_fail,
                              (unsigned long)g_dbg_tx_csi_ok,
                              (unsigned long)g_dbg_tx_csi_fail,
                              (unsigned long)cam.capturedFrames(),
                              (unsigned long)cam.droppedFrames(),
                              (int)targetAlertActive(now),
                              (unsigned long)g_dbg_flash_pulses);
                wifi_ps_type_t ps = WIFI_PS_MIN_MODEM;
                esp_wifi_get_ps(&ps);
                Serial.printf("[LINK] vlen=%lu gap=%lu heap=%lu ps=%d rssi=%d\n",
                              (unsigned long)g_dbg_video_len,
                              (unsigned long)g_dbg_video_gap_ms,
                              (unsigned long)ESP.getFreeHeap(),
                              (int)ps, (int)WiFi.RSSI());
                last_rx_count = g_dbg_rx_total;
            }
        }

        /* ---- LED status ---- */
        updateLed(now, server_ok, WiFi.status() == WL_CONNECTED,
                  autonomous, emergency, targetAlertActive(now));
    }
}

/* -------------------------------------------------------------------------- */
/*  Wi-Fi / ESP-NOW bring-up                                                  */
/* -------------------------------------------------------------------------- */

static bool wifiInit() {
    WiFi.persistent(false);
#if CAM_ENABLE_SOFTAP
    WiFi.mode(WIFI_AP_STA);
#else
    WiFi.mode(WIFI_STA);
#endif
    WiFi.setSleep(false);
    esp_wifi_set_ps(WIFI_PS_NONE);
    /* 802.11b-only + full TX power: the 2.4 GHz channel here is crowded, and
     * OFDM/N rates collapse into heavy retries with multi-second latency. */
    esp_wifi_set_protocol(WIFI_IF_STA, WIFI_PROTOCOL_11B);
    WiFi.setTxPower(WIFI_POWER_19_5dBm);

    bool ap_ok = true;
#if CAM_ENABLE_SOFTAP
    ap_ok = WiFi.softAP(CAM_AP_SSID, CAM_AP_PASS,
                        (int)CAM_WIFI_CHANNEL, 0, 4);
    if (!ap_ok) {
        Serial.println("[WIFI] softAP failed");
    }
#endif

    /* Follow the AP channel automatically (no forced channel) so changing
     * the router channel does not lock the CAM out of the network. */
    WiFi.begin(CAM_STA_SSID, CAM_STA_PASS);
    const uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && (uint32_t)(millis() - t0) < 8000u) {
        vTaskDelay(pdMS_TO_TICKS(50));
    }
    WiFi.setSleep(false);
    esp_wifi_set_ps(WIFI_PS_NONE);

    if (WiFi.status() == WL_CONNECTED) {
        g_wifi_channel = (uint8_t)WiFi.channel();
        Serial.printf("[WIFI] STA connected ip=%s ch=%u\n",
                      WiFi.localIP().toString().c_str(),
                      (unsigned)g_wifi_channel);
    } else {
        Serial.println("[WIFI] STA not connected yet, will retry");
    }
    return ap_ok;
}

/* -------------------------------------------------------------------------- */
/*  Arduino entry points                                                      */
/* -------------------------------------------------------------------------- */

void setup() {
    Serial.begin(115200);
    vTaskDelay(pdMS_TO_TICKS(200));
    Serial.println("[CAM] boot");

    pinMode(CAM_LED_GPIO, OUTPUT);
    digitalWrite(CAM_LED_GPIO, HIGH); /* off (active-low) */
    pinMode(CAM_FLASH_GPIO, OUTPUT);
    digitalWrite(CAM_FLASH_GPIO, LOW); /* off until a weapon alarm */

    const uint64_t mac = ESP.getEfuseMac();
    uint8_t id = (uint8_t)(mac & 0xFFu);
    if (id == 0u || id == 0xFFu) {
        id = 1u;
    }
    g_drone_id = id;
    Serial.printf("[CAM] drone_id=%u\n", (unsigned)g_drone_id);

    g_uart_rx_queue = xQueueCreate(16, sizeof(UartFrameMsg));
    g_relay_ctrl_queue = xQueueCreate(8, sizeof(ControlMsg));
    if (g_uart_rx_queue == nullptr || g_relay_ctrl_queue == nullptr) {
        Serial.println("[CAM] queue allocation failed");
        while (true) {
            vTaskDelay(pdMS_TO_TICKS(1000));
        }
    }

    if (!uart.begin()) {
        Serial.println("[CAM] UART init failed");
    } else {
        uart.setCallback(onUartFrame, nullptr);
        uart.startRxTask(CAM_TASK_UART_PRIO, CAM_CORE_NET);
    }

    if (!edge_cv.begin()) {
        Serial.println("[CAM] EdgeCV allocation failed");
    }

    if (!cam.begin()) {
        Serial.println("[CAM] camera init failed");
    }
    {
        const CamConfigPacket init_cfg = cam.activeConfig();
        taskENTER_CRITICAL(&g_cfg_mux);
        g_cam_cfg = init_cfg;
        g_cam_cfg.target_fps = CAM_SERVER_DEFAULT_FPS;
        g_cam_cfg.jpeg_quality = CAM_SERVER_DEFAULT_QUALITY;
        g_cam_cfg.frame_size = CAM_FRAME_SIZE_QQVGA;
        g_cam_cfg.drop_ratio = 0;
        taskEXIT_CRITICAL(&g_cfg_mux);
    }

    wifiInit();
    udpInit();
    if (!swarm.begin((uint8_t)g_wifi_channel, (uint8_t)g_drone_id)) {
        Serial.println("[CAM] ESP-NOW init failed");
    }
    swarm.setRelayCallback(onRelayPacket, nullptr);

#if CAM_CSI_ENABLE
    if (!wifi_csi.begin((uint8_t)g_drone_id, (uint8_t)g_wifi_channel, &swarm)) {
        Serial.println("[CSI] init failed");
    } else {
        Serial.printf("[CSI] enabled probe=%u Hz\n", (unsigned)CAM_CSI_PROBE_HZ);
    }
#endif

#if CAM_IR_ENABLE
    if (!ir.begin((uint8_t)g_drone_id)) {
        Serial.println("[CAM] IR transceiver init failed");
    } else {
        ir.setCallback(onIrFrame, nullptr);
    }
#endif

    xTaskCreatePinnedToCore([](void *arg) { cameraTaskLoop(arg); }, "cam_capture",
                            CAM_CAMERA_TASK_STACK, nullptr, CAM_TASK_CAMERA_PRIO,
                            nullptr, CAM_CORE_CAMERA);
    xTaskCreatePinnedToCore([](void *arg) { videoTxTaskLoop(arg); }, "cam_video_tx",
                            CAM_VIDEO_TASK_STACK, nullptr, CAM_TASK_VIDEO_PRIO,
                            nullptr, CAM_CORE_NET);
    xTaskCreatePinnedToCore([](void *arg) { netTaskLoop(arg); }, "cam_net",
                            CAM_NET_TASK_STACK, nullptr, CAM_TASK_NET_PRIO,
                            nullptr, CAM_CORE_NET);

    Serial.println("[CAM] tasks started");
}

void loop() {
    vTaskDelay(pdMS_TO_TICKS(1000));
}
