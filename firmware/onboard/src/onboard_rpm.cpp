#include "onboard_rpm.h"

#include <Arduino.h>
#include <atomic>
#include <string.h>

#include <driver/uart.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include "onboard_config.h"
#include "protocol.h"

namespace {

volatile uint32_t g_rpm[4] = {0, 0, 0, 0};
volatile uint32_t g_rpm_update_ms = 0;
volatile bool g_rpm_any = false;
volatile uint8_t g_pole_pairs = ONBOARD_MOTOR_POLE_PAIRS;
portMUX_TYPE g_rpm_mux = portMUX_INITIALIZER_UNLOCKED;

} // namespace

void onboardRpmInit() {
    taskENTER_CRITICAL(&g_rpm_mux);
    for (int i = 0; i < 4; ++i) g_rpm[i] = 0;
    g_rpm_update_ms = 0;
    g_rpm_any = false;
    g_pole_pairs = ONBOARD_MOTOR_POLE_PAIRS;
    taskEXIT_CRITICAL(&g_rpm_mux);
}

void onboardRpmSetMotorRpm(uint8_t motor, uint32_t rpm) {
    if (motor >= 4) return;
    taskENTER_CRITICAL(&g_rpm_mux);
    g_rpm[motor] = rpm;
    g_rpm_update_ms = (uint32_t)(esp_timer_get_time() / 1000);
    g_rpm_any = true;
    taskEXIT_CRITICAL(&g_rpm_mux);
}

OnboardRpmSnapshot onboardRpmSnapshot(uint32_t now_ms) {
    OnboardRpmSnapshot snap{};
    taskENTER_CRITICAL(&g_rpm_mux);
    const uint32_t last = g_rpm_update_ms;
    const bool any = g_rpm_any;
    const uint8_t pp = g_pole_pairs;
    uint32_t rpm[4];
    for (int i = 0; i < 4; ++i) rpm[i] = g_rpm[i];
    taskEXIT_CRITICAL(&g_rpm_mux);

    snap.pole_pairs = (pp == 0) ? (uint8_t)ONBOARD_MOTOR_POLE_PAIRS : pp;
    if (!any || (uint32_t)(now_ms - last) > ONBOARD_RPM_TIMEOUT_MS) {
        snap.valid = false;
        return snap;
    }
    snap.valid = true;
    uint32_t max_elec_hz = 0;
    for (int i = 0; i < 4; ++i) {
        snap.rpm[i] = (uint16_t)((rpm[i] > 65535u) ? 65535u : rpm[i]);
        const uint32_t elec_hz = (rpm[i] / 60u) * (uint32_t)snap.pole_pairs;
        if (elec_hz > max_elec_hz) max_elec_hz = elec_hz;
    }
    snap.max_electrical_hz_x10 = (uint16_t)((max_elec_hz > 6553u) ? 65535u : max_elec_hz * 10u);
    return snap;
}

static void handleRpmPacket(const TelemetryRpmPacket &pkt) {
    if (!swarm_validate_rpm_telemetry(&pkt)) return;
    if ((pkt.flags & SWARM_RPM_FLAG_VALID) == 0) return;
    if (pkt.motor_count == 0 || pkt.motor_count > 4) return;

    uint32_t vals[4] = {0, 0, 0, 0};
    const bool throttle = (pkt.flags & SWARM_RPM_FLAG_VALUE_IS_THROTTLE) != 0;
    for (uint8_t i = 0; i < pkt.motor_count; ++i) {
        uint32_t v = pkt.motor[i];
        if (throttle) {
            if (v > 2000u) v = 2000u;
            v = (uint32_t)(((uint64_t)v * ONBOARD_THROTTLE_MAX_RPM) / 2000u);
        }
        vals[i] = v;
    }

    taskENTER_CRITICAL(&g_rpm_mux);
    for (int i = 0; i < 4; ++i) g_rpm[i] = vals[i];
    if (pkt.pole_pairs != 0) g_pole_pairs = pkt.pole_pairs;
    g_rpm_update_ms = (uint32_t)(esp_timer_get_time() / 1000);
    g_rpm_any = true;
    taskEXIT_CRITICAL(&g_rpm_mux);
}

/* FC -> detector TelemetryRpmPacket parser on the shared 921600 UART2 RX. */
static void rpmParserTask(void *arg) {
    (void)arg;
    uint8_t buf[128];
    enum State : uint8_t { SYNC0, SYNC1, TYPE, LEN0, LEN1, PAYLOAD, CRC0, CRC1 };
    State state = SYNC0;
    uint8_t frame_type = 0;
    uint8_t len_lo = 0;
    uint16_t frame_len = 0;
    uint16_t frame_idx = 0;
    uint8_t crc_lo = 0;
    uint8_t payload[SWARM_UART_MAX_PAYLOAD];

    for (;;) {
        const int n = uart_read_bytes(ONBOARD_UART_PORT, buf, sizeof(buf),
                                      pdMS_TO_TICKS(50));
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
                const uint16_t calc = swarm_uart_frame_crc16(frame_type, payload, frame_len);
                state = SYNC0;
                if (rx_crc == calc && frame_type == SWARM_UART_TYPE_RPM_TELEMETRY &&
                    frame_len == sizeof(TelemetryRpmPacket)) {
                    TelemetryRpmPacket pkt{};
                    memcpy(&pkt, payload, sizeof(pkt));
                    handleRpmPacket(pkt);
                }
                break;
            }
            }
        }
    }
}

void onboardRpmStartParser() {
    /* UART2 is already installed by initOutputUart(): full-duplex shared link. */
    xTaskCreatePinnedToCore(rpmParserTask, "onboard_rpm", ONBOARD_RPM_TASK_STACK,
                            nullptr, ONBOARD_RPM_TASK_PRIO, nullptr,
                            ONBOARD_RPM_TASK_CORE);
}
