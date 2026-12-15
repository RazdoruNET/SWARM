#include <Arduino.h>
#include <Wire.h>
#include <ctype.h>
#include <esp_system.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>
#include <freertos/task.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "protocol.h"
#include "i2c_bus.h"
#include "imu_mpu6050.h"
#include "tof_array.h"
#include "pid_mixer.h"
#include "uart_bridge.h"
#include "autonomous_nav.h"

/* -------------------------------------------------------------------------- */
/*  Timing / safety constants                                                 */
/* -------------------------------------------------------------------------- */

#define FC_CORE                         1
#define AUX_CORE                        0
#define FC_LOOP_HZ                      1000u
#define FC_LOOP_DT                      (1.0f / (float)FC_LOOP_HZ)
#define FC_TASK_PRIO                    20
#define TOF_TASK_PRIO                   7
#define UART_TASK_PRIO                  8
#define TELEM_TASK_PRIO                 5
#define BENCH_TASK_PRIO                 3
#define WATCHDOG_TASK_PRIO              24

#define SERVER_LOSS_AUTONOMY_MS         200u
#define FULL_LOSS_EMERGENCY_MS          2000u
#define TOF_LOSS_MS                     TOF_MAX_AGE_MS
#define EMERGENCY_LAND_TIMEOUT_MS       3500u
#define EMERGENCY_DESCEND_RATE          180.0f   /* motor units / s */
#define FLOOR_GUARD_THROTTLE            450u
#define ARM_PACKETS_REQUIRED            10
#define BENCH_CMD_TIMEOUT_MS            2000u
#define BENCH_RAMP_UNITS_PER_S          800.0f
#define BATTERY_CRITICAL_MV             6000u    /* TBD: depends on 2S/3S */
#define BATTERY_DIVIDER_RATIO           3.0f     /* TBD: set to PCB divider */

/* -------------------------------------------------------------------------- */
/*  Shared state / cross-task data                                            */
/* -------------------------------------------------------------------------- */

SemaphoreHandle_t g_i2c_mutex = nullptr;

static portMUX_TYPE g_state_mux = portMUX_INITIALIZER_UNLOCKED;
static portMUX_TYPE g_tof_mux = portMUX_INITIALIZER_UNLOCKED;
static portMUX_TYPE g_bench_mux = portMUX_INITIALIZER_UNLOCKED;

struct SharedFcState {
    uint8_t state = SWARM_STATE_DISARMED;
    uint8_t flags = 0;
    uint16_t link_age_ms = 0xFFFF;
    float roll_deg = 0.0f;
    float pitch_deg = 0.0f;
    float yaw_deg = 0.0f;
    float gyro_dps[3] = {0.0f, 0.0f, 0.0f};
    float accel_g[3] = {0.0f, 0.0f, 1.0f};
    float altitude_m = -1.0f;
    uint16_t motor[4] = {0, 0, 0, 0};
    uint16_t dist_mm[5] = {SWARM_TOF_NONE, SWARM_TOF_NONE, SWARM_TOF_NONE,
                           SWARM_TOF_NONE, SWARM_TOF_NONE};
};

static SharedFcState g_shared;

static uint16_t g_tof_dist[SWARM_TOF_COUNT] = {
    SWARM_TOF_NONE, SWARM_TOF_NONE, SWARM_TOF_NONE, SWARM_TOF_NONE, SWARM_TOF_NONE};
static uint32_t g_tof_snapshot_ms = 0;
static bool g_tof_all_fresh = false;
static bool g_tof_any_fresh = false;
static uint8_t g_tof_fresh_count = 0;

static volatile uint16_t g_battery_mv = 0;
static volatile bool g_target_found = false;
static volatile uint16_t g_altitude_layer_mm = 0;
static volatile uint32_t g_last_swarm_ms = 0;
static volatile uint32_t g_fc_heartbeat = 0;
static volatile uint8_t g_initial_state = SWARM_STATE_DISARMED;
static uint8_t g_drone_id = 1;

struct ControlRx {
    ControlPacket pkt;
    uint32_t rx_ms;
};
static QueueHandle_t g_control_queue = nullptr;

struct BenchState {
    bool enabled = false;
    int motor = 0;           /* 0..3 */
    uint16_t target = 0;     /* 0..1000 */
    uint32_t last_cmd_ms = 0;
    float current = 0.0f;
    float rms[3] = {0.0f, 0.0f, 0.0f};
    float rms_mag = 0.0f;
    uint32_t samples = 0;
};
static BenchState g_bench;

static Mpu6050 imu;
static TofArray tof;
static PidMixer mixer;
static UartBridge uart;
static AutonomousNav nav;

/* -------------------------------------------------------------------------- */
/*  Future ESP-NOW/swarm integration hooks                                    */
/* -------------------------------------------------------------------------- */

extern "C" void fcNotifySwarmAlive(void) {
    g_last_swarm_ms = millis();
}

extern "C" void fcSetAltitudeLayer(uint16_t altitude_mm) {
    g_altitude_layer_mm = altitude_mm;
}

extern "C" void fcNotifyTargetFound(bool found) {
    g_target_found = found;
}

extern "C" void fcInjectServerControl(const ControlPacket *pkt) {
    if (pkt == nullptr || g_control_queue == nullptr) {
        return;
    }
    ControlPacket copy = *pkt;
    if (copy.version == 0) {
        copy.version = SWARM_VERSION;
    }
    if (copy.crc16 == 0 || !swarm_validate_control(&copy)) {
        copy.magic = SWARM_MAGIC_CTRL;
        copy.version = SWARM_VERSION;
        copy.crc16 = swarm_crc16_prefix(&copy, offsetof(ControlPacket, crc16));
    }
    if (!swarm_validate_control(&copy)) {
        return;
    }
    ControlRx rx{copy, millis()};
    xQueueSend(g_control_queue, &rx, 0);
}

/* -------------------------------------------------------------------------- */
/*  UART RX callback (runs in uart_rx task on Core 0)                         */
/* -------------------------------------------------------------------------- */

static void onUartFrame(void *user, uint8_t type,
                        const uint8_t *payload, uint16_t len) {
    (void)user;
    if (type != SWARM_UART_TYPE_CONTROL || len != sizeof(ControlPacket)) {
        return;
    }
    ControlPacket pkt;
    memcpy(&pkt, payload, sizeof(pkt));
    if (!swarm_validate_control(&pkt)) {
        return;
    }
    if (g_control_queue != nullptr) {
        ControlRx rx{pkt, millis()};
        xQueueSend(g_control_queue, &rx, 0);
    }
}

/* -------------------------------------------------------------------------- */
/*  ToF task (Core 0, 100 Hz poll, async)                                     */
/* -------------------------------------------------------------------------- */

static void tofTaskLoop(void *arg) {
    (void)arg;
    tof.begin();
    uint32_t last_retry_ms = millis();
    TickType_t last_wake = xTaskGetTickCount();

    for (;;) {
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(TOF_POLL_PERIOD_MS));
        tof.poll();

        const uint32_t now = millis();
        if ((uint32_t)(now - last_retry_ms) >= 2000u) {
            last_retry_ms = now;
            if (tof.presentCount() < (int)SWARM_TOF_COUNT) {
                tof.retryFailed();
            }
        }

        uint16_t snap[SWARM_TOF_COUNT];
        tof.snapshot(snap, now);
        uint8_t fresh_count = 0;
        for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
            if (tof.fresh(i, now)) {
                ++fresh_count;
            }
        }

        taskENTER_CRITICAL(&g_tof_mux);
        memcpy(g_tof_dist, snap, sizeof(g_tof_dist));
        g_tof_snapshot_ms = now;
        g_tof_fresh_count = fresh_count;
        g_tof_all_fresh = (fresh_count == SWARM_TOF_COUNT);
        g_tof_any_fresh = (fresh_count > 0);
        taskEXIT_CRITICAL(&g_tof_mux);
    }
}

/* -------------------------------------------------------------------------- */
/*  Telemetry task (Core 0, 50 Hz)                                            */
/* -------------------------------------------------------------------------- */

static void telemetryTaskLoop(void *arg) {
    (void)arg;
    TickType_t last_wake = xTaskGetTickCount();
    uint16_t seq = 0;

    for (;;) {
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(20));

        const int raw_mv = analogReadMilliVolts(34);
        float mv = (raw_mv > 0 ? (float)raw_mv : 0.0f) * BATTERY_DIVIDER_RATIO;
        if (mv < 0.0f) mv = 0.0f;
        if (mv > 65535.0f) mv = 65535.0f;
        const uint16_t battery_mv = (uint16_t)(mv + 0.5f);
        g_battery_mv = battery_mv;

        SharedFcState s;
        taskENTER_CRITICAL(&g_state_mux);
        s = g_shared;
        taskEXIT_CRITICAL(&g_state_mux);

        TelemetryPacket pkt{};
        pkt.magic = SWARM_MAGIC_TELEM;
        pkt.version = SWARM_VERSION;
        pkt.drone_id = g_drone_id;
        pkt.state = s.state;
        pkt.flags = s.flags;
        pkt.seq = seq++;
        pkt.link_age_ms = s.link_age_ms;
        pkt.timestamp_us = (uint32_t)esp_timer_get_time();
        pkt.roll_deg = s.roll_deg;
        pkt.pitch_deg = s.pitch_deg;
        pkt.yaw_deg = s.yaw_deg;
        for (int i = 0; i < 3; ++i) {
            pkt.gyro_dps[i] = s.gyro_dps[i];
            pkt.accel_g[i] = s.accel_g[i];
        }
        pkt.altitude_m = s.altitude_m;
        pkt.flow_vx_mps = 0.0f;
        pkt.flow_vy_mps = 0.0f;
        for (int i = 0; i < 4; ++i) {
            pkt.motor[i] = s.motor[i];
        }
        for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
            pkt.dist_mm[i] = s.dist_mm[i];
        }
        pkt.battery_mv = battery_mv;

        uart.sendTelemetry(pkt);
    }
}

/* -------------------------------------------------------------------------- */
/*  Bench test console (Core 0, USB Serial)                                   */
/* -------------------------------------------------------------------------- */

static void upperInPlace(char *s) {
    while (*s != '\0') {
        *s = (char)toupper((unsigned char)*s);
        ++s;
    }
}

static void benchSetEnabled(bool enabled) {
    taskENTER_CRITICAL(&g_bench_mux);
    g_bench.enabled = enabled;
    g_bench.target = 0;
    g_bench.last_cmd_ms = millis();
    taskEXIT_CRITICAL(&g_bench_mux);
    if (enabled) {
        Serial.println("[BENCH] ON: MOTOR <1-4> <0-1000>, STOP, BENCH OFF");
    } else {
        Serial.println("[BENCH] OFF");
    }
}

static void benchHandleCommand(char *line) {
    upperInPlace(line);
    char cmd[16] = {0};
    char a1[16] = {0};
    char a2[16] = {0};
    const int n = sscanf(line, "%15s %15s %15s", cmd, a1, a2);
    if (n <= 0) {
        return;
    }

    if (strcmp(cmd, "BENCH") == 0) {
        if (strcmp(a1, "ON") == 0 || strcmp(a1, "1") == 0) {
            benchSetEnabled(true);
        } else if (strcmp(a1, "OFF") == 0 || strcmp(a1, "0") == 0) {
            benchSetEnabled(false);
        } else if (a1[0] == '\0') {
            BenchState b;
            taskENTER_CRITICAL(&g_bench_mux);
            b = g_bench;
            taskEXIT_CRITICAL(&g_bench_mux);
            benchSetEnabled(!b.enabled);
        } else {
            Serial.println("[BENCH] usage: BENCH ON | BENCH OFF");
        }
        return;
    }

    if (strcmp(cmd, "HELP") == 0 || strcmp(cmd, "?") == 0) {
        Serial.println("[CMD] BENCH ON | BENCH OFF | MOTOR <1-4> <0-1000> | "
                       "M1..M4 <0-1000> | STOP");
        return;
    }

    if (strcmp(cmd, "STOP") == 0) {
        taskENTER_CRITICAL(&g_bench_mux);
        g_bench.target = 0;
        g_bench.last_cmd_ms = millis();
        taskEXIT_CRITICAL(&g_bench_mux);
        Serial.println("[BENCH] STOP");
        return;
    }

    int motor_no = 0;
    int throttle = 0;

    if (strcmp(cmd, "MOTOR") == 0) {
        if (sscanf(a1, "%d", &motor_no) != 1 || sscanf(a2, "%d", &throttle) != 1) {
            Serial.println("[BENCH] usage: MOTOR <1-4> <0-1000>");
            return;
        }
    } else if (cmd[0] == 'M' && cmd[1] >= '1' && cmd[1] <= '4' && cmd[2] == '\0') {
        motor_no = cmd[1] - '0';
        if (sscanf(a1, "%d", &throttle) != 1) {
            Serial.println("[BENCH] usage: M1 500");
            return;
        }
    } else {
        Serial.println("[BENCH] unknown command; type HELP");
        return;
    }

    if (motor_no < 1 || motor_no > 4 || throttle < 0 || throttle > MOTOR_MAX) {
        Serial.println("[BENCH] range: motor 1..4, throttle 0..1000");
        return;
    }

    BenchState b;
    taskENTER_CRITICAL(&g_bench_mux);
    b = g_bench;
    taskEXIT_CRITICAL(&g_bench_mux);

    if (!b.enabled) {
        Serial.println("[BENCH] not enabled; send BENCH ON first");
        return;
    }

    taskENTER_CRITICAL(&g_bench_mux);
    g_bench.motor = motor_no - 1;
    g_bench.target = (uint16_t)throttle;
    g_bench.last_cmd_ms = millis();
    taskEXIT_CRITICAL(&g_bench_mux);
    Serial.printf("[BENCH] M%d target=%d\n", motor_no, throttle);
}

static void benchTaskLoop(void *arg) {
    (void)arg;
    char line[128];
    size_t idx = 0;
    uint32_t last_print_ms = 0;
    TickType_t last_wake = xTaskGetTickCount();

    for (;;) {
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(10));
        while (Serial.available() > 0) {
            const int c = Serial.read();
            if (c == '\r') {
                continue;
            }
            if (c == '\n') {
                line[idx] = '\0';
                if (idx > 0) {
                    benchHandleCommand(line);
                }
                idx = 0;
            } else if (idx < sizeof(line) - 1) {
                line[idx++] = (char)c;
            }
        }

        const uint32_t now = millis();
        if ((uint32_t)(now - last_print_ms) >= 250u) {
            last_print_ms = now;
            BenchState b;
            taskENTER_CRITICAL(&g_bench_mux);
            b = g_bench;
            taskEXIT_CRITICAL(&g_bench_mux);
            if (b.enabled) {
                Serial.printf("[BENCH] M%d cur=%.0f rms_g=(%.4f,%.4f,%.4f) "
                              "mag=%.4f n=%lu\n",
                              b.motor + 1, b.current,
                              b.rms[0], b.rms[1], b.rms[2], b.rms_mag,
                              (unsigned long)b.samples);
            }
        }
    }
}

/* -------------------------------------------------------------------------- */
/*  Flight controller task (Core 1, 1000 Hz)                                  */
/* -------------------------------------------------------------------------- */

static void fcTaskLoop(void *arg) {
    (void)arg;
    imu.attachDataReadyTask(xTaskGetCurrentTaskHandle());

    ControlPacket server_ctrl{};
    bool have_server = false;
    uint32_t last_server_ms = 0;

    ControlPacket local_ctrl{};
    bool have_local = false;
    uint32_t last_local_ms = 0;

    uint8_t state = g_initial_state;
    uint8_t arm_count = 0;
    bool await_arm_release = false;
    int consecutive_imu_err = 0;

    float active_throttle = (float)MOTOR_IDLE;
    float emerg_throttle = (float)MOTOR_IDLE;
    uint32_t emerg_start_ms = 0;

    float bench_current = 0.0f;
    double bench_sum[3] = {0.0, 0.0, 0.0};
    double bench_sq[3] = {0.0, 0.0, 0.0};
    uint32_t bench_n = 0;
    uint32_t bench_rms_ms = 0;

    nav.reset();

    for (;;) {
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(2));
        const uint32_t now = millis();
        g_fc_heartbeat = now;

        /* ---- Drain latest control packets (server + local CAM guide) ---- */
        ControlRx rx;
        while (xQueueReceive(g_control_queue, &rx, 0) == pdTRUE) {
            if (rx.pkt.flags & CTRL_FLAG_LOCAL_GUIDE) {
                local_ctrl = rx.pkt;
                have_local = true;
                last_local_ms = rx.rx_ms;
            } else {
                server_ctrl = rx.pkt;
                have_server = true;
                last_server_ms = rx.rx_ms;
                if (await_arm_release) {
                    if ((rx.pkt.flags & CTRL_FLAG_ARM) == 0) {
                        await_arm_release = false;
                    }
                    arm_count = 0;
                } else if ((rx.pkt.flags & CTRL_FLAG_ARM) != 0 &&
                           (rx.pkt.flags & CTRL_FLAG_ESTOP) == 0 &&
                           rx.pkt.throttle < 50) {
                    if (arm_count < 255) {
                        ++arm_count;
                    }
                } else {
                    arm_count = 0;
                }
            }
        }

        /* ---- IMU burst + Madgwick ---- */
        const bool imu_read_ok = imu.update(FC_LOOP_DT);
        if (imu_read_ok) {
            consecutive_imu_err = 0;
        } else if (consecutive_imu_err < 1000) {
            ++consecutive_imu_err;
        }
        const bool imu_ok = imu.calibrated() && consecutive_imu_err < 10;
        const ImuEstimate &est = imu.estimate();

        AttitudeInput att{};
        att.roll_deg = est.roll_deg;
        att.pitch_deg = est.pitch_deg;
        att.roll_rate_dps = est.roll_rate_dps;
        att.pitch_rate_dps = est.pitch_rate_dps;
        att.yaw_rate_dps = est.yaw_rate_dps;

        /* ---- ToF snapshot + bumper ---- */
        uint16_t tof_dist[SWARM_TOF_COUNT];
        uint32_t tof_snap_ms = 0;
        bool tof_all = false;
        bool tof_any = false;
        taskENTER_CRITICAL(&g_tof_mux);
        memcpy(tof_dist, g_tof_dist, sizeof(tof_dist));
        tof_snap_ms = g_tof_snapshot_ms;
        tof_all = g_tof_all_fresh;
        tof_any = g_tof_any_fresh;
        taskEXIT_CRITICAL(&g_tof_mux);

        const uint32_t tof_task_age = (uint32_t)(now - tof_snap_ms);
        const bool tof_ok_task = (tof_task_age <= TOF_LOSS_MS) && tof_any;
        const bool tof_all_fresh_now = (tof_task_age <= TOF_LOSS_MS) && tof_all;
        const uint32_t bumper_age = tof_ok_task ? tof_task_age : 0xFFFFFFFFu;
        const AvoidanceVector bumper = tof.computeBumper(tof_dist, bumper_age);

        /* ---- Link ages / failsafe inputs ---- */
        const uint32_t server_age = have_server
                                        ? (uint32_t)(now - last_server_ms)
                                        : 0xFFFFFFFFu;
        const uint32_t swarm_age = (uint32_t)(now - g_last_swarm_ms);
        const uint32_t local_age = have_local
                                       ? (uint32_t)(now - last_local_ms)
                                       : 0xFFFFFFFFu;
        const bool server_fresh = (server_age <= SERVER_LOSS_AUTONOMY_MS);
        const bool swarm_fresh = (swarm_age <= SERVER_LOSS_AUTONOMY_MS);
        const bool local_fresh = (local_age <= SERVER_LOSS_AUTONOMY_MS);
        const bool full_loss = (server_age > FULL_LOSS_EMERGENCY_MS) &&
                               (swarm_age > FULL_LOSS_EMERGENCY_MS);

        const uint16_t battery_mv = g_battery_mv;
        const bool battery_valid = battery_mv >= 1500u;
        const bool battery_critical = battery_valid &&
                                      (battery_mv < BATTERY_CRITICAL_MV);

        const bool estop_cmd =
            (server_fresh && (server_ctrl.flags & CTRL_FLAG_ESTOP) != 0) ||
            (local_fresh && (local_ctrl.flags & CTRL_FLAG_ESTOP) != 0);

        /* ---- Bench state snapshot ---- */
        BenchState bench;
        taskENTER_CRITICAL(&g_bench_mux);
        bench = g_bench;
        taskEXIT_CRITICAL(&g_bench_mux);

        uint16_t motors[MOTOR_COUNT] = {0, 0, 0, 0};
        bool target_found_flag = false;
        bool used_mixer_update = false;

        if (bench.enabled) {
            state = SWARM_STATE_DISARMED;
            arm_count = 0;
            await_arm_release = false;

            bool bench_stop = false;
            if (!imu_ok) {
                bench_stop = true;
                Serial.println("[BENCH] DISABLED: IMU error");
            }
            if ((uint32_t)(now - bench.last_cmd_ms) > BENCH_CMD_TIMEOUT_MS &&
                bench.target > 0) {
                bench_stop = false;
                taskENTER_CRITICAL(&g_bench_mux);
                g_bench.target = 0;
                taskEXIT_CRITICAL(&g_bench_mux);
                bench.target = 0;
            }

            if (bench_stop) {
                benchSetEnabled(false);
                bench_current = 0.0f;
                bench_n = 0;
                bench.enabled = false;
            } else {
                const float step = BENCH_RAMP_UNITS_PER_S * FC_LOOP_DT;
                if (bench_current < (float)bench.target) {
                    bench_current += step;
                    if (bench_current > (float)bench.target) {
                        bench_current = (float)bench.target;
                    }
                } else if (bench_current > (float)bench.target) {
                    bench_current -= step;
                    if (bench_current < (float)bench.target) {
                        bench_current = (float)bench.target;
                    }
                }

                if (bench.motor >= 0 && bench.motor < MOTOR_COUNT) {
                    motors[bench.motor] = (uint16_t)(bench_current + 0.5f);
                }
                mixer.writeMotors(motors);

                if (imu_read_ok) {
                    for (int i = 0; i < 3; ++i) {
                        const double a = (double)est.accel_g[i];
                        bench_sum[i] += a;
                        bench_sq[i] += a * a;
                    }
                    ++bench_n;
                }
                if ((uint32_t)(now - bench_rms_ms) >= 250u) {
                    bench_rms_ms = now;
                    if (bench_n > 0) {
                        float rms[3];
                        for (int i = 0; i < 3; ++i) {
                            const double mean = bench_sum[i] / (double)bench_n;
                            double var = bench_sq[i] / (double)bench_n - mean * mean;
                            if (var < 0.0) var = 0.0;
                            rms[i] = (float)sqrt(var);
                        }
                        const float mag = sqrtf(rms[0] * rms[0] +
                                                rms[1] * rms[1] +
                                                rms[2] * rms[2]);
                        taskENTER_CRITICAL(&g_bench_mux);
                        g_bench.current = bench_current;
                        g_bench.rms[0] = rms[0];
                        g_bench.rms[1] = rms[1];
                        g_bench.rms[2] = rms[2];
                        g_bench.rms_mag = mag;
                        g_bench.samples = bench_n;
                        taskEXIT_CRITICAL(&g_bench_mux);
                    }
                    bench_sum[0] = bench_sum[1] = bench_sum[2] = 0.0;
                    bench_sq[0] = bench_sq[1] = bench_sq[2] = 0.0;
                    bench_n = 0;
                } else {
                    taskENTER_CRITICAL(&g_bench_mux);
                    g_bench.current = bench_current;
                    taskEXIT_CRITICAL(&g_bench_mux);
                }
            }
        } else {
            bench_current = 0.0f;
            bench_n = 0;
            bench_sum[0] = bench_sum[1] = bench_sum[2] = 0.0;
            bench_sq[0] = bench_sq[1] = bench_sq[2] = 0.0;

            switch (state) {
            case SWARM_STATE_DISARMED:
                mixer.update(FC_LOOP_DT, false, false, 0, 0.0f, 0.0f, 0.0f,
                             att, motors);
                used_mixer_update = true;
                if (imu_ok && tof_all_fresh_now && arm_count >= ARM_PACKETS_REQUIRED &&
                    have_server && server_fresh && !estop_cmd && !battery_critical) {
                    state = SWARM_STATE_SERVER_GUIDED;
                    mixer.reset();
                    Serial.println("[FC] ARM -> SERVER_GUIDED");
                }
                break;

            case SWARM_STATE_SERVER_GUIDED: {
                if (!imu_ok) {
                    state = SWARM_STATE_ERROR;
                    Serial.println("[FC] ERROR: IMU lost");
                    break;
                }
                if (estop_cmd) {
                    state = SWARM_STATE_FS_DISARM;
                    arm_count = 0;
                    await_arm_release = true;
                    Serial.println("[FC] ESTOP -> FS_DISARM");
                    break;
                }
                if (battery_critical) {
                    state = SWARM_STATE_EMERGENCY_LAND;
                    emerg_start_ms = now;
                    emerg_throttle = active_throttle > (float)MOTOR_IDLE
                                         ? active_throttle : (float)MOTOR_IDLE;
                    Serial.println("[FC] battery critical -> EMERGENCY_LAND");
                    break;
                }
                if (server_age > SERVER_LOSS_AUTONOMY_MS) {
                    state = SWARM_STATE_AUTONOMOUS_SWARM;
                    nav.reset();
                    Serial.println("[FC] server lost -> AUTONOMOUS_SWARM");
                    break;
                }
                if (!tof_ok_task) {
                    state = SWARM_STATE_EMERGENCY_LAND;
                    emerg_start_ms = now;
                    emerg_throttle = active_throttle > (float)MOTOR_IDLE
                                         ? active_throttle : (float)MOTOR_IDLE;
                    Serial.println("[FC] ToF lost -> EMERGENCY_LAND");
                    break;
                }

                uint16_t throttle_cmd = server_ctrl.throttle;
                if (throttle_cmd > MOTOR_MAX) throttle_cmd = MOTOR_MAX;
                const bool angle_mode = (server_ctrl.flags & CTRL_FLAG_ANGLE_MODE) != 0;
                float roll_sp = 0.0f;
                float pitch_sp = 0.0f;
                const float yaw_sp = (float)server_ctrl.yaw_rate / 10.0f;
                if (angle_mode) {
                    roll_sp = (float)server_ctrl.roll / 100.0f;
                    pitch_sp = (float)server_ctrl.pitch / 100.0f;
                } else {
                    roll_sp = (float)server_ctrl.roll / 10.0f;
                    pitch_sp = (float)server_ctrl.pitch / 10.0f;
                }

                if (!bumper.stale) {
                    if (angle_mode) {
                        roll_sp += bumper.roll_cdeg / 100.0f;
                        pitch_sp += bumper.pitch_cdeg / 100.0f;
                    } else {
                        roll_sp += (bumper.roll_cdeg / 100.0f) * 2.0f;
                        pitch_sp += (bumper.pitch_cdeg / 100.0f) * 2.0f;
                    }
                    if (bumper.floor_guard && throttle_cmd < FLOOR_GUARD_THROTTLE) {
                        throttle_cmd = FLOOR_GUARD_THROTTLE;
                    }
                }
                active_throttle = (float)throttle_cmd;
                mixer.update(FC_LOOP_DT, true, angle_mode, throttle_cmd,
                             roll_sp, pitch_sp, yaw_sp, att, motors);
                used_mixer_update = true;
                break;
            }

            case SWARM_STATE_AUTONOMOUS_SWARM: {
                if (!imu_ok) {
                    state = SWARM_STATE_ERROR;
                    Serial.println("[FC] ERROR: IMU lost");
                    break;
                }
                if (estop_cmd) {
                    state = SWARM_STATE_FS_DISARM;
                    arm_count = 0;
                    await_arm_release = true;
                    Serial.println("[FC] ESTOP -> FS_DISARM");
                    break;
                }
                if (battery_critical || full_loss) {
                    state = SWARM_STATE_EMERGENCY_LAND;
                    emerg_start_ms = now;
                    emerg_throttle = active_throttle > (float)MOTOR_IDLE
                                         ? active_throttle : (float)MOTOR_IDLE;
                    Serial.println(battery_critical
                                       ? "[FC] battery critical -> EMERGENCY_LAND"
                                       : "[FC] full link loss -> EMERGENCY_LAND");
                    break;
                }
                if (!tof_ok_task) {
                    state = SWARM_STATE_EMERGENCY_LAND;
                    emerg_start_ms = now;
                    emerg_throttle = active_throttle > (float)MOTOR_IDLE
                                         ? active_throttle : (float)MOTOR_IDLE;
                    Serial.println("[FC] ToF lost -> EMERGENCY_LAND");
                    break;
                }
                if (server_fresh && (server_ctrl.flags & CTRL_FLAG_ARM) != 0 &&
                    !estop_cmd && arm_count >= ARM_PACKETS_REQUIRED) {
                    state = SWARM_STATE_SERVER_GUIDED;
                    Serial.println("[FC] server back -> SERVER_GUIDED");
                    break;
                }

                NavOutput nav_out = nav.update(FC_LOOP_DT, now, tof_dist,
                                               tof_ok_task, est.yaw_deg,
                                               g_altitude_layer_mm);
                const bool local_target = local_fresh &&
                    (local_ctrl.flags & CTRL_FLAG_TARGET_FOUND) != 0;

                uint16_t throttle_cmd = nav_out.throttle;
                float roll_sp = nav_out.roll_deg;
                float pitch_sp = nav_out.pitch_deg;
                float yaw_sp = nav_out.yaw_rate_dps;
                bool angle_mode = true;

                if (local_target) {
                    /* ESP32-CAM local CV fallback guidance */
                    target_found_flag = true;
                    g_target_found = true;
                    angle_mode = (local_ctrl.flags & CTRL_FLAG_ANGLE_MODE) != 0;
                    if (angle_mode) {
                        roll_sp = (float)local_ctrl.roll / 100.0f;
                        pitch_sp = (float)local_ctrl.pitch / 100.0f;
                    } else {
                        roll_sp = (float)local_ctrl.roll / 10.0f;
                        pitch_sp = (float)local_ctrl.pitch / 10.0f;
                    }
                    yaw_sp = (float)local_ctrl.yaw_rate / 10.0f;
                } else {
                    g_target_found = false;
                }

                if (!bumper.stale) {
                    if (angle_mode) {
                        roll_sp += bumper.roll_cdeg / 100.0f;
                        pitch_sp += bumper.pitch_cdeg / 100.0f;
                    } else {
                        roll_sp += (bumper.roll_cdeg / 100.0f) * 2.0f;
                        pitch_sp += (bumper.pitch_cdeg / 100.0f) * 2.0f;
                    }
                    if (bumper.floor_guard && throttle_cmd < FLOOR_GUARD_THROTTLE) {
                        throttle_cmd = FLOOR_GUARD_THROTTLE;
                    }
                }
                active_throttle = (float)throttle_cmd;
                mixer.update(FC_LOOP_DT, true, angle_mode, throttle_cmd,
                             roll_sp, pitch_sp, yaw_sp, att, motors);
                used_mixer_update = true;
                break;
            }

            case SWARM_STATE_EMERGENCY_LAND:
            case SWARM_STATE_FS_DESCEND: {
                if (!imu_ok) {
                    state = SWARM_STATE_ERROR;
                    Serial.println("[FC] ERROR: IMU lost during emergency land");
                    break;
                }
                if (estop_cmd) {
                    state = SWARM_STATE_FS_DISARM;
                    arm_count = 0;
                    await_arm_release = true;
                    break;
                }

                const uint16_t down = tof_dist[SWARM_TOF_DOWN];
                if (down != SWARM_TOF_NONE && down < 80u) {
                    state = SWARM_STATE_FS_DISARM;
                    arm_count = 0;
                    await_arm_release = true;
                    active_throttle = 0.0f;
                    Serial.println("[FC] landed -> FS_DISARM");
                    break;
                }

                emerg_throttle -= EMERGENCY_DESCEND_RATE * FC_LOOP_DT;
                if (emerg_throttle < (float)MOTOR_IDLE) {
                    emerg_throttle = (float)MOTOR_IDLE;
                }
                active_throttle = emerg_throttle;
                mixer.update(FC_LOOP_DT, true, true,
                             (uint16_t)(emerg_throttle + 0.5f),
                             0.0f, 0.0f, 0.0f, att, motors);
                used_mixer_update = true;

                if ((uint32_t)(now - emerg_start_ms) > EMERGENCY_LAND_TIMEOUT_MS) {
                    state = SWARM_STATE_FS_DISARM;
                    arm_count = 0;
                    await_arm_release = true;
                    active_throttle = 0.0f;
                    Serial.println("[FC] emergency land timeout -> FS_DISARM");
                }
                break;
            }

            case SWARM_STATE_FS_DISARM:
                mixer.update(FC_LOOP_DT, false, false, 0, 0.0f, 0.0f, 0.0f,
                             att, motors);
                used_mixer_update = true;
                if (!await_arm_release &&
                    arm_count >= ARM_PACKETS_REQUIRED &&
                    imu_ok && tof_all_fresh_now && !battery_critical &&
                    have_server && server_fresh && !estop_cmd) {
                    state = SWARM_STATE_DISARMED;
                    Serial.println("[FC] FS latch cleared -> DISARMED");
                }
                break;

            case SWARM_STATE_ERROR:
            default:
                state = SWARM_STATE_ERROR;
                mixer.update(FC_LOOP_DT, false, false, 0, 0.0f, 0.0f, 0.0f,
                             att, motors);
                used_mixer_update = true;
                break;
            }
        }

        if (!used_mixer_update) {
            mixer.writeMotors(motors);
        }

        /* ---- Publish telemetry snapshot ---- */
        SharedFcState snap{};
        snap.state = state;
        snap.flags = 0;
        if (imu_ok) snap.flags |= TELEM_FLAG_IMU_OK;
        if (tof_all_fresh_now) snap.flags |= TELEM_FLAG_TOF_OK;
        if (server_fresh || swarm_fresh) snap.flags |= TELEM_FLAG_LINK_OK;
        if (state == SWARM_STATE_AUTONOMOUS_SWARM) {
            snap.flags |= TELEM_FLAG_AUTONOMOUS;
        }
        if (state == SWARM_STATE_EMERGENCY_LAND ||
            state == SWARM_STATE_FS_DESCEND ||
            state == SWARM_STATE_FS_DISARM) {
            snap.flags |= TELEM_FLAG_FAILSAFE;
        }
        if (state == SWARM_STATE_EMERGENCY_LAND ||
            state == SWARM_STATE_FS_DESCEND) {
            snap.flags |= TELEM_FLAG_EMERGENCY;
        }
        if (target_found_flag || g_target_found) {
            snap.flags |= TELEM_FLAG_TARGET_FOUND;
        }
        snap.link_age_ms = (server_age > 65535u) ? 65535u : (uint16_t)server_age;
        snap.roll_deg = est.roll_deg;
        snap.pitch_deg = est.pitch_deg;
        snap.yaw_deg = est.yaw_deg;
        snap.gyro_dps[0] = est.roll_rate_dps;
        snap.gyro_dps[1] = est.pitch_rate_dps;
        snap.gyro_dps[2] = est.yaw_rate_dps;
        for (int i = 0; i < 3; ++i) {
            snap.accel_g[i] = est.accel_g[i];
        }
        if (tof_dist[SWARM_TOF_DOWN] != SWARM_TOF_NONE) {
            snap.altitude_m = (float)tof_dist[SWARM_TOF_DOWN] / 1000.0f;
        } else {
            snap.altitude_m = -1.0f;
        }
        for (int i = 0; i < MOTOR_COUNT; ++i) {
            snap.motor[i] = motors[i];
        }
        for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
            snap.dist_mm[i] = tof_dist[i];
        }

        taskENTER_CRITICAL(&g_state_mux);
        g_shared = snap;
        taskEXIT_CRITICAL(&g_state_mux);
    }
}

static void fcTaskThunk(void *arg) { fcTaskLoop(arg); }
static void tofTaskThunk(void *arg) { tofTaskLoop(arg); }
static void telemetryTaskThunk(void *arg) { telemetryTaskLoop(arg); }
static void benchTaskThunk(void *arg) { benchTaskLoop(arg); }

/* -------------------------------------------------------------------------- */
/*  Watchdog task (Core 0)                                                    */
/* -------------------------------------------------------------------------- */

static void watchdogTaskLoop(void *arg) {
    (void)arg;
    TickType_t last_wake = xTaskGetTickCount();
    uint32_t stuck_since = 0;

    for (;;) {
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(50));
        const uint32_t now = millis();
        const uint32_t hb = g_fc_heartbeat;
        if ((uint32_t)(now - hb) > 100u) {
            mixer.stopAll();
            if (stuck_since == 0) {
                stuck_since = now;
            }
            if ((uint32_t)(now - stuck_since) > 200u) {
                Serial.println("[WDT] fc_loop stalled -> MCU reset");
                esp_restart();
            }
        } else {
            stuck_since = 0;
        }
    }
}

static void watchdogTaskThunk(void *arg) { watchdogTaskLoop(arg); }

/* -------------------------------------------------------------------------- */
/*  Arduino entry points                                                      */
/* -------------------------------------------------------------------------- */

void setup() {
    Serial.begin(115200);
    vTaskDelay(pdMS_TO_TICKS(200));
    Serial.println("[FC] boot");

    const uint64_t mac = ESP.getEfuseMac();
    uint8_t id = (uint8_t)(mac & 0xFFu);
    if (id == 0u || id == 0xFFu) {
        id = 1u;
    }
    g_drone_id = id;
    Serial.printf("[FC] drone_id=%u\n", (unsigned)g_drone_id);

    g_i2c_mutex = xSemaphoreCreateMutex();
    if (g_i2c_mutex == nullptr) {
        Serial.println("[FC] I2C mutex alloc failed");
        g_initial_state = SWARM_STATE_ERROR;
    }

    Wire.begin(IMU_I2C_SDA_PIN, IMU_I2C_SCL_PIN);
    Wire.setClock(400000);

    mixer.begin();
    mixer.stopAll();

    bool imu_ok = imu.begin(&Wire);
    if (imu_ok) {
        imu_ok = imu.calibrate(2000, 3);
    }
    if (!imu_ok) {
        Serial.println("[FC] IMU init/calibration FAILED -> ERROR state");
        g_initial_state = SWARM_STATE_ERROR;
    } else {
        g_initial_state = SWARM_STATE_DISARMED;
    }

    g_control_queue = xQueueCreate(8, sizeof(ControlRx));
    if (g_control_queue == nullptr) {
        Serial.println("[FC] control queue alloc failed");
        g_initial_state = SWARM_STATE_ERROR;
    }

    if (!uart.begin()) {
        Serial.println("[FC] UART bridge init failed");
        g_initial_state = SWARM_STATE_ERROR;
    } else {
        uart.setCallback(onUartFrame, nullptr);
        uart.startRxTask(UART_TASK_PRIO, AUX_CORE);
    }

    g_last_swarm_ms = millis();
    g_fc_heartbeat = millis();
    taskENTER_CRITICAL(&g_state_mux);
    g_shared.state = g_initial_state;
    taskEXIT_CRITICAL(&g_state_mux);

    xTaskCreatePinnedToCore(tofTaskThunk, "tof_poll", 6144, nullptr,
                            TOF_TASK_PRIO, nullptr, AUX_CORE);
    xTaskCreatePinnedToCore(fcTaskThunk, "fc_loop", 8192, nullptr,
                            FC_TASK_PRIO, nullptr, FC_CORE);
    xTaskCreatePinnedToCore(telemetryTaskThunk, "telemetry", 4096, nullptr,
                            TELEM_TASK_PRIO, nullptr, AUX_CORE);
    xTaskCreatePinnedToCore(benchTaskThunk, "bench_console", 4096, nullptr,
                            BENCH_TASK_PRIO, nullptr, AUX_CORE);
    xTaskCreatePinnedToCore(watchdogTaskThunk, "watchdog", 2048, nullptr,
                            WATCHDOG_TASK_PRIO, nullptr, AUX_CORE);
}

void loop() {
    vTaskDelay(pdMS_TO_TICKS(1000));
}
