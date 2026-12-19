#pragma once

/* Variant 1: 60 GHz vital-sign radar (HLK-LD6002 / Seeed MR60BHA1)
 * + quasi-optical dielectric lens + 2-axis pan/tilt scanner + RS-485.
 */

/* ---------- Radar UART (UART1) ---------- */
#define RADAR_V1_UART_PORT          1
#define RADAR_V1_UART_RX_PIN        16
#define RADAR_V1_UART_TX_PIN        4
#ifndef RADAR_V1_RADAR_BAUD
#define RADAR_V1_RADAR_BAUD         1382400   /* HLK-LD6002 default */
#endif
#define RADAR_V1_RADAR_BAUD_ALT     115200    /* MR60BHA1 / old LD6002 batches */
#define RADAR_V1_BAUD_RETRY_MS      4000u

/* ---------- Scanner: 0 = RC servos, 1 = step/dir steppers ---------- */
#ifndef RADAR_V1_SCANNER_TYPE
#define RADAR_V1_SCANNER_TYPE       0
#endif

/* RC servo PWM (LEDC, 50 Hz) */
#define RADAR_V1_PAN_SERVO_PIN      25
#define RADAR_V1_TILT_SERVO_PIN     26
#define RADAR_V1_SERVO_MIN_US       500
#define RADAR_V1_SERVO_MAX_US       2500
#define RADAR_V1_SERVO_RANGE_DEG    180.0f
/* Servo horn offset so that logical 0 deg = mechanical beam center. */
#define RADAR_V1_PAN_ZERO_TRIM_DEG  0.0f
#define RADAR_V1_TILT_ZERO_TRIM_DEG 0.0f
#define RADAR_V1_SERVO_SETTLE_MS    350u

/* Stepper mode (A4988 / TMC2208, STEP/DIR/EN) */
#define RADAR_V1_PAN_STEP_PIN       25
#define RADAR_V1_PAN_DIR_PIN        26
#define RADAR_V1_PAN_EN_PIN         27
#define RADAR_V1_TILT_STEP_PIN      32
#define RADAR_V1_TILT_DIR_PIN       33
#define RADAR_V1_TILT_EN_PIN        14
#define RADAR_V1_PAN_LIMIT_PIN      34
#define RADAR_V1_TILT_LIMIT_PIN     35
#define RADAR_V1_STEPPER_STEPS_REV  200.0f
#define RADAR_V1_STEPPER_MICROSTEP  16.0f
#define RADAR_V1_PAN_GEAR_RATIO     4.0f
#define RADAR_V1_TILT_GEAR_RATIO    4.0f
#define RADAR_V1_STEPPER_STEP_US    200u    /* half-period, ~2.5 kstep/s max */
#define RADAR_V1_STEPPER_HOMING     0       /* 1 = home to limit switches at boot */

/* ---------- RS-485 (UART2) ---------- */
#define RADAR_V1_RS485_UART         UART_NUM_2
#define RADAR_V1_RS485_TX_PIN       17
#define RADAR_V1_RS485_RX_PIN       13
#define RADAR_V1_RS485_DE_PIN       5
#define RADAR_V1_RS485_BAUD         921600
#define RADAR_V1_RS485_TX_BUF       4096
#define RADAR_V1_RS485_RX_BUF       1024

/* ---------- Status / alarm outputs ---------- */
#define RADAR_V1_ALERT_PIN          23
#define RADAR_V1_STATUS_LED_PIN     2
#define RADAR_V1_LINK_LED_PIN       12

#ifndef RADAR_V1_NODE_ID
#define RADAR_V1_NODE_ID            11
#endif

/* ---------- Sector scan geometry ---------- */
#define RADAR_V1_SCAN_PAN_MIN_DEG   (-45.0f)
#define RADAR_V1_SCAN_PAN_MAX_DEG   (45.0f)
#define RADAR_V1_SCAN_TILT_MIN_DEG  (-8.0f)
#define RADAR_V1_SCAN_TILT_MAX_DEG  (16.0f)
/* Full-aperture Fresnel zone plate HPBW ~2.3 deg: step <= HPBW/2.
 * With a 50 mm aperture mask (HPBW ~6.8 deg) raise the step to 6 deg. */
#define RADAR_V1_SCAN_PAN_STEP_DEG  3.0f
#define RADAR_V1_SCAN_TILT_STEP_DEG 3.0f
#define RADAR_V1_SCAN_DWELL_MS      400u
#define RADAR_V1_VITAL_ACQUIRE_MS   30000u  /* LD6002 needs 30-60 s, MR60BHA1 ~20 s */
#define RADAR_V1_LOCK_LOSS_MS       2500u
#define RADAR_V1_LOCK_MAX_MS        120000u
#define RADAR_V1_MOTION_HOLD_MS     3000u

/* ---------- Vital / wind rejection ---------- */
#define RADAR_V1_BREATH_MIN_BPM     6.0f     /* 0.1 Hz */
#define RADAR_V1_BREATH_MAX_BPM     45.0f    /* 0.75 Hz */
#define RADAR_V1_HEART_MIN_BPM      45.0f    /* 0.75 Hz */
#define RADAR_V1_HEART_MAX_BPM      180.0f   /* 3.0 Hz */
#define RADAR_V1_BPM_STABILITY_PCT  12.0f
#define RADAR_V1_PHASE_RING_SIZE    256u     /* ~12.8 s @ 20 Hz */
#define RADAR_V1_PHASE_MIN_SAMPLES  96u      /* ~4.8 s */
#define RADAR_V1_SPECTRAL_MIN_RATIO 0.22f
#define RADAR_V1_DISTANCE_STD_MAX_M 0.35f
#define RADAR_V1_VITAL_MIN_CONF     45.0f
#define RADAR_V1_WIND_HOLD_MS       5000u

/* ---------- Task configuration ---------- */
#define RADAR_V1_RADAR_TASK_CORE    0
#define RADAR_V1_RADAR_TASK_PRIO    12
#define RADAR_V1_RADAR_TASK_STACK   4096
#define RADAR_V1_SCAN_TASK_CORE     1
#define RADAR_V1_SCAN_TASK_PRIO     10
#define RADAR_V1_SCAN_TASK_STACK    8192
#define RADAR_V1_STEPPER_TASK_CORE  0
#define RADAR_V1_STEPPER_TASK_PRIO  14
#define RADAR_V1_STEPPER_TASK_STACK 3072

#define RADAR_V1_SCAN_PERIOD_MS     50u
#define RADAR_V1_STATUS_PERIOD_MS   1000u
#define RADAR_V1_TRACK_PERIOD_MS    200u

#ifndef RADAR_V1_DEBUG
#define RADAR_V1_DEBUG              1
#endif
