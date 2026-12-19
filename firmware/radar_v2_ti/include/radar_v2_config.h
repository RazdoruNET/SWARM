#pragma once

/* Variant 2: TI IWR6843ISK (60 GHz 3TX/4RX MIMO) + ESP32-S3 host.
 * Config UART 115200, Data UART 921600, RS-485 921600.
 */

/* ---------- TI mmWave UARTs ---------- */
#define RADAR_V2_CFG_UART_PORT      1
#define RADAR_V2_CFG_TX_PIN         17
#define RADAR_V2_CFG_RX_PIN         18
#define RADAR_V2_CFG_BAUD           115200

#define RADAR_V2_DATA_UART_PORT     2
#define RADAR_V2_DATA_RX_PIN        16
#define RADAR_V2_DATA_TX_PIN        15
#define RADAR_V2_DATA_BAUD          921600
#define RADAR_V2_DATA_RX_BUF        16384

/* ESP32-S3: UART0 is remapped to RS-485, debug goes over native USB CDC
 * (ARDUINO_USB_CDC_ON_BOOT=1). UART0 defaults GPIO43/44 stay unused. */
#define RADAR_V2_RS485_UART_PORT    0
#define RADAR_V2_RS485_TX_PIN       6
#define RADAR_V2_RS485_RX_PIN       7
#define RADAR_V2_RS485_DE_PIN       8
#define RADAR_V2_RS485_BAUD         921600

#define RADAR_V2_ALERT_PIN          4
#define RADAR_V2_STATUS_LED_PIN     13

#ifndef RADAR_V2_NODE_ID
#define RADAR_V2_NODE_ID            21
#endif

/* ---------- Config upload ---------- */
#define RADAR_V2_RADAR_BOOT_MS      4000u   /* IWR6843 boot before CLI is ready */
#define RADAR_V2_CFG_LINE_TIMEOUT_MS 1000u
#define RADAR_V2_CFG_RETRIES        3

/* ---------- Parser limits ---------- */
#define RADAR_V2_MAX_FRAME_BYTES    16384u
#define RADAR_V2_MAX_POINTS         96u
#define RADAR_V2_MAX_TRACKS         16u
#define RADAR_V2_MAX_VITALS         4u

/* ---------- Point-cloud clustering / classification ---------- */
#define RADAR_V2_MAX_CLUSTERS       8u
#define RADAR_V2_CLUSTER_RANGE_TOL_M 1.0f
#define RADAR_V2_CLUSTER_RANGE_TOL_FRAC 0.06f
#define RADAR_V2_CLUSTER_ANGLE_TOL_DEG 9.0f
#define RADAR_V2_CLUSTER_DOPPLER_TOL_MPS 1.5f
#define RADAR_V2_MIN_SNR_DB         3.0f
#define RADAR_V2_MAX_RANGE_M        150.0f
#define RADAR_V2_UAV_SPEED_MPS      3.0f
#define RADAR_V2_UAV_SPREAD_MPS     1.5f

/* ---------- Track persistence ---------- */
#define RADAR_V2_TRACK_HOLD_MS      1200u
#define RADAR_V2_TRACK_MATCH_DIST_M 2.5f
#define RADAR_V2_TRACK_MATCH_VEL_MPS 3.0f

/* ---------- Vital signs ---------- */
#define RADAR_V2_BREATH_MIN_BPM     5.0f
#define RADAR_V2_BREATH_MAX_BPM     60.0f
#define RADAR_V2_HEART_MIN_BPM      40.0f
#define RADAR_V2_HEART_MAX_BPM      200.0f
#define RADAR_V2_VITAL_HOLD_MS      3000u
#define RADAR_V2_VITAL_MIN_CONF     35u

/* ---------- Reporting ---------- */
#define RADAR_V2_STATUS_PERIOD_MS   1000u
#define RADAR_V2_TRACK_PERIOD_MS    100u    /* up to 10 Hz per RS-485 bus */

/* ---------- Tasks ---------- */
#define RADAR_V2_DATA_TASK_CORE     1
#define RADAR_V2_DATA_TASK_PRIO     12
#define RADAR_V2_DATA_TASK_STACK    8192
#define RADAR_V2_DATA_PERIOD_MS     2u

#ifndef RADAR_V2_DEBUG
#define RADAR_V2_DEBUG              1
#endif
