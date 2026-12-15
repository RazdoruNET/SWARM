#pragma once

/* Hardware, network and timing configuration for ESP32-CAM swarm bridge. */

#ifndef CAM_WIFI_CHANNEL
#define CAM_WIFI_CHANNEL            6
#endif
#ifndef CAM_STA_SSID
#define CAM_STA_SSID                "SWARM_AP"
#endif
#ifndef CAM_STA_PASS
#define CAM_STA_PASS                "swarm1234"
#endif
#ifndef CAM_AP_SSID
#define CAM_AP_SSID                 "SWARM_CAM"
#endif
#ifndef CAM_AP_PASS
#define CAM_AP_PASS                 "swarmcam"
#endif
#ifndef CAM_SERVER_IP
#define CAM_SERVER_IP               "192.168.0.216"
#endif

/* ESP32-CAM AI-Thinker pins. SD card is not used, GPIO14/15 are free. */
#define CAM_UART_PORT               1
#define CAM_UART_TX_PIN             14      /* -> ESP32-WROOM-DA GPIO16 (RX) */
#define CAM_UART_RX_PIN             15      /* <- ESP32-WROOM-DA GPIO17 (TX) */
#define CAM_UART_BAUD               921600
#define CAM_UART_RX_TIMEOUT_MS      50u

#define CAM_LED_GPIO                33      /* built-in red LED, active-low */
#define CAM_FLASH_GPIO              4       /* powerful white LED, never driven high */

/* Core assignment */
#define CAM_CORE_NET                0
#define CAM_CORE_CAMERA             1

/* Task priorities */
#define CAM_TASK_NET_PRIO           10
#define CAM_TASK_VIDEO_PRIO         7
#define CAM_TASK_UART_PRIO          9
#define CAM_TASK_CAMERA_PRIO        6

/* Network timing */
#define CAM_SERVER_LOSS_TIMEOUT_MS  200u
#define CAM_BEACON_PERIOD_MS        66u     /* ~15 Hz */
#define CAM_MISSION_TX_PERIOD_MS    200u    /* 5 Hz in autonomous mode */
#define CAM_CAM_STATUS_PERIOD_MS    1000u
#define CAM_NEIGHBOR_UART_PERIOD_MS 250u
#define CAM_WIFI_RETRY_MS           5000u
#define CAM_NET_TICK_MS             5u
#define CAM_VIDEO_TASK_STACK        6144
#define CAM_NET_TASK_STACK          8192
#define CAM_CAMERA_TASK_STACK       8192
#define CAM_UART_TASK_STACK         4096

/* Camera streaming */
#define CAM_JPEG_COPY_MAX           (160u * 1024u)
#define CAM_VIDEO_QUEUE_DEPTH       2
#define CAM_SERVER_DEFAULT_FPS      20
#define CAM_SERVER_DEFAULT_QUALITY  12
#define CAM_AUTONOMOUS_FPS          15
#define CAM_AUTONOMOUS_QUALITY      12

/* UART extension types used between CAM and FC (same framing as FC UART) */
#define CAM_UART_TYPE_SWARM_BEACON  0x06u
#define CAM_UART_TYPE_SWARM_MISSION 0x07u
