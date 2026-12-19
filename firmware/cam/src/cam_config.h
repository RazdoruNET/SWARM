#pragma once

/* Hardware, network and timing configuration for ESP32-CAM swarm bridge.
 *
 * Wi-Fi credentials and the control-auth key are secret and are NOT stored in
 * source. Copy include/swarm_secrets.example.h to include/swarm_secrets.h and
 * fill in the real values (that file is git-ignored), or pass the macros via
 * build flags/environment.
 */
#if __has_include("swarm_secrets.h")
#include "swarm_secrets.h"
#endif

#ifndef CAM_WIFI_CHANNEL
#define CAM_WIFI_CHANNEL            6
#endif

/* SoftAP is disabled by default. Enable only for controlled provisioning. */
#ifndef CAM_ENABLE_SOFTAP
#define CAM_ENABLE_SOFTAP           0
#endif

#ifndef CAM_STA_SSID
#error "CAM_STA_SSID is not configured (see include/swarm_secrets.example.h)"
#endif
#ifndef CAM_STA_PASS
#error "CAM_STA_PASS is not configured (see include/swarm_secrets.example.h)"
#endif
#ifndef CAM_SERVER_IP
#error "CAM_SERVER_IP is not configured (see include/swarm_secrets.example.h)"
#endif
#ifndef CAM_AUTH_KEY
#error "CAM_AUTH_KEY is not configured (must match server SWARM_AUTH_KEY)"
#endif

#if CAM_ENABLE_SOFTAP
#ifndef CAM_AP_SSID
#error "CAM_AP_SSID is required when CAM_ENABLE_SOFTAP=1"
#endif
#ifndef CAM_AP_PASS
#error "CAM_AP_PASS is required when CAM_ENABLE_SOFTAP=1"
#endif
#endif

/* ESP32-CAM AI-Thinker pins. SD card is not used, GPIO14/15 are free. */
#define CAM_UART_PORT               1
#define CAM_UART_TX_PIN             14      /* -> ESP32-WROOM-DA GPIO16 (RX) */
#define CAM_UART_RX_PIN             15      /* <- ESP32-WROOM-DA GPIO17 (TX) */
#define CAM_UART_BAUD               921600
#define CAM_UART_RX_TIMEOUT_MS      50u

#define CAM_LED_GPIO                33      /* built-in red LED, active-low */
#define CAM_FLASH_GPIO              4       /* bright white flash LED, active-high */
/* Weapon alarm strobe on the flash LED: it draws a lot of current, so it
 * is pulsed briefly instead of being held on (20 % duty at 4 Hz). */
#define CAM_FLASH_ALERT_STROBE_MS   50u
#define CAM_FLASH_ALERT_PERIOD_MS   250u

/* IR fallback transceiver (IrDA transceiver module, e.g. TFDU4101/4301).
 * AI-Thinker SD card is not used, so GPIO12/13 are free for UART2. */
#ifndef CAM_IR_ENABLE
#define CAM_IR_ENABLE               1
#endif
#ifndef CAM_IR_TX_GPIO
#define CAM_IR_TX_GPIO              12      /* -> transceiver TXD */
#endif
#ifndef CAM_IR_RX_GPIO
#define CAM_IR_RX_GPIO              13      /* <- transceiver RXD */
#endif
#define CAM_IR_UART_NUM             2
#define CAM_IR_RX_TIMEOUT_MS        100u

/* Wi-Fi CSI through-wall sensing. The CAM listens for CSI on every data frame
 * (promiscuous mode is already enabled for ESP-NOW RSSI) and broadcasts a
 * tiny probe at CAM_CSI_PROBE_HZ so peer links stay excited fast enough for
 * walking Doppler. Results go to the server on SWARM_UDP_PORT_CSI. */
#ifndef CAM_CSI_ENABLE
#define CAM_CSI_ENABLE              1
#endif
#ifndef CAM_PROMISCUOUS_ENABLE
#define CAM_PROMISCUOUS_ENABLE      1
#endif
#ifndef CAM_CSI_PROBE_HZ
#define CAM_CSI_PROBE_HZ            100
#endif
#define CAM_CSI_PROBE_PERIOD_MS     (1000u / (uint32_t)CAM_CSI_PROBE_HZ)
/* CSI uplink budget: each packet is 154 B and shares the weak 2.4 GHz uplink
 * with video/telemetry. 20 Hz is enough for the 1.5 s Doppler window. */
#ifndef CAM_CSI_UPLOAD_HZ
#define CAM_CSI_UPLOAD_HZ           3
#endif
#define CAM_CSI_UPLOAD_PERIOD_MS    (1000u / (uint32_t)CAM_CSI_UPLOAD_HZ)

/* Core assignment */
#define CAM_CORE_NET                0
#define CAM_CORE_CAMERA             1

/* Task priorities */
#define CAM_TASK_NET_PRIO           10
#define CAM_TASK_VIDEO_PRIO         7
#define CAM_TASK_UART_PRIO          9
#define CAM_TASK_CAMERA_PRIO        6

/* Network timing */
/* Camera mode hysteresis: tolerate Wi-Fi jitter without re-initialising the
 * camera (repeated deinit/init fragments PSRAM DMA buffers and kills video).
 * Flight failsafe is handled independently by the FC (200 ms). */
#define CAM_SERVER_LOSS_TIMEOUT_MS  5000u
/* How long a target sighting keeps the LED alarm blinking after the last
 * report (server flag, neighbour beacon or local EdgeCV detection). */
#define CAM_TARGET_ALERT_HOLD_MS    700u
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
#define CAM_SERVER_DEFAULT_FPS      8
#define CAM_SERVER_DEFAULT_QUALITY  50
#define CAM_AUTONOMOUS_FPS          15
#define CAM_AUTONOMOUS_QUALITY      12
/* On-board weapon CNN (autonomous mode, no server): the sliding-window sweep
 * advances inside this per-frame CPU budget and the last sweep result stays
 * valid for CAM_WEAPON_RESULT_TTL_MS so the LED alarm does not flicker. */
#define CAM_WEAPON_SCAN_BUDGET_MS   40u
#define CAM_WEAPON_RESULT_TTL_MS    1800u

/* UART extension types used between CAM and FC (same framing as FC UART) */
#define CAM_UART_TYPE_SWARM_BEACON  0x06u
#define CAM_UART_TYPE_SWARM_MISSION 0x07u
