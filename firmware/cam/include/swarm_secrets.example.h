#pragma once

/* Copy this file to include/swarm_secrets.h (git-ignored) and fill in real
 * values. Never commit the populated secrets file. */

#define CAM_STA_SSID        "YOUR_SWARM_WIFI_SSID"
#define CAM_STA_PASS        "YOUR_STRONG_WIFI_PASSWORD"

/* Fixed IP of the server host. Only datagrams from this address are
 * accepted on the control UDP port. */
#define CAM_SERVER_IP       "192.168.0.216"

/* Shared HMAC-SHA256 control-auth key; must equal the server's
 * SWARM_AUTH_KEY. Generate with e.g. `openssl rand -hex 32`. */
#define CAM_AUTH_KEY        "REPLACE_WITH_RANDOM_SHARED_KEY"

/* Optional OTA password (ArduinoOTA/espota). Defaults to CAM_AUTH_KEY. */
// #define CAM_OTA_PASSWORD    "ANOTHER_STRONG_PASSWORD"

/* Optional field-provisioning SoftAP (disabled by default). */
// #define CAM_ENABLE_SOFTAP 1
// #define CAM_AP_SSID        "YOUR_CAM_AP_SSID"
// #define CAM_AP_PASS        "YOUR_STRONG_AP_PASSWORD"
