#pragma once

#include <Arduino.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>

#include "protocol.h"

class SwarmEspNow;

/* Wi-Fi CSI collector: captures channel state for frames from known swarm
 * nodes and packages them for the server's wifi_sensing engine. */
class WifiCsi {
public:
    bool begin(uint8_t drone_id, uint8_t channel, SwarmEspNow *swarm);
    void poll(uint32_t now_ms);
    bool pop(WifiCsiPacket &out);
    uint32_t rxCount() const { return rx_frames_; }
    uint32_t txProbes() const { return tx_probes_; }
    uint32_t droppedCount() const { return dropped_; }
    bool enabled() const { return enabled_; }

private:
    static constexpr uint32_t kRingSize = 32;

    struct RingSlot {
        WifiCsiPacket pkt;
        bool used;
    };

    static void csiThunk(void *ctx, wifi_csi_info_t *info);
    void handleCsi(wifi_csi_info_t *info);
    void refreshApBssid();

    SwarmEspNow *swarm_ = nullptr;
    uint8_t ap_bssid_[6]{};
    bool ap_bssid_valid_ = false;
    uint32_t last_bssid_ms_ = 0;
    uint8_t drone_id_ = 0;
    uint8_t channel_ = 0;
    bool enabled_ = false;
    uint16_t seq_ = 0;
    uint16_t probe_seq_ = 0;
    uint32_t last_probe_ms_ = 0;
    uint32_t rx_frames_ = 0;
    uint32_t tx_probes_ = 0;
    uint32_t dropped_ = 0;
    RingSlot ring_[kRingSize]{};
    uint32_t head_ = 0;
    uint32_t tail_ = 0;
    portMUX_TYPE mux_ = portMUX_INITIALIZER_UNLOCKED;
};
