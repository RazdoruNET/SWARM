#include "wifi_csi.h"

#include <esp_now.h>
#include <esp_timer.h>
#include <string.h>

#include "cam_config.h"
#include "swarm_espnow.h"

namespace {
const uint8_t kCsiBroadcastMac[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
} // namespace

bool WifiCsi::begin(uint8_t drone_id, uint8_t channel, SwarmEspNow *swarm) {
    if (swarm == nullptr) {
        return false;
    }
    swarm_ = swarm;
    drone_id_ = drone_id;
    channel_ = channel;
    seq_ = 0;
    probe_seq_ = 0;
    rx_frames_ = 0;
    tx_probes_ = 0;
    dropped_ = 0;
    head_ = 0;
    tail_ = 0;
    memset(ring_, 0, sizeof(ring_));

    wifi_csi_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.lltf_en = true;
    cfg.htltf_en = true;
    cfg.stbc_htltf2_en = false;
    cfg.ltf_merge_en = true;
    cfg.channel_filter_en = false; /* keep adjacent subcarriers independent */
    cfg.manu_scale = false;
    cfg.shift = 0;

    if (esp_wifi_set_csi_rx_cb(&WifiCsi::csiThunk, this) != ESP_OK) {
        return false;
    }
    if (esp_wifi_set_csi_config(&cfg) != ESP_OK) {
        return false;
    }
    if (esp_wifi_set_csi(true) != ESP_OK) {
        return false;
    }
    enabled_ = true;
    last_probe_ms_ = millis() -
        (uint32_t)(((uint32_t)drone_id_ * 7u) % (uint32_t)CAM_CSI_PROBE_PERIOD_MS);
    refreshApBssid();
    last_bssid_ms_ = millis();
    return true;
}

void WifiCsi::refreshApBssid() {
    wifi_ap_record_t ap;
    if (esp_wifi_sta_get_ap_info(&ap) != ESP_OK) {
        return;
    }
    bool changed = !ap_bssid_valid_ || memcmp(ap_bssid_, ap.bssid, 6) != 0;
    if (!changed) {
        return;
    }
    portENTER_CRITICAL(&mux_);
    memcpy(ap_bssid_, ap.bssid, 6);
    ap_bssid_valid_ = true;
    portEXIT_CRITICAL(&mux_);
}

void WifiCsi::poll(uint32_t now_ms) {
    if (!enabled_) {
        return;
    }
    if ((uint32_t)(now_ms - last_bssid_ms_) >= 1000u) {
        last_bssid_ms_ = now_ms;
        refreshApBssid();
    }
    if ((uint32_t)(now_ms - last_probe_ms_) < (uint32_t)CAM_CSI_PROBE_PERIOD_MS) {
        return;
    }
    last_probe_ms_ = now_ms;
    WifiCsiProbePacket probe;
    memset(&probe, 0, sizeof(probe));
    probe.magic = SWARM_MAGIC_CSI_PROBE;
    probe.version = SWARM_VERSION;
    probe.drone_id = drone_id_;
    probe.seq = probe_seq_++;
    probe.crc16 = swarm_crc16_prefix(&probe, offsetof(WifiCsiProbePacket, crc16));
    if (esp_now_send(kCsiBroadcastMac, (const uint8_t *)&probe,
                     sizeof(probe)) == ESP_OK) {
        ++tx_probes_;
    }
}

bool WifiCsi::pop(WifiCsiPacket &out) {
    bool ok = false;
    portENTER_CRITICAL(&mux_);
    if (tail_ != head_) {
        out = ring_[tail_].pkt;
        ring_[tail_].used = false;
        tail_ = (tail_ + 1u) % kRingSize;
        ok = true;
    }
    portEXIT_CRITICAL(&mux_);
    return ok;
}

void WifiCsi::csiThunk(void *ctx, wifi_csi_info_t *info) {
    WifiCsi *self = (WifiCsi *)ctx;
    if (self != nullptr) {
        self->handleCsi(info);
    }
}

void WifiCsi::handleCsi(wifi_csi_info_t *info) {
    if (info == nullptr || info->buf == nullptr || info->len < 2) {
        return;
    }
    /* Keep only coherent links: the associated AP (beacons + downlink data,
     * enough for a single node to sense motion) and known swarm peers.
     * Promiscuous capture sees dozens of nearby MACs with 1-4 frames each,
     * which are useless for Doppler analysis. */
    bool is_ap = false;
    portENTER_CRITICAL(&mux_);
    is_ap = ap_bssid_valid_ && memcmp(info->mac, ap_bssid_, 6) == 0;
    portEXIT_CRITICAL(&mux_);
    if (!is_ap && (swarm_ == nullptr || !swarm_->isSwarmMac(info->mac))) {
        return;
    }
    uint32_t n = (uint32_t)info->len / 2u;
    if (n > SWARM_CSI_MAX_SUBCARRIERS) {
        n = SWARM_CSI_MAX_SUBCARRIERS;
    }
    if (n == 0) {
        return;
    }

    WifiCsiPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.magic = SWARM_MAGIC_CSI;
    pkt.version = SWARM_VERSION;
    pkt.drone_id = drone_id_;
    pkt.n_subcarriers = (uint8_t)n;
    pkt.flags = 0;
    if (info->first_word_invalid) {
        pkt.flags |= SWARM_CSI_FLAG_FIRST_WORD_INVALID;
    }
    if (info->rx_ctrl.sig_mode == 1u) {
        pkt.flags |= SWARM_CSI_FLAG_HT;
    }
    memcpy(pkt.tx_mac, info->mac, 6);
    pkt.seq = seq_++;
    pkt.timestamp_us = (uint32_t)info->rx_ctrl.timestamp;
    if (pkt.timestamp_us == 0u) {
        pkt.timestamp_us = (uint32_t)esp_timer_get_time();
    }
    pkt.rssi_dbm = (int8_t)info->rx_ctrl.rssi;
    pkt.noise_floor_dbm = (int8_t)info->rx_ctrl.noise_floor;
    pkt.channel = (uint8_t)info->rx_ctrl.channel;
    memcpy(pkt.csi, info->buf, n * 2u);
    pkt.crc16 = swarm_crc16_prefix(&pkt, offsetof(WifiCsiPacket, crc16));

    portENTER_CRITICAL(&mux_);
    if (((head_ + 1u) % kRingSize) == tail_) {
        tail_ = (tail_ + 1u) % kRingSize;
        ++dropped_;
    }
    ring_[head_].pkt = pkt;
    ring_[head_].used = true;
    head_ = (head_ + 1u) % kRingSize;
    ++rx_frames_;
    portEXIT_CRITICAL(&mux_);
}
