#include "swarm_espnow.h"

#include <string.h>

#include "swarm_auth.h"

namespace {
const uint8_t kBroadcastMac[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
constexpr uint32_t kNeighborFreshMs = 2000u;
constexpr uint32_t kSharedTargetFreshMs = 1000u;
} // namespace

SwarmEspNow *SwarmEspNow::s_instance = nullptr;

bool SwarmEspNow::begin(uint8_t channel, uint8_t drone_id) {
    s_instance = this;
    channel_ = channel;
    drone_id_ = drone_id;
    beacon_seq_ = (uint16_t)(millis() & 0xFFFFu);
    mission_seq_ = 0;

    memset(neighbors_, 0, sizeof(neighbors_));
    memset(rssi_cache_, 0, sizeof(rssi_cache_));
    memset(relay_history_, 0, sizeof(relay_history_));
    memset(known_macs_, 0, sizeof(known_macs_));
    rssi_cache_cursor_ = 0;
    relay_history_cursor_ = 0;
    known_mac_cursor_ = 0;
    has_last_mission_ = false;

    esp_err_t err = esp_now_init();
    if (err != ESP_OK && err != ESP_ERR_ESPNOW_INTERNAL) {
        Serial.printf("[SWARM] esp_now_init failed: %d\n", (int)err);
        return false;
    }
    err = esp_now_register_recv_cb(&SwarmEspNow::recvThunk);
    if (err != ESP_OK) {
        Serial.printf("[SWARM] register_recv_cb failed: %d\n", (int)err);
        return false;
    }
    esp_now_register_send_cb(&SwarmEspNow::sendThunk);

    esp_now_peer_info_t peer;
    memset(&peer, 0, sizeof(peer));
    memcpy(peer.peer_addr, kBroadcastMac, 6);
    peer.channel = channel_;
    peer.ifidx = WIFI_IF_STA;
    /* ESP-NOW link encryption is unicast-only, so broadcast frames are
     * authenticated at the application layer with HMAC-SHA256 (sendSigned /
     * handleRecv) instead of relying on the open broadcast link. */
    peer.encrypt = false;
    err = esp_now_add_peer(&peer);
    if (err != ESP_OK && err != ESP_ERR_ESPNOW_EXIST) {
        Serial.printf("[SWARM] add broadcast peer failed: %d\n", (int)err);
        return false;
    }

    /* Promiscuous RX is used only to capture the 802.11 RSSI of ESP-NOW
     * frames; the old two-argument ESP-NOW callback has no RSSI field. */
    wifi_promiscuous_filter_t filter;
    memset(&filter, 0, sizeof(filter));
    filter.filter_mask = WIFI_PROMIS_FILTER_MASK_DATA;
    /* Promiscuous RX is optional telemetry only; leaving it off keeps the
     * radio on the fast path and avoids RX/TX throughput collapse. */
#if CAM_PROMISCUOUS_ENABLE
    esp_wifi_set_promiscuous_filter(&filter);
    esp_wifi_set_promiscuous_rx_cb(&SwarmEspNow::promiscuousThunk);
    esp_wifi_set_promiscuous(true);
#else
    (void)filter;
#endif

    begun_ = true;
    Serial.printf("[SWARM] ESP-NOW ready, channel=%u drone_id=%u\n",
                  (unsigned)channel_, (unsigned)drone_id_);
    return true;
}

void SwarmEspNow::setLocalState(const SwarmLocalState &state) {
    portENTER_CRITICAL(&mux_);
    local_ = state;
    portEXIT_CRITICAL(&mux_);
}

bool SwarmEspNow::sendSigned(const void *data, size_t len) {
    if (!begun_ || data == nullptr || len + SWARM_AUTH_TAG_LEN > 250u) {
        return false;
    }
    uint8_t frame[250];
    memcpy(frame, data, len);
    if (!swarm_auth_tag(frame, len, frame + len)) {
        return false;
    }
    return esp_now_send(kBroadcastMac, frame, len + SWARM_AUTH_TAG_LEN) == ESP_OK;
}

bool SwarmEspNow::buildBeacon(SwarmBeaconPacket &pkt) {
    if (!begun_) {
        return false;
    }
    SwarmLocalState s;
    portENTER_CRITICAL(&mux_);
    s = local_;
    portEXIT_CRITICAL(&mux_);

    memset(&pkt, 0, sizeof(pkt));
    pkt.magic = SWARM_MAGIC_BEACON;
    pkt.version = SWARM_VERSION;
    pkt.drone_id = drone_id_;
    pkt.status = s.role;
    pkt.flags = s.beacon_flags;
    pkt.seq = beacon_seq_++;
    pkt.timestamp_ms = millis();
    for (int i = 0; i < 3; ++i) {
        pkt.vel_cms[i] = s.vel_cms[i];
    }
    pkt.yaw_cdeg = s.yaw_cdeg;
    pkt.altitude_mm = s.altitude_mm;
    pkt.battery_mv = s.battery_mv;
    pkt.dist_to_target_mm = s.dist_to_target_mm;
    pkt.ttl = SWARM_RELAY_DEFAULT_TTL;
    pkt.relay_id = drone_id_;
    pkt.crc16 = swarm_crc16_prefix(&pkt, offsetof(SwarmBeaconPacket, crc16));
    return true;
}

bool SwarmEspNow::sendBeaconPacket(const SwarmBeaconPacket &pkt) {
    const bool ok = sendSigned(&pkt, sizeof(pkt));
    if (ok) {
        ++tx_beacons_;
    }
    return ok;
}

bool SwarmEspNow::sendBeacon() {
    SwarmBeaconPacket pkt;
    if (!buildBeacon(pkt)) {
        return false;
    }
    return sendBeaconPacket(pkt);
}

bool SwarmEspNow::buildMission(SwarmMissionPacket &pkt) {
    if (!begun_) {
        return false;
    }
    SwarmLocalState s;
    portENTER_CRITICAL(&mux_);
    s = local_;
    portEXIT_CRITICAL(&mux_);

    memset(&pkt, 0, sizeof(pkt));
    pkt.magic = SWARM_MAGIC_SWARM_MISSION;
    pkt.version = SWARM_VERSION;
    pkt.drone_id = drone_id_;
    pkt.mode_flags = s.mission_mode_flags;
    pkt.ttl = SWARM_RELAY_DEFAULT_TTL;
    pkt.seq = mission_seq_++;
    pkt.timestamp_ms = millis();
    for (int i = 0; i < 3; ++i) {
        pkt.target_rel_cm[i] = s.target_rel_cm[i];
    }
    for (int i = 0; i < 2; ++i) {
        pkt.vel_cms[i] = s.vel_cms[i];
    }
    pkt.altitude_layer_mm = s.altitude_layer_mm;
    pkt.target_dist_mm = s.dist_to_target_mm;
    pkt.confidence = s.confidence;
    pkt.rssi_dbm = s.rssi_dbm;
    pkt.crc16 = swarm_crc16_prefix(&pkt, offsetof(SwarmMissionPacket, crc16));
    return true;
}

bool SwarmEspNow::sendMissionPacket(const SwarmMissionPacket &pkt) {
    return sendSigned(&pkt, sizeof(pkt));
}

bool SwarmEspNow::sendMission() {
    SwarmMissionPacket pkt;
    if (!buildMission(pkt)) {
        return false;
    }
    return sendMissionPacket(pkt);
}

void SwarmEspNow::noteIrBeacon(const SwarmBeaconPacket &pkt) {
    const uint32_t now = millis();
    portENTER_CRITICAL(&mux_);
    int slot = -1;
    int oldest = 0;
    uint32_t oldest_ms = 0xFFFFFFFFu;
    for (int i = 0; i < kMaxNeighbors; ++i) {
        if (neighbors_[i].used && pkt.drone_id != 0 &&
            neighbors_[i].drone_id == pkt.drone_id) {
            slot = i;
            break;
        }
        if (!neighbors_[i].used && slot < 0) {
            slot = i;
        }
        if (neighbors_[i].used && neighbors_[i].last_seen_ms < oldest_ms) {
            oldest_ms = neighbors_[i].last_seen_ms;
            oldest = i;
        }
    }
    if (slot < 0) {
        slot = oldest;
    }
    SwarmNeighbor &n = neighbors_[slot];
    memset(n.mac, 0, sizeof(n.mac));
    n.used = true;
    n.drone_id = pkt.drone_id;
    n.rssi = -55;
    n.last_seen_ms = now;
    n.status = pkt.status;
    n.flags = pkt.flags;
    n.altitude_mm = pkt.altitude_mm;
    n.battery_mv = pkt.battery_mv;
    n.dist_to_target_mm = pkt.dist_to_target_mm;
    n.via_ir = true;
    n.beacon = pkt;
    n.has_beacon = true;
    if ((pkt.flags & (BEACON_FLAG_TARGET_FOUND | BEACON_FLAG_SHARED_VISION)) == 0) {
        n.has_mission = false;
    }
    portEXIT_CRITICAL(&mux_);
    last_ir_rx_ms_ = now;
    ++rx_ir_beacons_;
}

void SwarmEspNow::noteIrMission(const SwarmMissionPacket &pkt) {
    const uint32_t now = millis();
    portENTER_CRITICAL(&mux_);
    last_mission_ = pkt;
    has_last_mission_ = true;
    for (int i = 0; i < kMaxNeighbors; ++i) {
        if (neighbors_[i].used && pkt.drone_id != 0 &&
            neighbors_[i].drone_id == pkt.drone_id) {
            neighbors_[i].last_seen_ms = now;
            neighbors_[i].dist_to_target_mm = pkt.target_dist_mm;
            neighbors_[i].altitude_mm = pkt.altitude_layer_mm;
            neighbors_[i].via_ir = true;
            neighbors_[i].mission = pkt;
            neighbors_[i].has_mission = true;
            neighbors_[i].mission_ms = now;
            break;
        }
    }
    portEXIT_CRITICAL(&mux_);
    last_ir_rx_ms_ = now;
    ++rx_ir_missions_;
}

bool SwarmEspNow::historySeenOrAdd(uint8_t origin_id, uint16_t msg_id) {
    bool seen = false;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < kRelayHistorySize; ++i) {
        if (relay_history_[i].used &&
            relay_history_[i].origin_id == origin_id &&
            relay_history_[i].msg_id == msg_id) {
            seen = true;
            break;
        }
    }
    if (!seen) {
        relay_history_[relay_history_cursor_].used = true;
        relay_history_[relay_history_cursor_].origin_id = origin_id;
        relay_history_[relay_history_cursor_].msg_id = msg_id;
        relay_history_cursor_ = (relay_history_cursor_ + 1) % kRelayHistorySize;
    }
    portEXIT_CRITICAL(&mux_);
    return seen;
}

bool SwarmEspNow::originateRelay(uint8_t kind, uint8_t origin_id, uint16_t msg_id,
                                 const void *payload, uint16_t len, uint8_t ttl) {
    if (!begun_ || payload == nullptr || len > SWARM_RELAY_PAYLOAD_MAX || ttl == 0) {
        return false;
    }
    if (historySeenOrAdd(origin_id, msg_id)) {
        return false;
    }

    SwarmRelayPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.magic = SWARM_MAGIC_RELAY;
    pkt.version = SWARM_VERSION;
    pkt.kind = kind;
    pkt.origin_id = origin_id;
    pkt.relay_id = drone_id_;
    pkt.msg_id = msg_id;
    pkt.ttl = ttl;
    pkt.hops = 0;
    pkt.payload_len = len;
    pkt.timestamp_ms = millis();
    memcpy(pkt.payload, payload, len);
    pkt.crc16 = swarm_relay_crc16(&pkt);

    const bool ok = sendSigned(&pkt, sizeof(pkt));
    if (ok) {
        ++relay_originated_;
    }
    return ok;
}

void SwarmEspNow::recordRssi(const uint8_t *mac, int8_t rssi) {
    if (mac == nullptr) {
        return;
    }
    const uint32_t now = millis();
    portENTER_CRITICAL(&mux_);
    /* Update existing cache entry or append at cursor. */
    int idx = -1;
    for (int i = 0; i < kRssiCacheSize; ++i) {
        if (rssi_cache_[i].used && memcmp(rssi_cache_[i].mac, mac, 6) == 0) {
            idx = i;
            break;
        }
    }
    if (idx < 0) {
        idx = rssi_cache_cursor_;
        rssi_cache_cursor_ = (rssi_cache_cursor_ + 1) % kRssiCacheSize;
        rssi_cache_[idx].used = true;
        memcpy(rssi_cache_[idx].mac, mac, 6);
    }
    rssi_cache_[idx].rssi = rssi;
    rssi_cache_[idx].timestamp_ms = now;

    /* Also update an already known neighbor immediately. */
    for (int i = 0; i < kMaxNeighbors; ++i) {
        if (neighbors_[i].used && memcmp(neighbors_[i].mac, mac, 6) == 0) {
            neighbors_[i].rssi = rssi;
            break;
        }
    }
    portEXIT_CRITICAL(&mux_);
}

int8_t SwarmEspNow::lookupRssi(const uint8_t *mac) const {
    if (mac == nullptr) {
        return -100;
    }
    const uint32_t now = millis();
    int8_t rssi = -100;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < kRssiCacheSize; ++i) {
        if (!rssi_cache_[i].used) {
            continue;
        }
        if (memcmp(rssi_cache_[i].mac, mac, 6) == 0 &&
            (uint32_t)(now - rssi_cache_[i].timestamp_ms) <= 1000u) {
            rssi = rssi_cache_[i].rssi;
            break;
        }
    }
    portEXIT_CRITICAL(&mux_);
    return rssi;
}

void SwarmEspNow::noteKnownMac(const uint8_t *mac, uint8_t drone_id) {
    if (mac == nullptr) {
        return;
    }
    const uint32_t now = millis();
    portENTER_CRITICAL(&mux_);
    int slot = -1;
    for (int i = 0; i < kKnownMacs; ++i) {
        if (known_macs_[i].used && memcmp(known_macs_[i].mac, mac, 6) == 0) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        for (int i = 0; i < kKnownMacs; ++i) {
            if (!known_macs_[i].used) {
                slot = i;
                break;
            }
        }
    }
    if (slot < 0) {
        slot = known_mac_cursor_;
        known_mac_cursor_ = (known_mac_cursor_ + 1) % kKnownMacs;
    }
    KnownMac &k = known_macs_[slot];
    k.used = true;
    memcpy(k.mac, mac, 6);
    if (drone_id != 0) {
        k.drone_id = drone_id;
    }
    k.last_seen_ms = now;
    portEXIT_CRITICAL(&mux_);
}

bool SwarmEspNow::isSwarmMac(const uint8_t mac[6]) const {
    if (mac == nullptr) {
        return false;
    }
    bool found = false;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < kKnownMacs; ++i) {
        if (known_macs_[i].used && memcmp(known_macs_[i].mac, mac, 6) == 0) {
            found = true;
            break;
        }
    }
    portEXIT_CRITICAL(&mux_);
    return found;
}

uint8_t SwarmEspNow::droneIdForMac(const uint8_t mac[6]) const {
    if (mac == nullptr) {
        return SWARM_DRONE_ID_BROADCAST;
    }
    uint8_t id = SWARM_DRONE_ID_BROADCAST;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < kKnownMacs; ++i) {
        if (known_macs_[i].used && memcmp(known_macs_[i].mac, mac, 6) == 0) {
            id = known_macs_[i].drone_id;
            break;
        }
    }
    portEXIT_CRITICAL(&mux_);
    return id;
}

void SwarmEspNow::handleBeacon(const uint8_t *mac, const SwarmBeaconPacket *pkt) {
    const int8_t rssi = lookupRssi(mac);
    const uint32_t now = millis();
    noteKnownMac(mac, pkt->drone_id);

    portENTER_CRITICAL(&mux_);
    int slot = -1;
    int oldest = 0;
    uint32_t oldest_ms = 0xFFFFFFFFu;
    for (int i = 0; i < kMaxNeighbors; ++i) {
        if (neighbors_[i].used &&
            (memcmp(neighbors_[i].mac, mac, 6) == 0 ||
             (pkt->drone_id != 0 && neighbors_[i].drone_id == pkt->drone_id))) {
            slot = i;
            break;
        }
        if (!neighbors_[i].used && slot < 0) {
            slot = i;
        }
        if (neighbors_[i].used && neighbors_[i].last_seen_ms < oldest_ms) {
            oldest_ms = neighbors_[i].last_seen_ms;
            oldest = i;
        }
    }
    if (slot < 0) {
        /* All slots used: expire the stalest neighbor. */
        slot = oldest;
    }
    SwarmNeighbor &n = neighbors_[slot];
    n.used = true;
    memcpy(n.mac, mac, 6);
    n.drone_id = pkt->drone_id;
    n.rssi = rssi;
    n.last_seen_ms = now;
    n.status = pkt->status;
    n.flags = pkt->flags;
    n.altitude_mm = pkt->altitude_mm;
    n.battery_mv = pkt->battery_mv;
    n.dist_to_target_mm = pkt->dist_to_target_mm;
    n.via_ir = false;
    n.beacon = *pkt;
    n.has_beacon = true;
    if ((pkt->flags & (BEACON_FLAG_TARGET_FOUND | BEACON_FLAG_SHARED_VISION)) == 0) {
        n.has_mission = false;
    }
    portEXIT_CRITICAL(&mux_);
    last_rx_ms_ = now;
    ++rx_beacons_;
}

void SwarmEspNow::handleMission(const uint8_t *mac, const SwarmMissionPacket *pkt) {
    const uint32_t now = millis();
    noteKnownMac(mac, pkt->drone_id);
    portENTER_CRITICAL(&mux_);
    last_mission_ = *pkt;
    has_last_mission_ = true;
    for (int i = 0; i < kMaxNeighbors; ++i) {
        if (neighbors_[i].used &&
            (memcmp(neighbors_[i].mac, mac, 6) == 0 ||
             (pkt->drone_id != 0 && neighbors_[i].drone_id == pkt->drone_id))) {
            neighbors_[i].last_seen_ms = now;
            neighbors_[i].dist_to_target_mm = pkt->target_dist_mm;
            neighbors_[i].altitude_mm = pkt->altitude_layer_mm;
            neighbors_[i].mission = *pkt;
            neighbors_[i].has_mission = true;
            neighbors_[i].mission_ms = now;
            break;
        }
    }
    portEXIT_CRITICAL(&mux_);
    last_rx_ms_ = now;
    ++rx_missions_;
}

void SwarmEspNow::handleRelay(const SwarmRelayPacket *pkt) {
    if (pkt->origin_id == drone_id_) {
        return;
    }
    last_rx_ms_ = millis();
    if (historySeenOrAdd(pkt->origin_id, pkt->msg_id)) {
        ++relay_dropped_;
        return;
    }
    if (pkt->ttl == 0) {
        return;
    }

    if (relay_cb_ != nullptr) {
        relay_cb_(relay_user_, pkt);
    }

    if (pkt->ttl > 1) {
        SwarmRelayPacket fwd = *pkt;
        fwd.ttl = (uint8_t)(pkt->ttl - 1);
        fwd.hops = (uint8_t)(pkt->hops + 1);
        fwd.relay_id = drone_id_;
        fwd.crc16 = swarm_relay_crc16(&fwd);
        if (sendSigned(&fwd, sizeof(fwd))) {
            ++relay_forwarded_;
        }
    }
}

void SwarmEspNow::handleRecv(const uint8_t *mac, const uint8_t *data, int data_len) {
    if (mac == nullptr || data == nullptr || data_len < 4) {
        return;
    }
    uint32_t magic = 0;
    memcpy(&magic, data, sizeof(magic));
    const int tag_len = (int)SWARM_AUTH_TAG_LEN;

    if (magic == SWARM_MAGIC_BEACON &&
        data_len == (int)sizeof(SwarmBeaconPacket) + tag_len) {
        SwarmBeaconPacket pkt;
        memcpy(&pkt, data, sizeof(pkt));
        if (!swarm_auth_verify(data, sizeof(pkt), data + sizeof(pkt))) {
            return;
        }
        if (swarm_validate_beacon(&pkt)) {
            handleBeacon(mac, &pkt);
        }
    } else if (magic == SWARM_MAGIC_SWARM_MISSION &&
               data_len == (int)sizeof(SwarmMissionPacket) + tag_len) {
        SwarmMissionPacket pkt;
        memcpy(&pkt, data, sizeof(pkt));
        if (!swarm_auth_verify(data, sizeof(pkt), data + sizeof(pkt))) {
            return;
        }
        if (swarm_validate_swarm_mission(&pkt)) {
            handleMission(mac, &pkt);
        }
    } else if (magic == SWARM_MAGIC_RELAY &&
               data_len == (int)sizeof(SwarmRelayPacket) + tag_len) {
        SwarmRelayPacket pkt;
        memcpy(&pkt, data, sizeof(pkt));
        if (!swarm_auth_verify(data, sizeof(pkt), data + sizeof(pkt))) {
            return;
        }
        if (swarm_validate_relay(&pkt)) {
            handleRelay(&pkt);
        }
    } else if (magic == SWARM_MAGIC_CSI_PROBE &&
               data_len == (int)sizeof(WifiCsiProbePacket)) {
        WifiCsiProbePacket probe;
        memcpy(&probe, data, sizeof(probe));
        if (swarm_validate_csi_probe(&probe)) {
            noteKnownMac(mac, probe.drone_id);
        }
    }
}

void SwarmEspNow::recvThunk(const uint8_t *mac, const uint8_t *data, int data_len) {
    if (s_instance != nullptr) {
        s_instance->handleRecv(mac, data, data_len);
    }
}

void SwarmEspNow::promiscuousThunk(void *buf, wifi_promiscuous_pkt_type_t type) {
    if (s_instance == nullptr || buf == nullptr || type != WIFI_PKT_DATA) {
        return;
    }
    const wifi_promiscuous_pkt_t *pkt = (const wifi_promiscuous_pkt_t *)buf;
    if (pkt->rx_ctrl.sig_len < 24) {
        return;
    }
    /* 802.11 header: fc(2) dur(2) addr1(6) addr2(6=source) addr3(6) */
    const uint8_t *src = pkt->payload + 10;
    s_instance->recordRssi(src, (int8_t)pkt->rx_ctrl.rssi);
}

void SwarmEspNow::sendThunk(const uint8_t *mac, esp_now_send_status_t status) {
    (void)mac;
    (void)status;
}

int SwarmEspNow::neighborCount() const {
    const uint32_t now = millis();
    int count = 0;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < kMaxNeighbors; ++i) {
        if (neighbors_[i].used &&
            (uint32_t)(now - neighbors_[i].last_seen_ms) <= kNeighborFreshMs) {
            ++count;
        }
    }
    portEXIT_CRITICAL(&mux_);
    return count;
}

bool SwarmEspNow::getNeighbor(int index, SwarmNeighbor &out) const {
    if (index < 0 || index >= kMaxNeighbors) {
        return false;
    }
    bool ok = false;
    portENTER_CRITICAL(&mux_);
    if (neighbors_[index].used) {
        out = neighbors_[index];
        ok = true;
    }
    portEXIT_CRITICAL(&mux_);
    return ok;
}

bool SwarmEspNow::nearestNeighbor(SwarmNeighbor &out) const {
    const uint32_t now = millis();
    bool found = false;
    int8_t best = -128;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < kMaxNeighbors; ++i) {
        if (!neighbors_[i].used) {
            continue;
        }
        if ((uint32_t)(now - neighbors_[i].last_seen_ms) > kNeighborFreshMs) {
            continue;
        }
        if (!found || neighbors_[i].rssi > best) {
            best = neighbors_[i].rssi;
            out = neighbors_[i];
            found = true;
        }
    }
    portEXIT_CRITICAL(&mux_);
    return found;
}

int8_t SwarmEspNow::bestRssi() const {
    SwarmNeighbor n;
    return nearestNeighbor(n) ? n.rssi : -100;
}

bool SwarmEspNow::anyNeighborTargetFound() const {
    const uint32_t now = millis();
    bool found = false;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < kMaxNeighbors; ++i) {
        if (!neighbors_[i].used) {
            continue;
        }
        if ((uint32_t)(now - neighbors_[i].last_seen_ms) > kNeighborFreshMs) {
            continue;
        }
        if ((neighbors_[i].flags & BEACON_FLAG_TARGET_FOUND) != 0) {
            found = true;
            break;
        }
    }
    portEXIT_CRITICAL(&mux_);
    return found;
}

int SwarmEspNow::freshNeighborIds(uint8_t *out, int max) const {
    if (out == nullptr || max <= 0) return 0;
    const uint32_t now = millis();
    int n = 0;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < kMaxNeighbors && n < max; ++i) {
        const SwarmNeighbor &nb = neighbors_[i];
        if (!nb.used || nb.drone_id == 0) continue;
        if ((uint32_t)(now - nb.last_seen_ms) > kNeighborFreshMs) continue;
        bool dup = false;
        for (int j = 0; j < n; ++j) {
            if (out[j] == nb.drone_id) { dup = true; break; }
        }
        if (!dup) out[n++] = nb.drone_id;
    }
    portEXIT_CRITICAL(&mux_);
    return n;
}

bool SwarmEspNow::freshNeighborTargetLowerId(uint8_t my_id) const {
    const uint32_t now = millis();
    bool lower = false;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < kMaxNeighbors; ++i) {
        const SwarmNeighbor &nb = neighbors_[i];
        if (!nb.used || nb.drone_id == 0) continue;
        if ((uint32_t)(now - nb.last_seen_ms) > kNeighborFreshMs) continue;
        if ((nb.flags & BEACON_FLAG_TARGET_FOUND) != 0 &&
            nb.drone_id < my_id) {
            lower = true;
            break;
        }
    }
    portEXIT_CRITICAL(&mux_);
    return lower;
}

bool SwarmEspNow::anyNeighborLost() const {
    const uint32_t now = millis();
    bool lost = false;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < kMaxNeighbors; ++i) {
        if (!neighbors_[i].used) {
            continue;
        }
        const uint32_t age = (uint32_t)(now - neighbors_[i].last_seen_ms);
        if (age > kNeighborFreshMs && age <= 10000u) {
            lost = true;
            break;
        }
    }
    portEXIT_CRITICAL(&mux_);
    return lost;
}

bool SwarmEspNow::bestNeighborSharedTarget(SharedTarget &out,
                                            SwarmMissionPacket *mission_out) const {
    const uint32_t now = millis();
    out = SharedTarget{};
    int best = -1;
    uint32_t best_ms = 0;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < kMaxNeighbors; ++i) {
        const SwarmNeighbor &n = neighbors_[i];
        if (!n.used || !n.has_mission || !n.has_beacon) {
            continue;
        }
        if ((uint32_t)(now - n.last_seen_ms) > kNeighborFreshMs ||
            (uint32_t)(now - n.mission_ms) > kSharedTargetFreshMs) {
            continue;
        }
        if ((n.mission.mode_flags & MISSION_FLAG_TARGET_FOUND) == 0) {
            continue;
        }
        /* Only direct witnesses: a peer that itself relays SHARED_VISION is
         * not used as a source, which stops the target hopping in loops. */
        if ((n.beacon.flags & BEACON_FLAG_TARGET_FOUND) == 0 ||
            (n.beacon.flags & BEACON_FLAG_SHARED_VISION) != 0) {
            continue;
        }
        if (best < 0 || (int32_t)(n.mission_ms - best_ms) > 0) {
            best = i;
            best_ms = n.mission_ms;
        }
    }
    if (best >= 0) {
        const SwarmNeighbor &n = neighbors_[best];
        out.valid = true;
        out.source_id = n.drone_id;
        out.source_yaw_cdeg = n.beacon.yaw_cdeg;
        out.source_rssi = n.rssi;
        out.rel_cm[0] = n.mission.target_rel_cm[0];
        out.rel_cm[1] = n.mission.target_rel_cm[1];
        out.rel_cm[2] = n.mission.target_rel_cm[2];
        out.dist_mm = n.mission.target_dist_mm;
        out.confidence = n.mission.confidence;
        if (mission_out != nullptr) {
            *mission_out = n.mission;
        }
    }
    portEXIT_CRITICAL(&mux_);
    return out.valid;
}

bool SwarmEspNow::lastNeighborMission(SwarmMissionPacket &out) const {
    bool ok = false;
    portENTER_CRITICAL(&mux_);
    if (has_last_mission_) {
        out = last_mission_;
        ok = true;
    }
    portEXIT_CRITICAL(&mux_);
    return ok;
}
