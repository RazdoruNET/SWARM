#pragma once

#include <Arduino.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>

#include "protocol.h"

struct SwarmLocalState {
    uint8_t role = SWARM_ROLE_SEARCH;
    uint8_t beacon_flags = 0;
    uint8_t mission_mode_flags = SWARM_MISSION_MODE_IDLE;
    int16_t vel_cms[3] = {0, 0, 0};
    int16_t yaw_cdeg = 0;
    uint16_t altitude_mm = 0;
    uint16_t battery_mv = 0;
    uint16_t dist_to_target_mm = SWARM_TARGET_NONE;
    int16_t target_rel_cm[3] = {0, 0, 0};
    uint16_t altitude_layer_mm = 0;
    uint8_t confidence = 0;
    int8_t rssi_dbm = 0;
};

struct SwarmNeighbor {
    bool used = false;
    uint8_t mac[6] = {0};
    uint8_t drone_id = 0;
    int8_t rssi = -100;
    uint32_t last_seen_ms = 0;
    uint8_t status = SWARM_ROLE_SEARCH;
    uint8_t flags = 0;
    uint16_t altitude_mm = 0;
    uint16_t battery_mv = 0;
    uint16_t dist_to_target_mm = SWARM_TARGET_NONE;
    bool has_beacon = false;
    bool via_ir = false;
    SwarmBeaconPacket beacon{};
    SwarmMissionPacket mission{};
    bool has_mission = false;
    uint32_t mission_ms = 0;
};

/* Contact fused from a neighbour's direct camera view (shared vision). */
struct SharedTarget {
    bool valid = false;
    uint8_t source_id = 0;
    int16_t source_yaw_cdeg = 0;
    int8_t source_rssi = -100;
    int16_t rel_cm[3] = {0, 0, 0};
    uint16_t dist_mm = SWARM_TARGET_NONE;
    uint8_t confidence = 0;
};

class SwarmEspNow {
public:
    using RelayCallback = void (*)(void *user, const SwarmRelayPacket *pkt);

    bool begin(uint8_t channel, uint8_t drone_id);
    void setRelayCallback(RelayCallback cb, void *user) {
        relay_cb_ = cb;
        relay_user_ = user;
    }

    void setLocalState(const SwarmLocalState &state);
    bool buildBeacon(SwarmBeaconPacket &out);
    bool sendBeaconPacket(const SwarmBeaconPacket &pkt);
    bool sendBeacon();
    bool buildMission(SwarmMissionPacket &out);
    bool sendMissionPacket(const SwarmMissionPacket &pkt);
    bool sendMission();

    /* IR fallback frames feed the same neighbor / mission tables. */
    void noteIrBeacon(const SwarmBeaconPacket &pkt);
    void noteIrMission(const SwarmMissionPacket &pkt);

    /* Originator / manual relay entry point. TTL is decremented per hop. */
    bool originateRelay(uint8_t kind, uint8_t origin_id, uint16_t msg_id,
                        const void *payload, uint16_t len,
                        uint8_t ttl = SWARM_RELAY_DEFAULT_TTL);

    int neighborCount() const;
    bool getNeighbor(int index, SwarmNeighbor &out) const;

    /* Source MACs of authenticated swarm traffic (beacons, missions, probes).
     * Used to keep Wi-Fi CSI capture limited to our own nodes. */
    bool isSwarmMac(const uint8_t mac[6]) const;
    uint8_t droneIdForMac(const uint8_t mac[6]) const;
    bool nearestNeighbor(SwarmNeighbor &out) const;
    int8_t bestRssi() const;
    bool anyNeighborTargetFound() const;

    /* Fresh neighbour IDs (for dead-hand leader election / takeover). */
    int freshNeighborIds(uint8_t *out, int max) const;
    bool freshNeighborTargetLowerId(uint8_t my_id) const;

    /* True when a previously seen neighbour went stale (link lost). */
    bool anyNeighborLost() const;

    /* Freshest direct-witness neighbour contact (beacon without
     * BEACON_FLAG_SHARED_VISION) in the neighbour's body frame. */
    bool bestNeighborSharedTarget(SharedTarget &out,
                                  SwarmMissionPacket *mission_out = nullptr) const;

    bool lastNeighborMission(SwarmMissionPacket &out) const;

    uint32_t relayForwarded() const { return relay_forwarded_; }
    uint32_t relayDropped() const { return relay_dropped_; }
    uint32_t relayOriginated() const { return relay_originated_; }
    uint32_t txBeacons() const { return tx_beacons_; }
    uint32_t rxBeacons() const { return rx_beacons_; }
    uint32_t rxMissions() const { return rx_missions_; }
    uint32_t lastRxMs() const { return last_rx_ms_; }
    uint32_t lastIrRxMs() const { return last_ir_rx_ms_; }
    uint32_t rxIrBeacons() const { return rx_ir_beacons_; }
    uint32_t rxIrMissions() const { return rx_ir_missions_; }

private:
    static constexpr int kMaxNeighbors = 8;
    static constexpr int kRssiCacheSize = 16;
    static constexpr int kRelayHistorySize = 32;
    static constexpr int kKnownMacs = 12;

    struct KnownMac {
        bool used = false;
        uint8_t mac[6] = {0};
        uint8_t drone_id = 0;
        uint32_t last_seen_ms = 0;
    };

    void noteKnownMac(const uint8_t *mac, uint8_t drone_id);

    struct RssiEntry {
        bool used = false;
        uint8_t mac[6] = {0};
        int8_t rssi = -100;
        uint32_t timestamp_ms = 0;
    };

    struct RelayHistoryEntry {
        bool used = false;
        uint8_t origin_id = 0;
        uint16_t msg_id = 0;
    };

    static void recvThunk(const uint8_t *mac, const uint8_t *data, int data_len);
    static void promiscuousThunk(void *buf, wifi_promiscuous_pkt_type_t type);
    static void sendThunk(const uint8_t *mac, esp_now_send_status_t status);

    void handleRecv(const uint8_t *mac, const uint8_t *data, int data_len);
    void handleBeacon(const uint8_t *mac, const SwarmBeaconPacket *pkt);
    void handleMission(const uint8_t *mac, const SwarmMissionPacket *pkt);
    void handleRelay(const SwarmRelayPacket *pkt);
    void recordRssi(const uint8_t *mac, int8_t rssi);
    int8_t lookupRssi(const uint8_t *mac) const;
    bool historySeenOrAdd(uint8_t origin_id, uint16_t msg_id);
    bool sendSigned(const void *data, size_t len);

    static SwarmEspNow *s_instance;

    uint8_t channel_ = 0;
    uint8_t drone_id_ = 1;
    bool begun_ = false;

    uint16_t beacon_seq_ = 0;
    uint16_t mission_seq_ = 0;
    uint32_t relay_forwarded_ = 0;
    uint32_t relay_dropped_ = 0;
    uint32_t relay_originated_ = 0;
    uint32_t tx_beacons_ = 0;
    uint32_t rx_beacons_ = 0;
    uint32_t rx_missions_ = 0;
    uint32_t rx_ir_beacons_ = 0;
    uint32_t rx_ir_missions_ = 0;
    volatile uint32_t last_rx_ms_ = 0;
    volatile uint32_t last_ir_rx_ms_ = 0;

    RelayCallback relay_cb_ = nullptr;
    void *relay_user_ = nullptr;

    mutable portMUX_TYPE mux_ = portMUX_INITIALIZER_UNLOCKED;
    SwarmLocalState local_{};
    SwarmNeighbor neighbors_[kMaxNeighbors]{};
    RssiEntry rssi_cache_[kRssiCacheSize]{};
    int rssi_cache_cursor_ = 0;
    KnownMac known_macs_[kKnownMacs]{};
    int known_mac_cursor_ = 0;
    RelayHistoryEntry relay_history_[kRelayHistorySize]{};
    int relay_history_cursor_ = 0;
    SwarmMissionPacket last_mission_{};
    bool has_last_mission_ = false;
};
