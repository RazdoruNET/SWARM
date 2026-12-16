#pragma once

#include <Arduino.h>

#include "cam_config.h"
#include "protocol.h"

/* IR fallback link for swarm coordination when the 2.4 GHz RF band is
 * suppressed (jammed) or otherwise silent.
 *
 * Hardware: an IrDA transceiver module (e.g. TFDU4101 / TFDU4301) wired to
 * UART2 on GPIO12 (TX) / GPIO13 (RX).  Frames are the same SwarmBeaconPacket
 * / SwarmMissionPacket payloads used over ESP-NOW, wrapped in a SwarmIrFrame
 * and authenticated with the shared HMAC tag.  The receiver is always
 * listening; transmission is enabled only while the fallback link is active.
 */
class SwarmIr {
public:
    using FrameCallback = void (*)(void *user, const SwarmIrFrame *frame);

    bool begin(uint8_t drone_id);
    void setCallback(FrameCallback cb, void *user) {
        cb_ = cb;
        cb_user_ = user;
    }
    void setActive(bool active) { active_ = active; }
    bool active() const { return active_; }

    bool sendBeacon(const SwarmBeaconPacket &pkt);
    bool sendMission(const SwarmMissionPacket &pkt);

    void poll(uint32_t now);

    uint32_t txFrames() const { return tx_frames_; }
    uint32_t rxFrames() const { return rx_frames_; }
    uint32_t crcErrors() const { return crc_errors_; }
    uint32_t framingErrors() const { return framing_errors_; }
    uint32_t lastRxMs() const { return last_rx_ms_; }

private:
    enum RxState : uint8_t {
        RX_SYNC0 = 0,
        RX_SYNC1,
        RX_LEN,
        RX_PAYLOAD,
        RX_CRC0,
        RX_CRC1,
    };

    bool sendSigned(uint8_t type, const void *packet, uint16_t packet_len);
    bool sendRawFrame(const uint8_t *payload, uint16_t len);
    void resetParser();
    bool feedByte(uint8_t b, SwarmIrFrame &out);

    bool begun_ = false;
    bool active_ = false;
    uint8_t drone_id_ = 1;
    uint16_t seq_ = 0;

    FrameCallback cb_ = nullptr;
    void *cb_user_ = nullptr;

    RxState state_ = RX_SYNC0;
    uint8_t len_ = 0;
    uint8_t idx_ = 0;
    uint8_t crc_lo_ = 0;
    uint8_t buffer_[sizeof(SwarmIrFrame)] = {};
    uint32_t last_byte_ms_ = 0;

    uint32_t tx_frames_ = 0;
    uint32_t rx_frames_ = 0;
    uint32_t crc_errors_ = 0;
    uint32_t framing_errors_ = 0;
    uint32_t last_rx_ms_ = 0;
};
