#pragma once

#include <stdint.h>

#include "protocol.h"

/* RS-485 half-duplex link on UART0 (ESP32-S3) with DE control. */
class Rs485Link {
public:
    bool begin();
    bool send(uint8_t type, const void *payload, uint16_t len);
    bool sendTrack(const RadarTrackPacket &pkt);
    bool sendStatus(const RadarStatusPacket &pkt);
    uint32_t tx_count() const { return tx_count_; }
    uint32_t tx_errors() const { return tx_errors_; }

private:
    uint32_t tx_count_ = 0;
    uint32_t tx_errors_ = 0;
};
