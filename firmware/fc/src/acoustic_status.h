#pragma once

#include <stdint.h>

enum AcousticPattern : uint8_t {
    ACOUSTIC_PATTERN_ACK = 0,
    ACOUSTIC_PATTERN_TARGET_FOUND,
    ACOUSTIC_PATTERN_LINK_LOST,
    ACOUSTIC_PATTERN_MOTHERSHIP_OFFLINE,
    ACOUSTIC_PATTERN_LOW_BATTERY,
    ACOUSTIC_PATTERN_ESTOP,
    ACOUSTIC_PATTERN_ECHO_PING,
};

struct AcousticStatusConfig {
    bool enabled = false;
    uint16_t safe_throttle_delta = 0;
    uint16_t min_armed_throttle = 450;
};

class AcousticStatus {
public:
    void begin();
    void setEnabled(bool enabled);
    bool trigger(AcousticPattern pattern);
    void update(uint32_t now_ms);
    bool busy() const;

    uint16_t applyThrottleGuard(uint16_t base_throttle,
                                uint16_t pulse_throttle) const;

private:
    bool enabled_ = false;
    bool active_ = false;
    AcousticPattern pattern_ = ACOUSTIC_PATTERN_ACK;
    uint32_t start_ms_ = 0;
    uint32_t duration_ms_ = 0;
    uint32_t phase_ms_ = 0;
};
