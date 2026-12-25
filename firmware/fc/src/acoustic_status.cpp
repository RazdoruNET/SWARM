#include "acoustic_status.h"

#include <Arduino.h>

namespace {
static uint32_t patternDuration(AcousticPattern pattern) {
    switch (pattern) {
    case ACOUSTIC_PATTERN_ACK:
        return 200u;
    case ACOUSTIC_PATTERN_TARGET_FOUND:
        return 310u;
    case ACOUSTIC_PATTERN_LINK_LOST:
        return 290u;
    case ACOUSTIC_PATTERN_MOTHERSHIP_OFFLINE:
        return 340u;
    case ACOUSTIC_PATTERN_LOW_BATTERY:
        return 350u;
    case ACOUSTIC_PATTERN_ESTOP:
        return 500u;
    case ACOUSTIC_PATTERN_ECHO_PING:
        return 25u;
    }
    return 200u;
}
}

void AcousticStatus::begin() {
    enabled_ = false;
    active_ = false;
    start_ms_ = 0;
    duration_ms_ = 0;
    phase_ms_ = 0;
}

void AcousticStatus::setEnabled(bool enabled) {
    if (!enabled) active_ = false;
    enabled_ = enabled;
}

bool AcousticStatus::trigger(AcousticPattern pattern) {
    if (!enabled_ || active_) {
        return false;
    }
    pattern_ = pattern;
    duration_ms_ = patternDuration(pattern);
    start_ms_ = millis();
    phase_ms_ = 0;
    active_ = true;
    return true;
}

void AcousticStatus::update(uint32_t now_ms) {
    if (!active_) {
        return;
    }
    phase_ms_ = now_ms - start_ms_;
    if (phase_ms_ >= duration_ms_) {
        active_ = false;
        phase_ms_ = 0;
    }
}

bool AcousticStatus::busy() const {
    return active_;
}

uint16_t AcousticStatus::applyThrottleGuard(
    uint16_t base_throttle,
    uint16_t pulse_throttle) const {
    if (!enabled_) {
        return base_throttle;
    }
    constexpr uint16_t kSafeDelta = 40u;
    const uint16_t lo =
        base_throttle > kSafeDelta ? base_throttle - kSafeDelta : 0u;
    const uint16_t hi =
        base_throttle < (1000u - kSafeDelta)
            ? base_throttle + kSafeDelta
            : 1000u;
    if (pulse_throttle < lo) return lo;
    if (pulse_throttle > hi) return hi;
    return pulse_throttle;
}
