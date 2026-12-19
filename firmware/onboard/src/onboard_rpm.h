#pragma once

#include <stdint.h>

struct OnboardRpmSnapshot {
    bool valid;
    uint16_t rpm[4];
    uint8_t pole_pairs;
    uint16_t max_electrical_hz_x10;
};

void onboardRpmInit();
void onboardRpmSetMotorRpm(uint8_t motor, uint32_t rpm);
OnboardRpmSnapshot onboardRpmSnapshot(uint32_t now_ms);
void onboardRpmStartParser();
