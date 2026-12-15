#include "tof_array.h"

#include "i2c_bus.h"

bool TofArray::begin() {
    static const uint8_t pins[SWARM_TOF_COUNT] = {
        TOF_XSHUT_DOWN_PIN, TOF_XSHUT_FRONT_PIN, TOF_XSHUT_LEFT_PIN,
        TOF_XSHUT_RIGHT_PIN, TOF_XSHUT_REAR_PIN,
    };

    for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
        sensors_[i].xshut_pin = pins[i];
        sensors_[i].address = (uint8_t)(TOF_ADDR_BASE + i);
        sensors_[i].present = false;
        sensors_[i].valid = false;
        sensors_[i].last_mm = SWARM_TOF_NONE;
        sensors_[i].last_update_ms = 0;
        pinMode(pins[i], OUTPUT);
        digitalWrite(pins[i], LOW);   /* all sensors in standby */
    }
    vTaskDelay(pdMS_TO_TICKS(2));

    int ok = 0;
    for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
        if (initOne(i)) {
            ++ok;
            Serial.printf("[TOF] ch%d addr=0x%02X OK\n", i, sensors_[i].address);
        } else {
            Serial.printf("[TOF] ch%d addr=0x%02X FAILED\n", i, sensors_[i].address);
        }
    }
    begun_ = true;
    return ok > 0;
}

bool TofArray::initOne(int index) {
    SensorState &s = sensors_[index];
    digitalWrite(s.xshut_pin, HIGH);
    vTaskDelay(pdMS_TO_TICKS(2));

    if (!i2cBusTake(pdMS_TO_TICKS(100))) {
        digitalWrite(s.xshut_pin, LOW);
        return false;
    }

    s.dev.setBus(&Wire);
    s.dev.setTimeout(50);
    bool ok = s.dev.init();
    if (ok) {
        s.dev.setAddress(s.address);
        s.dev.setDistanceMode(VL53L1X::Short);
        s.dev.setMeasurementTimingBudget((uint32_t)TOF_TIMING_BUDGET_MS * 1000u);
        s.dev.startContinuous(TOF_TIMING_BUDGET_MS);
    }
    i2cBusGive();

    if (!ok) {
        digitalWrite(s.xshut_pin, LOW);
        s.present = false;
        s.valid = false;
        return false;
    }

    s.present = true;
    s.valid = false;
    s.last_mm = SWARM_TOF_NONE;
    s.last_update_ms = 0;
    return true;
}

void TofArray::retryFailed() {
    if (!begun_) {
        return;
    }
    for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
        if (!sensors_[i].present) {
            digitalWrite(sensors_[i].xshut_pin, LOW);
            vTaskDelay(pdMS_TO_TICKS(2));
            if (initOne(i)) {
                Serial.printf("[TOF] ch%d retry OK\n", i);
            }
        }
    }
}

bool TofArray::poll() {
    bool updated = false;
    for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
        SensorState &s = sensors_[i];
        if (!s.present) {
            continue;
        }
        if (!i2cBusTake(pdMS_TO_TICKS(1))) {
            continue;
        }
        bool ready = s.dev.dataReady();
        if (ready) {
            uint16_t d = s.dev.read(false); /* non-blocking read + clear interrupt */
            i2cBusGive();
            if (d > 0 && d <= 4000) {
                s.last_mm = d;
                s.valid = true;
                s.last_update_ms = millis();
                updated = true;
            } else {
                s.valid = false;
            }
        } else {
            i2cBusGive();
        }
    }
    return updated;
}

bool TofArray::present(int index) const {
    return index >= 0 && index < (int)SWARM_TOF_COUNT && sensors_[index].present;
}

int TofArray::presentCount() const {
    int n = 0;
    for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
        if (sensors_[i].present) {
            ++n;
        }
    }
    return n;
}

uint16_t TofArray::lastDistanceMm(int index) const {
    if (!present(index) || !sensors_[index].valid) {
        return SWARM_TOF_NONE;
    }
    return sensors_[index].last_mm;
}

uint32_t TofArray::lastUpdateMs(int index) const {
    if (!present(index)) {
        return 0;
    }
    return sensors_[index].last_update_ms;
}

bool TofArray::fresh(int index, uint32_t now_ms) const {
    if (!present(index) || !sensors_[index].valid) {
        return false;
    }
    return (uint32_t)(now_ms - sensors_[index].last_update_ms) <= TOF_MAX_AGE_MS;
}

bool TofArray::allFresh(uint32_t now_ms) const {
    for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
        if (!fresh(i, now_ms)) {
            return false;
        }
    }
    return true;
}

bool TofArray::anyFresh(uint32_t now_ms) const {
    for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
        if (fresh(i, now_ms)) {
            return true;
        }
    }
    return false;
}

uint32_t TofArray::snapshotAgeMs(uint32_t now_ms) const {
    uint32_t worst_age = 0;
    bool any = false;
    for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
        if (!sensors_[i].present) {
            continue;
        }
        any = true;
        uint32_t age = (uint32_t)(now_ms - sensors_[i].last_update_ms);
        if (!sensors_[i].valid || age > worst_age) {
            worst_age = age;
        }
    }
    return any ? worst_age : 0xFFFFFFFFu;
}

void TofArray::snapshot(uint16_t out[5], uint32_t now_ms) const {
    for (int i = 0; i < (int)SWARM_TOF_COUNT; ++i) {
        if (fresh(i, now_ms)) {
            out[i] = sensors_[i].last_mm;
        } else {
            out[i] = SWARM_TOF_NONE;
        }
    }
}

AvoidanceVector TofArray::computeBumper(const uint16_t dist_mm[5],
                                        uint32_t snapshot_age_ms) const {
    AvoidanceVector out{};
    if (snapshot_age_ms > TOF_MAX_AGE_MS) {
        out.stale = true;
        return out;
    }

    auto add_repulsion = [&](uint16_t mm, float &axis_cdeg, float sign) {
        if (mm == SWARM_TOF_NONE) {
            return;
        }
        if (mm < BUMPER_EMERGENCY_MM) {
            out.emergency = true;
        }
        float d = (float)mm;
        if (d < BUMPER_D_MIN_MM) {
            d = BUMPER_D_MIN_MM;
        }
        if (d < BUMPER_D0_MM) {
            float mag = BUMPER_K_DEG_MM * (1.0f / d - 1.0f / BUMPER_D0_MM);
            if (mag > BUMPER_MAX_DEG) {
                mag = BUMPER_MAX_DEG;
            }
            axis_cdeg += sign * mag * 100.0f;
        }
    };

    /* Front obstacle -> pitch nose up / move back; rear -> nose down / forward */
    add_repulsion(dist_mm[SWARM_TOF_FRONT], out.pitch_cdeg, +1.0f);
    add_repulsion(dist_mm[SWARM_TOF_REAR], out.pitch_cdeg, -1.0f);
    /* Left obstacle -> roll right (positive); right obstacle -> roll left */
    add_repulsion(dist_mm[SWARM_TOF_LEFT], out.roll_cdeg, +1.0f);
    add_repulsion(dist_mm[SWARM_TOF_RIGHT], out.roll_cdeg, -1.0f);

    /* Down obstacle -> do not descend into floor */
    if (dist_mm[SWARM_TOF_DOWN] != SWARM_TOF_NONE &&
        dist_mm[SWARM_TOF_DOWN] < (uint16_t)BUMPER_FLOOR_GUARD_MM) {
        out.floor_guard = true;
    }
    return out;
}
