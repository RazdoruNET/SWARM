#pragma once

#include <Arduino.h>
#include <Wire.h>

// Shared I2C bus (GPIO 21/22) guard. The mutex instance lives in main.cpp.
extern SemaphoreHandle_t g_i2c_mutex;

inline bool i2cBusTake(TickType_t timeout = pdMS_TO_TICKS(5)) {
    return g_i2c_mutex != nullptr && xSemaphoreTake(g_i2c_mutex, timeout) == pdTRUE;
}

inline void i2cBusGive() {
    if (g_i2c_mutex != nullptr) {
        xSemaphoreGive(g_i2c_mutex);
    }
}
