#pragma once

#include <stdint.h>

#include "radar_uart_parser.h"
#include "vital_filter.h"

/* Two-axis pan/tilt positioner. Supports RC servos (LEDC 50 Hz) or
 * step/dir stepper drivers (A4988/TMC2208). Selected at compile time by
 * RADAR_V1_SCANNER_TYPE. */
class PanTilt {
public:
    void begin();
    void setTarget(float pan_deg, float tilt_deg);
    void update(); /* call at 1 kHz in stepper mode */
    bool atTarget() const;
    float panDeg() const;
    float tiltDeg() const;
    void setEnabled(bool en);
    void setOffsets(float pan_trim, float tilt_trim);

private:
#if RADAR_V1_SCANNER_TYPE == 0
    float pan_target_ = 0.0f;
    float tilt_target_ = 0.0f;
    void writeServo(uint8_t channel, float deg);
#else
    struct Axis {
        int step_pin;
        int dir_pin;
        int en_pin;
        int limit_pin;
        float steps_per_deg;
        volatile int32_t pos_steps;
        volatile int32_t target_steps;
        volatile int32_t max_steps;
    };
    Axis pan_ = {};
    Axis tilt_ = {};
    void axisBegin(Axis &a, int step_pin, int dir_pin, int en_pin, int limit_pin,
                   float gear_ratio);
    void axisStep(Axis &a);
    void axisHome(Axis &a, bool positive);
    bool axisAt(const Axis &a) const;
    volatile bool enabled_ = false;
#endif
    float pan_trim_ = 0.0f;
    float tilt_trim_ = 0.0f;
};

enum class ScannerState : uint8_t {
    Idle = 0,
    Scanning,
    Acquiring,
    LockedVital,
    LockedMotion,
};

struct ScanOutput {
    ScannerState state = ScannerState::Idle;
    uint8_t radar_state = 0; /* SWARM_RADAR_STATE_* */
    float pan_deg = 0.0f;
    float tilt_deg = 0.0f;
    bool have_target = false;
    bool target_vital = false;
    bool target_motion = false;
    bool target_is_uav = false;
    bool wind_reject = false;
    uint8_t target_count = 0;
    uint8_t confidence = 0;
    float breath_bpm = 0.0f;
    float heart_bpm = 0.0f;
    float distance_m = 0.0f;
};

class SectorScanner {
public:
    explicit SectorScanner(PanTilt &mount);

    void begin();
    void update(uint32_t now_ms, const RadarSample &s, const VitalResult &v);

    const ScanOutput &output() const { return out_; }
    bool busy() const { return out_.state != ScannerState::Idle; }
    void pause();
    void resume();

    void setSector(float pan_min, float pan_max, float tilt_min, float tilt_max,
                   float pan_step, float tilt_step);
    void manualMove(float pan_deg, float tilt_deg);
    void nextPoint();

private:
    PanTilt &mount_;
    ScanOutput out_;

    float pan_min_ = -45.0f;
    float pan_max_ = 45.0f;
    float tilt_min_ = -8.0f;
    float tilt_max_ = 16.0f;
    float pan_step_ = 3.0f;
    float tilt_step_ = 3.0f;

    float cur_pan_ = 0.0f;
    float cur_tilt_ = -8.0f;
    float next_pan_ = 0.0f;
    int8_t pan_dir_ = 1;
    bool paused_ = false;

    uint32_t dwell_start_ms_ = 0;
    uint32_t move_start_ms_ = 0;
    uint32_t state_since_ms_ = 0;
    uint32_t last_seen_ms_ = 0;
    uint32_t lock_start_ms_ = 0;
    uint32_t last_step_ms_ = 0;
    bool at_position_ = false;

    void setState(ScannerState st, uint32_t now_ms);
    void startScanning(uint32_t now_ms);
    void issueMove(float pan, float tilt, uint32_t now_ms);
};
