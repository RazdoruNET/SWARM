#include "scanner.h"

#include <Arduino.h>
#include <math.h>

#include "protocol.h"
#include "radar_v1_config.h"

namespace {

inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline bool elapsed(uint32_t now, uint32_t since, uint32_t ms) {
    return (uint32_t)(now - since) >= ms;
}

} // namespace

/* -------------------------------------------------------------------------- */
/*  PanTilt                                                                   */
/* -------------------------------------------------------------------------- */

void PanTilt::begin() {
#if RADAR_V1_SCANNER_TYPE == 0
    ledcSetup(0, 50, 16);
    ledcAttachPin(RADAR_V1_PAN_SERVO_PIN, 0);
    ledcSetup(1, 50, 16);
    ledcAttachPin(RADAR_V1_TILT_SERVO_PIN, 1);
    writeServo(0, 0.0f);
    writeServo(1, 0.0f);
#else
    axisBegin(pan_, RADAR_V1_PAN_STEP_PIN, RADAR_V1_PAN_DIR_PIN, RADAR_V1_PAN_EN_PIN,
              RADAR_V1_PAN_LIMIT_PIN, RADAR_V1_PAN_GEAR_RATIO);
    axisBegin(tilt_, RADAR_V1_TILT_STEP_PIN, RADAR_V1_TILT_DIR_PIN, RADAR_V1_TILT_EN_PIN,
              RADAR_V1_TILT_LIMIT_PIN, RADAR_V1_TILT_GEAR_RATIO);
    setEnabled(true);
#if RADAR_V1_STEPPER_HOMING
    axisHome(pan_, false);
    axisHome(tilt_, false);
#endif
    pan_.target_steps = 0;
    tilt_.target_steps = 0;
#endif
    pan_trim_ = 0.0f;
    tilt_trim_ = 0.0f;
}

void PanTilt::setOffsets(float pan_trim, float tilt_trim) {
    pan_trim_ = pan_trim;
    tilt_trim_ = tilt_trim;
}

void PanTilt::setEnabled(bool en) {
#if RADAR_V1_SCANNER_TYPE == 0
    (void)en;
#else
    enabled_ = en;
    /* A4988 / TMC2208 EN is active-low. */
    digitalWrite(pan_.en_pin, en ? LOW : HIGH);
    digitalWrite(tilt_.en_pin, en ? LOW : HIGH);
#endif
}

#if RADAR_V1_SCANNER_TYPE == 0

void PanTilt::writeServo(uint8_t channel, float deg) {
    const float d = clampf(deg, -90.0f, 90.0f);
    const float u = 1500.0f + (d / 90.0f) * 1000.0f;
    const float clamped_us = clampf(u, (float)RADAR_V1_SERVO_MIN_US,
                                    (float)RADAR_V1_SERVO_MAX_US);
    const uint32_t duty = (uint32_t)lroundf(clamped_us / 20000.0f * 65535.0f);
    ledcWrite(channel, duty);
}

void PanTilt::setTarget(float pan_deg, float tilt_deg) {
    pan_target_ = clampf(pan_deg + pan_trim_, -90.0f, 90.0f);
    tilt_target_ = clampf(tilt_deg + tilt_trim_, -90.0f, 90.0f);
    writeServo(0, pan_target_);
    writeServo(1, tilt_target_);
}

void PanTilt::update() {}

bool PanTilt::atTarget() const { return true; }

float PanTilt::panDeg() const { return pan_target_ - pan_trim_; }
float PanTilt::tiltDeg() const { return tilt_target_ - tilt_trim_; }

#else

void PanTilt::axisBegin(Axis &a, int step_pin, int dir_pin, int en_pin, int limit_pin,
                        float gear_ratio) {
    a.step_pin = step_pin;
    a.dir_pin = dir_pin;
    a.en_pin = en_pin;
    a.limit_pin = limit_pin;
    a.steps_per_deg = (RADAR_V1_STEPPER_STEPS_REV * RADAR_V1_STEPPER_MICROSTEP * gear_ratio) / 360.0f;
    a.pos_steps = 0;
    a.target_steps = 0;
    a.max_steps = (int32_t)(90.0f * a.steps_per_deg);
    pinMode(step_pin, OUTPUT);
    digitalWrite(step_pin, LOW);
    pinMode(dir_pin, OUTPUT);
    digitalWrite(dir_pin, LOW);
    pinMode(en_pin, OUTPUT);
    digitalWrite(en_pin, HIGH);
    pinMode(limit_pin, INPUT_PULLUP);
}

void PanTilt::axisStep(Axis &a) {
    if (a.pos_steps == a.target_steps) return;
    const int32_t delta = a.target_steps - a.pos_steps;
    digitalWrite(a.dir_pin, delta > 0 ? HIGH : LOW);
    digitalWrite(a.step_pin, HIGH);
    delayMicroseconds(5);
    digitalWrite(a.step_pin, LOW);
    a.pos_steps += (delta > 0) ? 1 : -1;
}

void PanTilt::axisHome(Axis &a, bool positive) {
    digitalWrite(a.dir_pin, positive ? HIGH : LOW);
    const uint32_t t0 = millis();
    while ((uint32_t)(millis() - t0) < 15000u) {
        if (digitalRead(a.limit_pin) == LOW) break;
        digitalWrite(a.step_pin, HIGH);
        delayMicroseconds(5);
        digitalWrite(a.step_pin, LOW);
        delayMicroseconds(400);
    }
    a.pos_steps = 0;
    a.target_steps = 0;
}

void PanTilt::setTarget(float pan_deg, float tilt_deg) {
    const float p = clampf(pan_deg + pan_trim_, -90.0f, 90.0f);
    const float t = clampf(tilt_deg + tilt_trim_, -90.0f, 90.0f);
    int32_t ps = (int32_t)lroundf(p * pan_.steps_per_deg);
    int32_t ts = (int32_t)lroundf(t * tilt_.steps_per_deg);
    ps = (int32_t)clampf((float)ps, (float)-pan_.max_steps, (float)pan_.max_steps);
    ts = (int32_t)clampf((float)ts, (float)-tilt_.max_steps, (float)tilt_.max_steps);
    pan_.target_steps = ps;
    tilt_.target_steps = ts;
}

void PanTilt::update() {
    if (!enabled_) return;
    axisStep(pan_);
    axisStep(tilt_);
}

bool PanTilt::atTarget() const {
    return pan_.pos_steps == pan_.target_steps && tilt_.pos_steps == tilt_.target_steps;
}

bool PanTilt::axisAt(const Axis &a) const { return a.pos_steps == a.target_steps; }

float PanTilt::panDeg() const { return (float)pan_.pos_steps / pan_.steps_per_deg - pan_trim_; }
float PanTilt::tiltDeg() const { return (float)tilt_.pos_steps / tilt_.steps_per_deg - tilt_trim_; }

#endif

/* -------------------------------------------------------------------------- */
/*  SectorScanner                                                             */
/* -------------------------------------------------------------------------- */

SectorScanner::SectorScanner(PanTilt &mount) : mount_(mount) {}

void SectorScanner::begin() {
    pan_min_ = RADAR_V1_SCAN_PAN_MIN_DEG;
    pan_max_ = RADAR_V1_SCAN_PAN_MAX_DEG;
    tilt_min_ = RADAR_V1_SCAN_TILT_MIN_DEG;
    tilt_max_ = RADAR_V1_SCAN_TILT_MAX_DEG;
    pan_step_ = RADAR_V1_SCAN_PAN_STEP_DEG;
    tilt_step_ = RADAR_V1_SCAN_TILT_STEP_DEG;
    cur_pan_ = pan_min_;
    cur_tilt_ = tilt_min_;
    next_pan_ = cur_pan_;
    pan_dir_ = 1;
    paused_ = false;
    at_position_ = false;
    out_ = ScanOutput{};
    out_.radar_state = SWARM_RADAR_STATE_SCAN;
    issueMove(cur_pan_, cur_tilt_, millis());
}

void SectorScanner::setSector(float pan_min, float pan_max, float tilt_min,
                              float tilt_max, float pan_step, float tilt_step) {
    pan_min_ = clampf(pan_min, -90.0f, 90.0f);
    pan_max_ = clampf(pan_max, pan_min_, 90.0f);
    tilt_min_ = clampf(tilt_min, -90.0f, 90.0f);
    tilt_max_ = clampf(tilt_max, tilt_min_, 90.0f);
    pan_step_ = clampf(pan_step, 1.0f, 45.0f);
    tilt_step_ = clampf(tilt_step, 1.0f, 45.0f);
    cur_pan_ = pan_min_;
    cur_tilt_ = tilt_min_;
    next_pan_ = cur_pan_;
    pan_dir_ = 1;
    issueMove(cur_pan_, cur_tilt_, millis());
    setState(ScannerState::Scanning, millis());
}

void SectorScanner::pause() {
    paused_ = true;
    setState(ScannerState::Idle, millis());
}

void SectorScanner::resume() {
    paused_ = false;
    startScanning(millis());
}

void SectorScanner::manualMove(float pan_deg, float tilt_deg) {
    cur_pan_ = clampf(pan_deg, -90.0f, 90.0f);
    cur_tilt_ = clampf(tilt_deg, -90.0f, 90.0f);
    issueMove(cur_pan_, cur_tilt_, millis());
    at_position_ = false;
    dwell_start_ms_ = millis();
}

void SectorScanner::setState(ScannerState st, uint32_t now_ms) {
    out_.state = st;
    state_since_ms_ = now_ms;
}

void SectorScanner::issueMove(float pan, float tilt, uint32_t now_ms) {
    mount_.setTarget(pan, tilt);
    move_start_ms_ = now_ms;
    at_position_ = false;
}

void SectorScanner::startScanning(uint32_t now_ms) {
    out_.have_target = false;
    out_.target_vital = false;
    out_.target_motion = false;
    out_.target_is_uav = false;
    out_.target_count = 0;
    out_.confidence = 0;
    out_.radar_state = SWARM_RADAR_STATE_SCAN;
    cur_pan_ = pan_min_;
    cur_tilt_ = tilt_min_;
    next_pan_ = cur_pan_;
    pan_dir_ = 1;
    issueMove(cur_pan_, cur_tilt_, now_ms);
    setState(ScannerState::Scanning, now_ms);
}

void SectorScanner::nextPoint() {
    /* Raster scan: serpentine pan at each tilt elevation. */
    float np = cur_pan_ + pan_dir_ * pan_step_;
    if (np > pan_max_ + 0.01f || np < pan_min_ - 0.01f) {
        pan_dir_ = (int8_t)-pan_dir_;
        np = clampf(cur_pan_, pan_min_, pan_max_);
        float nt = cur_tilt_ + tilt_step_;
        if (nt > tilt_max_ + 0.01f) nt = tilt_min_;
        cur_tilt_ = nt;
    } else {
        /* clamp to sector edge in case the step does not divide evenly */
        if (pan_dir_ > 0 && np + pan_step_ > pan_max_ + 0.01f) np = pan_max_;
        if (pan_dir_ < 0 && np - pan_step_ < pan_min_ - 0.01f) np = pan_min_;
    }
    cur_pan_ = clampf(np, pan_min_, pan_max_);
    next_pan_ = cur_pan_;
    issueMove(cur_pan_, cur_tilt_, millis());
}

void SectorScanner::update(uint32_t now_ms, const RadarSample &s, const VitalResult &v) {
    out_.pan_deg = mount_.panDeg();
    out_.tilt_deg = mount_.tiltDeg();
    out_.wind_reject = v.wind_reject;
    out_.breath_bpm = v.breath_bpm;
    out_.heart_bpm = v.heart_bpm;
    out_.confidence = v.confidence;
    out_.distance_m = s.distance_valid ? s.distance_m : 0.0f;

    if (paused_) {
        out_.state = ScannerState::Idle;
        out_.radar_state = SWARM_RADAR_STATE_IDLE;
        return;
    }

    switch (out_.state) {
    case ScannerState::Idle:
        startScanning(now_ms);
        break;

    case ScannerState::Scanning: {
        out_.radar_state = SWARM_RADAR_STATE_SCAN;
        out_.have_target = false;
        out_.target_vital = false;
        out_.target_motion = false;
        out_.target_is_uav = false;
        out_.target_count = 0;

        if (!at_position_) {
            if (mount_.atTarget() &&
                elapsed(now_ms, move_start_ms_, RADAR_V1_SERVO_SETTLE_MS)) {
                at_position_ = true;
                dwell_start_ms_ = now_ms;
            }
        }

        /* A stationary human gives presence + stable vital signs; wind/branches
         * are flagged by the spectral filter and do not stop the scan. */
        if (at_position_ && !v.wind_reject &&
            (v.valid || (s.presence && s.stationary) || v.motion_target)) {
            if (elapsed(now_ms, dwell_start_ms_, 150u)) {
                out_.have_target = s.presence || s.distance_valid || v.valid;
                out_.target_count = out_.have_target ? 1 : 0;
                setState(ScannerState::Acquiring, now_ms);
                out_.radar_state = SWARM_RADAR_STATE_VITAL;
                break;
            }
        }

        if (at_position_ && elapsed(now_ms, dwell_start_ms_, RADAR_V1_SCAN_DWELL_MS)) {
            nextPoint();
        }
        break;
    }

    case ScannerState::Acquiring: {
        out_.radar_state = SWARM_RADAR_STATE_VITAL;
        if (v.valid) {
            last_seen_ms_ = now_ms;
            lock_start_ms_ = now_ms;
            out_.have_target = true;
            out_.target_vital = true;
            out_.target_motion = false;
            out_.target_is_uav = false;
            out_.target_count = 1;
            setState(ScannerState::LockedVital, now_ms);
            out_.radar_state = SWARM_RADAR_STATE_LOCK;
            break;
        }
        if (v.motion_target) {
            last_seen_ms_ = now_ms;
            lock_start_ms_ = now_ms;
            out_.have_target = true;
            out_.target_vital = false;
            out_.target_motion = true;
            out_.target_is_uav = true;
            out_.target_count = 1;
            setState(ScannerState::LockedMotion, now_ms);
            out_.radar_state = SWARM_RADAR_STATE_TRACK;
            break;
        }
        if (v.wind_reject) {
            /* Branch sway: do not waste the vital acquisition window. */
            setState(ScannerState::Scanning, now_ms);
            at_position_ = true;
            dwell_start_ms_ = now_ms;
            break;
        }
        if (elapsed(now_ms, state_since_ms_, RADAR_V1_VITAL_ACQUIRE_MS)) {
            setState(ScannerState::Scanning, now_ms);
            at_position_ = true;
            dwell_start_ms_ = now_ms;
        }
        break;
    }

    case ScannerState::LockedVital: {
        out_.radar_state = SWARM_RADAR_STATE_LOCK;
        if (v.valid) {
            last_seen_ms_ = now_ms;
            out_.have_target = true;
            out_.target_vital = true;
            out_.target_motion = false;
            out_.target_is_uav = false;
            out_.target_count = 1;
        } else if (v.motion_target) {
            last_seen_ms_ = now_ms;
            out_.target_vital = false;
            out_.target_motion = true;
            out_.target_is_uav = true;
            setState(ScannerState::LockedMotion, now_ms);
            out_.radar_state = SWARM_RADAR_STATE_TRACK;
        } else if (elapsed(now_ms, last_seen_ms_, RADAR_V1_LOCK_LOSS_MS) ||
                   elapsed(now_ms, lock_start_ms_, RADAR_V1_LOCK_MAX_MS)) {
            startScanning(now_ms);
        }
        break;
    }

    case ScannerState::LockedMotion: {
        out_.radar_state = SWARM_RADAR_STATE_TRACK;
        if (v.valid) {
            last_seen_ms_ = now_ms;
            out_.target_vital = true;
            out_.target_motion = false;
            out_.target_is_uav = false;
            out_.target_count = 1;
            setState(ScannerState::LockedVital, now_ms);
            out_.radar_state = SWARM_RADAR_STATE_LOCK;
        } else if (v.motion_target || (s.presence && !s.stationary)) {
            last_seen_ms_ = now_ms;
            out_.have_target = true;
            out_.target_vital = false;
            out_.target_motion = true;
            out_.target_is_uav = true;
            out_.target_count = 1;
        } else if (elapsed(now_ms, last_seen_ms_, RADAR_V1_MOTION_HOLD_MS) ||
                   elapsed(now_ms, lock_start_ms_, RADAR_V1_LOCK_MAX_MS)) {
            startScanning(now_ms);
        }
        break;
    }
    }
}
