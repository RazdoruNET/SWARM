#include "cam_safety.h"

void DebouncedInput::configure(bool active_low, uint32_t debounce_ms) {
    active_low_ = active_low;
    debounce_ms_ = debounce_ms;
    configured_ = true;
    have_sample_ = false;
    last_raw_ = false;
    stable_ = false;
    raw_since_ms_ = 0;
    last_change_ms_ = 0;
    changed_ = false;
    rising_ = false;
    falling_ = false;
}

bool DebouncedInput::update(int raw_level, uint32_t now_ms) {
    if (!configured_) {
        configure(true, 0);
    }
    const bool logical = cam_gpio_logical_active(raw_level, active_low_);
    changed_ = false;
    rising_ = false;
    falling_ = false;

    if (!have_sample_) {
        have_sample_ = true;
        last_raw_ = logical;
        raw_since_ms_ = now_ms;
        /* Start from the physical state on the first sample so a switch that
         * is already closed at boot (stowed) is seen after one debounce
         * interval, never silently as "open". */
        return stable_;
    }

    if (logical != last_raw_) {
        last_raw_ = logical;
        raw_since_ms_ = now_ms;
    }
    if (stable_ != last_raw_ &&
        (uint32_t)(now_ms - raw_since_ms_) >= debounce_ms_) {
        stable_ = last_raw_;
        changed_ = true;
        rising_ = stable_;
        falling_ = !stable_;
        last_change_ms_ = now_ms;
    }
    return stable_;
}

void RedButtonEstop::configure(bool active_low, uint32_t debounce_ms) {
    button_.configure(active_low, debounce_ms);
    hardReset();
}

void RedButtonEstop::hardReset() {
    latched_ = false;
    just_latched_ = false;
    just_released_ = false;
    just_reset_ = false;
    server_estop_seen_ = false;
    explicit_reset_pending_ = false;
    latch_ms_ = 0;
    last_reset_ms_ = 0;
}

bool RedButtonEstop::update(int raw_gpio_level, uint32_t now_ms) {
    const bool was_pressed = button_.active();
    button_.update(raw_gpio_level, now_ms);
    just_latched_ = false;
    just_released_ = false;
    just_reset_ = false;

    if (button_.active() && !latched_) {
        latched_ = true;
        just_latched_ = true;
        latch_ms_ = now_ms;
        server_estop_seen_ = false;
        explicit_reset_pending_ = false;
        return true;
    }
    if (!button_.active() && was_pressed && latched_) {
        just_released_ = true;
    }
    return false;
}

bool RedButtonEstop::applyReset(bool explicit_reset,
                                bool server_estop_active,
                                uint32_t now_ms) {
    if (!latched_) {
        return false;
    }
    if (explicit_reset) {
        explicit_reset_pending_ = true;
    }
    /* Physical release is mandatory: a stuck/shorted button or an operator
     * reset issued while the button is still held must not re-enable ARM. */
    if (button_.active()) {
        return false;
    }
    if (explicit_reset_pending_) {
        latched_ = false;
        server_estop_seen_ = false;
        explicit_reset_pending_ = false;
        just_reset_ = true;
        last_reset_ms_ = now_ms;
        return true;
    }
    if (server_estop_active) {
        server_estop_seen_ = true;
        return false;
    }
    if (!server_estop_seen_) {
        return false;
    }
    latched_ = false;
    server_estop_seen_ = false;
    just_reset_ = true;
    last_reset_ms_ = now_ms;
    return true;
}

void PouchState::configure(bool active_low, uint32_t debounce_ms,
                           bool force_stowed) {
    input_.configure(active_low, debounce_ms);
    force_stowed_ = force_stowed;
    configured_ = true;
    changed_ = false;
}

bool PouchState::update(int raw_gpio_level, uint32_t now_ms) {
    const bool before = stowed();
    input_.update(raw_gpio_level, now_ms);
    changed_ = (stowed() != before);
    return stowed();
}
