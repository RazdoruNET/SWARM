#pragma once

#include <stdint.h>

/* Debounced GPIO helper, physical red E-STOP button latch and transport
 * pouch (stow) state.
 *
 * Pure logic module (no Arduino dependencies) for host testing.  The main
 * firmware feeds raw GPIO levels and sends the UART ControlPackets.
 */

inline bool cam_gpio_logical_active(int raw_level, bool active_low) {
    return active_low ? (raw_level == 0) : (raw_level != 0);
}

class DebouncedInput {
public:
    void configure(bool active_low, uint32_t debounce_ms);
    /* Feed the raw GPIO level (0/1).  Returns the debounced logical level. */
    bool update(int raw_level, uint32_t now_ms);

    bool configured() const { return configured_; }
    bool active() const { return stable_; }
    bool changed() const { return changed_; }
    bool rising() const { return rising_; }
    bool falling() const { return falling_; }
    uint32_t lastChangeMs() const { return last_change_ms_; }

private:
    bool active_low_ = true;
    uint32_t debounce_ms_ = 0;
    bool configured_ = false;
    bool have_sample_ = false;
    bool last_raw_ = false;
    bool stable_ = false;
    uint32_t raw_since_ms_ = 0;
    uint32_t last_change_ms_ = 0;
    bool changed_ = false;
    bool rising_ = false;
    bool falling_ = false;
};

/* Red emergency-stop button.
 *
 * A debounced press latches ONE-WAY local E-STOP (motors stop, ARM blocked)
 * until:
 *   - the physical button is released (debounced), AND
 *   - an explicit server/operator reset is observed:
 *       * ControlPacket.reserved bit CAM_CTRL_RESERVED_ESTOP_RESET, or
 *       * CamConfigPacket.reserved bit CAM_CFG_RESERVED_ESTOP_RESET, or
 *       * explicit server E-STOP handshake: the server sent a ControlPacket
 *         with CTRL_FLAG_ESTOP while latched and then cleared it.
 * Normal server control traffic (ARM packets without E-STOP) can never
 * clear the latch accidentally.
 */
#define CAM_CTRL_RESERVED_ESTOP_RESET 0x80u
#define CAM_CFG_RESERVED_ESTOP_RESET  0x8000u

class RedButtonEstop {
public:
    void configure(bool active_low, uint32_t debounce_ms);
    /* Returns true on the debounced press edge that newly latched E-STOP. */
    bool update(int raw_gpio_level, uint32_t now_ms);

    /* Feed server state / explicit reset events.  Call every loop or on each
     * server packet; returns true when the latch is cleared. */
    bool applyReset(bool explicit_reset, bool server_estop_active,
                    uint32_t now_ms);

    bool configured() const { return button_.configured(); }
    bool latched() const { return latched_; }
    bool pressed() const { return button_.active(); }
    bool justLatched() const { return just_latched_; }
    bool justReleased() const { return just_released_; }
    bool justReset() const { return just_reset_; }
    bool serverEstopSeen() const { return server_estop_seen_; }
    bool resetPending() const {
        return explicit_reset_pending_ || server_estop_seen_;
    }
    uint32_t latchMs() const { return latch_ms_; }
    void hardReset();

private:
    DebouncedInput button_;
    bool latched_ = false;
    bool just_latched_ = false;
    bool just_released_ = false;
    bool just_reset_ = false;
    bool server_estop_seen_ = false;
    bool explicit_reset_pending_ = false;
    uint32_t latch_ms_ = 0;
    uint32_t last_reset_ms_ = 0;
};

/* Transport pouch ("подсумок") / case-closed switch.
 * Active (stowed) forces ARM/autostart blocking and motors disarmed. */
class PouchState {
public:
    void configure(bool active_low, uint32_t debounce_ms,
                   bool force_stowed = false);
    bool update(int raw_gpio_level, uint32_t now_ms);
    bool stowed() const { return force_stowed_ || input_.active(); }
    bool changed() const { return changed_; }
    bool armAllowed() const { return !stowed(); }
    bool forced() const { return force_stowed_; }
    bool configured() const { return configured_; }

private:
    DebouncedInput input_;
    bool force_stowed_ = false;
    bool configured_ = false;
    bool changed_ = false;
};
