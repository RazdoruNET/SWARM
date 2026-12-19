#include "cqb_nav.h"

#include <math.h>

namespace {
inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float dist2d(float x0, float y0, float x1, float y1) {
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    return sqrtf(dx * dx + dy * dy);
}
} // namespace

void CqbNav::reset() {
    clearRoute();
    route_done_ = false;
    state_ = CQB_STATE_IDLE;
    phase_ = CQB_PHASE_IDLE;
    last_target_ = CqbTarget{};
    have_target_ = false;
    target_rx_ms_ = 0;
    route_start_ms_ = 0;
    waypoint_start_ms_ = 0;
    hold_until_ms_ = 0;
    last_update_ms_ = 0;
    have_last_ms_ = false;
    leg_start_x_ = 0.0f;
    leg_start_y_ = 0.0f;
    leg_progress_m_ = 0.0f;
    last_throttle_ = CQB_HOVER_THROTTLE;
}

void CqbNav::setRole(uint8_t role, uint8_t pair_size) {
    role_ = (role == CQB_ROLE_WING) ? CQB_ROLE_WING : CQB_ROLE_LEAD;
    if (pair_size < 1) pair_size = 1;
    if (pair_size > 2) pair_size = 2;
    pair_size_ = pair_size;
}

void CqbNav::clearRoute() {
    route_count_ = 0;
    wp_index_ = 0;
    auto_route_ = false;
    route_active_ = false;
    hold_until_ms_ = 0;
    leg_start_x_ = 0.0f;
    leg_start_y_ = 0.0f;
    leg_progress_m_ = 0.0f;
}

void CqbNav::setTarget(const CqbTarget &target) {
    last_target_ = target;
    have_target_ = target.valid;
    target_rx_ms_ = target.rx_ms;
    if (have_target_ && target_rx_ms_ == 0) {
        target_rx_ms_ = last_update_ms_;
    }
}

void CqbNav::clearTarget() {
    last_target_ = CqbTarget{};
    have_target_ = false;
    target_rx_ms_ = 0;
}

bool CqbNav::addWaypoint(const CqbWaypoint &wp) {
    if (route_count_ >= CQB_MAX_WAYPOINTS) {
        return false;
    }
    for (int i = route_count_ - 1; i >= 0 && i >= route_count_ - 2; --i) {
        if (dist2d(waypoints_[i].x_m, waypoints_[i].y_m, wp.x_m, wp.y_m) < 0.12f) {
            return false;
        }
    }
    waypoints_[route_count_++] = wp;
    return true;
}

bool CqbNav::planRoomEntry(const CqbTarget &target, float origin_x_m,
                           float origin_y_m, uint8_t contacts_in_room,
                           bool urgent) {
    clearRoute();
    route_done_ = false;
    state_ = CQB_STATE_IDLE;
    phase_ = CQB_PHASE_IDLE;
    auto_route_ = true;

    last_target_ = target;
    have_target_ = target.valid;
    target_rx_ms_ = target.rx_ms;
    if (have_target_ && target_rx_ms_ == 0) {
        target_rx_ms_ = last_update_ms_;
    }

    const float tx = target.x_m;
    const float ty = target.y_m;
    float dx = tx - origin_x_m;
    float dy = ty - origin_y_m;
    float dist = sqrtf(dx * dx + dy * dy);
    float dirx = 1.0f;
    float diry = 0.0f;
    if (dist > 1e-3f) {
        dirx = dx / dist;
        diry = dy / dist;
    } else {
        dist = 0.0f;
    }
    const float leftx = -diry;
    const float lefty = dirx;
    const float side = (role_ == CQB_ROLE_LEAD) ? 1.0f : -1.0f;

    float standoff = CQB_ROOM_STANDOFF_M;
    if (dist < 1.2f) {
        standoff = dist * 0.5f;
    }
    if (standoff < 0.25f) {
        standoff = 0.25f;
    }
    const float outx = tx - dirx * standoff;
    const float outy = ty - diry * standoff;

    /* Snake/column movement on a long approach corridor. */
    if (dist > CQB_SNAKE_MIN_DIST_M) {
        const float sx = origin_x_m + dirx * 0.35f;
        const float sy = origin_y_m + diry * 0.35f;
        const float ex = outx - dirx * 0.50f;
        const float ey = outy - diry * 0.50f;
        const float seg_len = dist2d(sx, sy, ex, ey);
        int n = (int)(seg_len / CQB_SNAKE_SPACING_M);
        if (n < 2) n = 2;
        if (n > 12) n = 12;
        for (int i = 0; i < n; ++i) {
            const float t = (float)(i + 1) / (float)(n + 1);
            const float px = sx + (ex - sx) * t;
            const float py = sy + (ey - sy) * t;
            float lat = CQB_FORMATION_AMP_M * side;
            if ((i % 2) == 1) {
                lat += CQB_SNAKE_AMP_M;
            }
            CqbWaypoint wp;
            wp.x_m = px + leftx * lat;
            wp.y_m = py + lefty * lat;
            wp.tactic = CQB_TACTIC_SNAKE;
            wp.radius_m = 0.30f;
            wp.speed_scale = CQB_SPEED_FULL;
            addWaypoint(wp);
        }
    }

    /* Slice-the-pie arc around the corner outside the room. */
    if (!(urgent && contacts_in_room > 0)) {
        const float lat_muls[2] = {CQB_SLICE_FAR_LAT_M, CQB_SLICE_NEAR_LAT_M};
        for (int i = 0; i < 2; ++i) {
            CqbWaypoint wp;
            wp.x_m = outx + leftx * side * lat_muls[i] - dirx * CQB_SLICE_BACK_M;
            wp.y_m = outy + lefty * side * lat_muls[i] - diry * CQB_SLICE_BACK_M;
            wp.tactic = CQB_TACTIC_SLICE;
            wp.radius_m = CQB_SLICE_RADIUS_M;
            wp.face_valid = true;
            wp.face_x_m = tx;
            wp.face_y_m = ty;
            wp.speed_scale = CQB_SPEED_SLOW;
            addWaypoint(wp);
        }
    }

    /* Stack outside the door; wing stacks behind the lead on the same side. */
    CqbWaypoint stack;
    if (role_ == CQB_ROLE_WING) {
        stack.x_m = outx - dirx * CQB_WING_STACK_BACK_M -
                    leftx * side * CQB_WING_STACK_LAT_M;
        stack.y_m = outy - diry * CQB_WING_STACK_BACK_M -
                    lefty * side * CQB_WING_STACK_LAT_M;
    } else {
        stack.x_m = outx + leftx * side * CQB_STACK_LAT_M;
        stack.y_m = outy + lefty * side * CQB_STACK_LAT_M;
    }
    stack.tactic = (contacts_in_room > 0) ? CQB_TACTIC_BREACH : CQB_TACTIC_STACK;
    stack.radius_m = CQB_STACK_RADIUS_M;
    stack.hold_ms = (contacts_in_room > 0) ? (uint16_t)CQB_BREACH_HOLD_MS : 0u;
    stack.face_valid = true;
    stack.face_x_m = tx;
    stack.face_y_m = ty;
    stack.speed_scale = CQB_SPEED_ROOM;
    addWaypoint(stack);

    /* Entry point just inside the threshold; target is the room anchor. */
    float entry_back = CQB_ENTRY_BACK_M;
    if (standoff * 0.5f < entry_back) {
        entry_back = standoff * 0.5f;
    }
    CqbWaypoint entry;
    entry.x_m = tx - dirx * entry_back;
    entry.y_m = ty - diry * entry_back;
    entry.tactic = CQB_TACTIC_ENTRY;
    entry.radius_m = CQB_ENTRY_RADIUS_M;
    entry.face_valid = true;
    entry.face_x_m = tx;
    entry.face_y_m = ty;
    entry.speed_scale = CQB_SPEED_ROOM;
    addWaypoint(entry);

    if (pair_size_ >= 2) {
        /* Per-role room sector with carousel bound/cover alternation:
         * lead holds at the far sector point, wing holds at the near one. */
        CqbWaypoint near_wp;
        near_wp.x_m = tx + leftx * side * CQB_SECTOR_LAT_M - dirx * 0.25f;
        near_wp.y_m = ty + lefty * side * CQB_SECTOR_LAT_M - diry * 0.25f;
        near_wp.tactic = CQB_TACTIC_CAROUSEL;
        near_wp.radius_m = CQB_ROOM_RADIUS_M;
        near_wp.hold_ms = (role_ == CQB_ROLE_WING) ? (uint16_t)CQB_CAROUSEL_HOLD_MS : 0u;
        near_wp.face_valid = true;
        near_wp.face_x_m = tx;
        near_wp.face_y_m = ty;
        near_wp.speed_scale = CQB_SPEED_ROOM;
        addWaypoint(near_wp);

        CqbWaypoint far_wp;
        far_wp.x_m = tx + leftx * side * CQB_SECTOR_LAT_M + dirx * 0.30f;
        far_wp.y_m = ty + lefty * side * CQB_SECTOR_LAT_M + diry * 0.30f;
        far_wp.tactic = CQB_TACTIC_CAROUSEL;
        far_wp.radius_m = CQB_ROOM_RADIUS_M;
        far_wp.hold_ms = (role_ == CQB_ROLE_LEAD) ? (uint16_t)CQB_CAROUSEL_HOLD_MS : 0u;
        far_wp.face_valid = true;
        far_wp.face_x_m = tx;
        far_wp.face_y_m = ty;
        far_wp.speed_scale = CQB_SPEED_ROOM;
        addWaypoint(far_wp);

        CqbWaypoint center_wp;
        center_wp.x_m = tx;
        center_wp.y_m = ty;
        center_wp.tactic = CQB_TACTIC_CAROUSEL;
        center_wp.radius_m = CQB_ENTRY_RADIUS_M;
        center_wp.face_valid = true;
        center_wp.face_x_m = tx;
        center_wp.face_y_m = ty;
        center_wp.speed_scale = CQB_SPEED_ROOM;
        addWaypoint(center_wp);
    } else {
        CqbWaypoint a;
        a.x_m = tx - leftx * 0.40f + dirx * 0.25f;
        a.y_m = ty - lefty * 0.40f + diry * 0.25f;
        a.tactic = CQB_TACTIC_ENTRY;
        a.radius_m = CQB_ROOM_RADIUS_M;
        a.speed_scale = CQB_SPEED_ROOM;
        addWaypoint(a);

        CqbWaypoint b;
        b.x_m = tx + leftx * 0.40f + dirx * 0.25f;
        b.y_m = ty + lefty * 0.40f + diry * 0.25f;
        b.tactic = CQB_TACTIC_ENTRY;
        b.radius_m = CQB_ROOM_RADIUS_M;
        b.speed_scale = CQB_SPEED_ROOM;
        addWaypoint(b);

        CqbWaypoint c;
        c.x_m = tx;
        c.y_m = ty;
        c.tactic = CQB_TACTIC_ENTRY;
        c.radius_m = CQB_ENTRY_RADIUS_M;
        c.face_valid = true;
        c.face_x_m = tx;
        c.face_y_m = ty;
        c.speed_scale = CQB_SPEED_ROOM;
        addWaypoint(c);
    }
    return route_count_ > 0;
}

void CqbNav::planSnakeCorridor(float from_x_m, float from_y_m,
                               float to_x_m, float to_y_m) {
    clearRoute();
    route_done_ = false;
    state_ = CQB_STATE_IDLE;
    phase_ = CQB_PHASE_IDLE;
    auto_route_ = false;

    const float dx = to_x_m - from_x_m;
    const float dy = to_y_m - from_y_m;
    const float len = sqrtf(dx * dx + dy * dy);
    if (len < 1e-3f) {
        return;
    }
    const float dirx = dx / len;
    const float diry = dy / len;
    const float leftx = -diry;
    const float lefty = dirx;
    const float side = (role_ == CQB_ROLE_LEAD) ? 1.0f : -1.0f;

    int n = (int)(len / CQB_SNAKE_SPACING_M);
    if (n < 2) n = 2;
    if (n > 16) n = 16;

    for (int i = 0; i < n; ++i) {
        const float t = (float)(i + 1) / (float)n;
        const float px = from_x_m + dx * t;
        const float py = from_y_m + dy * t;
        float lat = CQB_FORMATION_AMP_M * side;
        if ((i % 2) == 1) {
            lat += CQB_SNAKE_AMP_M;
        }
        CqbWaypoint wp;
        wp.x_m = px + leftx * lat;
        wp.y_m = py + lefty * lat;
        wp.tactic = CQB_TACTIC_SNAKE;
        wp.radius_m = 0.30f;
        wp.speed_scale = CQB_SPEED_FULL;
        addWaypoint(wp);
    }
}

void CqbNav::planCarousel(float center_x_m, float center_y_m, float radius_m,
                          uint8_t cycles) {
    clearRoute();
    route_done_ = false;
    state_ = CQB_STATE_IDLE;
    phase_ = CQB_PHASE_IDLE;
    auto_route_ = false;

    if (radius_m < 0.1f) radius_m = 0.1f;
    if (cycles < 1) cycles = 1;
    if (cycles > 4) cycles = 4;
    const float side = (role_ == CQB_ROLE_LEAD) ? 1.0f : -1.0f;

    for (uint8_t c = 0; c < cycles; ++c) {
        CqbWaypoint bound_wp;
        bound_wp.x_m = center_x_m + radius_m * 0.5f;
        bound_wp.y_m = center_y_m + radius_m * side;
        bound_wp.tactic = CQB_TACTIC_CAROUSEL;
        bound_wp.radius_m = 0.25f;
        bound_wp.hold_ms = (role_ == CQB_ROLE_WING) ? (uint16_t)CQB_CAROUSEL_HOLD_MS : 0u;
        bound_wp.face_valid = true;
        bound_wp.face_x_m = center_x_m;
        bound_wp.face_y_m = center_y_m;
        bound_wp.speed_scale = CQB_SPEED_ROOM;
        if (route_count_ < CQB_MAX_WAYPOINTS) {
            waypoints_[route_count_++] = bound_wp;
        }

        CqbWaypoint cover_wp;
        cover_wp.x_m = center_x_m - radius_m * 0.5f;
        cover_wp.y_m = center_y_m + radius_m * side;
        cover_wp.tactic = CQB_TACTIC_CAROUSEL;
        cover_wp.radius_m = 0.25f;
        cover_wp.hold_ms = (role_ == CQB_ROLE_LEAD) ? (uint16_t)CQB_CAROUSEL_HOLD_MS : 0u;
        cover_wp.face_valid = true;
        cover_wp.face_x_m = center_x_m;
        cover_wp.face_y_m = center_y_m;
        cover_wp.speed_scale = CQB_SPEED_ROOM;
        if (route_count_ < CQB_MAX_WAYPOINTS) {
            waypoints_[route_count_++] = cover_wp;
        }
    }
}

void CqbNav::setWaypoints(const CqbWaypoint *wps, int count) {
    clearRoute();
    route_done_ = false;
    state_ = CQB_STATE_IDLE;
    phase_ = CQB_PHASE_IDLE;
    auto_route_ = false;
    if (wps == nullptr || count <= 0) {
        return;
    }
    if (count > CQB_MAX_WAYPOINTS) count = CQB_MAX_WAYPOINTS;
    for (int i = 0; i < count; ++i) {
        waypoints_[i] = wps[i];
    }
    route_count_ = count;
}

void CqbNav::shiftTimers(uint32_t delta_ms) {
    if (!route_active_ || delta_ms == 0 || delta_ms > 60000u) {
        return;
    }
    route_start_ms_ += delta_ms;
    waypoint_start_ms_ += delta_ms;
    if (hold_until_ms_ != 0) {
        hold_until_ms_ += delta_ms;
    }
}

void CqbNav::beginRoute(uint32_t now_ms, const CqbNavInput &in) {
    route_active_ = true;
    route_done_ = false;
    route_start_ms_ = now_ms;
    waypoint_start_ms_ = now_ms;
    wp_index_ = 0;
    hold_until_ms_ = 0;
    leg_progress_m_ = 0.0f;
    if (in.pos_valid) {
        leg_start_x_ = in.pos_x_m;
        leg_start_y_ = in.pos_y_m;
    } else {
        leg_start_x_ = 0.0f;
        leg_start_y_ = 0.0f;
    }
    state_ = CQB_STATE_NAVIGATING;
}

void CqbNav::advanceWaypoint(uint32_t now_ms, const CqbWaypoint &prev_wp) {
    leg_start_x_ = prev_wp.x_m;
    leg_start_y_ = prev_wp.y_m;
    leg_progress_m_ = 0.0f;
    hold_until_ms_ = 0;
    waypoint_start_ms_ = now_ms;
    ++wp_index_;
}

float CqbNav::wrapAngleDeg(float a) {
    a = fmodf(a + 180.0f, 360.0f);
    if (a < 0.0f) a += 360.0f;
    return a - 180.0f;
}

CqbPhase CqbNav::phaseForTactic(uint8_t tactic) {
    switch (tactic) {
    case CQB_TACTIC_MOVE: return CQB_PHASE_MOVE;
    case CQB_TACTIC_SLICE: return CQB_PHASE_SLICE;
    case CQB_TACTIC_STACK: return CQB_PHASE_STACK;
    case CQB_TACTIC_BREACH: return CQB_PHASE_BREACH;
    case CQB_TACTIC_ENTRY: return CQB_PHASE_ENTRY;
    case CQB_TACTIC_CAROUSEL: return CQB_PHASE_CAROUSEL;
    case CQB_TACTIC_SNAKE: return CQB_PHASE_SNAKE;
    case CQB_TACTIC_HOLD: return CQB_PHASE_HOLD;
    default: return CQB_PHASE_IDLE;
    }
}

const char *CqbNav::stateName(CqbState state) {
    switch (state) {
    case CQB_STATE_IDLE: return "IDLE";
    case CQB_STATE_NAVIGATING: return "NAVIGATING";
    case CQB_STATE_COMPLETE: return "COMPLETE";
    case CQB_STATE_SAFE_HOLD: return "SAFE_HOLD";
    case CQB_STATE_TIMEOUT: return "TIMEOUT";
    default: return "?";
    }
}

const char *CqbNav::phaseName(CqbPhase phase) {
    switch (phase) {
    case CQB_PHASE_IDLE: return "IDLE";
    case CQB_PHASE_MOVE: return "MOVE";
    case CQB_PHASE_SNAKE: return "SNAKE";
    case CQB_PHASE_SLICE: return "SLICE";
    case CQB_PHASE_STACK: return "STACK";
    case CQB_PHASE_BREACH: return "BREACH";
    case CQB_PHASE_ENTRY: return "ENTRY";
    case CQB_PHASE_CAROUSEL: return "CAROUSEL";
    case CQB_PHASE_HOLD: return "HOLD";
    case CQB_PHASE_COMPLETE: return "COMPLETE";
    case CQB_PHASE_SAFE_HOLD: return "SAFE_HOLD";
    case CQB_PHASE_TIMEOUT: return "TIMEOUT";
    default: return "?";
    }
}

const char *CqbNav::tacticName(uint8_t tactic) {
    switch (tactic) {
    case CQB_TACTIC_MOVE: return "move";
    case CQB_TACTIC_SLICE: return "slice";
    case CQB_TACTIC_STACK: return "stack";
    case CQB_TACTIC_BREACH: return "breach";
    case CQB_TACTIC_ENTRY: return "entry";
    case CQB_TACTIC_CAROUSEL: return "carousel";
    case CQB_TACTIC_SNAKE: return "snake";
    case CQB_TACTIC_HOLD: return "hold";
    default: return "?";
    }
}

uint16_t CqbNav::altitudeThrottle(const CqbNavInput &in) {
    if (in.tof_down_mm == CQB_TOF_NONE) {
        return (uint16_t)(last_throttle_ + 0.5f);
    }
    const float target = (in.altitude_layer_mm > 0)
                             ? (float)in.altitude_layer_mm
                             : (float)target_altitude_mm_;
    const float error_mm = target - (float)in.tof_down_mm;
    float desired = CQB_HOVER_THROTTLE + CQB_ALT_KP * error_mm;
    desired = clampf(desired, CQB_THROTTLE_MIN, CQB_THROTTLE_MAX);
    const float alpha = clampf(in.dt * 5.0f, 0.0f, 1.0f);
    last_throttle_ += (desired - last_throttle_) * alpha;
    return (uint16_t)(clampf(last_throttle_, CQB_THROTTLE_MIN, CQB_THROTTLE_MAX) + 0.5f);
}

float CqbNav::centeringRoll(const CqbNavInput &in) const {
    const uint16_t l = in.tof_left_mm;
    const uint16_t r = in.tof_right_mm;
    float roll = 0.0f;
    if (l != CQB_TOF_NONE && r != CQB_TOF_NONE) {
        roll = CQB_CENTER_GAIN_DEG_MM * ((float)r - (float)l);
    } else if (l != CQB_TOF_NONE && (float)l < CQB_SIDE_WALL_MM) {
        roll = CQB_CENTER_GAIN_DEG_MM * (CQB_SIDE_WALL_MM - (float)l);
    } else if (r != CQB_TOF_NONE && (float)r < CQB_SIDE_WALL_MM) {
        roll = -CQB_CENTER_GAIN_DEG_MM * (CQB_SIDE_WALL_MM - (float)r);
    }
    return clampf(roll, -CQB_MAX_ROLL_DEG, CQB_MAX_ROLL_DEG);
}

CqbNavOutput CqbNav::update(const CqbNavInput &in, const CqbTarget *target) {
    CqbNavOutput out{};
    out.throttle = altitudeThrottle(in);
    out.role = role_;
    out.sector_id = sector_id_;

    const uint32_t delta_ms = have_last_ms_ ? (uint32_t)(in.now_ms - last_update_ms_) : 0u;
    last_update_ms_ = in.now_ms;
    have_last_ms_ = true;

    if (target != nullptr && target->valid) {
        last_target_ = *target;
        have_target_ = true;
        target_rx_ms_ = (target->rx_ms != 0) ? target->rx_ms : in.now_ms;
    }
    if (have_target_ && target_rx_ms_ == 0) {
        target_rx_ms_ = in.now_ms;
    }

    const bool target_fresh = have_target_ &&
        (uint32_t)(in.now_ms - target_rx_ms_) <= command_timeout_ms_;
    const bool target_stale = !target_fresh;

    /* Auto-plan a room-entry route from a fresh target when no route exists. */
    if (route_count_ == 0 && !route_done_ && auto_plan_enabled_ &&
        target_fresh) {
        const float ox = in.pos_valid ? in.pos_x_m : 0.0f;
        const float oy = in.pos_valid ? in.pos_y_m : 0.0f;
        const uint8_t contacts = last_target_.contacts_in_room;
        planRoomEntry(last_target_, ox, oy, contacts, contacts > 0);
    }

    if (route_count_ == 0) {
        state_ = CQB_STATE_SAFE_HOLD;
        phase_ = CQB_PHASE_SAFE_HOLD;
        out.active = true;
        out.safe_hold = true;
        out.no_target = !have_target_;
        out.stale_target = have_target_ && target_stale;
        out.stale_tof = !in.tof_fresh;
        out.state = state_;
        out.phase = phase_;
        return out;
    }

    if (!route_active_ && !route_done_) {
        beginRoute(in.now_ms, in);
    }

    const bool auto_stale = auto_route_ && target_stale;
    if (!in.tof_fresh || auto_stale) {
        if (state_ != CQB_STATE_SAFE_HOLD) {
            state_ = CQB_STATE_SAFE_HOLD;
        }
        shiftTimers(delta_ms);
        phase_ = CQB_PHASE_SAFE_HOLD;
        out.active = true;
        out.safe_hold = true;
        out.stale_tof = !in.tof_fresh;
        out.stale_target = auto_stale;
        out.no_target = !have_target_;
        out.state = state_;
        out.phase = phase_;
        out.waypoint_index = wp_index_;
        out.waypoint_count = route_count_;
        return out;
    }

    if (route_done_) {
        if (state_ == CQB_STATE_TIMEOUT) {
            phase_ = CQB_PHASE_TIMEOUT;
            out.timed_out = true;
            out.safe_hold = true;
        } else {
            state_ = CQB_STATE_COMPLETE;
            phase_ = CQB_PHASE_COMPLETE;
            out.complete = true;
        }
        out.active = true;
        out.state = state_;
        out.phase = phase_;
        out.waypoint_index = route_count_;
        out.waypoint_count = route_count_;
        return out;
    }

    state_ = CQB_STATE_NAVIGATING;

    for (int guard = 0; guard < CQB_MAX_WAYPOINTS + 2; ++guard) {
        if (wp_index_ >= route_count_) {
            route_done_ = true;
            route_active_ = false;
            state_ = CQB_STATE_COMPLETE;
            phase_ = CQB_PHASE_COMPLETE;
            out.active = true;
            out.complete = true;
            out.safe_hold = false;
            out.holding = true;
            out.roll_deg = 0.0f;
            out.pitch_deg = 0.0f;
            out.yaw_rate_dps = 0.0f;
            out.state = state_;
            out.phase = phase_;
            out.waypoint_index = route_count_;
            out.waypoint_count = route_count_;
            return out;
        }

        if ((uint32_t)(in.now_ms - route_start_ms_) > mission_timeout_ms_) {
            route_done_ = true;
            route_active_ = false;
            state_ = CQB_STATE_TIMEOUT;
            phase_ = CQB_PHASE_TIMEOUT;
            out.active = true;
            out.timed_out = true;
            out.safe_hold = true;
            out.roll_deg = 0.0f;
            out.pitch_deg = 0.0f;
            out.yaw_rate_dps = 0.0f;
            out.state = state_;
            out.phase = phase_;
            out.waypoint_index = wp_index_;
            out.waypoint_count = route_count_;
            return out;
        }

        if ((uint32_t)(in.now_ms - waypoint_start_ms_) > waypoint_timeout_ms_) {
            route_done_ = true;
            route_active_ = false;
            state_ = CQB_STATE_TIMEOUT;
            phase_ = CQB_PHASE_TIMEOUT;
            out.active = true;
            out.timed_out = true;
            out.safe_hold = true;
            out.roll_deg = 0.0f;
            out.pitch_deg = 0.0f;
            out.yaw_rate_dps = 0.0f;
            out.state = state_;
            out.phase = phase_;
            out.waypoint_index = wp_index_;
            out.waypoint_count = route_count_;
            return out;
        }

        const CqbWaypoint wp = waypoints_[wp_index_];
        out.waypoint_tactic = wp.tactic;
        out.waypoint_index = wp_index_;
        out.waypoint_count = route_count_;
        out.state = state_;

        /* Timed hold (breach hold / carousel cover). */
        if (hold_until_ms_ != 0) {
            if ((int32_t)(hold_until_ms_ - in.now_ms) > 0) {
                phase_ = phaseForTactic(wp.tactic);
                out.active = true;
                out.holding = true;
                out.roll_deg = 0.0f;
                out.pitch_deg = 0.0f;
                out.yaw_rate_dps = 0.0f;
                out.phase = phase_;
                return out;
            }
            hold_until_ms_ = 0;
            advanceWaypoint(in.now_ms, wp);
            continue;
        }

        /* Arrival check. */
        bool arrived = false;
        if (in.pos_valid) {
            const float d = dist2d(in.pos_x_m, in.pos_y_m, wp.x_m, wp.y_m);
            arrived = d <= fmaxf(0.05f, wp.radius_m);
        } else {
            const float leg_len = dist2d(leg_start_x_, leg_start_y_,
                                         wp.x_m, wp.y_m);
            const float need = leg_len - fmaxf(0.05f, wp.radius_m);
            if (leg_len <= fmaxf(0.05f, wp.radius_m)) {
                arrived = true;
            } else if (need > 0.0f && leg_progress_m_ >= need) {
                arrived = true;
            }
        }

        if (arrived) {
            if (wp.hold_ms > 0 && hold_until_ms_ == 0) {
                hold_until_ms_ = in.now_ms + (uint32_t)wp.hold_ms;
                phase_ = phaseForTactic(wp.tactic);
                out.active = true;
                out.holding = true;
                out.roll_deg = 0.0f;
                out.pitch_deg = 0.0f;
                out.yaw_rate_dps = 0.0f;
                out.phase = phase_;
                return out;
            }
            advanceWaypoint(in.now_ms, wp);
            continue;
        }

        /* Guidance toward the current waypoint. */
        float dx = 0.0f;
        float dy = 0.0f;
        if (in.pos_valid) {
            dx = wp.x_m - in.pos_x_m;
            dy = wp.y_m - in.pos_y_m;
        } else {
            dx = wp.x_m - leg_start_x_;
            dy = wp.y_m - leg_start_y_;
        }
        const float target_yaw = atan2f(-dy, dx) * 57.29578f;
        const float heading_err = wrapAngleDeg(target_yaw - in.yaw_deg);

        float roll = centeringRoll(in);
        float pitch = 0.0f;
        float yaw_rate = clampf(heading_err * CQB_YAW_KP,
                                -CQB_MAX_YAW_RATE_DPS, CQB_MAX_YAW_RATE_DPS);
        const bool aligned = fabsf(heading_err) <= CQB_HEADING_TOL_DEG;
        const float speed_scale = clampf(wp.speed_scale, 0.1f, 1.5f);
        float forward_factor = 0.0f;
        if (aligned) {
            forward_factor = speed_scale;
            pitch = -CQB_FORWARD_TILT_DEG * forward_factor;
        }

        bool obstacle_stop = false;
        if (in.tof_front_mm != CQB_TOF_NONE) {
            const float front = (float)in.tof_front_mm;
            if (front < CQB_FRONT_STOP_MM) {
                obstacle_stop = true;
                pitch = 0.0f;
                forward_factor = 0.0f;
            } else if (front < CQB_FRONT_SLOW_MM) {
                float scale = (front - CQB_FRONT_STOP_MM) /
                              (CQB_FRONT_SLOW_MM - CQB_FRONT_STOP_MM);
                scale = clampf(scale, 0.0f, 1.0f);
                if (aligned) {
                    pitch = -CQB_FORWARD_TILT_DEG * speed_scale * scale;
                }
                forward_factor *= scale;
            }
        }

        if (!in.pos_valid && forward_factor > 0.0f) {
            const float dt = clampf(in.dt, 0.0f, 0.1f);
            leg_progress_m_ += CQB_CRUISE_SPEED_MPS * forward_factor * dt;
        }

        phase_ = phaseForTactic(wp.tactic);
        out.active = true;
        out.safe_hold = false;
        out.holding = false;
        out.obstacle_stop = obstacle_stop;
        out.roll_deg = roll;
        out.pitch_deg = pitch;
        out.yaw_rate_dps = yaw_rate;
        out.phase = phase_;
        return out;
    }

    /* Unreachable guard fallback: hold safe. */
    state_ = CQB_STATE_SAFE_HOLD;
    phase_ = CQB_PHASE_SAFE_HOLD;
    out.active = true;
    out.safe_hold = true;
    out.phase = phase_;
    out.state = state_;
    return out;
}
