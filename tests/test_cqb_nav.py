"""Host tests for the FC CQB navigation state machine (firmware/fc/src/cqb_nav.*)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


_HARNESS = r"""
#include "cqb_nav.h"
#include <cassert>
#include <cmath>
#include <cstdio>

static bool nearf(float a, float b, float eps = 1e-2f) {
    return std::fabs(a - b) <= eps;
}

static CqbNavInput baseInput(uint32_t now) {
    CqbNavInput in{};
    in.now_ms = now;
    in.dt = 0.01f;
    in.yaw_deg = 0.0f;
    in.tof_fresh = true;
    in.tof_front_mm = 1500;
    in.tof_left_mm = 1000;
    in.tof_right_mm = 1000;
    in.tof_down_mm = 400;
    in.pos_valid = true;
    in.pos_x_m = 0.0f;
    in.pos_y_m = 0.0f;
    return in;
}

static CqbTarget makeTarget(float x, float y, uint32_t rx_ms = 1000) {
    CqbTarget t{};
    t.valid = true;
    t.rx_ms = rx_ms;
    t.x_m = x;
    t.y_m = y;
    t.range_m = std::sqrt(x * x + y * y);
    return t;
}

static bool hasTactic(const CqbNav &nav, uint8_t tactic) {
    for (int i = 0; i < nav.routeCount(); ++i) {
        if (nav.waypointAt(i).tactic == tactic) return true;
    }
    return false;
}

static int countTactic(const CqbNav &nav, uint8_t tactic) {
    int n = 0;
    for (int i = 0; i < nav.routeCount(); ++i) {
        if (nav.waypointAt(i).tactic == tactic) ++n;
    }
    return n;
}

static const CqbWaypoint *nthTactic(const CqbNav &nav, uint8_t tactic, int nth) {
    int seen = 0;
    for (int i = 0; i < nav.routeCount(); ++i) {
        if (nav.waypointAt(i).tactic == tactic) {
            if (seen == nth) return &nav.waypointAt(i);
            ++seen;
        }
    }
    return nullptr;
}

int main() {
    /* 1. Role pairing: lead/wing slice, stack, sector and snake offsets. */
    {
        CqbTarget t = makeTarget(4.0f, 0.0f, 1000);
        CqbNav lead;
        lead.setRole(CQB_ROLE_LEAD, 2);
        assert(lead.planRoomEntry(t, 0.0f, 0.0f, 0, false));
        CqbNav wing;
        wing.setRole(CQB_ROLE_WING, 2);
        assert(wing.planRoomEntry(t, 0.0f, 0.0f, 0, false));

        assert(hasTactic(lead, CQB_TACTIC_SNAKE));
        assert(hasTactic(lead, CQB_TACTIC_SLICE));
        assert(hasTactic(lead, CQB_TACTIC_STACK));
        assert(hasTactic(lead, CQB_TACTIC_ENTRY));
        assert(hasTactic(lead, CQB_TACTIC_CAROUSEL));
        assert(countTactic(lead, CQB_TACTIC_SLICE) == 2);
        assert(countTactic(wing, CQB_TACTIC_SLICE) == 2);

        const CqbWaypoint *ls0 = nthTactic(lead, CQB_TACTIC_SLICE, 0);
        const CqbWaypoint *ls1 = nthTactic(lead, CQB_TACTIC_SLICE, 1);
        const CqbWaypoint *ws0 = nthTactic(wing, CQB_TACTIC_SLICE, 0);
        assert(ls0 && ls1 && ws0);
        assert(nearf(ls0->y_m, CQB_SLICE_FAR_LAT_M));
        assert(nearf(ls1->y_m, CQB_SLICE_NEAR_LAT_M));
        assert(nearf(ls0->x_m, 3.1f - CQB_SLICE_BACK_M));
        assert(nearf(ws0->y_m, -CQB_SLICE_FAR_LAT_M));
        assert(ls0->face_valid && nearf(ls0->face_x_m, 4.0f));
        assert(ls0->speed_scale < CQB_SPEED_ROOM);

        const CqbWaypoint *lst = nthTactic(lead, CQB_TACTIC_STACK, 0);
        const CqbWaypoint *wst = nthTactic(wing, CQB_TACTIC_STACK, 0);
        assert(lst && wst);
        assert(nearf(lst->x_m, 3.1f) && nearf(lst->y_m, CQB_STACK_LAT_M));
        assert(nearf(wst->x_m, 3.1f - CQB_WING_STACK_BACK_M));
        assert(nearf(wst->y_m, CQB_WING_STACK_LAT_M));

        /* Snake/column corridor: alternating lateral steps + role lane. */
        const CqbWaypoint *lsn0 = nthTactic(lead, CQB_TACTIC_SNAKE, 0);
        const CqbWaypoint *lsn1 = nthTactic(lead, CQB_TACTIC_SNAKE, 1);
        const CqbWaypoint *wsn0 = nthTactic(wing, CQB_TACTIC_SNAKE, 0);
        assert(lsn0 && lsn1 && wsn0);
        assert(nearf(lsn0->y_m, CQB_FORMATION_AMP_M));
        assert(nearf(lsn1->y_m, CQB_FORMATION_AMP_M + CQB_SNAKE_AMP_M));
        assert(nearf(wsn0->y_m, -CQB_FORMATION_AMP_M));

        /* Carousel: role sectors plus alternating bound/cover holds. */
        const CqbWaypoint *lc0 = nthTactic(lead, CQB_TACTIC_CAROUSEL, 0);
        const CqbWaypoint *lc1 = nthTactic(lead, CQB_TACTIC_CAROUSEL, 1);
        const CqbWaypoint *wc0 = nthTactic(wing, CQB_TACTIC_CAROUSEL, 0);
        const CqbWaypoint *wc1 = nthTactic(wing, CQB_TACTIC_CAROUSEL, 1);
        assert(lc0 && lc1 && wc0 && wc1);
        assert(lc0->y_m > 0.0f && wc0->y_m < 0.0f);
        assert(lc0->hold_ms == 0 && lc1->hold_ms == CQB_CAROUSEL_HOLD_MS);
        assert(wc0->hold_ms == CQB_CAROUSEL_HOLD_MS && wc1->hold_ms == 0);

        /* Single drone has no carousel sector. */
        CqbNav solo;
        solo.setRole(CQB_ROLE_LEAD, 1);
        assert(solo.planRoomEntry(t, 0.0f, 0.0f, 0, false));
        assert(!hasTactic(solo, CQB_TACTIC_CAROUSEL));
        assert(hasTactic(solo, CQB_TACTIC_ENTRY));
        printf("roles_ok\n");
    }

    /* 2. Hot room: urgent entry skips slicing and performs breach hold. */
    {
        CqbTarget t = makeTarget(4.0f, 0.0f, 1000);
        t.contacts_in_room = 1;
        CqbNav lead;
        lead.setRole(CQB_ROLE_LEAD, 2);
        assert(lead.planRoomEntry(t, 0.0f, 0.0f, 1, true));
        assert(!hasTactic(lead, CQB_TACTIC_SLICE));
        const CqbWaypoint *br = nthTactic(lead, CQB_TACTIC_BREACH, 0);
        assert(br && br->hold_ms == CQB_BREACH_HOLD_MS);
        printf("breach_ok\n");
    }

    /* 3. Waypoint sequencing, timed hold, completion hold. */
    {
        CqbWaypoint wps[2];
        wps[0].x_m = 2.0f; wps[0].y_m = 0.0f;
        wps[0].tactic = CQB_TACTIC_MOVE;
        wps[0].radius_m = 0.20f;
        wps[0].hold_ms = 100;
        wps[1].x_m = 4.0f; wps[1].y_m = 0.0f;
        wps[1].tactic = CQB_TACTIC_MOVE;
        wps[1].radius_m = 0.20f;

        CqbNav nav;
        nav.setWaypoints(wps, 2);
        assert(nav.routeCount() == 2);
        CqbNavInput in = baseInput(1000);
        CqbNavOutput out = nav.update(in, nullptr);
        assert(out.state == CQB_STATE_NAVIGATING);
        assert(out.waypoint_index == 0 && out.phase == CQB_PHASE_MOVE);
        assert(out.pitch_deg < -1.0f);
        assert(nearf(out.yaw_rate_dps, 0.0f) && nearf(out.roll_deg, 0.0f));
        assert(out.throttle > 0);

        in.now_ms = 1010;
        in.pos_x_m = 2.0f;
        out = nav.update(in, nullptr);
        assert(out.holding && out.waypoint_index == 0);
        assert(nearf(out.pitch_deg, 0.0f));

        in.now_ms = 1050;
        out = nav.update(in, nullptr);
        assert(out.holding && out.waypoint_index == 0);

        in.now_ms = 1120;
        out = nav.update(in, nullptr);
        assert(!out.holding && out.waypoint_index == 1);
        assert(out.pitch_deg < -1.0f);

        in.now_ms = 1130;
        in.pos_x_m = 4.0f;
        out = nav.update(in, nullptr);
        assert(out.complete && out.state == CQB_STATE_COMPLETE);
        assert(out.phase == CQB_PHASE_COMPLETE);
        assert(nearf(out.pitch_deg, 0.0f) && nearf(out.yaw_rate_dps, 0.0f));
        assert(out.throttle > 0);

        /* Complete hold persists without re-planning. */
        in.now_ms = 1140;
        out = nav.update(in, nullptr);
        assert(out.complete && out.state == CQB_STATE_COMPLETE);
        printf("sequence_ok\n");
    }

    /* 4. Waypoint and mission timeouts -> safe timed-out hold. */
    {
        CqbWaypoint wp;
        wp.x_m = 5.0f; wp.y_m = 0.0f; wp.tactic = CQB_TACTIC_MOVE;
        CqbNav nav;
        nav.setWaypointTimeoutMs(1000);
        nav.setMissionTimeoutMs(5000);
        nav.setWaypoints(&wp, 1);
        CqbNavInput in = baseInput(2000);
        CqbNavOutput out = nav.update(in, nullptr);
        assert(out.state == CQB_STATE_NAVIGATING);
        in.now_ms = 3001;
        out = nav.update(in, nullptr);
        assert(out.timed_out && out.state == CQB_STATE_TIMEOUT);
        assert(out.safe_hold && nearf(out.pitch_deg, 0.0f));
        assert(nearf(out.yaw_rate_dps, 0.0f));

        CqbNav nav2;
        nav2.setWaypointTimeoutMs(5000);
        nav2.setMissionTimeoutMs(500);
        nav2.setWaypoints(&wp, 1);
        in = baseInput(4000);
        out = nav2.update(in, nullptr);
        assert(out.state == CQB_STATE_NAVIGATING);
        in.now_ms = 4600;
        out = nav2.update(in, nullptr);
        assert(out.timed_out && out.state == CQB_STATE_TIMEOUT);
        printf("timeout_ok\n");
    }

    /* 5. No target/waypoint -> safe hover hold; stale target pauses route. */
    {
        CqbNav nav;
        CqbNavInput in = baseInput(1000);
        CqbNavOutput out = nav.update(in, nullptr);
        assert(out.state == CQB_STATE_SAFE_HOLD);
        assert(out.safe_hold && out.no_target && out.active);
        assert(nearf(out.roll_deg, 0.0f) && nearf(out.pitch_deg, 0.0f));
        assert(nearf(out.yaw_rate_dps, 0.0f));
        assert(out.throttle > 0);

        CqbTarget t = makeTarget(4.0f, 0.0f, 1000);
        CqbNav auto_nav;
        auto_nav.setRole(CQB_ROLE_LEAD, 2);
        auto_nav.setCommandTimeoutMs(500);
        in = baseInput(1000);
        out = auto_nav.update(in, &t);
        assert(out.state == CQB_STATE_NAVIGATING);
        assert(auto_nav.routeCount() > 0);
        assert(out.phase == CQB_PHASE_SNAKE);

        in.now_ms = 1200;
        out = auto_nav.update(in, nullptr);
        assert(out.state == CQB_STATE_NAVIGATING);

        in.now_ms = 1600;
        out = auto_nav.update(in, nullptr);
        assert(out.state == CQB_STATE_SAFE_HOLD);
        assert(out.safe_hold && out.stale_target);
        assert(nearf(out.pitch_deg, 0.0f) && nearf(out.yaw_rate_dps, 0.0f));

        CqbTarget t2 = makeTarget(4.0f, 0.0f, 1700);
        in.now_ms = 1700;
        out = auto_nav.update(in, &t2);
        assert(out.state == CQB_STATE_NAVIGATING && !out.safe_hold);
        printf("safe_ok\n");
    }

    /* 6. ToF obstacle guard and altitude hold. */
    {
        CqbWaypoint wp;
        wp.x_m = 5.0f; wp.y_m = 0.0f; wp.tactic = CQB_TACTIC_MOVE;
        CqbNav nav;
        nav.setWaypoints(&wp, 1);
        CqbNavInput in = baseInput(1000);
        in.tof_front_mm = 200;
        in.tof_down_mm = 300;
        CqbNavOutput out = nav.update(in, nullptr);
        assert(out.obstacle_stop);
        assert(nearf(out.pitch_deg, 0.0f));
        assert(out.throttle > 500);  /* target 400 mm, actual 300 mm -> climb */

        in = baseInput(1010);
        in.tof_front_mm = 500;  /* between stop and slow -> partial forward */
        out = nav.update(in, nullptr);
        assert(!out.obstacle_stop);
        assert(out.pitch_deg < 0.0f && out.pitch_deg > -CQB_FORWARD_TILT_DEG);

        /* Stale ToF also holds safely. */
        in = baseInput(1020);
        in.tof_fresh = false;
        out = nav.update(in, nullptr);
        assert(out.safe_hold && out.stale_tof && nearf(out.pitch_deg, 0.0f));
        printf("tof_ok\n");
    }

    /* 7. No-odometry bearing/leg dead-reckoning fallback. */
    {
        CqbWaypoint wp;
        wp.x_m = 1.0f; wp.y_m = 0.0f; wp.tactic = CQB_TACTIC_MOVE;
        wp.radius_m = 0.20f;
        CqbNav nav;
        nav.setWaypoints(&wp, 1);
        CqbNavInput in = baseInput(1000);
        in.pos_valid = false;
        in.dt = 0.1f;
        in.yaw_deg = 90.0f;  /* off-heading -> turn first, no forward */
        CqbNavOutput out = nav.update(in, nullptr);
        assert(!out.complete);
        assert(out.yaw_rate_dps < -10.0f);
        assert(nearf(out.pitch_deg, 0.0f));

        in.yaw_deg = 0.0f;
        bool completed = false;
        for (int i = 0; i < 15; ++i) {
            in.now_ms = 1100 + (uint32_t)i * 100;
            out = nav.update(in, nullptr);
            if (out.complete) { completed = true; break; }
        }
        assert(completed);
        assert(out.state == CQB_STATE_COMPLETE);
        printf("deadreckon_ok\n");
    }

    /* 8. Standalone snake and carousel planners. */
    {
        CqbNav lead;
        lead.setRole(CQB_ROLE_LEAD, 2);
        lead.planSnakeCorridor(0.0f, 0.0f, 0.0f, 5.0f);
        assert(lead.routeCount() >= 2);
        assert(countTactic(lead, CQB_TACTIC_SNAKE) == lead.routeCount());
        const CqbWaypoint &l0 = lead.waypointAt(0);
        const CqbWaypoint &l1 = lead.waypointAt(1);
        /* direction +y -> left is -x */
        assert(l0.x_m < 0.0f);
        assert(l1.x_m < l0.x_m);  /* odd leg adds extra snake amplitude */

        CqbNav wing;
        wing.setRole(CQB_ROLE_WING, 2);
        wing.planSnakeCorridor(0.0f, 0.0f, 0.0f, 5.0f);
        const CqbWaypoint &w0 = wing.waypointAt(0);
        assert(w0.x_m > 0.0f);
        assert(nearf(std::fabs(w0.x_m - l0.x_m), 2.0f * CQB_FORMATION_AMP_M));

        CqbNav car_lead;
        car_lead.setRole(CQB_ROLE_LEAD, 2);
        car_lead.planCarousel(0.0f, 0.0f, 1.0f, 2);
        assert(car_lead.routeCount() == 4);
        for (int i = 0; i < car_lead.routeCount(); ++i) {
            const CqbWaypoint &w = car_lead.waypointAt(i);
            assert(w.tactic == CQB_TACTIC_CAROUSEL);
            assert(w.y_m > 0.0f);
            assert(w.hold_ms == ((i % 2 == 1) ? CQB_CAROUSEL_HOLD_MS : 0));
        }
        CqbNav car_wing;
        car_wing.setRole(CQB_ROLE_WING, 2);
        car_wing.planCarousel(0.0f, 0.0f, 1.0f, 2);
        for (int i = 0; i < car_wing.routeCount(); ++i) {
            const CqbWaypoint &w = car_wing.waypointAt(i);
            assert(w.y_m < 0.0f);
            assert(w.hold_ms == ((i % 2 == 0) ? CQB_CAROUSEL_HOLD_MS : 0));
        }
        printf("planners_ok\n");
    }

    printf("ALL_OK\n");
    return 0;
}
"""


class CqbNavFirmwareLogicTests(unittest.TestCase):
    def test_fc_cqb_nav_host_harness(self):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("no host C++ compiler available")
        src_dir = _ROOT / "firmware" / "fc" / "src"
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
            harness = Path(td) / "harness.cpp"
            harness.write_text(_HARNESS)
            binary = Path(td) / "cqb_nav_test"
            cmd = [
                compiler, "-std=c++17", "-Wall", "-Wextra",
                f"-I{src_dir}",
                str(src_dir / "cqb_nav.cpp"), str(harness),
                "-o", str(binary), "-lm",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertIn("ALL_OK", run.stdout)
            for tag in ("roles_ok", "breach_ok", "sequence_ok", "timeout_ok",
                        "safe_ok", "tof_ok", "deadreckon_ok", "planners_ok"):
                self.assertIn(tag, run.stdout)


class CqbNavSourceTests(unittest.TestCase):
    def test_module_has_no_arduino_dependencies(self):
        src = (_ROOT / "firmware" / "fc" / "src" / "cqb_nav.h").read_text()
        cpp = (_ROOT / "firmware" / "fc" / "src" / "cqb_nav.cpp").read_text()
        for text in (src, cpp):
            self.assertNotIn("Arduino.h", text)
            self.assertNotIn("protocol.h", text)
            self.assertNotIn("Serial.", text)


if __name__ == "__main__":
    unittest.main()
