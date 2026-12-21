
#include "preflight.h"
#include "case_autostart.h"
#include "cam_safety.h"
#include "protocol.h"
#include <cassert>
#include <cstdio>
#include <cstring>

static PreflightInput healthyInput() {
    PreflightInput in;
    in.camera_ok = true;
    in.camera_frames = 30;
    in.telemetry_valid = true;
    in.telemetry_age_ms = 50;
    in.telemetry_flags = TELEM_FLAG_IMU_OK | TELEM_FLAG_TOF_OK;
    in.battery_mv = 15800;
    in.tof_valid_count = 5;
    in.uart_initialized = true;
    in.wifi_connected = true;
    in.server_link_ok = true;
    in.server_age_ms = 100;
    in.espnow_ready = true;
    in.espnow_peers = 4;
    return in;
}

int main() {
    /* 1. Preflight: all pass, each check fails, timeout, optional server. */
    {
        PreflightConfig cfg;
        CamPreflight pf;
        pf.begin(cfg, 0);
        PreflightInput in = healthyInput();
        PreflightResult r = pf.evaluate(in, 100);
        assert(r.status == PREFLIGHT_PASS);
        assert(r.failed_checks == 0);
        r = pf.armCheck(in, 100);
        assert(r.status == PREFLIGHT_PASS);
        assert(pf.canArm());

        PreflightInput bad = healthyInput();
        bad.camera_ok = false;
        bad.camera_frames = 0;
        r = pf.evaluate(bad, 100);
        assert(r.status == PREFLIGHT_FAIL);
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_CAMERA));

        bad = healthyInput();
        bad.telemetry_flags = TELEM_FLAG_TOF_OK; /* IMU missing */
        r = pf.evaluate(bad, 100);
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_IMU));
        assert(!(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_TOF)));

        bad = healthyInput();
        bad.battery_mv = 13000;
        r = pf.evaluate(bad, 100);
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_BATTERY));

        bad = healthyInput();
        bad.uart_initialized = false;
        r = pf.evaluate(bad, 100);
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_UART));

        bad = healthyInput();
        bad.wifi_connected = false;
        r = pf.evaluate(bad, 100);
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_WIFI));

        bad = healthyInput();
        bad.server_link_ok = false;
        bad.server_age_ms = 0xFFFFFFFFu;
        r = pf.evaluate(bad, 100);
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_SERVER));

        bad = healthyInput();
        bad.espnow_ready = false;
        r = pf.evaluate(bad, 100);
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_ESPNOW));

        bad = healthyInput();
        bad.telemetry_age_ms = 5000;
        r = pf.evaluate(bad, 100);
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_IMU));
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_TOF));
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_BATTERY));
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_UART));

        PreflightConfig opt = cfg;
        opt.require_server = false;
        opt.min_espnow_peers = 2;
        pf.begin(opt, 0);
        bad = healthyInput();
        bad.server_link_ok = false;
        bad.server_age_ms = 0xFFFFFFFFu;
        bad.espnow_peers = 1;
        r = pf.evaluate(bad, 50);
        assert(!(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_SERVER)));
        assert(r.failed_checks & PREFLIGHT_CHECK_BIT(PREFLIGHT_CHECK_ESPNOW));

        /* Boot poll: running -> timeout fail; armCheck can recover. */
        PreflightConfig boot = cfg;
        boot.boot_timeout_ms = 1000;
        pf.begin(boot, 0);
        bad = healthyInput();
        bad.battery_mv = 12000;
        r = pf.pollBoot(bad, 100);
        assert(r.status == PREFLIGHT_RUNNING);
        assert(!pf.bootLatched());
        r = pf.pollBoot(bad, 1100);
        assert(r.status == PREFLIGHT_FAIL);
        assert(pf.bootLatched());
        assert(pf.bootTimedOut());
        assert(!pf.canArm());
        r = pf.armCheck(healthyInput(), 1200);
        assert(r.status == PREFLIGHT_PASS);
        assert(pf.canArm());

        pf.begin(cfg, 2000);
        r = pf.pollBoot(healthyInput(), 2050);
        assert(r.status == PREFLIGHT_PASS);
        assert(!pf.bootTimedOut());
        printf("preflight_ok\n");
    }

    /* 2. Case autostart state machine. */
    {
        CaseAutostartConfig cfg;
        cfg.enabled = true;
        cfg.require_server = true;
        cfg.start_delay_ms = 100;
        cfg.arm_period_ms = 100;
        CaseAutostart ca;
        ca.begin(cfg, 0);
        CaseAutostartInput in;
        in.stowed = true;
        in.case_open = false;
        CaseAutostartOutput out = ca.update(in, 0);
        assert(out.state == CASE_STATE_STOWED);
        assert(out.block_arm);

        in.stowed = false;
        in.case_open = true;
        in.preflight_status = PREFLIGHT_RUNNING;
        out = ca.update(in, 10);
        assert(out.state == CASE_STATE_PREFLIGHT);
        assert(out.block_arm);

        in.preflight_status = PREFLIGHT_PASS;
        out = ca.update(in, 20);
        assert(out.state == CASE_STATE_PREFLIGHT); /* settle delay */
        out = ca.update(in, 130);
        assert(out.state == CASE_STATE_WAIT_START);
        assert(out.block_arm);

        in.server_link_ok = false;
        out = ca.update(in, 140);
        assert(out.state == CASE_STATE_WAIT_START);
        assert(!out.request_arm);

        in.server_link_ok = true;
        out = ca.update(in, 200);
        assert(out.state == CASE_STATE_READY);
        assert(out.request_arm);
        assert(!out.block_arm);
        out = ca.update(in, 210);
        assert(!out.request_arm);
        out = ca.update(in, 310);
        assert(out.request_arm);

        in.preflight_status = PREFLIGHT_FAIL;
        out = ca.update(in, 320);
        assert(out.state == CASE_STATE_BLOCKED);
        assert(out.block_arm);
        in.preflight_status = PREFLIGHT_PASS;
        out = ca.update(in, 330);
        assert(out.state == CASE_STATE_READY);

        in.estop_latched = true;
        out = ca.update(in, 340);
        assert(out.state == CASE_STATE_ESTOP);
        assert(out.block_arm);
        in.estop_latched = false;
        out = ca.update(in, 350);
        assert(out.state == CASE_STATE_PREFLIGHT);

        /* Disabled config stays disabled. */
        CaseAutostartConfig off;
        off.enabled = false;
        CaseAutostart ca_off;
        ca_off.begin(off, 0);
        out = ca_off.update(in, 10);
        assert(out.state == CASE_STATE_DISABLED);
        printf("case_autostart_ok\n");
    }

    /* 3. Red button debounce / latch / release + explicit reset. */
    {
        RedButtonEstop btn;
        btn.configure(true /* active-low */, 50);
        /* First sample at t=0, bounce for 30ms -> not latched yet. */
        assert(!btn.update(0, 0));
        assert(!btn.latched());
        assert(!btn.update(1, 20));
        assert(!btn.update(0, 30));
        assert(!btn.update(0, 70));
        assert(!btn.latched()); /* only 40ms stable since t=30 */
        bool just = btn.update(0, 80);
        assert(just);
        assert(btn.latched());
        assert(btn.pressed());

        /* Normal server packets without E-STOP cannot clear the latch. */
        assert(!btn.applyReset(false, false, 100));
        assert(btn.latched());
        /* Explicit reset while the button is still held is refused. */
        assert(!btn.applyReset(true, false, 110));
        assert(btn.latched());
        /* Release the button (debounced). */
        btn.update(1, 120);
        btn.update(1, 180);
        assert(!btn.pressed());
        assert(btn.latched());
        /* Pending explicit reset now applies after release. */
        assert(btn.applyReset(false, false, 190));
        assert(!btn.latched());

        /* Active-high works too, and server E-STOP handshake resets. */
        RedButtonEstop hi;
        hi.configure(false /* active-high */, 20);
        hi.update(1, 0);
        just = hi.update(1, 30);
        assert(just);
        assert(hi.latched());
        hi.update(0, 40);
        hi.update(0, 70);
        assert(!hi.pressed());
        hi.applyReset(false, true, 80);  /* server E-STOP seen */
        assert(hi.latched());
        assert(hi.serverEstopSeen());
        assert(hi.applyReset(false, false, 90));
        assert(!hi.latched());
        assert(CAM_CTRL_RESERVED_ESTOP_RESET == 0x80u);
        printf("red_button_ok\n");
    }

    /* 4. Pouch state: debounce, polarity, force-stowed. */
    {
        PouchState p;
        p.configure(true, 50, false);
        p.update(0, 0);           /* active-low raw 0 = stowed candidate */
        assert(!p.stowed());
        p.update(0, 60);
        assert(p.stowed());
        assert(!p.armAllowed());
        p.update(1, 70);
        p.update(1, 130);
        assert(!p.stowed());
        assert(p.armAllowed());

        PouchState forced;
        forced.configure(true, 10, true);
        forced.update(1, 0);
        forced.update(1, 100);
        assert(forced.stowed());
        assert(!forced.armAllowed());
        printf("pouch_ok\n");
    }

    printf("ALL_OK\n");
    return 0;
}
