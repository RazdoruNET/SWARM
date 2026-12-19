"""Tests for CAM preflight self-test, case auto-start, red button and pouch.

Covers:
* Python SITL scenario ``sim/case_launch.py`` (5 drones in a case, success and
  individual preflight failure cases);
* host-compiled pure C++ CAM modules (``preflight.cpp``, ``case_autostart.cpp``,
  ``cam_safety.cpp``) with the same logic used by the firmware;
* protocol-level assertions for E-STOP / idle ARM ControlPackets and CAM status
  reserved bits (no shared/protocol change required).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _p in (str(_SIM), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protocol import (  # noqa: E402
    CamStatusPacket,
    ControlPacket,
    CTRL_FLAG_ALT_HOLD,
    CTRL_FLAG_ANGLE_MODE,
    CTRL_FLAG_ARM,
    CTRL_FLAG_ESTOP,
    CTRL_FLAG_LOCAL_GUIDE,
    SWARM_ASSESS_FLAG_VALID,
    SWARM_MAGIC_CAM_STATUS,
)
from case_launch import (  # noqa: E402
    CAM_CASE_AUTOSTART_DELAY_MS,
    CAM_STATUS_RESERVED_CASE_AUTOSTART,
    CAM_STATUS_RESERVED_ESTOP_LATCHED,
    CAM_STATUS_RESERVED_PREFLIGHT_FAIL,
    CAM_STATUS_RESERVED_PREFLIGHT_PASS,
    CAM_STATUS_RESERVED_RED_BUTTON_PRESSED,
    CAM_STATUS_RESERVED_SOLO_ACTIVE,
    CAM_STATUS_RESERVED_STOWED,
    CamPreflight,
    CaseAutostart,
    CaseAutostartConfig,
    CaseAutostartInput,
    CaseLaunchScenario,
    CaseState,
    PreflightConfig,
    PreflightInput,
    PREFLIGHT_CHECK_BATTERY,
    PREFLIGHT_CHECK_CAMERA,
    PREFLIGHT_CHECK_ESPNOW,
    PREFLIGHT_CHECK_IMU,
    PREFLIGHT_CHECK_SERVER,
    PREFLIGHT_CHECK_TOF,
    PREFLIGHT_CHECK_UART,
    PREFLIGHT_CHECK_WIFI,
    PREFLIGHT_FAIL,
    PREFLIGHT_PASS,
    PREFLIGHT_RUNNING,
    preflight_bit,
    preflight_failed_names,
)


def _healthy_preflight_input(**overrides) -> PreflightInput:
    base = dict(
        camera_ok=True,
        camera_frames=30,
        telemetry_valid=True,
        telemetry_age_ms=50,
        telemetry_flags=0x03,  # IMU_OK | TOF_OK
        battery_mv=15800,
        tof_valid_count=5,
        uart_initialized=True,
        wifi_connected=True,
        server_link_ok=True,
        server_age_ms=100,
        espnow_ready=True,
        espnow_peers=4,
    )
    base.update(overrides)
    return PreflightInput(**base)


class ProtocolFieldTests(unittest.TestCase):
    def test_estop_packet_flags_valid(self):
        pkt = ControlPacket(
            drone_id=2,
            flags=CTRL_FLAG_LOCAL_GUIDE | CTRL_FLAG_ESTOP,
            throttle=0,
        )
        raw = pkt.pack()
        parsed = ControlPacket.unpack(raw)
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.flags & CTRL_FLAG_ESTOP, CTRL_FLAG_ESTOP)
        self.assertEqual(parsed.flags & CTRL_FLAG_LOCAL_GUIDE,
                         CTRL_FLAG_LOCAL_GUIDE)
        self.assertEqual(parsed.throttle, 0)

    def test_idle_arm_packet_flags(self):
        pkt = ControlPacket(
            drone_id=1,
            flags=CTRL_FLAG_ARM | CTRL_FLAG_ANGLE_MODE | CTRL_FLAG_ALT_HOLD,
            throttle=0,
        )
        raw = pkt.pack()
        parsed = ControlPacket.unpack(raw)
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.flags & CTRL_FLAG_ARM, CTRL_FLAG_ARM)
        self.assertEqual(parsed.flags & CTRL_FLAG_ESTOP, 0)
        self.assertEqual(parsed.throttle, 0)

    def test_cam_status_reserved_bits_roundtrip(self):
        bits = (CAM_STATUS_RESERVED_PREFLIGHT_PASS |
                CAM_STATUS_RESERVED_ESTOP_LATCHED |
                CAM_STATUS_RESERVED_STOWED |
                CAM_STATUS_RESERVED_CASE_AUTOSTART |
                CAM_STATUS_RESERVED_SOLO_ACTIVE |
                CAM_STATUS_RESERVED_RED_BUTTON_PRESSED)
        st = CamStatusPacket(drone_id=3, reserved=bits, seq=7)
        raw = st.pack()
        parsed = CamStatusPacket.unpack(raw)
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.magic, SWARM_MAGIC_CAM_STATUS)
        self.assertEqual(parsed.reserved, bits)
        self.assertTrue(parsed.reserved & CAM_STATUS_RESERVED_PREFLIGHT_FAIL
                        == 0)
        # Existing assessment flag constant kept intact (sanity guard).
        self.assertEqual(SWARM_ASSESS_FLAG_VALID, 0x01)


class PreflightLogicTests(unittest.TestCase):
    def test_all_checks_pass(self):
        pf = CamPreflight(PreflightConfig())
        pf.begin(0)
        res = pf.evaluate(_healthy_preflight_input(), 100)
        self.assertEqual(res.status, PREFLIGHT_PASS)
        self.assertEqual(res.failed_checks, 0)
        self.assertEqual(preflight_failed_names(res.failed_checks), [])
        res = pf.arm_check(_healthy_preflight_input(), 100)
        self.assertEqual(res.status, PREFLIGHT_PASS)
        self.assertTrue(pf.can_arm)

    def test_each_check_can_fail(self):
        cases = {
            PREFLIGHT_CHECK_CAMERA: dict(camera_ok=False),
            PREFLIGHT_CHECK_IMU: dict(telemetry_flags=0x02),
            PREFLIGHT_CHECK_TOF: dict(telemetry_flags=0x01),
            PREFLIGHT_CHECK_BATTERY: dict(battery_mv=13000),
            PREFLIGHT_CHECK_UART: dict(uart_initialized=False),
            PREFLIGHT_CHECK_WIFI: dict(wifi_connected=False),
            PREFLIGHT_CHECK_SERVER: dict(server_link_ok=False),
            PREFLIGHT_CHECK_ESPNOW: dict(espnow_ready=False),
        }
        pf = CamPreflight(PreflightConfig())
        pf.begin(0)
        for check, overrides in cases.items():
            with self.subTest(check=check):
                res = pf.evaluate(_healthy_preflight_input(**overrides), 100)
                self.assertEqual(res.status, PREFLIGHT_FAIL)
                self.assertTrue(res.failed_checks & preflight_bit(check),
                                f"{check} not in failed mask 0x{res.failed_checks:02X}")

    def test_telemetry_stale_and_tof_count_threshold(self):
        pf = CamPreflight(PreflightConfig())
        pf.begin(0)
        res = pf.evaluate(_healthy_preflight_input(telemetry_age_ms=5000), 100)
        self.assertEqual(res.status, PREFLIGHT_FAIL)
        for chk in (PREFLIGHT_CHECK_IMU, PREFLIGHT_CHECK_TOF,
                    PREFLIGHT_CHECK_BATTERY, PREFLIGHT_CHECK_UART):
            self.assertTrue(res.failed_checks & preflight_bit(chk))

        pf2 = CamPreflight(PreflightConfig(min_tof_count=4))
        pf2.begin(0)
        res = pf2.evaluate(_healthy_preflight_input(tof_valid_count=3), 100)
        self.assertEqual(res.status, PREFLIGHT_FAIL)
        self.assertTrue(res.failed_checks & preflight_bit(PREFLIGHT_CHECK_TOF))

        pf3 = CamPreflight(PreflightConfig(min_espnow_peers=2))
        pf3.begin(0)
        res = pf3.evaluate(_healthy_preflight_input(espnow_peers=1), 100)
        self.assertEqual(res.status, PREFLIGHT_FAIL)
        self.assertTrue(res.failed_checks & preflight_bit(PREFLIGHT_CHECK_ESPNOW))

    def test_server_optional_for_solo_preflight(self):
        pf = CamPreflight(PreflightConfig(require_server=False))
        pf.begin(0)
        res = pf.evaluate(_healthy_preflight_input(server_link_ok=False,
                                                   server_age_ms=0xFFFFFFFF), 100)
        self.assertEqual(res.status, PREFLIGHT_PASS)
        self.assertTrue(res.passed_checks &
                        preflight_bit(PREFLIGHT_CHECK_SERVER))

    def test_poll_boot_running_then_pass_and_timeout_fail(self):
        pf = CamPreflight(PreflightConfig(boot_timeout_ms=1000))
        pf.begin(0)
        bad = _healthy_preflight_input(battery_mv=12000)
        res = pf.poll_boot(bad, 100)
        self.assertEqual(res.status, PREFLIGHT_RUNNING)
        self.assertFalse(pf.boot_latched)
        self.assertTrue(res.failed_checks & preflight_bit(PREFLIGHT_CHECK_BATTERY))
        res = pf.poll_boot(bad, 1100)
        self.assertEqual(res.status, PREFLIGHT_FAIL)
        self.assertTrue(pf.boot_latched)
        self.assertTrue(pf.boot_timed_out)
        self.assertFalse(pf.can_arm)
        # armCheck can recover once the condition is fixed -> fresh result.
        res = pf.arm_check(_healthy_preflight_input(), 1200)
        self.assertEqual(res.status, PREFLIGHT_PASS)
        self.assertTrue(pf.can_arm)

    def test_poll_boot_passes_early(self):
        pf = CamPreflight(PreflightConfig(boot_timeout_ms=5000))
        pf.begin(0)
        res = pf.poll_boot(_healthy_preflight_input(), 50)
        self.assertEqual(res.status, PREFLIGHT_PASS)
        self.assertTrue(pf.boot_latched)
        self.assertFalse(pf.boot_timed_out)


class CaseAutostartLogicTests(unittest.TestCase):
    def _cfg(self, **kw) -> CaseAutostartConfig:
        base = dict(enabled=True, require_server=True, arm_on_ready=True,
                    start_delay_ms=100, arm_period_ms=100)
        base.update(kw)
        return CaseAutostartConfig(**base)

    def test_full_sequence_stowed_preflight_wait_ready(self):
        ca = CaseAutostart(self._cfg())
        ca.begin(ca.cfg, 0)
        out = ca.update(CaseAutostartInput(stowed=True, case_open=False), 0)
        self.assertEqual(out.state, CaseState.STOWED)
        self.assertTrue(out.block_arm)
        out = ca.update(CaseAutostartInput(stowed=True, case_open=True), 10)
        self.assertEqual(out.state, CaseState.STOWED)
        self.assertTrue(out.block_arm)

        out = ca.update(CaseAutostartInput(stowed=False, case_open=True,
                                           preflight_status=PREFLIGHT_RUNNING), 20)
        self.assertEqual(out.state, CaseState.PREFLIGHT)
        self.assertTrue(out.block_arm)

        # Preflight passes but settle delay not elapsed yet.
        out = ca.update(CaseAutostartInput(stowed=False, case_open=True,
                                           preflight_status=PREFLIGHT_PASS), 50)
        self.assertEqual(out.state, CaseState.PREFLIGHT)
        self.assertFalse(out.request_arm)

        out = ca.update(CaseAutostartInput(stowed=False, case_open=True,
                                           preflight_status=PREFLIGHT_PASS), 130)
        self.assertEqual(out.state, CaseState.WAIT_START)
        self.assertTrue(out.block_arm)

        # Server absent -> stays waiting, never arms.
        out = ca.update(CaseAutostartInput(stowed=False, case_open=True,
                                           preflight_status=PREFLIGHT_PASS,
                                           server_link_ok=False), 200)
        self.assertEqual(out.state, CaseState.WAIT_START)
        self.assertFalse(out.request_arm)

        out = ca.update(CaseAutostartInput(stowed=False, case_open=True,
                                           preflight_status=PREFLIGHT_PASS,
                                           server_link_ok=True), 250)
        self.assertEqual(out.state, CaseState.READY)
        self.assertTrue(out.request_arm)
        self.assertFalse(out.block_arm)
        # Next tick within arm period -> no duplicate request.
        out = ca.update(CaseAutostartInput(stowed=False, case_open=True,
                                           preflight_status=PREFLIGHT_PASS,
                                           server_link_ok=True), 260)
        self.assertFalse(out.request_arm)
        out = ca.update(CaseAutostartInput(stowed=False, case_open=True,
                                           preflight_status=PREFLIGHT_PASS,
                                           server_link_ok=True), 360)
        self.assertTrue(out.request_arm)
        # (READY transition performed by the previous call already armed.)
        self.assertEqual(out.state, CaseState.READY)

    def test_preflight_failure_blocks_and_estop_overrides(self):
        ca = CaseAutostart(self._cfg())
        ca.begin(ca.cfg, 0)
        out = ca.update(CaseAutostartInput(stowed=False, case_open=True,
                                           preflight_status=PREFLIGHT_FAIL,
                                           server_link_ok=True), 10)
        self.assertEqual(out.state, CaseState.BLOCKED)
        out = ca.update(CaseAutostartInput(stowed=False, case_open=True,
                                           preflight_status=PREFLIGHT_FAIL,
                                           server_link_ok=True), 20)
        self.assertEqual(out.state, CaseState.BLOCKED)
        self.assertTrue(out.block_arm)
        self.assertFalse(out.request_arm)

        out = ca.update(CaseAutostartInput(stowed=False, case_open=True,
                                           estop_latched=True,
                                           preflight_status=PREFLIGHT_PASS,
                                           server_link_ok=True), 30)
        self.assertEqual(out.state, CaseState.ESTOP)
        self.assertTrue(out.block_arm)

    def test_server_loss_and_stow_after_ready(self):
        ca = CaseAutostart(self._cfg(start_delay_ms=0))
        ca.begin(ca.cfg, 0)
        inp = CaseAutostartInput(stowed=False, case_open=True,
                                 preflight_status=PREFLIGHT_PASS,
                                 server_link_ok=True)
        ca.update(inp, 10)
        ca.update(inp, 20)
        self.assertEqual(ca.state, CaseState.READY)
        out = ca.update(CaseAutostartInput(stowed=False, case_open=True,
                                           preflight_status=PREFLIGHT_PASS,
                                           server_link_ok=False), 30)
        self.assertEqual(out.state, CaseState.WAIT_START)
        self.assertFalse(out.request_arm)
        out = ca.update(CaseAutostartInput(stowed=True, case_open=False,
                                           preflight_status=PREFLIGHT_PASS,
                                           server_link_ok=True), 40)
        self.assertEqual(out.state, CaseState.STOWED)
        self.assertTrue(out.block_arm)


class CaseLaunchSimTests(unittest.TestCase):
    def test_five_drones_case_launch_success(self):
        sc = CaseLaunchScenario(5)
        # While closed/stowed nothing arms even if server is already up.
        sc.start_server(0)
        sc.run_for(2000)
        self.assertEqual(sc.armed_ids(), [])
        for did, d in sc.drones.items():
            self.assertEqual(d.autostart.state, CaseState.STOWED)
            self.assertTrue(d.stowed)

        sc.open_case()
        sc.run_for(3000)
        self.assertEqual(sc.armed_ids(), [1, 2, 3, 4, 5])
        for did, d in sc.drones.items():
            self.assertEqual(d.autostart.state, CaseState.READY)
            self.assertTrue(d.armed)
            self.assertGreaterEqual(len(d.arm_packets), 1)
            first = d.arm_packets[0]
            self.assertTrue(first.valid())
            self.assertEqual(first.flags & CTRL_FLAG_ARM, CTRL_FLAG_ARM)
            self.assertEqual(first.flags & CTRL_FLAG_ESTOP, 0)
            self.assertEqual(first.throttle, 0)
            self.assertTrue(d.preflight.passed)

    def test_single_fault_blocks_only_that_drone(self):
        faults = [
            ("battery_low", PREFLIGHT_CHECK_BATTERY),
            ("camera_fail", PREFLIGHT_CHECK_CAMERA),
            ("imu_fail", PREFLIGHT_CHECK_IMU),
            ("tof_missing", PREFLIGHT_CHECK_TOF),
            ("telemetry_stale", PREFLIGHT_CHECK_UART),
            ("wifi_down", PREFLIGHT_CHECK_WIFI),
            ("espnow_down", PREFLIGHT_CHECK_ESPNOW),
            ("uart_down", PREFLIGHT_CHECK_UART),
        ]
        for fault, check in faults:
            with self.subTest(fault=fault):
                sc = CaseLaunchScenario(5)
                sc.set_fault(3, fault)
                sc.open_case(0)
                sc.start_server(100)
                sc.run_for(14000)
                self.assertNotIn(3, sc.armed_ids(), fault)
                self.assertEqual(sc.armed_ids(), [1, 2, 4, 5], fault)
                d3 = sc.drones[3]
                self.assertEqual(d3.autostart.state,
                                 CaseState.BLOCKED, fault)
                res = d3.preflight.last
                self.assertEqual(res.status, PREFLIGHT_FAIL, fault)
                self.assertTrue(res.failed_checks & preflight_bit(check),
                                f"{fault}: 0x{res.failed_checks:02X}")
                self.assertEqual(d3.arm_packets, [])

    def test_per_drone_server_fault_blocks_only_that_drone(self):
        sc = CaseLaunchScenario(5)
        sc.set_fault(2, "server_link_down")
        sc.open_case(0)
        sc.start_server(100)
        sc.run_for(14000)
        self.assertNotIn(2, sc.armed_ids())
        self.assertEqual(sc.armed_ids(), [1, 3, 4, 5])
        res = sc.drones[2].preflight.last
        self.assertTrue(res.failed_checks &
                        preflight_bit(PREFLIGHT_CHECK_SERVER))

    def test_wait_for_server_start_condition(self):
        # Preflight tolerates no server (solo launch config), but case
        # autostart still waits for the server/start condition.
        pf_cfg = PreflightConfig(require_server=False)
        sc = CaseLaunchScenario(5, preflight_cfg=pf_cfg)
        sc.open_case(0)
        sc.run_for(3000)
        self.assertEqual(sc.armed_ids(), [])
        for d in sc.drones.values():
            self.assertEqual(d.autostart.state, CaseState.WAIT_START)
            self.assertTrue(d.preflight.passed)
        sc.start_server()
        sc.run_for(500)
        self.assertEqual(sc.armed_ids(), [1, 2, 3, 4, 5])

    def test_fault_recovery_rearms_after_retry(self):
        sc = CaseLaunchScenario(5)
        sc.set_fault(4, "battery_low")
        sc.open_case(0)
        sc.start_server(100)
        sc.run_for(14000)
        self.assertNotIn(4, sc.armed_ids())
        self.assertEqual(sc.armed_ids(), [1, 2, 3, 5])
        sc.set_fault(4, "battery_low", False)
        sc.run_for(2000)
        self.assertEqual(sc.armed_ids(), [1, 2, 3, 4, 5])
        self.assertEqual(sc.drones[4].autostart.state, CaseState.READY)

    def test_red_button_and_pouch_block_and_require_explicit_reset(self):
        sc = CaseLaunchScenario(5)
        sc.open_case(0)
        sc.start_server(100)
        sc.run_for(3000)
        self.assertEqual(sc.armed_ids(), [1, 2, 3, 4, 5])

        sc.press_red_button(2, now_ms=3200)
        sc.step(100)
        d2 = sc.drones[2]
        self.assertTrue(d2.estop_latched)
        self.assertFalse(d2.armed)
        self.assertEqual(d2.autostart.state, CaseState.ESTOP)
        self.assertGreaterEqual(len(d2.estop_packets), 1)
        estop = d2.estop_packets[0]
        self.assertTrue(estop.valid())
        self.assertEqual(estop.flags & CTRL_FLAG_ESTOP, CTRL_FLAG_ESTOP)
        self.assertEqual(estop.flags & CTRL_FLAG_LOCAL_GUIDE,
                         CTRL_FLAG_LOCAL_GUIDE)
        self.assertEqual(estop.throttle, 0)

        # Release button without explicit reset -> stays latched.
        sc.release_red_button(2)
        sc.run_for(1000)
        self.assertTrue(d2.estop_latched)
        self.assertFalse(d2.armed)
        self.assertFalse(sc.reset_estop(2, explicit=False))
        self.assertTrue(d2.estop_latched)
        self.assertTrue(sc.reset_estop(2, explicit=True))
        self.assertFalse(d2.estop_latched)
        sc.run_for(1500)
        self.assertIn(2, sc.armed_ids())

        # Pouch / closed case blocks arm for that drone.
        sc.drones[1].stowed = True
        sc.step(100)
        self.assertFalse(sc.drones[1].armed)
        self.assertEqual(sc.drones[1].autostart.state, CaseState.STOWED)
        sc.drones[1].stowed = False
        sc.run_for(1500)
        self.assertIn(1, sc.armed_ids())


class CaseFirmwareHostTests(unittest.TestCase):
    _HARNESS = r"""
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
"""

    def test_cam_safety_modules_host_harness(self):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("no host C++ compiler available")
        src_dir = _ROOT / "firmware" / "cam" / "src"
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
            harness = Path(td) / "harness.cpp"
            harness.write_text(self._HARNESS)
            binary = Path(td) / "cam_case_test"
            cmd = [
                compiler, "-std=c++17", "-Wall", "-Wextra",
                f"-I{_ROOT / 'shared'}", f"-I{src_dir}",
                str(src_dir / "preflight.cpp"),
                str(src_dir / "case_autostart.cpp"),
                str(src_dir / "cam_safety.cpp"),
                str(harness), "-o", str(binary), "-lm",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertIn("ALL_OK", run.stdout)
            for tag in ("preflight_ok", "case_autostart_ok",
                        "red_button_ok", "pouch_ok"):
                self.assertIn(tag, run.stdout)


if __name__ == "__main__":
    unittest.main()
