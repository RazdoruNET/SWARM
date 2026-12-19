"""SITL model: "пятёрка из кейса" — case auto-start with preflight self-test.

This is a lightweight, hardware-independent simulation of five drones sitting
in a transport case.  It mirrors the ESP32-CAM state machines compiled into
``firmware/cam/src/preflight.cpp`` and ``firmware/cam/src/case_autostart.cpp``
so the same success and failure cases can be exercised without PyBullet or
real hardware:

* the case opens (lid switch / pouch released), each CAM runs a preflight
  self-test (camera frame, IMU/FC telemetry freshness, ToF presence, battery,
  UART link, Wi-Fi/server link, ESP-NOW peers);
* on PREFLIGHT PASS the CAM waits for the server/start condition and then
  sends idle ARM ``ControlPacket``s to its FC;
* any failed check keeps that drone blocked (and logs why) while the rest of
  the flock can still launch;
* red-button E-STOP / transport-pouch stow block arm and auto-start.

Run standalone:
    python sim/case_launch.py --drones 5
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Dict, Iterable, List, Optional

_HERE = Path(__file__).resolve().parent
_SHARED = _HERE.parent / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from protocol import (  # noqa: E402
    CTRL_FLAG_ALT_HOLD,
    CTRL_FLAG_ANGLE_MODE,
    CTRL_FLAG_ARM,
    CTRL_FLAG_ESTOP,
    CTRL_FLAG_LOCAL_GUIDE,
    ControlPacket,
    SWARM_MAGIC_CTRL,
    SWARM_VERSION,
    TELEM_FLAG_IMU_OK,
    TELEM_FLAG_TOF_OK,
    SWARM_TOF_COUNT,
    crc16_ccitt,
)

# Defaults mirror firmware/cam/src/cam_config.h.
CAM_PREFLIGHT_MIN_BATTERY_MV = 14000
CAM_PREFLIGHT_TELEMETRY_TIMEOUT_MS = 1500
CAM_PREFLIGHT_SERVER_TIMEOUT_MS = 5000
CAM_PREFLIGHT_BOOT_TIMEOUT_MS = 12000
CAM_PREFLIGHT_RETRY_MS = 500
CAM_PREFLIGHT_MIN_TOF_COUNT = 2
CAM_PREFLIGHT_MIN_ESPNOW_PEERS = 0
CAM_PREFLIGHT_REQUIRE_WIFI = True
CAM_PREFLIGHT_REQUIRE_SERVER = True
CAM_PREFLIGHT_REQUIRE_ESPNOW = True

CAM_CASE_AUTOSTART_DELAY_MS = 1000
CAM_CASE_ARM_PERIOD_MS = 100

CAM_STATUS_RESERVED_PREFLIGHT_PASS = 0x01
CAM_STATUS_RESERVED_PREFLIGHT_FAIL = 0x02
CAM_STATUS_RESERVED_ESTOP_LATCHED = 0x04
CAM_STATUS_RESERVED_STOWED = 0x08
CAM_STATUS_RESERVED_CASE_AUTOSTART = 0x10
CAM_STATUS_RESERVED_SOLO_ACTIVE = 0x20
CAM_STATUS_RESERVED_RED_BUTTON_PRESSED = 0x40
CAM_STATUS_RESERVED_SOLO_FORCED = 0x80

PREFLIGHT_CHECK_CAMERA = 0
PREFLIGHT_CHECK_IMU = 1
PREFLIGHT_CHECK_TOF = 2
PREFLIGHT_CHECK_BATTERY = 3
PREFLIGHT_CHECK_UART = 4
PREFLIGHT_CHECK_WIFI = 5
PREFLIGHT_CHECK_SERVER = 6
PREFLIGHT_CHECK_ESPNOW = 7
PREFLIGHT_CHECK_COUNT = 8

PREFLIGHT_NOT_RUN = 0
PREFLIGHT_RUNNING = 1
PREFLIGHT_PASS = 2
PREFLIGHT_FAIL = 3

_CHECK_NAMES = (
    "CAMERA", "IMU", "TOF", "BATTERY", "UART", "WIFI", "SERVER", "ESPNOW",
)
_STATUS_NAMES = {0: "NOT_RUN", 1: "RUNNING", 2: "PASS", 3: "FAIL"}


def preflight_bit(check: int) -> int:
    return 1 << int(check)


def preflight_status_name(status: int) -> str:
    return _STATUS_NAMES.get(int(status), "UNKNOWN")


def preflight_check_name(check: int) -> str:
    if 0 <= check < len(_CHECK_NAMES):
        return _CHECK_NAMES[check]
    return "UNKNOWN"


def preflight_failed_names(failed_mask: int) -> List[str]:
    return [_CHECK_NAMES[i] for i in range(PREFLIGHT_CHECK_COUNT)
            if failed_mask & (1 << i)]


@dataclass
class PreflightConfig:
    min_battery_mv: int = CAM_PREFLIGHT_MIN_BATTERY_MV
    telemetry_timeout_ms: int = CAM_PREFLIGHT_TELEMETRY_TIMEOUT_MS
    server_timeout_ms: int = CAM_PREFLIGHT_SERVER_TIMEOUT_MS
    boot_timeout_ms: int = CAM_PREFLIGHT_BOOT_TIMEOUT_MS
    min_tof_count: int = CAM_PREFLIGHT_MIN_TOF_COUNT
    min_espnow_peers: int = CAM_PREFLIGHT_MIN_ESPNOW_PEERS
    require_wifi: bool = CAM_PREFLIGHT_REQUIRE_WIFI
    require_server: bool = CAM_PREFLIGHT_REQUIRE_SERVER
    require_espnow: bool = CAM_PREFLIGHT_REQUIRE_ESPNOW


@dataclass
class PreflightInput:
    camera_ok: bool = False
    camera_frames: int = 0
    telemetry_valid: bool = False
    telemetry_age_ms: int = 0xFFFFFFFF
    telemetry_flags: int = 0
    battery_mv: int = 0
    tof_valid_count: int = 0
    uart_initialized: bool = False
    wifi_connected: bool = False
    server_link_ok: bool = False
    server_age_ms: int = 0xFFFFFFFF
    espnow_ready: bool = False
    espnow_peers: int = 0


@dataclass
class PreflightResult:
    status: int = PREFLIGHT_NOT_RUN
    failed_checks: int = 0xFF
    passed_checks: int = 0
    battery_mv: int = 0
    tof_valid_count: int = 0
    espnow_peers: int = 0
    updated_ms: int = 0


class CamPreflight:
    """Python mirror of firmware/cam/src/preflight.{h,cpp}."""

    def __init__(self, cfg: Optional[PreflightConfig] = None) -> None:
        self.cfg = cfg or PreflightConfig()
        self.last = PreflightResult()
        self.boot_started_ms = 0
        self.begun = False
        self.boot_latched = False
        self.boot_timed_out = False

    def begin(self, now_ms: int = 0) -> None:
        self.last = PreflightResult(updated_ms=int(now_ms))
        self.boot_started_ms = int(now_ms)
        self.begun = True
        self.boot_latched = False
        self.boot_timed_out = False

    def evaluate(self, inp: PreflightInput, now_ms: int) -> PreflightResult:
        cfg = self.cfg
        telemetry_fresh = (
            inp.telemetry_valid and
            inp.telemetry_age_ms <= cfg.telemetry_timeout_ms
        )
        ok = [
            inp.camera_ok and inp.camera_frames > 0,
            telemetry_fresh and (inp.telemetry_flags & TELEM_FLAG_IMU_OK) != 0,
            (telemetry_fresh and
             (inp.telemetry_flags & TELEM_FLAG_TOF_OK) != 0 and
             inp.tof_valid_count >= cfg.min_tof_count),
            telemetry_fresh and inp.battery_mv >= cfg.min_battery_mv,
            inp.uart_initialized and telemetry_fresh,
            (not cfg.require_wifi) or inp.wifi_connected,
            ((not cfg.require_server) or
             (inp.server_link_ok and
              inp.server_age_ms <= cfg.server_timeout_ms)),
            ((not cfg.require_espnow) or
             (inp.espnow_ready and
              inp.espnow_peers >= cfg.min_espnow_peers)),
        ]
        failed = 0
        passed = 0
        for i, good in enumerate(ok):
            if good:
                passed |= preflight_bit(i)
            else:
                failed |= preflight_bit(i)
        return PreflightResult(
            status=PREFLIGHT_PASS if failed == 0 else PREFLIGHT_FAIL,
            failed_checks=failed,
            passed_checks=passed,
            battery_mv=int(inp.battery_mv),
            tof_valid_count=int(inp.tof_valid_count),
            espnow_peers=int(inp.espnow_peers),
            updated_ms=int(now_ms),
        )

    def poll_boot(self, inp: PreflightInput, now_ms: int) -> PreflightResult:
        if not self.begun:
            self.begin(now_ms)
        if self.boot_latched:
            return self.last
        res = self.evaluate(inp, now_ms)
        elapsed = int(now_ms) - self.boot_started_ms
        if res.failed_checks == 0:
            res.status = PREFLIGHT_PASS
            self.boot_latched = True
            self.last = res
            return self.last
        if self.cfg.boot_timeout_ms > 0 and elapsed >= self.cfg.boot_timeout_ms:
            res.status = PREFLIGHT_FAIL
            self.boot_latched = True
            self.boot_timed_out = True
            self.last = res
            return self.last
        res.status = PREFLIGHT_RUNNING
        self.last = res
        return self.last

    def arm_check(self, inp: PreflightInput, now_ms: int) -> PreflightResult:
        if not self.begun:
            self.begin(now_ms)
        res = self.evaluate(inp, now_ms)
        self.boot_latched = True
        if res.status == PREFLIGHT_PASS:
            self.boot_timed_out = False
        self.last = res
        return self.last

    def reset(self, now_ms: int = 0) -> None:
        self.last = PreflightResult(updated_ms=int(now_ms))
        self.boot_started_ms = int(now_ms)
        self.boot_latched = False
        self.boot_timed_out = False
        self.begun = True

    @property
    def passed(self) -> bool:
        return self.last.status == PREFLIGHT_PASS

    @property
    def can_arm(self) -> bool:
        return self.passed


class CaseState(IntEnum):
    DISABLED = 0
    STOWED = 1
    PREFLIGHT = 2
    WAIT_START = 3
    READY = 4
    BLOCKED = 5
    ESTOP = 6


_CASE_NAMES = {
    0: "DISABLED", 1: "STOWED", 2: "PREFLIGHT", 3: "WAIT_START",
    4: "READY", 5: "BLOCKED", 6: "ESTOP",
}


def case_state_name(state: int) -> str:
    return _CASE_NAMES.get(int(state), "UNKNOWN")


@dataclass
class CaseAutostartConfig:
    enabled: bool = False
    require_server: bool = True
    require_start: bool = False
    arm_on_ready: bool = True
    start_delay_ms: int = 0
    arm_period_ms: int = CAM_CASE_ARM_PERIOD_MS


@dataclass
class CaseAutostartInput:
    stowed: bool = True
    case_open: bool = False
    estop_latched: bool = False
    preflight_status: int = PREFLIGHT_NOT_RUN
    server_link_ok: bool = False
    start_authorized: bool = True


@dataclass
class CaseAutostartOutput:
    state: int = CaseState.DISABLED
    request_arm: bool = False
    block_arm: bool = True
    case_blocked: bool = True
    state_since_ms: int = 0
    arm_requests: int = 0
    reason: str = "disabled"


class CaseAutostart:
    """Python mirror of firmware/cam/src/case_autostart.{h,cpp}."""

    def __init__(self, cfg: Optional[CaseAutostartConfig] = None) -> None:
        self.cfg = cfg or CaseAutostartConfig()
        self.out = CaseAutostartOutput()
        self.last_arm_ms = 0
        self.arm_requests = 0
        self.arm_sent = False
        self.begun = False

    def begin(self, cfg: Optional[CaseAutostartConfig] = None,
              now_ms: int = 0) -> None:
        if cfg is not None:
            self.cfg = cfg
        self.out = CaseAutostartOutput(state=CaseState.DISABLED,
                                       state_since_ms=int(now_ms))
        self.last_arm_ms = 0
        self.arm_requests = 0
        self.arm_sent = False
        self.begun = True

    def _set_state(self, state: int, now_ms: int, reason: str) -> None:
        if int(self.out.state) != int(state):
            self.out.state = int(state)
            self.out.state_since_ms = int(now_ms)
            if int(state) != int(CaseState.READY):
                self.arm_sent = False
        self.out.reason = reason

    def update(self, inp: CaseAutostartInput,
               now_ms: int) -> CaseAutostartOutput:
        if not self.begun:
            self.begin(self.cfg, now_ms)
        self.out.request_arm = False
        self.out.block_arm = True
        self.out.case_blocked = True
        cfg = self.cfg

        if not cfg.enabled:
            self._set_state(CaseState.DISABLED, now_ms, "disabled")
            return self.out
        if inp.estop_latched:
            self._set_state(CaseState.ESTOP, now_ms, "e-stop latched")
            return self.out
        if inp.stowed:
            self._set_state(CaseState.STOWED, now_ms, "transport pouch")
            return self.out
        if not inp.case_open:
            self._set_state(CaseState.STOWED, now_ms, "case closed")
            return self.out

        if self.out.state in (CaseState.DISABLED, CaseState.STOWED,
                              CaseState.ESTOP):
            self._set_state(CaseState.PREFLIGHT, now_ms, "case open")

        state = int(self.out.state)
        if state == int(CaseState.PREFLIGHT):
            if inp.preflight_status == PREFLIGHT_PASS:
                elapsed = int(now_ms) - int(self.out.state_since_ms)
                if elapsed >= cfg.start_delay_ms:
                    self._set_state(CaseState.WAIT_START, now_ms,
                                    "preflight pass")
                else:
                    self.out.reason = "settle delay"
                    return self.out
            elif inp.preflight_status == PREFLIGHT_FAIL:
                self._set_state(CaseState.BLOCKED, now_ms,
                                "preflight failed")
                return self.out
            else:
                self.out.reason = "preflight running"
                return self.out
        if int(self.out.state) == int(CaseState.BLOCKED):
            if inp.preflight_status == PREFLIGHT_PASS:
                self._set_state(CaseState.WAIT_START, now_ms,
                                "preflight recovered")
            else:
                self.out.reason = "preflight failed"
                return self.out
        if int(self.out.state) == int(CaseState.WAIT_START):
            if inp.preflight_status == PREFLIGHT_FAIL:
                self._set_state(CaseState.BLOCKED, now_ms,
                                "preflight failed")
                return self.out
            if inp.preflight_status != PREFLIGHT_PASS:
                self._set_state(CaseState.PREFLIGHT, now_ms,
                                "preflight not current")
                return self.out
            server_ok = (not cfg.require_server) or inp.server_link_ok
            start_ok = (not cfg.require_start) or inp.start_authorized
            if server_ok and start_ok:
                self._set_state(CaseState.READY, now_ms, "ready")
                # fall through to READY handling in the same tick
            else:
                self.out.reason = ("waiting for start" if server_ok
                                   else "waiting for server")
                return self.out
        if int(self.out.state) == int(CaseState.READY):
            if inp.preflight_status == PREFLIGHT_FAIL:
                self._set_state(CaseState.BLOCKED, now_ms,
                                "preflight failed")
                return self.out
            if inp.preflight_status != PREFLIGHT_PASS:
                self._set_state(CaseState.PREFLIGHT, now_ms,
                                "preflight not current")
                return self.out
            if cfg.require_server and not inp.server_link_ok:
                self._set_state(CaseState.WAIT_START, now_ms, "server lost")
                return self.out
            if cfg.require_start and not inp.start_authorized:
                self._set_state(CaseState.WAIT_START, now_ms,
                                "start revoked")
                return self.out
            self.out.block_arm = False
            self.out.case_blocked = False
            self.out.reason = "ready"
            if cfg.arm_on_ready:
                due = (not self.arm_sent or
                       int(now_ms) - self.last_arm_ms >= cfg.arm_period_ms)
                if due:
                    self.out.request_arm = True
                    self.last_arm_ms = int(now_ms)
                    self.arm_sent = True
                    self.arm_requests += 1
                    self.out.arm_requests = self.arm_requests
            return self.out
        self._set_state(CaseState.DISABLED, now_ms, "invalid state")
        return self.out

    @property
    def state(self) -> int:
        return int(self.out.state)

    @property
    def ready(self) -> bool:
        return int(self.out.state) == int(CaseState.READY)


class CaseLaunchDrone:
    """One CAM+FC unit simulated inside the transport case."""

    def __init__(self, drone_id: int,
                 preflight_cfg: Optional[PreflightConfig] = None,
                 case_cfg: Optional[CaseAutostartConfig] = None,
                 *, now_ms: int = 0) -> None:
        self.drone_id = int(drone_id)
        self.preflight = CamPreflight(preflight_cfg)
        self.preflight.begin(now_ms)
        self.autostart = CaseAutostart(case_cfg)
        self.autostart.begin(case_cfg, now_ms)

        # Hardware snapshot (healthy defaults).
        self.camera_ok = True
        self.camera_frames = 30
        self.uart_initialized = True
        self.imu_ok = True
        self.tof_ok = True
        self.tof_valid_count = int(SWARM_TOF_COUNT)
        self.battery_mv = 15800
        self.wifi_connected = True
        self.espnow_ready = True
        self.espnow_peers = 4
        self.telemetry_valid = True
        self.telemetry_age_ms = 50
        self.server_fault = False

        # Physical/safety state.
        self.stowed = True
        self.case_open = False
        self.estop_latched = False
        self.red_button_pressed = False

        # Outputs.
        self.armed = False
        self.arm_packets: List[ControlPacket] = []
        self.estop_packets: List[ControlPacket] = []
        self.events: List[str] = []
        self._arm_seq = 0
        self._estop_seq = 0
        self._last_retry_ms = 0
        self._last_state = self.autostart.state
        self._preflight_logged: Optional[tuple] = None

    def build_preflight_input(self, now_ms: int,
                              server_running: bool) -> PreflightInput:
        flags = 0
        if self.imu_ok:
            flags |= TELEM_FLAG_IMU_OK
        if self.tof_ok:
            flags |= TELEM_FLAG_TOF_OK
        server_link = bool(server_running and not self.server_fault)
        return PreflightInput(
            camera_ok=self.camera_ok,
            camera_frames=self.camera_frames,
            telemetry_valid=self.telemetry_valid,
            telemetry_age_ms=self.telemetry_age_ms,
            telemetry_flags=flags,
            battery_mv=self.battery_mv,
            tof_valid_count=self.tof_valid_count,
            uart_initialized=self.uart_initialized,
            wifi_connected=self.wifi_connected,
            server_link_ok=server_link,
            server_age_ms=100 if server_link else 0xFFFFFFFF,
            espnow_ready=self.espnow_ready,
            espnow_peers=self.espnow_peers,
        )

    def press_red_button(self, now_ms: int) -> None:
        self.red_button_pressed = True
        if not self.estop_latched:
            self.estop_latched = True
            self.armed = False
            self._emit(now_ms, "red E-STOP latched")
            self._send_estop(now_ms)

    def release_red_button(self) -> None:
        self.red_button_pressed = False

    def reset_estop(self, now_ms: int, *, explicit: bool = True) -> bool:
        if not self.estop_latched:
            return False
        if self.red_button_pressed:
            return False
        if not explicit:
            return False
        self.estop_latched = False
        self._emit(now_ms, "E-STOP reset")
        return True

    def _send_estop(self, now_ms: int) -> None:
        pkt = ControlPacket(
            drone_id=self.drone_id,
            flags=CTRL_FLAG_LOCAL_GUIDE | CTRL_FLAG_ESTOP,
            seq=self._estop_seq,
            timestamp_ms=int(now_ms) & 0xFFFFFFFF,
            throttle=0,
        )
        pkt.crc16 = crc16_ccitt(pkt.pack(with_crc=False))
        self._estop_seq = (self._estop_seq + 1) & 0xFFFF
        self.estop_packets.append(pkt)

    def _send_idle_arm(self, now_ms: int) -> None:
        pkt = ControlPacket(
            drone_id=self.drone_id,
            flags=CTRL_FLAG_ARM | CTRL_FLAG_ANGLE_MODE | CTRL_FLAG_ALT_HOLD,
            seq=self._arm_seq,
            timestamp_ms=int(now_ms) & 0xFFFFFFFF,
            throttle=0,
        )
        pkt.crc16 = crc16_ccitt(pkt.pack(with_crc=False))
        self._arm_seq = (self._arm_seq + 1) & 0xFFFF
        self.arm_packets.append(pkt)
        if not self.armed:
            self.armed = True
            self._emit(now_ms, "idle ARM sent")

    def _emit(self, now_ms: int, text: str) -> None:
        self.events.append(f"t={int(now_ms)} d{self.drone_id} {text}")

    def _log_preflight(self, now_ms: int, res: PreflightResult) -> None:
        key = (res.status, res.failed_checks)
        if key != self._preflight_logged:
            self._preflight_logged = key
            names = ",".join(preflight_failed_names(res.failed_checks))
            self._emit(now_ms, f"preflight {preflight_status_name(res.status)}"
                               f" failed=0x{res.failed_checks:02X}"
                               + (f" [{names}]" if names else ""))

    def step(self, now_ms: int, server_running: bool) -> None:
        inp = self.build_preflight_input(now_ms, server_running)
        if self.estop_latched and not self.red_button_pressed:
            pass
        if not self.preflight.boot_latched:
            res = self.preflight.poll_boot(inp, now_ms)
        else:
            res = self.preflight.last
            if (self.autostart.cfg.enabled and
                    not self.stowed and not self.estop_latched and
                    res.status != PREFLIGHT_PASS and
                    now_ms - self._last_retry_ms >= CAM_PREFLIGHT_RETRY_MS):
                self._last_retry_ms = now_ms
                res = self.preflight.arm_check(inp, now_ms)
        self._log_preflight(now_ms, res)

        if self.estop_latched:
            # Keep the local ESTOP stream alive at 20 Hz.
            if not self.estop_packets or \
                    now_ms - int(self.estop_packets[-1].timestamp_ms) >= 50:
                self._send_estop(now_ms)

        cinput = CaseAutostartInput(
            stowed=self.stowed,
            case_open=self.case_open,
            estop_latched=self.estop_latched,
            preflight_status=res.status,
            server_link_ok=bool(server_running and not self.server_fault),
            start_authorized=True,
        )
        out = self.autostart.update(cinput, now_ms)
        if int(out.state) != int(self._last_state):
            self._emit(now_ms,
                       f"case {case_state_name(self._last_state)} -> "
                       f"{case_state_name(out.state)} ({out.reason})")
            self._last_state = int(out.state)

        if out.request_arm:
            if self.estop_latched or self.stowed or not self.case_open:
                self._emit(now_ms, "ARM blocked by safety state")
            else:
                fresh = self.preflight.arm_check(inp, now_ms)
                self._log_preflight(now_ms, fresh)
                if fresh.status == PREFLIGHT_PASS:
                    self._send_idle_arm(now_ms)
                else:
                    self._emit(now_ms, "ARM blocked by preflight "
                                       f"failed=0x{fresh.failed_checks:02X}")
        if self.stowed or self.estop_latched:
            self.armed = False


class CaseLaunchScenario:
    """Five (or N) drones powered in a transport case."""

    def __init__(self, n_drones: int = 5,
                 preflight_cfg: Optional[PreflightConfig] = None,
                 case_cfg: Optional[CaseAutostartConfig] = None) -> None:
        self.n_drones = int(n_drones)
        self.preflight_cfg = preflight_cfg or PreflightConfig()
        self.case_cfg = case_cfg or CaseAutostartConfig(
            enabled=True,
            require_server=True,
            arm_on_ready=True,
            start_delay_ms=CAM_CASE_AUTOSTART_DELAY_MS,
            arm_period_ms=CAM_CASE_ARM_PERIOD_MS,
        )
        self.now_ms = 0
        self.server_running = False
        self.case_open = False
        self.drones: Dict[int, CaseLaunchDrone] = {
            i: CaseLaunchDrone(i, self.preflight_cfg, self.case_cfg,
                               now_ms=self.now_ms)
            for i in range(1, self.n_drones + 1)
        }
        self.events: List[str] = []

    def open_case(self, now_ms: Optional[int] = None) -> None:
        if now_ms is not None:
            self.now_ms = int(now_ms)
        self.case_open = True
        for drone in self.drones.values():
            drone.case_open = True
            drone.stowed = False
        self.events.append(f"t={self.now_ms} case opened")

    def close_case(self, now_ms: Optional[int] = None) -> None:
        if now_ms is not None:
            self.now_ms = int(now_ms)
        self.case_open = False
        for drone in self.drones.values():
            drone.case_open = False
            drone.stowed = True
        self.events.append(f"t={self.now_ms} case closed")

    def start_server(self, now_ms: Optional[int] = None) -> None:
        if now_ms is not None:
            self.now_ms = int(now_ms)
        self.server_running = True
        self.events.append(f"t={self.now_ms} server started")

    def stop_server(self, now_ms: Optional[int] = None) -> None:
        if now_ms is not None:
            self.now_ms = int(now_ms)
        self.server_running = False
        self.events.append(f"t={self.now_ms} server stopped")

    def set_fault(self, drone_id: int, name: str, value=True) -> None:
        """Inject / clear a preflight fault on one drone.

        Supported names: battery_low, battery_mv, camera_fail, camera_frames,
        uart_down, imu_fail, tof_missing, tof_ok, tof_count, wifi_down,
        espnow_down, espnow_peers, telemetry_stale, server_link_down.
        """
        d = self.drones[int(drone_id)]
        if name == "battery_low":
            d.battery_mv = 12500 if value else 15800
        elif name == "battery_mv":
            d.battery_mv = int(value)
        elif name == "camera_fail":
            d.camera_ok = not bool(value)
            if value:
                d.camera_frames = 0
            else:
                d.camera_frames = 30
        elif name == "camera_frames":
            d.camera_frames = int(value)
        elif name == "uart_down":
            d.uart_initialized = not bool(value)
        elif name == "imu_fail":
            d.imu_ok = not bool(value)
        elif name == "tof_missing":
            d.tof_ok = not bool(value)
            d.tof_valid_count = 0 if value else int(SWARM_TOF_COUNT)
        elif name == "tof_ok":
            d.tof_ok = bool(value)
        elif name == "tof_count":
            d.tof_valid_count = int(value)
        elif name == "wifi_down":
            d.wifi_connected = not bool(value)
        elif name == "espnow_down":
            d.espnow_ready = not bool(value)
        elif name == "espnow_peers":
            d.espnow_peers = int(value)
        elif name == "telemetry_stale":
            d.telemetry_age_ms = 9000 if value else 50
        elif name == "server_link_down":
            d.server_fault = bool(value)
        else:
            raise ValueError(f"unknown fault: {name}")

    def press_red_button(self, drone_id: int,
                         now_ms: Optional[int] = None) -> None:
        if now_ms is not None:
            self.now_ms = int(now_ms)
        self.drones[int(drone_id)].press_red_button(self.now_ms)

    def release_red_button(self, drone_id: int) -> None:
        self.drones[int(drone_id)].release_red_button()

    def reset_estop(self, drone_id: int, *, explicit: bool = True,
                    now_ms: Optional[int] = None) -> bool:
        if now_ms is not None:
            self.now_ms = int(now_ms)
        return self.drones[int(drone_id)].reset_estop(self.now_ms,
                                                      explicit=explicit)

    def step(self, dt_ms: int = 100) -> None:
        self.now_ms += int(dt_ms)
        for drone in self.drones.values():
            drone.step(self.now_ms, self.server_running)

    def run_for(self, duration_ms: int, dt_ms: int = 100) -> None:
        steps = max(1, int(duration_ms) // int(dt_ms))
        for _ in range(steps):
            self.step(dt_ms)

    def run_until(self, predicate, max_ms: int, dt_ms: int = 100) -> bool:
        elapsed = 0
        if predicate(self):
            return True
        while elapsed < int(max_ms):
            self.step(dt_ms)
            elapsed += int(dt_ms)
            if predicate(self):
                return True
        return False

    def armed_ids(self) -> List[int]:
        return sorted(did for did, d in self.drones.items() if d.armed)

    def ready_ids(self) -> List[int]:
        return sorted(did for did, d in self.drones.items()
                      if d.autostart.state == CaseState.READY)

    def states(self) -> Dict[int, str]:
        return {did: case_state_name(d.autostart.state)
                for did, d in self.drones.items()}

    def all_events(self) -> List[str]:
        out = list(self.events)
        for did in sorted(self.drones):
            out.extend(self.drones[did].events)
        return out


def _demo(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="SITL: 5-drone case launch preflight/autostart")
    ap.add_argument("--drones", type=int, default=5)
    ap.add_argument("--fault", action="append", default=[],
                    help="drone:fault (e.g. 3:battery_low)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--dt-ms", type=int, default=100)
    args = ap.parse_args(argv)

    sc = CaseLaunchScenario(args.drones)
    for spec in args.fault:
        did_s, _, fault = spec.partition(":")
        if did_s and fault:
            sc.set_fault(int(did_s), fault)
    sc.open_case(500)
    sc.start_server(1500)
    for _ in range(args.steps):
        sc.step(args.dt_ms)
    print("case_launch: n=%d case_open=%s server=%s"
          % (args.drones, sc.case_open, sc.server_running))
    for did in sorted(sc.drones):
        d = sc.drones[did]
        print("  d%d state=%s armed=%s arm_pkts=%d"
              % (did, case_state_name(d.autostart.state), d.armed,
                 len(d.arm_packets)))
    for ev in sc.all_events():
        print("  " + ev)
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())
