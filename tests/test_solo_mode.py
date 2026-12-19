"""Tests for CAM solo mode (single drone without server/swarm).

* host-compiled pure C++ state machine (firmware/cam/src/solo_mode.{h,cpp});
* protocol/state assertions: solo mode reuses existing beacon flags/role and
  mission mode fields (no shared/protocol change), and safety ControlPackets
  remain valid.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SHARED = _ROOT / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from protocol import (  # noqa: E402
    BEACON_FLAG_AUTONOMOUS,
    BEACON_FLAG_DEAD_HAND,
    BEACON_FLAG_EMERGENCY_LAND,
    BEACON_FLAG_SERVER_LINK_OK,
    BEACON_FLAG_TARGET_FOUND,
    CTRL_FLAG_ESTOP,
    CTRL_FLAG_LOCAL_GUIDE,
    ControlPacket,
    MISSION_FLAG_TARGET_FOUND,
    SWARM_MISSION_MODE_AUTONOMOUS,
    SWARM_MISSION_MODE_IDLE,
    SWARM_ROLE_AUTONOMOUS_SEARCH,
    SWARM_ROLE_AUTONOMOUS_TRACK,
    SWARM_ROLE_EMERGENCY_LAND,
    SWARM_ROLE_SEARCH,
    SwarmBeaconPacket,
    SwarmMissionPacket,
)


class SoloProtocolMappingTests(unittest.TestCase):
    """Solo mode must publish using existing protocol fields only."""

    def test_beacon_fields_valid_and_distinguishable(self):
        beacon = SwarmBeaconPacket(
            drone_id=4,
            status=SWARM_ROLE_AUTONOMOUS_TRACK,
            flags=(BEACON_FLAG_AUTONOMOUS | BEACON_FLAG_DEAD_HAND |
                   BEACON_FLAG_TARGET_FOUND),
            seq=3,
            battery_mv=15200,
            dist_to_target_mm=1800,
        )
        raw = beacon.pack()
        parsed = SwarmBeaconPacket.unpack(raw)
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.status, SWARM_ROLE_AUTONOMOUS_TRACK)
        self.assertTrue(parsed.flags & BEACON_FLAG_AUTONOMOUS)
        self.assertTrue(parsed.flags & BEACON_FLAG_DEAD_HAND)
        self.assertTrue(parsed.flags & BEACON_FLAG_TARGET_FOUND)
        self.assertFalse(parsed.flags & BEACON_FLAG_SERVER_LINK_OK)
        # Solo search role is the existing autonomous search role.
        self.assertNotEqual(SWARM_ROLE_AUTONOMOUS_SEARCH, SWARM_ROLE_SEARCH)

    def test_solo_mission_mode_and_search_role(self):
        mission = SwarmMissionPacket(
            drone_id=4,
            mode_flags=SWARM_MISSION_MODE_AUTONOMOUS,
            seq=5,
            confidence=0,
            target_dist_mm=0xFFFF,
        )
        parsed = SwarmMissionPacket.unpack(mission.pack())
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.mode_flags & 0x0F,
                         SWARM_MISSION_MODE_AUTONOMOUS)
        self.assertFalse(parsed.mode_flags & MISSION_FLAG_TARGET_FOUND)

        mission_locked = SwarmMissionPacket(
            drone_id=4,
            mode_flags=(SWARM_MISSION_MODE_AUTONOMOUS |
                        MISSION_FLAG_TARGET_FOUND),
            seq=6,
            confidence=80,
        )
        parsed2 = SwarmMissionPacket.unpack(mission_locked.pack())
        self.assertTrue(parsed2.valid())
        self.assertEqual(parsed2.mode_flags & 0x0F,
                         SWARM_MISSION_MODE_AUTONOMOUS)
        self.assertTrue(parsed2.mode_flags & MISSION_FLAG_TARGET_FOUND)

    def test_idle_and_emergency_mapping_exist(self):
        self.assertEqual(SWARM_MISSION_MODE_IDLE, 0)
        self.assertEqual(SWARM_ROLE_EMERGENCY_LAND, 6)
        self.assertEqual(BEACON_FLAG_EMERGENCY_LAND, 0x04)

    def test_local_estop_control_packet_valid(self):
        pkt = ControlPacket(
            drone_id=4,
            flags=CTRL_FLAG_LOCAL_GUIDE | CTRL_FLAG_ESTOP,
            throttle=0,
        )
        parsed = ControlPacket.unpack(pkt.pack())
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.flags & CTRL_FLAG_ESTOP, CTRL_FLAG_ESTOP)
        self.assertEqual(parsed.flags & CTRL_FLAG_LOCAL_GUIDE,
                         CTRL_FLAG_LOCAL_GUIDE)


class SoloModeFirmwareHostTests(unittest.TestCase):
    _HARNESS = r"""
#include "solo_mode.h"
#include "protocol.h"
#include <cassert>
#include <cstdio>
#include <cstring>

static SoloInput baseInput() {
    SoloInput in;
    in.server_linked = false;
    in.fresh_neighbors = 0;
    in.preflight_passed = true;
    in.red_estop_latched = false;
    in.stowed = false;
    in.emergency = false;
    in.telemetry_armed = true;
    in.target_found = false;
    in.radar_intercept_valid = false;
    return in;
}

int main() {
    /* 1. Disabled mode never activates. */
    {
        SoloConfig cfg;
        cfg.mode = SOLO_MODE_OFF;
        cfg.enter_grace_ms = 100;
        SoloMode solo;
        solo.begin(cfg);
        SoloInput in = baseInput();
        in.target_found = true;
        SoloOutput out = solo.update(in, 0);
        assert(out.state == SOLO_STATE_OFF);
        assert(!out.active);
        assert(!out.local_guidance);
        assert(out.role == SWARM_ROLE_SEARCH);
        assert(out.beacon_flags == 0);
        out = solo.update(in, 1000);
        assert(!out.active);
        printf("disabled_ok\n");
    }

    /* 2. Auto mode: server loss + no neighbours -> PENDING -> ACTIVE. */
    {
        SoloConfig cfg;
        cfg.mode = SOLO_MODE_AUTO;
        cfg.enter_grace_ms = 1000;
        cfg.exit_grace_ms = 500;
        cfg.auto_arm = true;
        SoloMode solo;
        solo.begin(cfg);

        SoloInput in = baseInput();
        in.server_linked = true;
        SoloOutput out = solo.update(in, 0);
        assert(out.state == SOLO_STATE_OFF);
        assert(!out.active);

        /* Server lost, but a fresh swarm peer is visible: no solo. */
        in.server_linked = false;
        in.fresh_neighbors = 2;
        out = solo.update(in, 100);
        assert(out.state == SOLO_STATE_OFF);
        assert(!out.active);

        in.fresh_neighbors = 0;
        out = solo.update(in, 200);
        assert(out.state == SOLO_STATE_PENDING);
        assert(out.pending);
        assert(!out.active);
        assert(!out.local_guidance);

        out = solo.update(in, 1199);
        assert(out.state == SOLO_STATE_PENDING);

        out = solo.update(in, 1200);
        assert(out.state == SOLO_STATE_ACTIVE);
        assert(out.active);
        assert(out.local_guidance);
        assert(out.suppress_server_control);
        assert(out.priority == SOLO_PRIORITY_SEARCH);
        assert(out.role == SWARM_ROLE_AUTONOMOUS_SEARCH);
        assert(out.beacon_flags ==
               (BEACON_FLAG_AUTONOMOUS | BEACON_FLAG_DEAD_HAND));
        assert(out.mission_mode_flags == SWARM_MISSION_MODE_AUTONOMOUS);

        /* Target has priority over radar and search. */
        in.target_found = true;
        in.radar_intercept_valid = true;
        out = solo.update(in, 1300);
        assert(out.active);
        assert(out.priority == SOLO_PRIORITY_TARGET);
        assert(out.target_priority && !out.radar_priority);
        assert(out.role == SWARM_ROLE_AUTONOMOUS_TRACK);
        assert(out.mission_mode_flags &
               (SWARM_MISSION_MODE_AUTONOMOUS | MISSION_FLAG_TARGET_FOUND));

        /* Radar intercept next when no camera contact. */
        in.target_found = false;
        out = solo.update(in, 1400);
        assert(out.priority == SOLO_PRIORITY_RADAR);
        assert(out.radar_priority && !out.target_priority);
        assert(out.role == SWARM_ROLE_AUTONOMOUS_TRACK);
        assert(out.mission_mode_flags & MISSION_FLAG_TARGET_FOUND);

        /* Server returns -> EXITING, server guidance restored after grace. */
        in.server_linked = true;
        in.radar_intercept_valid = false;
        out = solo.update(in, 1500);
        assert(out.state == SOLO_STATE_EXITING);
        assert(out.exit_to_server);
        assert(!out.active);
        assert(!out.local_guidance);
        assert(!out.suppress_server_control);
        out = solo.update(in, 1600);
        assert(out.state == SOLO_STATE_EXITING);
        out = solo.update(in, 2000);
        assert(out.state == SOLO_STATE_OFF);
        assert(!out.active);
        assert(out.role == SWARM_ROLE_SEARCH);
        assert(out.beacon_flags == 0);
        printf("auto_ok\n");
    }

    /* 3. Neighbour return also exits solo; safety blocks override. */
    {
        SoloConfig cfg;
        cfg.mode = SOLO_MODE_AUTO;
        cfg.enter_grace_ms = 100;
        cfg.exit_grace_ms = 100;
        cfg.auto_arm = true;
        SoloMode solo;
        solo.begin(cfg);
        SoloInput in = baseInput();
        in.telemetry_armed = false;
        SoloOutput out = solo.update(in, 0);
        assert(out.state == SOLO_STATE_PENDING);
        out = solo.update(in, 100);
        assert(out.active);
        assert(out.arm_requested);  /* preflight passed + auto_arm */

        in.preflight_passed = false;
        out = solo.update(in, 110);
        assert(out.active);
        assert(!out.arm_requested);
        in.preflight_passed = true;

        /* Red E-STOP blocks guidance and arm; state returns to OFF. */
        in.red_estop_latched = true;
        out = solo.update(in, 120);
        assert(out.state == SOLO_STATE_OFF);
        assert(!out.active);
        assert(!out.local_guidance);
        assert(!out.arm_requested);
        assert(!out.suppress_server_control);
        in.red_estop_latched = false;

        out = solo.update(in, 130);
        assert(out.state == SOLO_STATE_PENDING);
        out = solo.update(in, 230);
        assert(out.active);

        /* Emergency state blocks too. */
        in.emergency = true;
        out = solo.update(in, 240);
        assert(out.state == SOLO_STATE_OFF);
        assert(!out.local_guidance);
        in.emergency = false;

        /* Stowed/pouch blocks. */
        out = solo.update(in, 250);
        assert(out.state == SOLO_STATE_PENDING);
        in.stowed = true;
        out = solo.update(in, 260);
        assert(out.state == SOLO_STATE_OFF);
        in.stowed = false;

        out = solo.update(in, 270);
        assert(out.state == SOLO_STATE_PENDING);
        out = solo.update(in, 370);
        assert(out.active);

        /* Neighbour appears: exit solo after grace, not to server-guided
         * but back to normal swarm/dead-hand handling. */
        in.fresh_neighbors = 1;
        out = solo.update(in, 380);
        assert(out.state == SOLO_STATE_EXITING);
        assert(!out.exit_to_server);
        out = solo.update(in, 500);
        assert(out.state == SOLO_STATE_OFF);
        assert(in.fresh_neighbors == 1);
        printf("safety_ok\n");
    }

    /* 4. Forced mode ignores a present server while active. */
    {
        SoloConfig cfg;
        cfg.mode = SOLO_MODE_FORCED;
        cfg.auto_arm = false;
        SoloMode solo;
        solo.begin(cfg);
        SoloInput in = baseInput();
        in.server_linked = true;
        in.telemetry_armed = false;
        SoloOutput out = solo.update(in, 0);
        assert(out.state == SOLO_STATE_ACTIVE);
        assert(out.active);
        assert(out.suppress_server_control);
        assert(out.local_guidance);
        assert(!out.arm_requested);
        in.red_estop_latched = true;
        out = solo.update(in, 10);
        assert(out.state == SOLO_STATE_OFF);
        assert(!out.active);
        printf("forced_ok\n");
    }

    /* 5. State names and reset. */
    {
        SoloMode solo;
        SoloConfig cfg;
        cfg.mode = SOLO_MODE_AUTO;
        cfg.enter_grace_ms = 0;
        solo.begin(cfg);
        SoloInput in = baseInput();
        SoloOutput out = solo.update(in, 0);
        assert(out.state == SOLO_STATE_PENDING);
        out = solo.update(in, 1);
        assert(out.state == SOLO_STATE_ACTIVE);
        assert(strcmp(SoloMode::stateName(out.state), "ACTIVE") == 0);
        out = solo.reset(1);
        assert(out.state == SOLO_STATE_OFF);
        assert(!out.active);
        printf("reset_ok\n");
    }

    printf("ALL_OK\n");
    return 0;
}
"""

    def test_solo_mode_host_harness(self):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("no host C++ compiler available")
        src_dir = _ROOT / "firmware" / "cam" / "src"
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
            harness = Path(td) / "harness.cpp"
            harness.write_text(self._HARNESS)
            binary = Path(td) / "solo_mode_test"
            cmd = [
                compiler, "-std=c++17", "-Wall", "-Wextra",
                f"-I{_ROOT / 'shared'}", f"-I{src_dir}",
                str(src_dir / "solo_mode.cpp"), str(harness),
                "-o", str(binary), "-lm",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertIn("ALL_OK", run.stdout)
            for tag in ("disabled_ok", "auto_ok", "safety_ok", "forced_ok",
                        "reset_ok"):
                self.assertIn(tag, run.stdout)


if __name__ == "__main__":
    unittest.main()
