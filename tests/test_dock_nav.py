"""Dock navigation/beacon protocol and FC DockNav state machine tests."""

from __future__ import annotations

import shutil
import struct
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
    DOCK_NAV_STRUCT,
    DockNavPacket,
    SWARM_DOCK_NAV_FLAG_BEACON_VALID,
    SWARM_DOCK_NAV_FLAG_CHARGING,
    SWARM_DOCK_NAV_FLAG_COORDS_VALID,
    SWARM_DOCK_NAV_FLAG_FULL,
    SWARM_DOCK_NAV_FLAG_LANDED,
    SWARM_DOCK_NAV_FLAG_VALID,
    SWARM_DOCK_RANGE_UNKNOWN,
    SWARM_MAGIC_DOCK_NAV,
    SWARM_STATE_CHARGING,
    SWARM_STATE_RETURN_TO_CHARGE,
    SWARM_UART_TYPE_DOCK_NAV,
    crc16_ccitt,
)


class DockNavProtocolTests(unittest.TestCase):
    def test_packet_layout_and_roundtrip(self):
        self.assertEqual(DOCK_NAV_STRUCT.size, 34)
        self.assertEqual(SWARM_UART_TYPE_DOCK_NAV, 0x0F)
        self.assertEqual(SWARM_STATE_CHARGING, 9)
        self.assertEqual(SWARM_STATE_RETURN_TO_CHARGE, 8)
        pkt = DockNavPacket(
            drone_id=3,
            flags=(SWARM_DOCK_NAV_FLAG_VALID |
                   SWARM_DOCK_NAV_FLAG_COORDS_VALID |
                   SWARM_DOCK_NAV_FLAG_BEACON_VALID),
            dock_id=2,
            seq=7,
            timestamp_ms=123456,
            x_cm=150,
            y_cm=-75,
            z_cm=10,
            beacon_bearing_cdeg=9000,
            beacon_range_cm=250,
            beacon_rssi_dbm=-62,
            pad_radius_cm=35,
            charge_voltage_mv=7420,
            charge_current_ma=1200,
        )
        raw = pkt.pack()
        self.assertEqual(len(raw), 34)
        self.assertEqual(struct.unpack_from("<I", raw, 0)[0],
                         SWARM_MAGIC_DOCK_NAV)
        parsed = DockNavPacket.unpack(raw)
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.magic, SWARM_MAGIC_DOCK_NAV)
        self.assertEqual(parsed.drone_id, 3)
        self.assertEqual(parsed.dock_id, 2)
        self.assertEqual((parsed.x_cm, parsed.y_cm, parsed.z_cm), (150, -75, 10))
        self.assertEqual(parsed.beacon_bearing_cdeg, 9000)
        self.assertEqual(parsed.beacon_range_cm, 250)
        self.assertEqual(parsed.beacon_rssi_dbm, -62)
        self.assertEqual(parsed.pad_radius_cm, 35)
        self.assertEqual(parsed.charge_voltage_mv, 7420)
        self.assertEqual(parsed.charge_current_ma, 1200)
        self.assertTrue(parsed.coords_valid)
        self.assertTrue(parsed.beacon_valid)
        self.assertFalse(parsed.landed)
        self.assertFalse(parsed.charging)
        self.assertFalse(parsed.battery_full)

    def test_status_flags_and_crc_rejection(self):
        pkt = DockNavPacket(
            drone_id=1,
            flags=(SWARM_DOCK_NAV_FLAG_VALID |
                   SWARM_DOCK_NAV_FLAG_LANDED |
                   SWARM_DOCK_NAV_FLAG_CHARGING |
                   SWARM_DOCK_NAV_FLAG_FULL),
            charge_current_ma=1500,
        )
        raw = bytearray(pkt.pack())
        parsed = DockNavPacket.unpack(bytes(raw))
        self.assertTrue(parsed.valid())
        self.assertTrue(parsed.landed)
        self.assertTrue(parsed.charging)
        self.assertTrue(parsed.battery_full)
        raw[10] ^= 0x40  # flip a payload byte
        bad = DockNavPacket.unpack(bytes(raw))
        self.assertFalse(bad.valid())

    def test_defaults(self):
        pkt = DockNavPacket()
        self.assertEqual(pkt.beacon_range_cm, SWARM_DOCK_RANGE_UNKNOWN)
        raw = bytearray(pkt.pack())
        crc = crc16_ccitt(bytes(raw[:-2]))
        self.assertEqual(struct.unpack_from("<H", raw, 32)[0], crc)


_HARNESS = r"""
#include "dock_nav.h"
#include <cassert>
#include <cstdio>

static DockNavPacket make_pkt(uint8_t flags, int16_t bearing_cdeg,
                              uint16_t range_cm, uint16_t pad_radius_cm,
                              int16_t charge_ma = 0) {
    DockNavPacket p{};
    p.magic = SWARM_MAGIC_DOCK_NAV;
    p.version = SWARM_VERSION;
    p.drone_id = SWARM_DOCK_NAV_FLAG_VALID;  /* not used by DockNav */
    p.flags = flags;
    p.dock_id = 1;
    p.pad_radius_cm = pad_radius_cm;
    p.beacon_bearing_cdeg = bearing_cdeg;
    p.beacon_range_cm = range_cm;
    p.charge_current_ma = charge_ma;
    p.crc16 = swarm_crc16_prefix(&p, offsetof(DockNavPacket, crc16));
    return p;
}

struct Pose { int16_t x, y; bool ok; };
static bool pose_cb(void *ctx, int16_t *x, int16_t *y) {
    Pose *p = static_cast<Pose *>(ctx);
    *x = p->x; *y = p->y;
    return p->ok;
}
struct Charge { uint16_t mv; int16_t ma; bool ok; };
static bool charge_cb(void *ctx, uint16_t *mv, int16_t *ma) {
    Charge *c = static_cast<Charge *>(ctx);
    *mv = c->mv; *ma = c->ma;
    return c->ok;
}

int main() {
    const uint8_t VALID = SWARM_DOCK_NAV_FLAG_VALID |
                          SWARM_DOCK_NAV_FLAG_BEACON_VALID;
    /* 1. Beacon homing, descend, landing, charging. */
    {
        DockNav nav;
        nav.begin(1000, 500.0f);
        DockNavInput in{};
        in.now_ms = 1000; in.dt = 0.01f;
        in.tof_down_mm = 500; in.tof_front_mm = SWARM_TOF_NONE;
        in.yaw_deg = 0.0f; in.battery_mv = 7000;
        in.dock_fresh = true;
        in.dock = make_pkt(VALID, 9000, 200, 35);
        DockNavOutput out = nav.update(in);
        assert(out.phase == DockNav::PHASE_HOMING);
        assert(out.yaw_rate_dps > 20.0f);
        in.yaw_deg = 85.0f;
        in.now_ms += 10;
        out = nav.update(in);
        assert(out.pitch_deg < -1.0f);
        in.now_ms += 10;
        in.dock = make_pkt(VALID, 9000, 30, 35);
        out = nav.update(in);
        assert(out.phase == DockNav::PHASE_DESCEND);
        in.now_ms += 10;
        in.tof_down_mm = 50;
        out = nav.update(in);
        assert(out.landed && out.on_dock && out.phase == DockNav::PHASE_LANDED);
        assert(!out.charging);
        /* Dock packet reports charging current/flag. */
        DockNavPacket chg = make_pkt(VALID | SWARM_DOCK_NAV_FLAG_CHARGING |
                                     SWARM_DOCK_NAV_FLAG_LANDED, 0, 0, 35, 1200);
        out = nav.updateCharging(in.now_ms + 10, 7050, 50, &chg, true);
        assert(out.phase == DockNav::PHASE_CHARGING);
        assert(out.landed && out.on_dock && out.charging);
        DockNavPacket full = make_pkt(VALID | SWARM_DOCK_NAV_FLAG_FULL, 0, 0, 35, 0);
        out = nav.updateCharging(in.now_ms + 20, 8400, 50, &full, true);
        assert(out.battery_full);
        printf("beacon_ok\n");
    }
    /* 2. No dock packet -> safe fallback descent, no on-dock charging. */
    {
        DockNav nav;
        nav.begin(2000, 520.0f);
        DockNavInput in{};
        in.now_ms = 2000; in.dt = 0.01f;
        in.tof_down_mm = 500; in.tof_front_mm = SWARM_TOF_NONE;
        in.dock_fresh = false;
        DockNavOutput out = nav.update(in);
        assert(out.phase == DockNav::PHASE_FALLBACK_DESCEND);
        assert(out.fallback);
        assert(out.throttle > 0);
        in.now_ms += 10;
        in.tof_down_mm = 40;
        out = nav.update(in);
        assert(out.landed && !out.on_dock && !out.charging);
        printf("fallback_ok\n");
    }
    /* 3. Homing timeout and landing timeout -> timeout phase. */
    {
        DockNav nav;
        nav.begin(3000, 500.0f);
        DockNavInput in{};
        in.now_ms = 3000; in.dt = 0.01f;
        in.tof_down_mm = 500; in.tof_front_mm = SWARM_TOF_NONE;
        in.dock_fresh = true;
        in.dock = make_pkt(VALID, 0, 500, 35);
        DockNavOutput out = nav.update(in);
        assert(out.phase == DockNav::PHASE_HOMING);
        in.now_ms = 3000 + DOCK_NAV_HOMING_TIMEOUT_MS + 10;
        in.dock = make_pkt(VALID, 0, 500, 35);
        out = nav.update(in);
        assert(out.phase == DockNav::PHASE_FALLBACK_DESCEND);
        in.now_ms += 10;
        in.dock = make_pkt(VALID, 0, 30, 35);
        /* Still over pad would transition to descend after fallback; finish
         * fallback timeout instead with no landing. */
        in.now_ms += DOCK_NAV_LAND_TIMEOUT_MS + 100;
        out = nav.update(in);
        assert(out.timeout || out.phase == DockNav::PHASE_TIMEOUT);
        printf("timeout_ok\n");
    }
    /* 4. Coordinate homing through optional pose provider. */
    {
        Pose pose{100, 0, true};
        DockNav nav;
        nav.setPoseProvider(pose_cb, &pose);
        nav.begin(4000, 500.0f);
        DockNavInput in{};
        in.now_ms = 4000; in.dt = 0.01f;
        in.tof_down_mm = 500; in.tof_front_mm = SWARM_TOF_NONE;
        in.yaw_deg = 180.0f; in.dock_fresh = true;
        DockNavPacket pkt = make_pkt(SWARM_DOCK_NAV_FLAG_VALID |
                                     SWARM_DOCK_NAV_FLAG_COORDS_VALID,
                                     0, SWARM_DOCK_RANGE_UNKNOWN, 35);
        pkt.x_cm = 0; pkt.y_cm = 0;
        in.dock = pkt;
        DockNavOutput out = nav.update(in);
        assert(out.phase == DockNav::PHASE_HOMING);
        assert(out.pitch_deg < -1.0f);  /* facing dock within 20 deg */
        pose.x = 10; pose.y = 0;
        in.now_ms += 10;
        out = nav.update(in);
        assert(out.phase == DockNav::PHASE_DESCEND);
        printf("coords_ok\n");
    }
    /* 5. Charge sensor hook overrides voltage inference. */
    {
        Charge charge{7400, 800, true};
        DockNav nav;
        nav.setChargeSensor(charge_cb, &charge);
        nav.begin(5000, 500.0f);
        DockNavInput in{};
        in.now_ms = 5000; in.dt = 0.01f;
        in.tof_down_mm = 500; in.tof_front_mm = SWARM_TOF_NONE;
        in.dock_fresh = true;
        in.dock = make_pkt(VALID, 0, 30, 35);
        nav.update(in);
        in.now_ms += 10;
        in.tof_down_mm = 50;
        DockNavOutput out = nav.update(in);
        assert(out.landed && out.on_dock);
        out = nav.updateCharging(in.now_ms + 10, 7400, 50, &in.dock, true);
        assert(out.charging);
        charge.ma = 0;
        out = nav.updateCharging(in.now_ms + 20, 7400, 50, &in.dock, true);
        assert(!out.charging);
        printf("sensor_ok\n");
    }
    printf("ALL_OK\n");
    return 0;
}
"""


class DockNavFirmwareLogicTests(unittest.TestCase):
    def test_fc_dock_nav_module_host_harness(self):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("no host C++ compiler available")
        src_dir = _ROOT / "firmware" / "fc" / "src"
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
            harness = Path(td) / "harness.cpp"
            harness.write_text(_HARNESS)
            binary = Path(td) / "dock_nav_test"
            cmd = [
                compiler, "-std=c++17", "-Wall", "-Wextra",
                f"-I{_ROOT / 'shared'}", f"-I{src_dir}",
                str(src_dir / "dock_nav.cpp"), str(harness),
                "-o", str(binary), "-lm",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertIn("ALL_OK", run.stdout)
            for tag in ("beacon_ok", "fallback_ok", "timeout_ok",
                        "coords_ok", "sensor_ok"):
                self.assertIn(tag, run.stdout)


if __name__ == "__main__":
    unittest.main()
