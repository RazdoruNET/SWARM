"""Unit tests for Wi-Fi CSI motion/presence sensing."""

from __future__ import annotations

import math
import struct
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SERVER = _ROOT / "server"
_SHARED = _ROOT / "shared"
for _p in (str(_SERVER), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as config_module  # noqa: E402
from net_udp import NetworkEngine  # noqa: E402
from protocol import (  # noqa: E402
    SWARM_CSI_FLAG_FIRST_WORD_INVALID,
    SWARM_CSI_MAX_BYTES,
    SWARM_MAGIC_CSI,
    WifiCsiPacket,
)
from wifi_sensing import WifiSensingEngine  # noqa: E402


def make_csi(amps, rx_id=1, tx_mac=bytes.fromhex("aabbccddeeff"),
             seq=0, ts_us=0, flags=0):
    raw = bytearray(SWARM_CSI_MAX_BYTES)
    for i, amp in enumerate(amps[:64]):
        v = max(-127, min(127, int(round(amp))))
        raw[2 * i] = v & 0xFF       # imag
        raw[2 * i + 1] = 0          # real
    pkt = WifiCsiPacket(
        drone_id=rx_id,
        n_subcarriers=len(amps),
        flags=flags,
        tx_mac=tx_mac,
        seq=seq,
        timestamp_us=ts_us,
        rssi_dbm=-50,
        noise_floor_dbm=-90,
        channel=6,
        csi=bytes(raw),
    )
    return WifiCsiPacket.unpack(pkt.pack())


def make_cfg(**overrides):
    cfg = config_module.Config()
    cfg.csi_enabled = True
    cfg.csi_window_s = 1.0
    cfg.csi_motion_threshold = 0.03
    cfg.csi_presence_timeout_s = 1.0
    cfg.csi_link_timeout_s = 1.0
    cfg.csi_min_frames = 8
    cfg.csi_score_interval_s = 0.0
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


N_SUB = 20
BASE = [40.0 + i for i in range(N_SUB)]


def idle_amps(k):
    return [BASE[i] + (0.4 if (k + i) % 2 else -0.4) for i in range(N_SUB)]


def moving_amps(k, t):
    wobble = 8.0 * math.sin(2.0 * math.pi * 3.0 * t)
    return [BASE[i] + wobble for i in range(N_SUB)]


class WifiCsiProtocolTests(unittest.TestCase):
    def test_roundtrip_and_amplitudes(self):
        pkt = make_csi([10.0, -20.0, 30.0, -40.0], seq=7)
        raw = pkt.pack()
        self.assertEqual(raw[:4], struct.pack("<I", SWARM_MAGIC_CSI))
        self.assertEqual(len(raw), 154)
        self.assertTrue(pkt.valid())
        self.assertEqual(pkt.amplitudes(), [10.0, 20.0, 30.0, 40.0])

    def test_crc_rejects_corruption(self):
        pkt = make_csi([10.0, 20.0, 30.0, 40.0])
        raw = bytearray(pkt.pack())
        raw[30] ^= 0x01
        bad = WifiCsiPacket.unpack(bytes(raw))
        self.assertFalse(bad.valid())

    def test_network_engine_dispatches_valid_csi(self):
        cfg = config_module.Config()
        got = []
        net = NetworkEngine(
            cfg,
            on_video=lambda data, addr: None,
            on_telemetry=lambda pkt, addr, relayed: None,
            on_cam_status=lambda pkt, addr, relayed: None,
            on_csi=lambda pkt, addr: got.append((pkt, addr)),
        )
        pkt = make_csi([10.0, 20.0, 30.0, 40.0])
        net._handle_csi(pkt.pack(), ("10.0.0.11", 5603))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0][0].drone_id, 1)
        self.assertEqual(got[0][1][0], "10.0.0.11")

        raw = bytearray(pkt.pack())
        raw[30] ^= 0x01
        net._handle_csi(bytes(raw), ("10.0.0.11", 5603))
        self.assertEqual(len(got), 1)


class WifiSensingTests(unittest.TestCase):
    def test_idle_link_stays_quiet(self):
        eng = WifiSensingEngine(make_cfg())
        t = 100.0
        for k in range(140):
            eng.ingest(make_csi(idle_amps(k), seq=k), ("10.0.0.11", 5603), t)
            t += 0.01
        self.assertEqual(len(eng.links), 1)
        self.assertFalse(eng.motion)
        self.assertFalse(eng.presence)
        self.assertLess(eng.max_score(), 0.03)

    def test_motion_then_idle_transitions(self):
        eng = WifiSensingEngine(make_cfg())
        t = 100.0
        for k in range(120):
            eng.ingest(make_csi(idle_amps(k), seq=k), ("10.0.0.11", 5603), t)
            t += 0.01
        self.assertFalse(eng.motion)
        eng.pop_transitions()

        for k in range(150):
            eng.ingest(make_csi(moving_amps(k, t - 100.0), seq=120 + k),
                       ("10.0.0.11", 5603), t)
            t += 0.01
        self.assertTrue(eng.motion)
        self.assertTrue(eng.presence)
        self.assertGreater(eng.max_score(), 0.03)
        buf = next(iter(eng.links.values()))
        self.assertGreater(buf.peak_hz, 1.5)
        self.assertLess(buf.peak_hz, 4.5)
        events = eng.pop_transitions()
        self.assertIn("motion_start", events)
        self.assertIn("presence_start", events)

        for k in range(160):
            eng.ingest(make_csi(idle_amps(1000 + k), seq=300 + k),
                       ("10.0.0.11", 5603), t)
            t += 0.01
        self.assertFalse(eng.motion)
        events = eng.pop_transitions()
        self.assertIn("motion_end", events)

        eng.expire(t + 1.5)
        self.assertFalse(eng.presence)
        self.assertIn("presence_end", eng.pop_transitions())

    def test_first_word_invalid_drops_two_subcarriers(self):
        eng = WifiSensingEngine(make_cfg())
        amps = [10.0, 20.0] + [50.0] * 10
        pkt = make_csi(amps, flags=SWARM_CSI_FLAG_FIRST_WORD_INVALID)
        act = eng.ingest(pkt, ("10.0.0.11", 5603), 1.0)
        self.assertIsNotNone(act)
        self.assertEqual(act.n_subcarriers, 10)

    def test_links_are_per_receiver_and_expire(self):
        eng = WifiSensingEngine(make_cfg(csi_presence_timeout_s=0.1))
        mac_a = bytes.fromhex("010203040506")
        mac_b = bytes.fromhex("111213141516")
        t = 10.0
        for k in range(20):
            eng.ingest(make_csi(idle_amps(k), rx_id=1, tx_mac=mac_a),
                       ("10.0.0.11", 5603), t)
            eng.ingest(make_csi(idle_amps(k), rx_id=2, tx_mac=mac_a),
                       ("10.0.0.12", 5603), t)
            eng.ingest(make_csi(idle_amps(k), rx_id=1, tx_mac=mac_b),
                       ("10.0.0.11", 5603), t)
            t += 0.01
        self.assertEqual(len(eng.links), 3)

        eng.expire(t + 1.1)
        self.assertEqual(len(eng.links), 0)
        self.assertFalse(eng.presence)

    def test_bad_packet_is_ignored(self):
        eng = WifiSensingEngine(make_cfg())
        pkt = make_csi(idle_amps(0))
        raw = bytearray(pkt.pack())
        raw[20] ^= 0xFF
        bad = WifiCsiPacket.unpack(bytes(raw))
        self.assertIsNone(eng.ingest(bad, ("10.0.0.11", 5603), 1.0))
        self.assertEqual(eng.packets, 0)
        self.assertEqual(eng.bad_packets, 1)
        self.assertEqual(len(eng.links), 0)

    def test_disabled_engine_ignores_packets(self):
        eng = WifiSensingEngine(make_cfg(csi_enabled=False))
        self.assertIsNone(eng.ingest(make_csi(idle_amps(0)),
                                     ("10.0.0.11", 5603), 1.0))
        self.assertEqual(len(eng.links), 0)


if __name__ == "__main__":
    unittest.main()
