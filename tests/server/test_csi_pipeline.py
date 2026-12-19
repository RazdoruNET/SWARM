"""Tests for CSI spectrogram, motion classifier, path and zone fusion."""

from __future__ import annotations

import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_SERVER = _ROOT / "server"
_SHARED = _ROOT / "shared"
for _p in (str(_SERVER), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as config_module  # noqa: E402
from occupancy_map import OccupancyMap  # noqa: E402
from protocol import SWARM_CSI_MAX_BYTES, WifiCsiPacket  # noqa: E402
from swarm_coordinator import SwarmCoordinator  # noqa: E402
from web_console import WebConsole  # noqa: E402
from wifi_sensing import WifiSensingEngine  # noqa: E402


N_SUB = 20
BASE = [40.0 + i for i in range(N_SUB)]
DT = 0.01


def make_csi(amps, rx_id=1, tx_mac=bytes.fromhex("aabbccddeeff"),
             seq=0, rssi_dbm=-50, noise_floor_dbm=-90):
    raw = bytearray(SWARM_CSI_MAX_BYTES)
    for i, amp in enumerate(amps[:64]):
        v = max(-127, min(127, int(round(amp))))
        raw[2 * i] = v & 0xFF
    pkt = WifiCsiPacket(
        drone_id=rx_id,
        n_subcarriers=len(amps),
        flags=0,
        tx_mac=tx_mac,
        seq=seq,
        timestamp_us=0,
        rssi_dbm=rssi_dbm,
        noise_floor_dbm=noise_floor_dbm,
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
    cfg.csi_link_timeout_s = 2.0
    cfg.csi_min_frames = 8
    cfg.csi_score_interval_s = 0.0
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def idle_amps(k):
    return [BASE[i] + (0.4 if (k + i) % 2 else -0.4) for i in range(N_SUB)]


def sine_amps(t, hz, amp=8.0):
    wobble = amp * math.sin(2.0 * math.pi * hz * t)
    return [BASE[i] + wobble for i in range(N_SUB)]


def feed(eng, fn, t, frames, rx_id=1, tx_mac=bytes.fromhex("aabbccddeeff"),
         rssi_dbm=-50):
    seq = 0
    for k in range(frames):
        eng.ingest(make_csi(fn(k, t), rx_id=rx_id, tx_mac=tx_mac,
                            seq=seq, rssi_dbm=rssi_dbm),
                   ("10.0.0.11", 5603), t)
        t += DT
        seq += 1
    return t


def warm_and_run(eng, t, signal_fn, frames=150, warm=110,
                 rssi_dbm=-50):
    t = feed(eng, lambda k, tt: idle_amps(k), t, warm, rssi_dbm=rssi_dbm)
    t = feed(eng, signal_fn, t, frames, rssi_dbm=rssi_dbm)
    return t


class CsiSpectrogramTests(unittest.TestCase):
    def test_spectrogram_shape_axis_and_peak(self):
        eng = WifiSensingEngine(make_cfg())
        t0 = 100.0
        last = None
        for k in range(110):
            last = eng.ingest(make_csi(idle_amps(k), seq=k),
                              ("10.0.0.11", 5603), t0)
            t0 += DT
        for k in range(150):
            last = eng.ingest(make_csi(sine_amps(t0 - 100.0, 3.0), seq=200),
                              ("10.0.0.11", 5603), t0)
            t0 += DT
        self.assertIsNotNone(last)
        self.assertIsNotNone(last.spectrogram)
        self.assertEqual(last.classification, "human")

        link = eng.links_summary(t0)[0]
        spec = link["spectrogram"]
        self.assertIsNotNone(spec)
        self.assertEqual(spec["shape"], [12, 16])
        self.assertEqual(len(spec["freq_hz"]), 16)
        self.assertEqual(len(spec["time_s"]), 12)
        self.assertEqual(len(spec["power_db"]), 12)
        self.assertTrue(all(len(row) == 16 for row in spec["power_db"]))
        self.assertEqual(spec["freq_hz"], sorted(spec["freq_hz"]))
        self.assertGreater(spec["freq_hz"][0], 0.5)
        self.assertLess(spec["freq_hz"][0], 0.8)
        flat = [v for row in spec["power_db"] for v in row]
        self.assertLessEqual(max(flat), 0.0)
        self.assertGreaterEqual(min(flat), -60.0)
        self.assertAlmostEqual(max(flat), 0.0, places=1)

        matrix = np.asarray(spec["power_db"], dtype=float)
        freq_profile = matrix.mean(axis=0)
        peak_hz = spec["freq_hz"][int(np.argmax(freq_profile))]
        self.assertGreater(peak_hz, 1.5)
        self.assertLess(peak_hz, 4.5)

        dedicated = eng.spectrograms(t0)
        self.assertEqual(len(dedicated), 1)
        self.assertEqual(dedicated[0]["zone"], link["zone"])
        self.assertEqual(dedicated[0]["spectrogram"]["shape"], [12, 16])
        self.assertEqual(dedicated[0]["spectrogram"]["power_db"],
                         spec["power_db"])


class CsiClassifierTests(unittest.TestCase):
    def test_idle_is_none(self):
        eng = WifiSensingEngine(make_cfg())
        t = feed(eng, lambda k, tt: idle_amps(k), 100.0, 150)
        link = eng.links_summary(t)[0]
        self.assertEqual(link["classification"], "none")
        self.assertFalse(link["motion"])
        self.assertEqual(eng.summary(t)["classifications"]["none"], 1)
        self.assertEqual(eng.localization_summary(t)["hypothesis"], "none")

    def test_human_motion_is_classified_human(self):
        eng = WifiSensingEngine(make_cfg())
        t = warm_and_run(
            eng, 100.0, lambda k, tt: sine_amps(tt - 100.0, 3.0))
        link = eng.links_summary(t)[0]
        self.assertTrue(link["motion"])
        self.assertEqual(link["classification"], "human")
        self.assertGreater(link["confidence"], 0.5)
        self.assertGreaterEqual(link["features"]["human_band_ratio"], 0.35)
        self.assertTrue(link["features"]["in_human_band"])
        self.assertGreater(link["features"]["periodicity"], 0.0)
        s = eng.summary(t)
        self.assertEqual(s["classifications"]["human"], 1)
        self.assertIn(link["zone"], s["human_zones"])
        self.assertIn(link["zone"], s["active_zones"])

    def test_slow_breathing_is_classified_human(self):
        cfg = make_cfg(csi_window_s=2.0)
        eng = WifiSensingEngine(cfg)
        t = feed(eng, lambda k, tt: idle_amps(k), 100.0, 60)
        t = feed(eng, lambda k, tt: sine_amps(tt - 100.0, 0.4),
                 t, 230)
        link = eng.links_summary(t)[0]
        self.assertEqual(link["classification"], "human")
        self.assertGreater(link["features"]["human_band_ratio"], 0.5)

    def test_high_frequency_is_interference(self):
        eng = WifiSensingEngine(make_cfg())
        t = warm_and_run(
            eng, 100.0, lambda k, tt: sine_amps(tt - 100.0, 15.0))
        link = eng.links_summary(t)[0]
        self.assertTrue(link["motion"])
        self.assertEqual(link["classification"], "interference")
        self.assertGreater(link["peak_hz"], 4.0)
        self.assertGreater(link["features"]["high_band_ratio"], 0.5)
        s = eng.summary(t)
        self.assertEqual(s["classifications"]["interference"], 1)
        self.assertIn(link["zone"], s["interference_zones"])
        self.assertNotIn(link["zone"], s["human_zones"])

    def test_broadband_noise_is_interference(self):
        rng = np.random.default_rng(7)
        eng = WifiSensingEngine(make_cfg())
        t = feed(eng, lambda k, tt: idle_amps(k), 100.0, 110)
        t = feed(eng, lambda k, tt: [BASE[i] + rng.normal(0.0, 8.0)
                                      for i in range(N_SUB)], t, 150)
        link = eng.links_summary(t)[0]
        self.assertTrue(link["motion"])
        self.assertEqual(link["classification"], "interference")
        self.assertLess(link["features"]["human_band_ratio"], 0.35)


class CsiPathAndZoneTests(unittest.TestCase):
    def test_direct_attenuated_behind_wall_paths(self):
        for rssi, expected in ((-50, "direct"), (-66, "attenuated"),
                               (-80, "behind_wall")):
            eng = WifiSensingEngine(make_cfg())
            t = feed(eng, lambda k, tt: idle_amps(k), 10.0, 30,
                     rssi_dbm=rssi)
            link = eng.links_summary(t)[0]
            self.assertEqual(link["path"], expected, msg=f"rssi={rssi}")
            self.assertEqual(link["snr_db"], float(rssi + 90))

    def test_multilink_zones_and_localization(self):
        eng = WifiSensingEngine(make_cfg())
        mac_a = bytes.fromhex("010203040506")
        mac_b = bytes.fromhex("111213141516")
        t = 50.0
        for k in range(110):
            eng.ingest(make_csi(idle_amps(k), rx_id=1, tx_mac=mac_a),
                       ("10.0.0.11", 5603), t)
            eng.ingest(make_csi(idle_amps(k), rx_id=2, tx_mac=mac_b),
                       ("10.0.0.12", 5603), t)
            t += DT
        for k in range(150):
            eng.ingest(make_csi(sine_amps(t - 50.0, 3.0), rx_id=1,
                                tx_mac=mac_a),
                       ("10.0.0.11", 5603), t)
            eng.ingest(make_csi(sine_amps(t - 50.0, 15.0), rx_id=2,
                                tx_mac=mac_b),
                       ("10.0.0.12", 5603), t)
            t += DT

        links = eng.links_summary(t)
        self.assertEqual(len(links), 2)
        zones = {link["zone"] for link in links}
        self.assertEqual(len(zones), 2)
        by_rx = {link["rx_id"]: link for link in links}
        self.assertEqual(by_rx[1]["classification"], "human")
        self.assertEqual(by_rx[2]["classification"], "interference")

        summary = eng.summary(t)
        self.assertEqual(set(summary["active_zones"]), zones)
        self.assertEqual(summary["human_zones"], [by_rx[1]["zone"]])
        self.assertEqual(summary["interference_zones"], [by_rx[2]["zone"]])
        loc = summary["localization"]
        self.assertEqual(len(loc["zones"]), 2)
        self.assertFalse(loc["metric_coordinates"])
        self.assertIn("geometry", loc["note"])
        self.assertIn(loc["hypothesis"], ("human", "interference"))
        self.assertGreater(loc["confidence"], 0.0)
        # Stability: same zones before/after another evaluation.
        t2 = feed(eng, lambda k, tt: idle_amps(k), t, 5)
        self.assertEqual({link["zone"] for link in eng.links_summary(t2)},
                         zones)


class CsiIntegrationTests(unittest.TestCase):
    def test_occupancy_map_overlay_anchors_receiver_not_target(self):
        omap = OccupancyMap()
        omap._pose[1] = (1.5, 2.0)
        localization = {
            "hypothesis": "human",
            "confidence": 0.8,
            "active_zones": ["rx1-abcdef"],
            "human_zones": ["rx1-abcdef"],
            "interference_zones": [],
            "zones": [{
                "zone": "rx1-abcdef", "rx_id": 1, "path": "direct",
                "classification": "human", "confidence": 0.8,
                "motion": True, "score": 0.12, "peak_hz": 3.0,
                "rssi_dbm": -50,
            }],
        }
        overlay = omap.csi_overlay(localization)
        self.assertFalse(overlay["metric"])
        self.assertEqual(overlay["hypothesis"], "human")
        self.assertEqual(overlay["human_zones"], ["rx1-abcdef"])
        self.assertEqual(len(overlay["anchors"]), 1)
        anchor = overlay["anchors"][0]
        self.assertEqual(anchor["anchor"]["source"], "receiver_pose")
        self.assertAlmostEqual(anchor["anchor"]["x"], 1.5)
        self.assertAlmostEqual(anchor["anchor"]["y"], 2.0)
        self.assertIn("does not claim person coordinates", overlay["note"])
        empty = omap.csi_overlay(None)
        self.assertEqual(empty["anchors"], [])
        self.assertFalse(empty["active"])

    def test_web_console_state_exposes_csi_pipeline(self):
        cfg = make_cfg()
        coord = SwarmCoordinator(cfg)
        coord._ensure_drone(1, "10.0.0.11")
        coord.map._pose[1] = (0.5, -1.0)
        sensing = WifiSensingEngine(cfg)
        console = WebConsole(cfg, coord, sensing)
        t = 100.0
        for k in range(110):
            sensing.ingest(make_csi(idle_amps(k), seq=k),
                           ("10.0.0.11", 5603), t)
            t += DT
        for k in range(150):
            sensing.ingest(make_csi(sine_amps(t - 100.0, 3.0), seq=200),
                           ("10.0.0.11", 5603), t)
            t += DT

        state = console.build_state(t)
        csi = state["csi"]
        self.assertTrue(csi["summary"]["motion"])
        self.assertIn("localization", csi)
        self.assertEqual(csi["localization"]["hypothesis"], "human")
        self.assertEqual(len(csi["spectrograms"]), 1)
        self.assertIsNotNone(csi["spectrogram"])
        self.assertEqual(csi["spectrogram"]["shape"], [12, 16])
        link = csi["links"][0]
        self.assertEqual(link["classification"], "human")
        self.assertEqual(link["path"], "direct")
        self.assertIn("zone", link)
        self.assertIn("spectrogram", link)
        # Backward-compatible legacy fields remain present.
        for key in ("rx_id", "tx_mac", "score", "motion", "peak_hz",
                    "frames", "n_subcarriers", "rssi_dbm", "channel",
                    "sample_hz", "last_seen_age_s"):
            self.assertIn(key, link)
        for key in ("enabled", "packets", "bad_packets", "links",
                    "active_links", "motion", "presence", "max_score",
                    "threshold", "last_motion_age_s"):
            self.assertIn(key, csi["summary"])

        overlay = state["map"]["csi_overlay"]
        self.assertIsNotNone(overlay)
        self.assertFalse(overlay["metric"])
        self.assertEqual(len(overlay["anchors"]), 1)
        self.assertEqual(overlay["anchors"][0]["anchor"]["source"],
                         "receiver_pose")
        self.assertAlmostEqual(overlay["anchors"][0]["anchor"]["x"], 0.5)
        self.assertAlmostEqual(overlay["anchors"][0]["anchor"]["y"], -1.0)


if __name__ == "__main__":
    unittest.main()
