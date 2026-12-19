"""Tests for the colour-invariant weapon detector and live feedback capture."""

from __future__ import annotations

import csv
import importlib
import os
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_SERVER = _ROOT / "server"
_SHARED = _ROOT / "shared"
_SIM = _ROOT / "sim"
for _p in (str(_SERVER), str(_SHARED), str(_SIM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2  # noqa: E402

import config as config_module  # noqa: E402
from protocol import TARGET_TYPE_WEAPON_SHAPE  # noqa: E402
from swarm_coordinator import SwarmCoordinator  # noqa: E402
from vision_engine import VisionEngine  # noqa: E402
from web_console import WebConsole  # noqa: E402


def _make_weapon_frame(color, seed: int = 1, size=(320, 240)):
    from train_weapon_cnn import _TEMPLATES, _weapon_polygon
    width, height = size
    rng = random.Random(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (80, 130, 70)
    pts = _weapon_polygon(_TEMPLATES[0], rng, width * 0.16, height * 0.14)
    pts = pts + np.array([width * 0.5, height * 0.5])
    cv2.fillPoly(img, [np.round(pts).astype(np.int32)], color)
    return cv2.GaussianBlur(img, (3, 3), 0)


class WeaponConfigTests(unittest.TestCase):
    def setUp(self):
        self._saved = os.environ.get("SWARM_TARGET_TYPE")

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("SWARM_TARGET_TYPE", None)
        else:
            os.environ["SWARM_TARGET_TYPE"] = self._saved
        importlib.reload(config_module)

    def test_weapon_aliases_select_shape_detector(self):
        for alias in ("weapon", "weapon_shape", "shape", "silhouette"):
            os.environ["SWARM_TARGET_TYPE"] = alias
            importlib.reload(config_module)
            cfg = config_module.Config()
            self.assertEqual(cfg.target_type, TARGET_TYPE_WEAPON_SHAPE)


class WeaponVisionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config_module.Config()
        self.cfg.target_type = TARGET_TYPE_WEAPON_SHAPE
        self.engine = VisionEngine(self.cfg)
        if self.engine._weapon_model is None:
            self.skipTest("weapon CNN model missing")

    def test_detects_weapon_regardless_of_paint_colour(self):
        colours = {
            "red": (20, 20, 220),
            "green": (30, 190, 40),
            "blue": (220, 40, 20),
            "yellow": (20, 220, 230),
            "white": (235, 235, 235),
            "black": (10, 10, 10),
        }
        for name, color in colours.items():
            frame = _make_weapon_frame(color)
            det = self.engine.detect(frame)
            self.assertTrue(det.found, f"weapon not detected when painted {name}")
            self.assertEqual(det.label, "weapon")
            self.assertGreater(det.confidence, 0.5)

    def test_blank_frame_is_not_a_weapon(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:] = (80, 130, 70)
        self.assertFalse(self.engine.detect(frame).found)


class FeedbackCaptureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = config_module.Config()
        self.cfg.weapon_feedback_dir = self.tmp.name
        self.coord = SwarmCoordinator(self.cfg)
        d = self.coord._ensure_drone(1, "10.0.0.11")
        from vision_engine import TargetDetection
        d.detection = TargetDetection(found=True, confidence=0.8,
                                      bbox=(10, 20, 30, 40))
        self.frame = _make_weapon_frame((20, 20, 220))
        self.console = WebConsole(self.cfg, self.coord, None,
                                  frames_getter=lambda: {1: self.frame})

    def tearDown(self):
        self.tmp.cleanup()

    def test_reinforce_saves_frame_and_label_row(self):
        res = self.console.handle_reinforce({"label": "weapon", "drone_id": 1},
                                            client="10.0.0.5")
        self.assertTrue(res["ok"])
        self.assertEqual(res["label"], "weapon")
        saved = Path(self.tmp.name) / res["saved"]
        self.assertTrue(saved.exists())
        self.assertIsNotNone(cv2.imread(str(saved)))
        labels = Path(self.tmp.name) / "labels.csv"
        with open(labels, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label"], "weapon")
        self.assertEqual(rows[0]["drone_id"], "1")
        self.assertEqual(rows[0]["bbox_w"], "30")
        self.assertEqual(rows[0]["detected"], "1")

    def test_reinforce_rejects_unknown_label(self):
        with self.assertRaises(ValueError):
            self.console.handle_reinforce({"label": "maybe"}, client="x")

    def test_feedback_loader_builds_training_windows(self):
        from train_weapon_cnn import load_feedback_dataset
        self.console.handle_reinforce({"label": "weapon", "drone_id": 1})
        self.console.handle_reinforce({"label": "negative", "drone_id": 1})
        rng = random.Random(7)
        xs, ys, pos, neg = load_feedback_dataset(self.tmp.name, rng)
        self.assertGreater(len(xs), 0)
        self.assertGreater(pos, 0)
        self.assertGreater(neg, 0)
        self.assertEqual(len(xs), len(ys))


if __name__ == "__main__":
    unittest.main()
