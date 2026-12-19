"""Tests for the drone-with-charge CNN training data, model and detector."""

from __future__ import annotations

import importlib.util
import random
import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SERVER = _ROOT / "server"
_SHARED = _ROOT / "shared"
_SIM = _ROOT / "sim"
for _p in (str(_SERVER), str(_SHARED), str(_SIM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2  # noqa: E402

import train_charge_cnn as tc  # noqa: E402
from train_cnn_vision import CNN_INPUT  # noqa: E402

_EXPORTER = _ROOT / "tools" / "export_cnn_to_firmware.py"
_MODEL = _ROOT / "sim" / "models" / "charge_cnn.npz"


def _load_exporter():
    spec = importlib.util.spec_from_file_location("export_cnn_to_firmware", _EXPORTER)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _raw_gray(rng: random.Random, positive: bool) -> np.ndarray:
    if positive:
        scene = tc._render_drone_scene(rng, with_payload=True)
    else:
        roll = rng.random()
        if roll < 0.42:
            scene = tc._render_negative_texture(rng)
        elif roll < 0.62:
            scene = tc._render_scene(rng, with_weapon=False)
        elif roll < 0.78:
            scene = tc._render_drone_scene(rng, with_payload=False)
        elif roll < 0.90:
            scene = tc._render_payload_only(rng)
        else:
            scene = tc._render_scene(rng, with_weapon=True)
    small = cv2.resize(scene, (CNN_INPUT, CNN_INPUT),
                       interpolation=cv2.INTER_AREA)
    b = small[..., 0].astype(np.float64)
    g = small[..., 1].astype(np.float64)
    r = small[..., 2].astype(np.float64)
    return ((77.0 * r + 150.0 * g + 29.0 * b) / 256.0).astype(np.uint8)


class ChargeDatasetTests(unittest.TestCase):
    def test_synthetic_samples_are_deterministic_and_normalized(self):
        rng_a = random.Random(123)
        rng_b = random.Random(123)
        for positive in (True, False, True, False):
            a = tc.make_sample(rng_a, positive)
            b = tc.make_sample(rng_b, positive)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.shape, (CNN_INPUT * CNN_INPUT,))
            self.assertTrue(np.all(np.isfinite(a)))
        rng = random.Random(7)
        pos = tc.make_sample(rng, True)
        self.assertAlmostEqual(float(pos.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(pos.std()), 1.0, places=3)

    def test_collect_dataset_balances_classes(self):
        xs, ys, pos, neg = tc.collect_charge_dataset(40, seed=11)
        self.assertEqual(len(xs), 40)
        self.assertEqual(pos, 20)
        self.assertEqual(neg, 20)
        self.assertEqual(int(np.sum(np.asarray(ys) > 0.5)), 20)


class ChargeModelTests(unittest.TestCase):
    def test_model_structure_and_metadata(self):
        self.assertTrue(_MODEL.exists(), "run sim/train_charge_cnn.py")
        data = np.load(str(_MODEL))
        for key in ("w1", "b1", "w2", "b2", "w3", "b3",
                    "mean", "std", "threshold"):
            self.assertIn(key, data.files)
        self.assertEqual(data["w1"].shape, (8, 1, 3, 3))
        self.assertEqual(data["w2"].shape, (16, 8, 3, 3))
        self.assertEqual(data["w3"].shape, (1, 256))
        for key in ("w1", "b1", "w2", "b2", "w3", "b3"):
            self.assertTrue(np.all(np.isfinite(data[key])))
        thr = float(np.asarray(data["threshold"]).reshape(-1)[0])
        self.assertGreater(thr, 0.05)
        self.assertLess(thr, 0.95)
        self.assertGreaterEqual(float(data["val_acc"]), 0.70)
        self.assertGreaterEqual(float(data["val_f1"]), 0.60)

    def test_float_model_separates_held_out_synthetic_windows(self):
        mod = _load_exporter()
        data = np.load(str(_MODEL))
        thr = float(np.asarray(data["threshold"]).reshape(-1)[0])
        rng = random.Random(987)
        correct = 0
        total = 0
        for i in range(80):
            positive = (i % 2 == 0)
            gray = _raw_gray(rng, positive)
            prob = mod._reference_forward(data, gray, "charge")
            correct += int((prob >= thr) == positive)
            total += 1
        self.assertGreaterEqual(correct / total, 0.70)


class ChargeVisionEngineTests(unittest.TestCase):
    def setUp(self):
        import config as config_module
        from vision_engine import VisionEngine, TARGET_TYPE_DRONE_CHARGE
        self.cfg = config_module.Config()
        self.cfg.target_type = TARGET_TYPE_DRONE_CHARGE
        self.engine = VisionEngine(self.cfg)
        if self.engine._charge_model is None:
            self.skipTest("charge CNN model missing")

    def test_detects_rendered_drone_with_charge(self):
        rng = random.Random(4)
        for i in range(5):
            scene = tc._render_drone_scene(rng, with_payload=True)
            frame = cv2.resize(scene, (320, 240),
                               interpolation=cv2.INTER_LINEAR)
            det = self.engine.detect(frame)
            self.assertTrue(det.found, f"charge drone not detected (case {i})")
            self.assertEqual(det.label, "drone_charge")
            self.assertGreater(det.confidence, 0.4)

    def test_blank_frame_is_not_detected(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:] = (80, 130, 70)
        self.assertFalse(self.engine.detect(frame).found)


if __name__ == "__main__":
    unittest.main()
