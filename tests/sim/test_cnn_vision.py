"""Unit tests for the ESP32-CAM white-flag CNN training code."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_SIM = _ROOT / "sim"
for _p in (str(_SIM),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_cnn_vision import (  # noqa: E402
    CNN_INPUT,
    TinyCnn,
    gray_flag_crop_features,
)
from train_charge_cnn import (  # noqa: E402
    charge_window_features,
    make_sample,
)


class CnnVisionTests(unittest.TestCase):
    def test_gray_crop_matches_firmware_formula(self):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, :] = (10, 20, 30)  # BGR
        feats = gray_flag_crop_features(frame, (8, 8, 16, 16))
        self.assertEqual(feats.shape, (CNN_INPUT * CNN_INPUT,))
        expected = (77 * 30 + 150 * 20 + 29 * 10) >> 8
        np.testing.assert_allclose(feats, expected / 255.0, atol=1e-6)

    def test_forward_probability_and_state_roundtrip(self):
        rng = np.random.RandomState(3)
        x = rng.rand(2, 1, CNN_INPUT, CNN_INPUT)
        model = TinyCnn(seed=5)
        prob, _ = model.forward(x)
        self.assertTrue(np.all((prob > 0.0) & (prob < 1.0)))
        clone = TinyCnn(seed=9)
        clone.load_state_dict(model.state_dict())
        prob2, _ = clone.forward(x)
        np.testing.assert_allclose(prob, prob2, atol=1e-12)

    def test_charge_window_features_match_firmware_normalization(self):
        rng = np.random.RandomState(5)
        window = rng.randint(0, 256, (CNN_INPUT, CNN_INPUT, 3),
                             dtype=np.uint8)
        feats = charge_window_features(window)
        self.assertEqual(feats.shape, (CNN_INPUT * CNN_INPUT,))
        # Per-window zero-mean / unit-variance, matching ChargeCnn::scoreGray.
        self.assertAlmostEqual(float(feats.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(feats.std()), 1.0, places=3)
        self.assertEqual(make_sample(random.Random(1), True).shape,
                         (CNN_INPUT * CNN_INPUT,))


if __name__ == "__main__":
    unittest.main()
