"""Unit tests for the SWARM_TARGET_TYPE config switch."""

from __future__ import annotations

import importlib
import os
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
from protocol import TARGET_TYPE_CNN_FLAG, TARGET_TYPE_HSV_COLOR  # noqa: E402

_TARGET_ENV = (
    "SWARM_TARGET_TYPE", "SWARM_TARGET_H_MIN", "SWARM_TARGET_H_MAX",
    "SWARM_TARGET_S_MIN", "SWARM_TARGET_S_MAX", "SWARM_TARGET_V_MIN",
    "SWARM_TARGET_V_MAX",
)


class TargetConfigTests(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in _TARGET_ENV}

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(config_module)

    def test_hsv_is_default(self):
        for k in _TARGET_ENV:
            os.environ.pop(k, None)
        importlib.reload(config_module)
        cfg = config_module.Config()
        self.assertEqual(cfg.target_type, TARGET_TYPE_HSV_COLOR)

    def test_cnn_flag_selects_white_mask_defaults(self):
        for k in _TARGET_ENV:
            os.environ.pop(k, None)
        os.environ["SWARM_TARGET_TYPE"] = "cnn_flag"
        importlib.reload(config_module)
        cfg = config_module.Config()
        self.assertEqual(cfg.target_type, TARGET_TYPE_CNN_FLAG)
        self.assertEqual((cfg.h_min, cfg.h_max), (0, 179))
        self.assertEqual((cfg.s_min, cfg.s_max), (0, 35))
        self.assertEqual((cfg.v_min, cfg.v_max), (150, 255))

    def test_explicit_thresholds_override_cnn_defaults(self):
        for k in _TARGET_ENV:
            os.environ.pop(k, None)
        os.environ["SWARM_TARGET_TYPE"] = "cnn_flag"
        os.environ["SWARM_TARGET_S_MAX"] = "40"
        importlib.reload(config_module)
        cfg = config_module.Config()
        self.assertEqual(cfg.s_max, 40)


if __name__ == "__main__":
    unittest.main()
