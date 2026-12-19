"""Verify the on-board CNN exporter emits int8 weights/scales."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_EXPORTER = _ROOT / "tools" / "export_cnn_to_firmware.py"


def _load_exporter():
    spec = importlib.util.spec_from_file_location("export_cnn_to_firmware", _EXPORTER)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class CnnInt8ExportTests(unittest.TestCase):
    def test_float_models_export_int8_tables_and_requant_scales(self):
        mod = _load_exporter()
        for kind in ("flag", "weapon"):
            spec = mod.KINDS[kind]
            data = np.load(str(spec["model"]))
            header = mod.render_header(data, kind)
            self.assertIn("static const int8_t", header)
            self.assertIn("static const int32_t", header)
            self.assertIn("CONV1_MULT", header)
            self.assertIn("CONV2_SHIFT", header)
            q = mod.quantize_for_firmware(data, kind)
            self.assertGreater(q["input_scale"], 0.0)
            self.assertGreater(q["output_scale"], 0.0)
            self.assertGreaterEqual(int(q["q1"].min()), -127)
            self.assertLessEqual(int(q["q1"].max()), 127)
            self.assertGreaterEqual(int(q["q2"].min()), -127)
            self.assertLessEqual(int(q["q2"].max()), 127)


if __name__ == "__main__":
    unittest.main()
