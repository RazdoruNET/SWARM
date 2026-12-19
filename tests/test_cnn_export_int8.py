"""Verify the on-board CNN exporter emits int8 weights/scales."""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_EXPORTER = _ROOT / "tools" / "export_cnn_to_firmware.py"
KINDS = ("flag", "weapon", "charge")


def _load_exporter():
    spec = importlib.util.spec_from_file_location("export_cnn_to_firmware", _EXPORTER)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class CnnInt8ExportTests(unittest.TestCase):
    def test_float_models_export_int8_tables_and_requant_scales(self):
        mod = _load_exporter()
        for kind in KINDS:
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
            self.assertGreaterEqual(int(q["q3"].min()), -127)
            self.assertLessEqual(int(q["q3"].max()), 127)

    def test_exported_headers_are_byte_identical_to_exporter(self):
        mod = _load_exporter()
        for kind in KINDS:
            spec = mod.KINDS[kind]
            data = np.load(str(spec["model"]))
            rendered = mod.render_header(data, kind)
            self.assertEqual(Path(spec["out"]).read_text(encoding="utf-8"),
                             rendered,
                             f"{kind} header is stale; re-run the exporter")

    def test_cli_accepts_verify_flag(self):
        mod = _load_exporter()
        with tempfile.TemporaryDirectory(dir=str(_ROOT / "tests")) as td:
            out = Path(td) / "charge_cnn_data.h"
            with mock.patch.object(mod, "verify", return_value=True) as ver:
                rc = mod.main(["--kind", "charge", "--verify", "--out", str(out)])
            self.assertEqual(rc, 0)
            ver.assert_called_once()
            self.assertTrue(out.exists())

    def test_host_cpp_int8_matches_float_reference_for_all_kinds(self):
        if shutil.which("g++") is None and shutil.which("clang++") is None:
            self.skipTest("no host C++ compiler")
        mod = _load_exporter()
        for kind in KINDS:
            spec = mod.KINDS[kind]
            data = np.load(str(spec["model"]))
            with self.subTest(kind=kind):
                self.assertTrue(mod.verify(data, kind))


if __name__ == "__main__":
    unittest.main()
