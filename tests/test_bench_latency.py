"""Tests for the SWARM latency benchmark harness (tools/bench_latency.py)."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TOOL = _ROOT / "tools" / "bench_latency.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("bench_latency", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules.setdefault("bench_latency", mod)
    spec.loader.exec_module(mod)
    return mod


bench = _load_module()


def _state(latency, drone_id=1, has_frame=True):
    drone = {"drone_id": drone_id, "has_frame": has_frame}
    if latency is not None:
        drone["video_latency_ms"] = latency
    return {"now": 1.0, "drones": [drone]}


class StatsTests(unittest.TestCase):
    def test_summarize_known_values(self):
        stats = bench.summarize([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(stats["count"], 5)
        self.assertAlmostEqual(stats["min_ms"], 1.0)
        self.assertAlmostEqual(stats["median_ms"], 3.0)
        self.assertAlmostEqual(stats["mean_ms"], 3.0)
        self.assertAlmostEqual(stats["p95_ms"], 5.0)
        self.assertAlmostEqual(stats["max_ms"], 5.0)
        self.assertAlmostEqual(stats["stdev_ms"], math.sqrt(2.0), places=6)

    def test_percentile_nearest_rank(self):
        values = list(range(1, 21))
        self.assertEqual(bench.percentile(values, 95.0), 19.0)
        self.assertEqual(bench.percentile(values, 50.0), 10.0)
        self.assertEqual(bench.percentile(values, 100.0), 20.0)
        self.assertIsNone(bench.percentile([], 95.0))

    def test_summarize_empty(self):
        stats = bench.summarize([])
        self.assertEqual(stats["count"], 0)
        self.assertIsNone(stats["p95_ms"])
        self.assertIsNone(stats["max_ms"])

    def test_jitter_is_absolute_successive_difference(self):
        jitter = bench.jitter_summary([10.0, 12.0, 11.0, 15.0])
        self.assertEqual(jitter["count"], 3)
        self.assertAlmostEqual(jitter["min_ms"], 1.0)
        self.assertAlmostEqual(jitter["median_ms"], 2.0)
        self.assertAlmostEqual(jitter["max_ms"], 4.0)
        self.assertAlmostEqual(jitter["mean_ms"], 7.0 / 3.0)


class VideoTests(unittest.TestCase):
    def test_state_url_handles_base_and_full_path(self):
        self.assertEqual(bench.state_url("http://127.0.0.1:8080"),
                         "http://127.0.0.1:8080/api/state")
        self.assertEqual(bench.state_url("http://host:8080/"),
                         "http://host:8080/api/state")
        self.assertEqual(bench.state_url("http://host:8080/api/state"),
                         "http://host:8080/api/state")

    def test_video_pass_collects_samples_and_stats(self):
        values = [10, 20, 30, 40, 50]
        calls = {"i": 0}

        def fake_fetch(url, timeout):
            self.assertTrue(url.endswith("/api/state"))
            value = values[calls["i"]]
            calls["i"] += 1
            return _state(value)

        result = bench.run_video(url="http://stub:8080", samples=5, interval=0,
                                 fetch_fn=fake_fetch)
        self.assertTrue(result["passed"])
        self.assertEqual(result["failures"], [])
        stats = result["stats"]
        self.assertEqual(stats["count"], 5)
        self.assertAlmostEqual(stats["min_ms"], 10.0)
        self.assertAlmostEqual(stats["median_ms"], 30.0)
        self.assertAlmostEqual(stats["p95_ms"], 50.0)
        self.assertAlmostEqual(stats["max_ms"], 50.0)
        self.assertEqual(result["details"]["polls_ok"], 5)
        self.assertEqual(result["details"]["drones_seen"], ["1"])
        self.assertEqual(result["details"]["by_drone"]["1"]["count"], 5)
        self.assertEqual(result["details"]["active_frame_polls"], 5)
        json.dumps(result)

    def test_video_threshold_failure(self):
        result = bench.run_video(url="http://stub:8080", samples=3, interval=0,
                                 threshold=60.0,
                                 fetch_fn=lambda url, timeout: _state(70))
        self.assertFalse(result["passed"])
        self.assertTrue(any("p95" in msg for msg in result["failures"]))
        self.assertAlmostEqual(result["stats"]["p95_ms"], 70.0)

    def test_video_no_data_raises(self):
        with self.assertRaises(bench.BenchmarkError):
            bench.run_video(url="http://stub:8080", samples=3, interval=0,
                            fetch_fn=lambda url, timeout: _state(None))

    def test_video_timeouts_raise_with_error_detail(self):
        def failing_fetch(url, timeout):
            raise TimeoutError("stub timeout")

        with self.assertRaises(bench.BenchmarkError) as ctx:
            bench.run_video(url="http://stub:8080", samples=2, interval=0,
                            fetch_fn=failing_fetch)
        self.assertIn("TimeoutError", str(ctx.exception))

    def test_video_tolerates_transient_error(self):
        sequence = [TimeoutError("blip"), _state(25), _state(35)]

        def flaky_fetch(url, timeout):
            item = sequence.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        result = bench.run_video(url="http://stub:8080", samples=3, interval=0,
                                 fetch_fn=flaky_fetch)
        self.assertTrue(result["passed"])
        self.assertEqual(result["details"]["http_errors"], 1)
        self.assertEqual(result["stats"]["count"], 2)


class ControlTests(unittest.TestCase):
    def test_dry_run_is_deterministic_and_passes(self):
        first = bench.run_control_dry_run(samples=50, seed=5)
        second = bench.run_control_dry_run(samples=50, seed=5)
        self.assertTrue(first["passed"])
        self.assertEqual(first["stats"], second["stats"])
        self.assertEqual(first["details"]["jitter"], second["details"]["jitter"])
        self.assertEqual(first["stats"]["count"], 50)
        self.assertEqual(first["details"]["jitter"]["count"], 49)
        self.assertEqual(first["details"]["losses"], 0)
        json.dumps(first)

    def test_dry_run_rtt_threshold_failure(self):
        result = bench.run_control_dry_run(samples=50, base_ms=2.0,
                                           jitter_ms=0.2, threshold=1.0)
        self.assertFalse(result["passed"])
        self.assertTrue(any("p95" in msg for msg in result["failures"]))

    def test_dry_run_jitter_threshold_failure(self):
        result = bench.run_control_dry_run(samples=50, base_ms=2.0,
                                           jitter_ms=0.5,
                                           jitter_threshold=0.01)
        self.assertFalse(result["passed"])
        self.assertTrue(any("jitter" in msg for msg in result["failures"]))

    def test_loopback_udp_roundtrip(self):
        result = bench.run_control_loopback(samples=10, interval=0,
                                            timeout=1.0, threshold=500.0,
                                            jitter_threshold=500.0)
        self.assertTrue(result["passed"])
        self.assertEqual(result["details"]["mode"], "loopback")
        self.assertEqual(result["stats"]["count"], 10)
        self.assertEqual(result["details"]["losses"], 0)
        self.assertEqual(result["details"]["loss_rate"], 0.0)
        self.assertIn("endpoint", result["details"])
        json.dumps(result)


class EspNowTests(unittest.TestCase):
    def test_synthetic_three_hop_passes(self):
        result = bench.run_espnow_simulate(messages=25, hops=3, seed=7)
        self.assertTrue(result["passed"])
        self.assertEqual(result["details"]["hop_count"], 3)
        hops = result["details"]["hops"]
        self.assertEqual([entry["hop"] for entry in hops], [1, 2, 3])
        for entry in hops:
            self.assertEqual(entry["stats"]["count"], 25)
            self.assertLess(entry["stats"]["max_ms"], 3.0)
            self.assertTrue(entry["passed"])
        self.assertEqual(result["stats"]["count"], 75)
        self.assertLess(result["stats"]["max_ms"], 3.0)
        json.dumps(result)

    def test_synthetic_threshold_failure(self):
        result = bench.run_espnow_simulate(messages=10, hops=2, seed=1,
                                           base_ms=2.0, jitter_ms=0.5,
                                           threshold=1.0)
        self.assertFalse(result["passed"])
        self.assertTrue(result["failures"])
        self.assertEqual(len(result["details"]["hops"]), 2)

    def test_parse_canonical_log_and_analyze(self):
        lines = [
            "[ESPNOW] msg=1 origin=1 hop=0 relay=1 ts_us=1000000",
            "[ESPNOW] msg=1 origin=1 hop=1 relay=2 ts_us=1000400",
            "[ESPNOW] msg=1 origin=1 hop=2 relay=3 ts_us=1000900",
            "[ESPNOW] msg=1 origin=1 hop=3 relay=4 ts_us=1001500",
            "[ESPNOW] msg=2 origin=1 hop=0 relay=1 ts_us=2000000",
            "[ESPNOW] msg=2 origin=1 hop=1 relay=2 ts_us=2000500",
            "[ESPNOW] msg=2 origin=1 hop=2 relay=3 ts_us=2000900",
            "[ESPNOW] msg=2 origin=1 hop=3 relay=4 ts_us=2001400",
            "garbage line without timestamps",
        ]
        result = bench.run_espnow_log(lines)
        self.assertTrue(result["passed"])
        samples, meta = bench.parse_hop_log(lines)
        self.assertEqual(sorted(samples), [1, 2, 3])
        self.assertEqual(len(samples[1]), 2)
        self.assertEqual(meta["parsed_lines"], 8)
        self.assertEqual(meta["skipped_lines"], 1)
        self.assertAlmostEqual(samples[1][0], 0.4, places=3)
        self.assertAlmostEqual(samples[2][0], 0.5, places=3)
        self.assertAlmostEqual(samples[3][0], 0.6, places=3)
        self.assertEqual(result["details"]["parse"]["parsed_lines"], 8)

    def test_parse_ms_and_bare_timestamp_units(self):
        lines = [
            "msg_id=3 hop=0 ts_ms=10.0",
            "msg_id=3 hop=1 ts_ms=11.5",
            "msg_id=4 hop=0 ts=20.0",
            "msg_id=4 hop=1 ts=21.25",
        ]
        samples, _meta = bench.parse_hop_log(lines, default_unit="ms")
        self.assertEqual(len(samples[1]), 2)
        self.assertAlmostEqual(samples[1][0], 1.5, places=3)
        self.assertAlmostEqual(samples[1][1], 1.25, places=3)
        samples_us, _meta = bench.parse_hop_log(
            ["msg=5 hop=0 ts=1000", "msg=5 hop=1 ts=1600"],
            default_unit="us")
        self.assertAlmostEqual(samples_us[1][0], 0.6, places=3)

    def test_log_without_hop_pairs_raises(self):
        with self.assertRaises(bench.BenchmarkError):
            bench.run_espnow_log(["[SWARM] ESP-NOW ready, channel=6"])
        with self.assertRaises(bench.BenchmarkError):
            bench.run_espnow_log([
                "msg=1 hop=0 ts_ms=1.0",
                "msg=1 hop=2 ts_ms=2.0",
            ])

    def test_port_requires_explicit_live_flag(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                bench.main(["espnow_hop", "--port", "/dev/null"])
        self.assertEqual(ctx.exception.code, 2)


class Rs485Tests(unittest.TestCase):
    def test_uart_frame_format_and_crc(self):
        frame = bench.build_uart_frame(bytes(range(36)), 0x09)
        self.assertEqual(len(frame), 43)
        self.assertEqual(frame[:2], b"\xAA\x55")
        self.assertEqual(frame[2], 0x09)
        self.assertEqual(struct.unpack("<H", frame[3:5])[0], 36)
        crc = struct.unpack("<H", frame[-2:])[0]
        self.assertEqual(crc, bench._crc16_ccitt(frame[:-2]))

    def test_dry_run_passes_with_theoretical_wire_time(self):
        result = bench.run_rs485_dry_run(samples=50, seed=3)
        self.assertTrue(result["passed"])
        self.assertEqual(result["stats"]["count"], 50)
        self.assertEqual(result["details"]["errors"], 0)
        self.assertEqual(result["details"]["error_rate"], 0.0)
        self.assertAlmostEqual(result["details"]["wire_ms_per_frame"],
                               43 * 10 / 921600 * 1000, places=6)
        self.assertLess(result["stats"]["p95_ms"], 5.0)
        json.dumps(result)

    def test_300m_field_acceptance_requires_attestation(self):
        unverified = bench.run_rs485_dry_run(samples=20,
                                             field_length_m=300.0)
        self.assertFalse(unverified["passed"])
        self.assertTrue(any("300 m" in msg for msg in unverified["failures"]))
        verified = bench.run_rs485_dry_run(samples=20, field_length_m=300.0,
                                           field_verified=True)
        self.assertTrue(verified["passed"])
        field = verified["details"]["field_acceptance"]
        self.assertEqual(field["target_length_m"], 300.0)
        self.assertTrue(field["field_verified"])
        self.assertTrue(any("120 Ohm" in item for item in field["checks"]))
        self.assertTrue(any("repeater" in item for item in field["checks"]))

    def test_error_rate_failure(self):
        result = bench.run_rs485_dry_run(samples=100, sim_errors=5,
                                         max_error_rate=0.001)
        self.assertFalse(result["passed"])
        self.assertEqual(result["details"]["errors"], 5)
        self.assertAlmostEqual(result["details"]["error_rate"], 0.05)
        self.assertEqual(result["stats"]["count"], 95)
        self.assertTrue(any("error rate" in msg for msg in result["failures"]))

    def test_turnaround_threshold_failure(self):
        result = bench.run_rs485_dry_run(samples=20, threshold=0.01)
        self.assertFalse(result["passed"])
        self.assertTrue(any("p95" in msg for msg in result["failures"]))


class ReportTests(unittest.TestCase):
    def test_csv_schema_and_rows_for_all_modes(self):
        video = bench.run_video(url="http://stub", samples=2, interval=0,
                                fetch_fn=lambda url, timeout: _state(12))
        control = bench.run_control_dry_run(samples=5, seed=4)
        espnow = bench.run_espnow_simulate(messages=3, hops=3, seed=2)
        rs485 = bench.run_rs485_dry_run(samples=5, seed=2)
        for result, expected_rows in ((video, 1), (control, 1), (espnow, 4),
                                      (rs485, 1)):
            text = bench.result_to_csv(result)
            rows = list(csv.DictReader(io.StringIO(text)))
            self.assertEqual(len(rows), expected_rows)
            self.assertEqual(list(rows[0].keys()), bench.CSV_FIELDS)
            self.assertEqual(json.loads(bench.result_to_json(result))["schema"],
                             bench.SCHEMA)
        rs_rows = list(csv.DictReader(io.StringIO(bench.result_to_csv(rs485))))
        self.assertEqual(rs_rows[0]["scope"], "rs485_echo")
        self.assertEqual(rs_rows[0]["error_rate"], "0.000000")
        self.assertEqual(rs_rows[0]["max_error_rate"], "0.001000")

    def test_csv_error_row(self):
        err = bench.error_result("video", "no samples")
        rows = list(csv.DictReader(io.StringIO(bench.result_to_csv(err))))
        self.assertEqual(rows[0]["passed"], "false")
        self.assertIn("no samples", rows[0]["note"])

    def test_human_table_contains_threshold_and_status(self):
        espnow = bench.run_espnow_simulate(messages=4, hops=3, seed=1)
        text = bench.format_human(espnow)
        self.assertIn("hop1", text)
        self.assertIn("hop3", text)
        self.assertIn("overall", text)
        self.assertIn("status: PASS", text)
        control = bench.run_control_dry_run(samples=5)
        self.assertIn("jitter", bench.format_human(control).lower())

    def test_cli_writes_json_csv_and_exit_codes(self):
        with tempfile.TemporaryDirectory(dir=str(_ROOT),
                                         prefix=".bench_test_") as tmp:
            json_path = str(Path(tmp) / "out.json")
            csv_path = str(Path(tmp) / "out.csv")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = bench.main([
                    "control", "--mode", "dry-run", "--samples", "10",
                    "--seed", "2", "--json", json_path, "--csv", csv_path,
                    "--quiet",
                ])
            self.assertEqual(rc, 0)
            data = json.loads(Path(json_path).read_text(encoding="utf-8"))
            self.assertTrue(data["passed"])
            self.assertEqual(data["mode"], "control")
            with Path(csv_path).open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["mode"], "control")
            self.assertEqual(rows[0]["passed"], "true")

            fail_json = str(Path(tmp) / "fail.json")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = bench.main([
                    "espnow_hop", "--simulate", "--messages", "3", "--hops", "1",
                    "--threshold", "0.01", "--json", fail_json, "--quiet",
                ])
            self.assertEqual(rc, 1)
            fail_data = json.loads(Path(fail_json).read_text(encoding="utf-8"))
            self.assertFalse(fail_data["passed"])

            err_json = str(Path(tmp) / "error.json")
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = bench.main([
                    "espnow_hop", "--log", str(Path(tmp) / "missing.log"),
                    "--json", err_json, "--quiet",
                ])
            self.assertEqual(rc, 2)
            err_data = json.loads(Path(err_json).read_text(encoding="utf-8"))
            self.assertFalse(err_data["passed"])
            self.assertIn("cannot read log file", err_data["error"])

    def test_help_exits_zero(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                bench.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
