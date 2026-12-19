#!/usr/bin/env python3
"""Reproducible host benchmark + ESP32 memory/latency estimates for the tiny CNNs.

Compiles the firmware int8 classes (``edge_cnn.cpp``, ``weapon_cnn.cpp``,
``charge_cnn.cpp``) for the host with ``g++ -O2`` and times ``scoreGray()`` on
deterministic 16x16 grayscale windows.  Also reports the static int8 weights
size, the PSRAM workspace, per-inference stack usage and an ESP32 latency
estimate computed from the exact MAC count of the 16x16 topology.

No external dependencies or network access are used.  The scratch build
directory lives under the repository and is removed before exit.

Usage:
    python3 tools/bench_cnn.py
    python3 tools/bench_cnn.py --iters 5000 --json
    python3 tools/bench_cnn.py --esp32-cycles-per-mac 5 --esp32-clock-mhz 240
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_CAM_SRC = _ROOT / "firmware" / "cam" / "src"
_CAM_INC = _ROOT / "firmware" / "cam" / "include"
_EXPORTER = _HERE / "export_cnn_to_firmware.py"

# From firmware/cam/src/tiny_cnn.h:
# 16x16x8 int8 conv scratch + 8x8x8 int8 pool scratch (reused by conv2/pool2).
WORK_BYTES = 16 * 16 * 8 + 8 * 8 * 8  # kTinyCnnWorkBytes = 2560
# Float input[256] (1024 B) + int8 qin[256] (256 B) + caller gray[256] (256 B).
STACK_BYTES = 16 * 16 * 4 + 16 * 16 + 16 * 16
WEIGHT_BYTES = (
    8 * 1 * 3 * 3          # conv1 int8
    + 8 * 4                # conv1 int32 bias
    + 16 * 8 * 3 * 3       # conv2 int8
    + 16 * 4               # conv2 int32 bias
    + 16 * 4 * 4           # dense int8
    + 4                    # dense int32 bias
)  # 1580 B per model; flag adds 2 x 16x16 float mean/std tables (2048 B)

HARNESS = r"""
#include "edge_cnn.h"
#include "weapon_cnn.h"
#include "charge_cnn.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static uint8_t g_gray[256];
static volatile float g_sink = 0.0f;

template <typename Net>
static void bench(const char *name, int iters) {
    Net net;
    if (!net.begin()) {
        printf("error %s begin failed\n", name);
        return;
    }
    double best = 1e30, total = 0.0;
    for (int i = 0; i < iters; ++i) {
        for (int k = 0; k < 256; ++k) {
            g_gray[k] = (uint8_t)((k * 37 + i * 13 + (k >> 2) * 7) & 0xFF);
        }
        const auto t0 = std::chrono::steady_clock::now();
        float p = net.scoreGray(g_gray);
        const auto t1 = std::chrono::steady_clock::now();
        g_sink = p;
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        if (ns < best) best = ns;
        total += ns;
    }
    printf("bench %s %.3f %.3f %.3f\n", name, total / iters, best, (double)g_sink);
    net.end();
}

int main(int argc, char **argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 2000;
    const TinyCnnBackendInfo info = tinyCnnBackendInfo();
    printf("meta backend=%s work_bytes=%d total_macs=%d\n", info.name,
           (int)kTinyCnnWorkBytes, (int)kTinyCnnTotalMacs);
    bench<EdgeCnn>("flag", iters);
    bench<WeaponCnn>("weapon", iters);
    bench<ChargeCnn>("charge", iters);
    return 0;
}
"""


def _load_exporter():
    spec = importlib.util.spec_from_file_location("export_cnn_to_firmware", _EXPORTER)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _bench_numpy(kind, data, iters):
    import time
    mod = _load_exporter()
    fn = getattr(mod, "_reference_forward")
    rng = np.random.RandomState(11)
    cases = [rng.randint(0, 256, (16, 16)).astype(np.uint8) for _ in range(8)]
    fn(data, cases[0], kind)
    t0 = time.perf_counter()
    for i in range(iters):
        fn(data, cases[i % len(cases)], kind)
    dt = time.perf_counter() - t0
    return dt * 1e6 / max(1, iters)


def _run_host_bench(iters: int):
    gxx = shutil.which("g++") or shutil.which("clang++")
    if gxx is None:
        raise RuntimeError("no host C++ compiler (g++/clang++) found")
    scratch = _ROOT / ".cnn_bench_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        harness = scratch / "harness.cpp"
        harness.write_text(HARNESS, encoding="utf-8")
        exe = scratch / "bench_cnn"
        cmd = [
            gxx, "-O2", "-std=c++17",
            f"-I{_CAM_INC}", f"-I{_CAM_SRC}",
            str(harness),
            str(_CAM_SRC / "edge_cnn.cpp"),
            str(_CAM_SRC / "weapon_cnn.cpp"),
            str(_CAM_SRC / "charge_cnn.cpp"),
            "-o", str(exe), "-lm",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"host build failed:\n{proc.stdout}\n{proc.stderr}")
        run = subprocess.run([str(exe), str(iters)], capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"host benchmark failed rc={run.returncode}\n{run.stderr}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    meta = {}
    timings = {}
    for line in run.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "meta":
            for item in parts[1:]:
                k, v = item.split("=", 1)
                meta[k] = v
        elif parts[0] == "bench" and len(parts) >= 4:
            timings[parts[1]] = {
                "avg_ns": float(parts[2]),
                "min_ns": float(parts[3]),
            }
    return meta, timings


def _kind_rows(args, host_timings, meta):
    mod = _load_exporter()
    total_macs = int(meta.get("total_macs", 0))
    clock_hz = args.esp32_clock_mhz * 1_000_000.0
    esp_cycles = total_macs * args.esp32_cycles_per_mac + args.esp32_overhead_cycles
    esp_ms = esp_cycles / clock_hz * 1000.0
    esp_low_ms = ((total_macs * max(1, args.esp32_cycles_per_mac - 2)
                   + args.esp32_overhead_cycles * 0.6) / clock_hz) * 1000.0
    esp_high_ms = ((total_macs * (args.esp32_cycles_per_mac + 3)
                    + args.esp32_overhead_cycles * 1.4) / clock_hz) * 1000.0

    rows = []
    for kind in ("flag", "weapon", "charge"):
        spec = mod.KINDS[kind]
        model_path = Path(spec["model"])
        if model_path.exists():
            data = np.load(str(model_path))
            model_bytes = model_path.stat().st_size
            numpy_us = _bench_numpy(kind, data, args.py_iters)
        else:
            model_bytes = 0
            numpy_us = float("nan")
        norm_bytes = 2048 if spec["normalize"] == "pixel" else 0
        tim = host_timings.get(kind, {})
        rows.append({
            "kind": kind,
            "model": str(model_path.relative_to(_ROOT)) if model_path.exists() else "",
            "model_file_bytes": model_bytes,
            "flash_weights_bytes": WEIGHT_BYTES + norm_bytes,
            "psram_workspace_bytes": WORK_BYTES,
            "stack_bytes_per_inference": STACK_BYTES,
            "macs_per_inference": total_macs,
            "host_avg_us": tim.get("avg_ns", float("nan")) / 1000.0,
            "host_min_us": tim.get("min_ns", float("nan")) / 1000.0,
            "numpy_server_us": numpy_us,
            "esp32_est_ms": esp_ms,
            "esp32_est_range_ms": [esp_low_ms, esp_high_ms],
        })
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark the tiny on-board CNNs")
    ap.add_argument("--iters", type=int, default=2000,
                    help="host C++ iterations per classifier")
    ap.add_argument("--py-iters", type=int, default=200,
                    help="numpy float-reference iterations per classifier")
    ap.add_argument("--esp32-clock-mhz", type=float, default=240.0)
    ap.add_argument("--esp32-cycles-per-mac", type=float, default=6.0,
                    help="scalar int8 MAC cost assumption on ESP32-S3/ESP32")
    ap.add_argument("--esp32-overhead-cycles", type=float, default=120000.0,
                    help="pool/requant/input-normalization overhead assumption")
    ap.add_argument("--json", action="store_true",
                    help="emit machine-readable JSON instead of a table")
    args = ap.parse_args(argv)

    meta, timings = _run_host_bench(args.iters)
    rows = _kind_rows(args, timings, meta)
    payload = {
        "backend": meta.get("backend", "unknown"),
        "host_compiler": (shutil.which("g++") or shutil.which("clang++") or ""),
        "iterations": args.iters,
        "assumptions": {
            "esp32_clock_mhz": args.esp32_clock_mhz,
            "esp32_cycles_per_mac": args.esp32_cycles_per_mac,
            "esp32_overhead_cycles": args.esp32_overhead_cycles,
            "psram_note": "one kTinyCnnWorkBytes workspace per started classifier; "
                          "all three begun simultaneously = 7680 B PSRAM",
            "model_ram_note": "weights are static const in flash; no runtime weight RAM copy",
        },
        "kinds": rows,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"backend={payload['backend']}  host_compiler={payload['host_compiler']}")
    print(f"topology: {rows[0]['macs_per_inference']} MACs/inference, "
          f"workspace={WORK_BYTES} B PSRAM/classifier, stack~={STACK_BYTES} B")
    print(f"{'kind':<7} {'host avg':>10} {'host min':>10} {'numpy ref':>10} "
          f"{'flash':>8} {'ESP32 est':>11}")
    for r in rows:
        lo, hi = r["esp32_est_range_ms"]
        print(f"{r['kind']:<7} {r['host_avg_us']:>8.2f}us {r['host_min_us']:>8.2f}us "
              f"{r['numpy_server_us']:>8.2f}us {r['flash_weights_bytes']:>7}B "
              f"{r['esp32_est_ms']:>7.2f}ms ({lo:.1f}-{hi:.1f})")
    print("\nESP32 estimate assumptions:")
    print(f"  clock={args.esp32_clock_mhz:.0f} MHz, "
          f"{args.esp32_cycles_per_mac:.1f} cycles/MAC scalar int8, "
          f"{args.esp32_overhead_cycles:.0f} cycles pool/requant overhead.")
    print("  Weights live in flash; workspace is allocated once in PSRAM "
          "(fallback internal heap).")
    print("  No SIMD/DSP acceleration is assumed; TFLite Micro/ESP-DL backends "
          "can be registered via tinyCnnSetBackend().")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
