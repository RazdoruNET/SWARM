#!/usr/bin/env python3
"""Export a trained on-board CNN (white flag, weapon or drone charge) to ESP32-CAM sources.

``--kind flag`` reads ``sim/models/white_flag_cnn.npz`` and writes
``firmware/cam/include/edge_cnn_data.h``; ``--kind weapon`` reads
``sim/models/weapon_cnn.npz`` and writes ``firmware/cam/include/weapon_cnn_data.h``;
``--kind charge`` reads ``sim/models/charge_cnn.npz`` and writes
``firmware/cam/include/charge_cnn_data.h``.
All headers carry int8 weight tables/activations scales, decision threshold and
an FNV-1a checksum; the host verifier compares the int8 C++ inference against
the float reference.

The flag model is normalized with the per-pixel ``mean``/``std`` tables stored
in the model; the weapon and drone-charge models are normalized per 16x16
window inside ``WeaponCnn::scoreGray`` / ``ChargeCnn::scoreGray`` (zero mean,
unit variance), so paint colour and lighting brightness do not matter.

With ``--verify`` (default) the exporter compiles the matching firmware class
(``edge_cnn.cpp`` / ``weapon_cnn.cpp`` / ``charge_cnn.cpp``) for the host, feeds
deterministic 16x16 grayscale images through both the C++ inference and a numpy
reference using the same weights, and checks the probabilities match.

Usage:
    python3 tools/export_cnn_to_firmware.py            # white flag, export + verify
    python3 tools/export_cnn_to_firmware.py --kind weapon --verify
    python3 tools/export_cnn_to_firmware.py --kind charge --verify
    python3 tools/export_cnn_to_firmware.py --no-verify
"""
from __future__ import annotations

import argparse
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_CAM_SRC = _ROOT / "firmware" / "cam" / "src"
_CAM_INC = _ROOT / "firmware" / "cam" / "include"

CNN_INPUT = 16
CONV1_OUT = 8
CONV2_OUT = 16
FEATURE_COUNT = CONV2_OUT * 4 * 4
WEIGHT_KEYS = ("w1", "b1", "w2", "b2", "w3", "b3")
NORM_KEYS = ("mean", "std")

# Per-model export targets.  ``normalize`` selects how the firmware class turns
# a raw grayscale window into CNN input:
#   "pixel"  - (g/255 - mean[i]) / std[i] using the exported tables (white flag)
#   "window" - zero-mean / unit-variance normalization of the 16x16 window
KINDS = {
    "flag": {
        "prefix": "EDGE_CNN",
        "symbol": "kEdgeCnn",
        "guard": "SWARM_EDGE_CNN_DATA_H",
        "class": "EdgeCnn",
        "header": "edge_cnn.h",
        "source": "edge_cnn.cpp",
        "model": _ROOT / "sim" / "models" / "white_flag_cnn.npz",
        "out": _CAM_INC / "edge_cnn_data.h",
        "normalize": "pixel",
        "crop": True,
    },
    "weapon": {
        "prefix": "WEAPON_CNN",
        "symbol": "kWeaponCnn",
        "guard": "SWARM_WEAPON_CNN_DATA_H",
        "class": "WeaponCnn",
        "header": "weapon_cnn.h",
        "source": "weapon_cnn.cpp",
        "model": _ROOT / "sim" / "models" / "weapon_cnn.npz",
        "out": _CAM_INC / "weapon_cnn_data.h",
        "normalize": "window",
        "crop": False,
    },
    "charge": {
        "prefix": "CHARGE_CNN",
        "symbol": "kChargeCnn",
        "guard": "SWARM_CHARGE_CNN_DATA_H",
        "class": "ChargeCnn",
        "header": "charge_cnn.h",
        "source": "charge_cnn.cpp",
        "model": _ROOT / "sim" / "models" / "charge_cnn.npz",
        "out": _CAM_INC / "charge_cnn_data.h",
        "normalize": "window",
        "crop": False,
    },
}


def _f(v: float) -> str:
    s = f"{float(v):.9g}"
    if "e" not in s and "." not in s:
        s += ".0"
    return s + "f"


def fnv1a_weights(data: dict) -> int:
    h = 2166136261
    blobs = (
        np.asarray(data["w1"], dtype="<f4").reshape(CONV1_OUT, 1, 3, 3),
        np.asarray(data["b1"], dtype="<f4").reshape(CONV1_OUT),
        np.asarray(data["w2"], dtype="<f4").reshape(CONV2_OUT, CONV1_OUT, 3, 3),
        np.asarray(data["b2"], dtype="<f4").reshape(CONV2_OUT),
        np.asarray(data["w3"], dtype="<f4").reshape(FEATURE_COUNT),
        np.asarray(data["b3"], dtype="<f4").reshape(1),
        np.asarray(data["mean"], dtype="<f4").reshape(CNN_INPUT, CNN_INPUT),
        np.asarray(data["std"], dtype="<f4").reshape(CNN_INPUT, CNN_INPUT),
    )
    for arr in blobs:
        for b in arr.tobytes():
            h ^= b
            h = (h * 16777619) & 0xFFFFFFFF
    return h


def _format_array(vals, per_line: int = 8) -> str:
    items = [_f(v) for v in np.asarray(vals, dtype=np.float64).reshape(-1)]
    lines = []
    for i in range(0, len(items), per_line):
        lines.append("    " + ", ".join(items[i:i + per_line]) + ",")
    return "\n".join(lines)


def _round_half_away(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0.0, np.floor(x + 0.5), np.ceil(x - 0.5))


def _int32(v) -> int:
    return int(max(-(1 << 31), min((1 << 31) - 1, int(v))))


def _quantize_tensor(values):
    arr = np.asarray(values, dtype=np.float64)
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = max(max_abs / 127.0, 1.0e-7)
    q = _round_half_away(arr / scale)
    q = np.clip(q, -127, 127).astype(np.int64)
    return q, scale


def _requant_params(ratio: float):
    ratio = max(float(ratio), 0.0)
    if ratio <= 0.0:
        return 0, 1
    shift = 30
    mult = int(round(ratio * (1 << shift)))
    while mult > (1 << 31) - 1 and shift > 1:
        shift -= 1
        mult = int(round(ratio * (1 << shift)))
    mult = max(1, min((1 << 31) - 1, mult))
    return mult, shift


def _calibration_inputs(kind: str, data: dict, n: int = 192):
    spec = KINDS[kind]
    rng = np.random.RandomState(17)
    grays = []
    for i in range(n):
        if i % 5 == 0:
            g = rng.randint(0, 256, (CNN_INPUT, CNN_INPUT)).astype(np.float64)
        elif i % 5 == 1:
            yy, xx = np.mgrid[0:CNN_INPUT, 0:CNN_INPUT]
            g = (xx * rng.uniform(4, 16) + yy * rng.uniform(4, 16) +
                 rng.uniform(0, 255)) % 256
        elif i % 5 == 2:
            g = np.full((CNN_INPUT, CNN_INPUT), rng.uniform(0, 255))
            g += rng.normal(0, rng.uniform(2, 40), g.shape)
        elif i % 5 == 3:
            g = np.where(rng.rand(CNN_INPUT, CNN_INPUT) > 0.5, 235.0, 20.0)
        else:
            g = rng.uniform(0, 255, (CNN_INPUT, CNN_INPUT))
        grays.append(np.clip(g, 0, 255) / 255.0)
    x = np.stack(grays)[:, None, :, :]
    if spec["normalize"] == "pixel":
        mean = np.asarray(data["mean"], dtype=np.float64).reshape(1, 1, CNN_INPUT, CNN_INPUT)
        std = np.asarray(data["std"], dtype=np.float64).reshape(1, 1, CNN_INPUT, CNN_INPUT)
        std = np.where(std > 1e-9, std, 1.0)
        x = (x - mean) / std
    else:
        mean = x.mean(axis=(2, 3), keepdims=True)
        std = x.std(axis=(2, 3), keepdims=True) + 1e-6
        x = (x - mean) / std
    return x


def _float_layers(data: dict, x: np.ndarray):
    w1 = np.asarray(data["w1"], dtype=np.float64)
    b1 = np.asarray(data["b1"], dtype=np.float64)
    w2 = np.asarray(data["w2"], dtype=np.float64)
    b2 = np.asarray(data["b2"], dtype=np.float64)
    w3 = np.asarray(data["w3"], dtype=np.float64).reshape(-1)
    b3 = float(np.asarray(data["b3"]).reshape(-1)[0])

    def conv(inp, w, b):
        xp = np.pad(inp, ((0, 0), (0, 0), (1, 1), (1, 1)))
        win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(2, 3))
        out = np.tensordot(win, w, axes=([1, 4, 5], [1, 2, 3]))
        return np.maximum(out.transpose(0, 3, 1, 2) + b[None, :, None, None], 0.0)

    def pool(inp):
        n, c, h, w = inp.shape
        return inp.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))

    h1 = conv(x, w1, b1)
    h2 = conv(pool(h1), w2, b2)
    return h1, h2, (w1, b1, w2, b2, w3, b3)


def quantize_for_firmware(data: dict, kind: str) -> dict:
    model = KINDS[kind]
    calib = _calibration_inputs(kind, data)
    h1, h2, ws = _float_layers(data, calib)
    w1, b1, w2, b2, w3, b3 = ws
    # Input range: exact theoretical range for pixel normalization, calibrated
    # headroom for per-window normalization.
    if model["normalize"] == "pixel":
        mean = np.asarray(data["mean"], dtype=np.float64).reshape(CNN_INPUT, CNN_INPUT)
        std = np.asarray(data["std"], dtype=np.float64).reshape(CNN_INPUT, CNN_INPUT)
        std = np.where(std > 1e-9, std, 1.0)
        lo = (0.0 - mean) / std
        hi = (1.0 - mean) / std
        input_max = max(float(np.abs(lo).max()), float(np.abs(hi).max()))
    else:
        input_max = float(np.abs(calib).max()) * 1.25
    input_scale = max(input_max / 127.0, 1.0e-7)
    a1_scale = max(float(np.abs(h1).max()) * 1.15 / 127.0, 1.0e-7)
    a2_scale = max(float(np.abs(h2).max()) * 1.15 / 127.0, 1.0e-7)

    qw1, ws1 = _quantize_tensor(w1)
    qw2, ws2 = _quantize_tensor(w2)
    qw3, ws3 = _quantize_tensor(w3)
    qb1 = np.clip(_round_half_away(b1 / (input_scale * ws1)),
                  -(1 << 31), (1 << 31) - 1).astype(np.int64)
    qb2 = np.clip(_round_half_away(b2 / (a1_scale * ws2)),
                  -(1 << 31), (1 << 31) - 1).astype(np.int64)
    qb3 = _int32(_round_half_away(float(b3) / (a2_scale * ws3)))

    c1_mult, c1_shift = _requant_params((input_scale * ws1) / a1_scale)
    c2_mult, c2_shift = _requant_params((a1_scale * ws2) / a2_scale)
    return {
        "q1": qw1.reshape(CONV1_OUT, 1, 3, 3),
        "b1": qb1.reshape(CONV1_OUT),
        "q2": qw2.reshape(CONV2_OUT, CONV1_OUT, 3, 3),
        "b2": qb2.reshape(CONV2_OUT),
        "q3": qw3.reshape(FEATURE_COUNT),
        "b3": qb3,
        "input_scale": input_scale,
        "output_scale": a2_scale * ws3,
        "c1_mult": c1_mult,
        "c1_shift": c1_shift,
        "c2_mult": c2_mult,
        "c2_shift": c2_shift,
    }


def _format_int_array(vals, per_line: int = 16) -> str:
    items = [str(int(v)) for v in np.asarray(vals).reshape(-1)]
    lines = []
    for i in range(0, len(items), per_line):
        lines.append("    " + ", ".join(items[i:i + per_line]) + ",")
    return "\n".join(lines)


def render_header(data: dict, kind: str = "flag") -> str:
    model = KINDS[kind]
    pfx = model["prefix"]
    sym = model["symbol"]
    guard = model["guard"]
    threshold = float(np.asarray(data["threshold"]).reshape(-1)[0])
    acc = float(np.asarray(data["val_acc"]).reshape(-1)[0]) if "val_acc" in data else float("nan")
    f1 = float(np.asarray(data["val_f1"]).reshape(-1)[0]) if "val_f1" in data else float("nan")
    checksum = fnv1a_weights(data)
    model_rel = model["model"].relative_to(_ROOT)
    q = quantize_for_firmware(data, kind)

    lines = [
        "/* AUTO-GENERATED by tools/export_cnn_to_firmware.py.",
        f" * Kind: {kind}.  Source: {model_rel}.",
        " * Do not edit by hand — re-run the exporter after training.",
        " *",
        f" * validation: acc={acc:.3f} f1={f1:.3f} threshold={threshold:.3f}",
        " * int8 weights/activations; int32 accumulation; fixed-point requantization",
    ]
    if model["normalize"] == "window":
        lines.append(" * normalization: per-16x16-window zero-mean / unit-variance")
    lines += [
        " */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        f"#define {pfx}_INPUT_SIZE    {CNN_INPUT}",
        f"#define {pfx}_CONV1_OUT     {CONV1_OUT}",
        f"#define {pfx}_CONV2_OUT     {CONV2_OUT}",
        f"#define {pfx}_FEATURE_COUNT {FEATURE_COUNT}",
        f"#define {pfx}_THRESHOLD     {_f(threshold)}",
        f"#define {pfx}_CHECKSUM      0x{checksum:08X}u",
        f"#define {pfx}_INPUT_SCALE   {_f(q['input_scale'])}",
        f"#define {pfx}_OUTPUT_SCALE  {_f(q['output_scale'])}",
        f"#define {pfx}_CONV1_MULT    {q['c1_mult']}",
        f"#define {pfx}_CONV1_SHIFT   {q['c1_shift']}",
        f"#define {pfx}_CONV2_MULT    {q['c2_mult']}",
        f"#define {pfx}_CONV2_SHIFT   {q['c2_shift']}",
        "",
    ]
    if model["normalize"] == "pixel":
        mean = np.asarray(data["mean"], dtype=np.float64).reshape(CNN_INPUT, CNN_INPUT)
        std = np.asarray(data["std"], dtype=np.float64).reshape(CNN_INPUT, CNN_INPUT)
        lines += [
            f"static const float {sym}Mean[{pfx}_INPUT_SIZE * {pfx}_INPUT_SIZE] = {{",
            _format_array(mean),
            "};",
            f"static const float {sym}Std[{pfx}_INPUT_SIZE * {pfx}_INPUT_SIZE] = {{",
            _format_array(std),
            "};",
        ]
    lines += [
        f"static const int8_t {sym}Conv1W[{pfx}_CONV1_OUT][1][3][3] = {{",
        _format_int_array(q["q1"]),
        "};",
        f"static const int32_t {sym}Conv1B[{pfx}_CONV1_OUT] = {{",
        _format_int_array(q["b1"]),
        "};",
        f"static const int8_t {sym}Conv2W[{pfx}_CONV2_OUT][{pfx}_CONV1_OUT][3][3] = {{",
        _format_int_array(q["q2"]),
        "};",
        f"static const int32_t {sym}Conv2B[{pfx}_CONV2_OUT] = {{",
        _format_int_array(q["b2"]),
        "};",
        f"static const int8_t {sym}DenseW[{pfx}_FEATURE_COUNT] = {{",
        _format_int_array(q["q3"]),
        "};",
        f"static const int32_t {sym}DenseB = {int(q['b3'])};",
        "",
        f"#endif /* {guard} */",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------- numpy ref
def _reference_forward(data: dict, gray: np.ndarray, kind: str = "flag") -> float:
    x = gray.astype(np.float64) / 255.0
    if KINDS[kind]["normalize"] == "pixel":
        mean = np.asarray(data["mean"], dtype=np.float64).reshape(CNN_INPUT, CNN_INPUT)
        std = np.asarray(data["std"], dtype=np.float64).reshape(CNN_INPUT, CNN_INPUT)
        x = (x - mean) / std
    else:
        x = (x - float(x.mean())) / (float(x.std()) + 1e-6)
    x = x.reshape(1, 1, CNN_INPUT, CNN_INPUT)
    w1 = np.asarray(data["w1"], dtype=np.float64)
    b1 = np.asarray(data["b1"], dtype=np.float64)
    w2 = np.asarray(data["w2"], dtype=np.float64)
    b2 = np.asarray(data["b2"], dtype=np.float64)
    w3 = np.asarray(data["w3"], dtype=np.float64).reshape(-1)
    b3 = float(np.asarray(data["b3"], dtype=np.float64).reshape(-1)[0])

    def conv(inp, w, b):
        xp = np.pad(inp, ((0, 0), (0, 0), (1, 1), (1, 1)))
        win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(2, 3))
        out = np.tensordot(win, w, axes=([1, 4, 5], [1, 2, 3]))
        return np.maximum(out.transpose(0, 3, 1, 2) + b[None, :, None, None], 0.0)

    def pool(inp):
        n, c, h, w = inp.shape
        return inp.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))

    h1 = pool(conv(x, w1, b1))
    h2 = pool(conv(h1, w2, b2))
    logit = float(h2.reshape(-1) @ w3 + b3)
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))


def _bgr_to_rgb565(bgr: np.ndarray):
    b = bgr[..., 0].astype(np.uint16)
    g = bgr[..., 1].astype(np.uint16)
    r = bgr[..., 2].astype(np.uint16)
    px = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
    out = np.empty((bgr.shape[0], bgr.shape[1], 2), dtype=np.uint8)
    out[..., 0] = (px >> 8) & 0xFF
    out[..., 1] = px & 0xFF
    return out, px


def _cpp_crop_gray(px: np.ndarray, width: int, height: int,
                   bx: int, by: int, bw: int, bh: int) -> np.ndarray:
    """Python mirror of EdgeCnn::scoreRgb565 crop + bilinear + grayscale."""
    r5 = (px >> 11) & 0x1F
    g6 = (px >> 5) & 0x3F
    b5 = px & 0x1F
    r = (r5 * 255 + 15) // 31
    g = (g6 * 255 + 31) // 63
    b = (b5 * 255 + 15) // 31

    def clamp(v, lo, hi):
        return lo if v < lo else (hi if v > hi else v)

    pad = int(0.25 * float(max(bw, bh)))
    pad_px = 2 if pad < 2 else pad
    x0 = clamp(bx - pad_px, 0, width - 1)
    y0 = clamp(by - pad_px, 0, height - 1)
    x1 = clamp(bx + bw + pad_px, 0, width)
    y1 = clamp(by + bh + pad_px, 0, height)
    scale_x = float(x1 - x0) / CNN_INPUT
    scale_y = float(y1 - y0) / CNN_INPUT
    gray = np.zeros((CNN_INPUT, CNN_INPUT), dtype=np.uint8)
    for oy in range(CNN_INPUT):
        sy = float(y0) + (float(oy) + 0.5) * scale_y - 0.5
        sy = clamp(sy, float(y0), float(y1 - 1))
        iy0 = int(math.floor(sy))
        iy1 = clamp(iy0 + 1, 0, y1 - 1)
        fy = sy - float(iy0)
        for ox in range(CNN_INPUT):
            sx = float(x0) + (float(ox) + 0.5) * scale_x - 0.5
            sx = clamp(sx, float(x0), float(x1 - 1))
            ix0 = int(math.floor(sx))
            ix1 = clamp(ix0 + 1, 0, x1 - 1)
            fx = sx - float(ix0)
            w00 = (1.0 - fx) * (1.0 - fy)
            w01 = fx * (1.0 - fy)
            w10 = (1.0 - fx) * fy
            w11 = fx * fy
            rr = (w00 * float(r[iy0, ix0]) + w01 * float(r[iy0, ix1]) +
                  w10 * float(r[iy1, ix0]) + w11 * float(r[iy1, ix1]))
            gg = (w00 * float(g[iy0, ix0]) + w01 * float(g[iy0, ix1]) +
                  w10 * float(g[iy1, ix0]) + w11 * float(g[iy1, ix1]))
            bb = (w00 * float(b[iy0, ix0]) + w01 * float(b[iy0, ix1]) +
                  w10 * float(b[iy1, ix0]) + w11 * float(b[iy1, ix1]))
            r8 = clamp(int(rr + 0.5), 0, 255)
            g8 = clamp(int(gg + 0.5), 0, 255)
            b8 = clamp(int(bb + 0.5), 0, 255)
            gray[oy, ox] = (77 * r8 + 150 * g8 + 29 * b8) >> 8
    return gray


def verify(data: dict, kind: str = "flag") -> bool:
    model = KINDS[kind]
    rng = np.random.RandomState(7)
    cases = [
        np.zeros((CNN_INPUT, CNN_INPUT), dtype=np.uint8),
        np.full((CNN_INPUT, CNN_INPUT), 255, dtype=np.uint8),
        np.full((CNN_INPUT, CNN_INPUT), 200, dtype=np.uint8),
        rng.randint(0, 256, size=(CNN_INPUT, CNN_INPUT)).astype(np.uint8),
        np.tile(np.linspace(0, 255, CNN_INPUT, dtype=np.uint8), (CNN_INPUT, 1)),
        # A dark frame with a bright diagonal stroke: per-window normalization
        # keeps the statistics identical to a bright frame with a dark stroke.
        np.where(rng.rand(CNN_INPUT, CNN_INPUT) > 0.6, 235, 20).astype(np.uint8),
    ]
    parts = [b"\x00" + c.tobytes() for c in cases]
    expected = [_reference_forward(data, c, kind) for c in cases]

    if model["crop"]:
        w, h = 320, 240
        bgr = np.zeros((h, w, 3), dtype=np.uint8)
        yy, xx = np.mgrid[0:h, 0:w]
        bgr[..., 0] = (xx * 3 + yy) % 256
        bgr[..., 1] = (xx + yy * 2) % 256
        bgr[..., 2] = (xx * 2 + 40) % 256
        frame_bytes, px = _bgr_to_rgb565(bgr)
        boxes = [(100, 80, 60, 45), (0, 0, 8, 8), (300, 220, 18, 18)]
        for (bx, by, bw, bh) in boxes:
            parts.append(b"\x01" + struct.pack("<6H", w, h, bx, by, bw, bh) +
                         frame_bytes.tobytes())
            expected.append(_reference_forward(
                data, _cpp_crop_gray(px, w, h, bx, by, bw, bh), kind))
    payload = b"".join(parts)

    harness = r"""
#include "%(header)s"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
int main() {
    %(cls)s net;
    if (!net.begin()) return 2;
    int mode = 0;
    while (fread(&mode, 1, 1, stdin) == 1) {
        if (mode == 0) {
            uint8_t g[256];
            if (fread(g, 1, 256, stdin) != 256) return 3;
            printf("%%.9g\n", net.scoreGray(g));
        } else if (mode == 1) {
%(crop)s
        } else {
            return 4;
        }
    }
    net.end();
    return 0;
}
""" % {
        "header": model["header"],
        "cls": model["class"],
        "crop": ("""            uint16_t hdr[6];
            if (fread(hdr, 2, 6, stdin) != 6) return 3;
            const size_t n = (size_t)hdr[0] * hdr[1] * 2;
            uint8_t *buf = (uint8_t *)malloc(n);
            if (buf == 0 || fread(buf, 1, n, stdin) != n) return 3;
            printf("%.9g\\n", net.scoreRgb565(buf, hdr[0], hdr[1],
                                             hdr[2], hdr[3], hdr[4], hdr[5]));
            free(buf);""" if model["crop"] else "            return 4;"),
    }
    with tempfile.TemporaryDirectory(prefix=".cnn_verify_", dir=str(_ROOT)) as td:
        td_path = Path(td)
        harness_path = td_path / "harness.cpp"
        harness_path.write_text(harness, encoding="utf-8")
        exe = td_path / "cnn_verify"
        cmd = [
            "g++", "-O2", "-std=c++17",
            f"-I{_CAM_INC}", f"-I{_CAM_SRC}",
            str(harness_path), str(_CAM_SRC / model["source"]),
            "-o", str(exe), "-lm",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            print("[cnn-export] host compilation failed", file=sys.stderr)
            return False
        run = subprocess.run([str(exe)], input=payload, capture_output=True)
        if run.returncode != 0:
            print(f"[cnn-export] harness failed rc={run.returncode}", file=sys.stderr)
            return False
        lines = [ln.strip() for ln in run.stdout.decode().splitlines() if ln.strip()]
        if len(lines) != len(expected):
            print(f"[cnn-export] expected {len(expected)} outputs, got {len(lines)}",
                  file=sys.stderr)
            return False
        ok = True
        max_err = 0.0
        for i, (want, line) in enumerate(zip(expected, lines)):
            got = float(line)
            err = abs(got - want)
            max_err = max(max_err, err)
            if err > 0.08:
                ok = False
                print(f"[cnn-export] case {i}: c={got:.6f} ref={want:.6f} "
                      f"err={err:.2e}", file=sys.stderr)
        if ok:
            print(f"[cnn-export:{kind}] verified {len(expected)} cases "
                  f"against float reference (int8 max err {max_err:.3f} <= 0.08)")
        return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export an on-board CNN to firmware")
    ap.add_argument("--kind", choices=sorted(KINDS), default="flag",
                    help="which model to export (flag = white flag, weapon = weapon shapes, "
                         "charge = drone with payload/charge)")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--verify", dest="verify", action="store_true", default=True,
                    help="host-verify int8 C++ against the float reference (default)")
    ap.add_argument("--no-verify", dest="verify", action="store_false",
                    help="skip the host C++ verification")
    args = ap.parse_args(argv)

    model_spec = KINDS[args.kind]
    model_path = Path(args.model) if args.model else model_spec["model"]
    out_path = Path(args.out) if args.out else model_spec["out"]

    if not model_path.exists():
        print(f"[cnn-export] model not found: {model_path}", file=sys.stderr)
        return 2
    data = np.load(str(model_path))
    for key in WEIGHT_KEYS + NORM_KEYS + ("threshold",):
        if key not in data.files:
            print(f"[cnn-export] missing key '{key}' in {model_path}", file=sys.stderr)
            return 2
    w1 = np.asarray(data["w1"])
    w2 = np.asarray(data["w2"])
    if w1.shape != (CONV1_OUT, 1, 3, 3) or w2.shape != (CONV2_OUT, CONV1_OUT, 3, 3):
        print("[cnn-export] unexpected weight shapes", file=sys.stderr)
        return 2

    header = render_header(data, args.kind)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header, encoding="utf-8")
    print(f"[cnn-export:{args.kind}] wrote {out_path} "
          f"(threshold={float(np.asarray(data['threshold']).reshape(-1)[0]):.3f})")
    if args.verify:
        return 0 if verify(data, args.kind) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
