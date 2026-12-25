#!/usr/bin/env python3
"""CanMV K230 host for the high-end fiber payload profile."""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "shared"))
sys.path.insert(0, os.path.join(ROOT, "sim"))

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import serial
except ImportError:
    serial = None

from fiber_payload import BUDGET_PROFILE, HIGH_END_PROFILE, FiberObservation, FiberPayloadTracker


def _serial_port(path: str, baud: int):
    if serial is None:
        return None
    return serial.Serial(path, baud, timeout=0.05)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="K230/OV9281/InGaAs fiber payload")
    ap.add_argument("--camera", default="/dev/video0")
    ap.add_argument("--serial", default="/dev/ttyS0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--duration", type=float, default=10.0)
    args = ap.parse_args(argv)

    tracker = FiberPayloadTracker(HIGH_END_PROFILE)
    tracker.pair()
    port = _serial_port(args.serial, args.baud)

    if cv2 is None:
        print("[fiber-k230] cv2 unavailable")
        return 2
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[fiber-k230] camera unavailable: {args.camera}")
        return 2

    start = time.time()
    print("[fiber-k230] K230 profile active; OV9281/InGaAs fusion")
    while time.time() - start < args.duration:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
        ys, xs = np.where(mask > 0)
        line_px = float(xs.mean()) if xs.size else None
        ir_power_db = -45.0 if xs.size else -90.0
        obs = FiberObservation(
            line_px=line_px,
            line_angle_deg=0.0,
            ir_power_db=ir_power_db,
            tension_n=1.0,
            timestamp_s=time.time(),
        )
        track = tracker.update([obs])
        if track.valid:
            print(f"[fiber-k230] LOCK offset_cm={track.offset_cm:.1f} "
                  f"conf={track.confidence:.2f} clamp={track.clamp_allowed}")
        else:
            print("[fiber-k230] SEARCH")

        if port is not None:
            port.write(f"{track.valid},{track.confidence:.3f},"
                       f"{track.offset_cm:.1f}\n".encode("ascii"))
        time.sleep(0.05)

    cap.release()
    if port is not None:
        port.close()
    print("[fiber-k230] stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
