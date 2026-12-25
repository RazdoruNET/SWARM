#!/usr/bin/env python3
"""Record a 10,000-drone swarm formation and attack visualization."""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SWARM_CONFIG = _ROOT / "sim" / "models" / "swarm_mind.npz"
_OUT_DIR = _ROOT / "sim" / "recordings"


def _h264_writer(path: Path, width: int, height: int, fps: float):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE), "ffmpeg"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer: {path}")
    return writer, "cv2"


def _write_frame(writer, mode: str, frame: np.ndarray) -> None:
    frame = np.ascontiguousarray(frame, dtype=np.uint8)
    if mode == "ffmpeg":
        writer.stdin.write(frame.tobytes())
    else:
        writer.write(frame)


def _close_writer(writer, mode: str) -> None:
    if mode == "ffmpeg":
        writer.stdin.close()
        rc = writer.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc})")
    else:
        writer.release()


def _draw_label(frame: np.ndarray, text: str, org, color,
                scale: float = 0.55) -> None:
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 1, cv2.LINE_AA)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Record a 10,000-drone formation/attack video")
    ap.add_argument("--count", type=int, default=10000)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--duration", type=float, default=24.0)
    ap.add_argument("--out-dir", default=str(_OUT_DIR))
    ap.add_argument("--prefix", default="swarm_10k")
    args = ap.parse_args(argv)

    count = max(100, int(args.count))
    width, height = (int(v) for v in args.size.lower().split("x"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / f"{args.prefix}_formation_attack.mp4"
    sheet_path = out_dir / f"{args.prefix}_contact.png"

    side = max(1, int(round(math.sqrt(count))))
    cols = side
    rows = int(math.ceil(count / cols))
    row = np.arange(rows, dtype=np.float64)[:, None]
    col = np.arange(cols, dtype=np.float64)[None, :]
    xx = np.broadcast_to(col, (rows, cols)).reshape(-1)[:count]
    yy = np.broadcast_to(row, (rows, cols)).reshape(-1)[:count]
    gx = xx - (cols - 1) * 0.5
    gy = yy - (rows - 1) * 0.5

    sector_x = (xx.astype(np.int32) // 10).clip(0, cols // 10)
    sector_y = (yy.astype(np.int32) // 10).clip(0, rows // 10)
    sector = sector_y * 10 + sector_x
    sector %= 100
    palette = np.array([
        (80, 240, 255), (80, 255, 170), (255, 190, 80),
        (255, 120, 190), (170, 130, 255), (120, 220, 255),
    ], dtype=np.uint8)

    cfg_mothership = "LOADED" if _SWARM_CONFIG.exists() else "OFFLINE"
    print(f"[10k] drones={count} matrix={cols}x{rows} "
          f"sectors={len(np.unique(sector))} mothership={cfg_mothership}",
          flush=True)

    fps = max(1.0, float(args.fps))
    duration = max(1.0, float(args.duration))
    frames = int(round(duration * fps))
    writer, mode = _h264_writer(video_path, width, height, fps)
    thumbs = []

    try:
        for fi in range(frames):
            t = fi / fps
            phase = min(1.0, max(0.0, (t - 3.0) / 11.0))
            start_x = -0.5
            end_x = 0.13
            center_x = start_x + (end_x - start_x) * phase
            center_y = 0.08 * math.sin(2.0 * math.pi * t / 8.0)

            if t < 3.0:
                formation = "ASSEMBLY"
                attack = 0.0
            elif t < 14.0:
                formation = "V-FORMATION"
                attack = 0.15 * (t - 3.0) / 11.0
            else:
                formation = "ATTACK WAVE"
                attack = min(1.0, 0.15 + (t - 14.0) / 10.0)

            # Tight wedge: 10k positions remain in a stable grid while
            # sector rows move toward the target with a visible V offset.
            wedge = np.abs(gx) * 0.006
            yy_shift = gy * 0.006
            xx_shift = gx * (0.0062 - 0.0010 * phase)

            target_x = 0.82
            if attack > 0.0:
                nose = np.minimum(attack, 1.0)
                advance = nose * (target_x - center_x)
                xx_shift += advance * (0.55 + 0.45 * (1.0 - np.abs(gx) /
                                                      max(1.0, cols * 0.5)))
            else:
                advance = 0.0

            nx = xx_shift + center_x - wedge
            ny = yy_shift + center_y + (gx * gx) * 0.00008

            world_x = np.clip((nx + 0.62) / 1.24, 0.0, 1.0)
            world_y = np.clip((ny + 0.54) / 1.08, 0.0, 1.0)
            px = (world_x * (width - 160) + 80).astype(np.int32)
            py = (world_y * (height - 180) + 70).astype(np.int32)

            frame = np.full((height, width, 3), (10, 14, 18), dtype=np.uint8)
            cv2.rectangle(frame, (0, 0), (width, 130), (18, 24, 30), -1)
            cv2.line(frame, (width - 250, 170), (width - 250, height - 90),
                     (70, 80, 90), 2)
            cv2.circle(frame, (width - 250, height // 2),
                       18, (90, 90, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (width - 250, height // 2),
                       28, (150, 150, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, "TARGET", (width - 300, height // 2 - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 255), 1,
                        cv2.LINE_AA)

            # Sector trail lines make the swarm movement legible without
            # creating 10k labels or hiding individual drones.
            if t >= 3.0:
                for sy in range(0, rows, 10):
                    ids = np.where((yy.astype(np.int32) // 10) == sy)[0]
                    if ids.size:
                        n = min(ids.size, 100)
                        i = ids[::max(1, ids.size // n)]
                        pts = np.column_stack((px[i], py[i]))
                        cv2.polylines(frame, [pts], False, (35, 55, 65), 1,
                                      cv2.LINE_AA)

            for i in range(count):
                col_bgr = tuple(int(v) for v in palette[sector[i] % len(palette)])
                cv2.circle(frame, (int(px[i]), int(py[i])), 1, col_bgr, -1,
                           cv2.LINE_AA)

            alive = count
            _draw_label(frame, f"SWARM 10K  |  {formation}  |  t={t:05.1f}s",
                        (20, 42), (255, 255, 255), 0.68)
            _draw_label(frame,
                        f"drones={alive}/{count}  sectors={len(np.unique(sector))} "
                        f"leader=d00001  mothership={cfg_mothership}",
                        (20, 78), (180, 225, 255), 0.55)
            _draw_label(frame,
                        "formation=100x100  spacing=0.25m  mode=attack  "
                        "coordination=sector leader election",
                        (20, 112), (210, 210, 210), 0.48)

            if fi % max(1, int(round(fps))) == 0 and len(thumbs) < 12:
                thumbs.append((t, cv2.resize(frame, (320, 180))))

            _write_frame(writer, mode, frame)

        _close_writer(writer, mode)
    except Exception:
        try:
            _close_writer(writer, mode)
        except Exception:
            pass
        raise

    # Contact sheet of assembly, movement and attack phases.
    if thumbs:
        if len(thumbs) < 6:
            picks = thumbs
        else:
            picks = [thumbs[i] for i in
                     (0, len(thumbs) // 4, len(thumbs) // 2,
                      3 * len(thumbs) // 4, len(thumbs) - 1)]
        padded = list(picks)
        while len(padded) < 6:
            padded.append(padded[-1] if padded else (0.0, np.zeros(
                (180, 320, 3), dtype=np.uint8)))
        sheet = np.vstack([
            np.hstack([p[1] for p in padded[:3]]),
            np.hstack([p[1] for p in padded[3:6]])
        ])
        cv2.imwrite(str(sheet_path), sheet)

    print(f"[10k] wrote {video_path}  {frames} frames "
          f"{width}x{height}@{fps:.0f}")
    print(f"[10k] contact sheet {sheet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
