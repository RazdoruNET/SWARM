#!/usr/bin/env python3
"""Reproducible SWARM latency benchmark harness (TD-7).

Measures the deployable latency claims using existing server/agent interfaces
and logs, without requiring hardware for the default self-test modes:

  video       sample ``drones[].video_latency_ms`` from a running server
              ``GET /api/state`` and check the 60 ms p95 threshold;
  control     control/telemetry roundtrip RTT + jitter over real UDP loopback
              (SWARM ControlPacket/HMAC -> TelemetryPacket) or deterministic
              dry-run self-test;
  espnow_hop  per-hop ESP-NOW latency from serial log timestamps or a
              deterministic 3-hop relay simulation, check <3 ms per hop;
  rs485       RS-485 echo/turnaround latency + error rate over an explicitly
              supplied serial port, or a deterministic dry-run model; 300 m is
              a field acceptance test with termination/repeater checks.

Every mode prints a human table and can write JSON/CSV reports via
``--json [PATH]`` / ``--csv [PATH]``.  Exit codes: 0 = pass, 1 = threshold
failure, 2 = data/IO error (e.g. no samples, timeout, missing pyserial).

Usage:
    .venv/bin/python tools/bench_latency.py video --url http://127.0.0.1:8080
    .venv/bin/python tools/bench_latency.py control --mode dry-run --json out.json
    .venv/bin/python tools/bench_latency.py control --mode loopback --csv out.csv
    .venv/bin/python tools/bench_latency.py espnow_hop --simulate
    .venv/bin/python tools/bench_latency.py espnow_hop --log espnow_serial.log
    .venv/bin/python tools/bench_latency.py rs485 --dry-run --field-length-m 300

Requires Python 3 standard library only; ``pyserial`` is optional and imported
only in explicitly requested live serial modes (``espnow_hop --live --port``,
``rs485 --port``).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
import socket
import statistics
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA = "swarm.bench_latency.v1"

# Acceptance thresholds from docs/SITE_COVERAGE_MATRIX.md / README.md.
VIDEO_P95_THRESHOLD_MS = 60.0
ESPNOW_HOP_THRESHOLD_MS = 3.0
CONTROL_RTT_P95_THRESHOLD_MS = 60.0
CONTROL_JITTER_P95_THRESHOLD_MS = 15.0
CONTROL_MAX_LOSS_RATE = 0.01
RS485_TURNAROUND_P95_THRESHOLD_MS = 5.0
RS485_MAX_ERROR_RATE = 0.001
RS485_FIELD_LENGTH_M = 300.0
RS485_FRAME_BYTES = 43  # AA 55 | type | len(2) | MagUnified 36 B | CRC16(2)

CSV_FIELDS = [
    "schema", "mode", "scope", "count", "min_ms", "median_ms", "mean_ms",
    "p95_ms", "max_ms", "stdev_ms", "threshold_ms", "error_rate",
    "max_error_rate", "passed", "note",
]

_SHARED = Path(__file__).resolve().parent.parent / "shared"

_CAVEATS = {
    "video": [
        "video_latency_ms is the server capture->display estimate from the CAM "
        "millisecond stamp (server/main.py FrameProcessor._track_latency); it "
        "excludes operator-side display refresh and network beyond the server.",
        "A state poll without drones[].video_latency_ms counts as no data; the "
        "run fails (exit 2) if no samples are collected after all polls.",
    ],
    "control": [
        "loopback measures host UDP + protocol serialization on 127.0.0.1 only, "
        "not Wi-Fi/ESP-NOW; dry-run is a deterministic synthetic self-test.",
        "For a live LAN/SITL run include the drone/radio path in the measured "
        "loop; this harness never opens hardware sockets unless requested.",
    ],
    "espnow_hop": [
        "Synthetic mode validates the statistics/threshold harness, not the radio.",
        "Live serial timing depends on the timestamp source: millis() has 1 ms "
        "resolution (too coarse for a <3 ms/hop claim) and USB-serial buffering "
        "adds jitter; use micros()/external logic-analyzer timestamps.",
        "Canonical log lines use key=value pairs: msg=<id> hop=<0..N> "
        "ts_us=<us> (hop 0 is the origin TX timestamp).",
    ],
    "rs485": [
        "300 m is a physical field acceptance test; dry-run/CI cannot prove it.",
        "Field link requires twisted pair A/B + GND, 120 Ohm termination at both "
        "ends, fail-safe bias, TVS/common-mode protection and a repeater if the "
        "300 m link shows errors or marginal signal.",
    ],
}


class BenchmarkError(RuntimeError):
    """Data/IO problem that prevents the benchmark from producing samples."""


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def percentile(sorted_values: Sequence[float], pct: float) -> Optional[float]:
    """Nearest-rank percentile (deterministic, no interpolation)."""
    if not sorted_values:
        return None
    n = len(sorted_values)
    rank = max(1, min(n, int(math.ceil((pct / 100.0) * n))))
    return float(sorted_values[rank - 1])


def summarize(samples: Sequence[float]) -> Dict[str, Any]:
    """Return count/min/median/mean/p95/max/pstdev for a sample list."""
    values = [float(v) for v in samples]
    if not values:
        return {
            "count": 0, "min_ms": None, "median_ms": None, "mean_ms": None,
            "p95_ms": None, "max_ms": None, "stdev_ms": None,
        }
    ordered = sorted(values)
    return {
        "count": len(values),
        "min_ms": ordered[0],
        "median_ms": float(statistics.median(ordered)),
        "mean_ms": float(statistics.fmean(ordered)),
        "p95_ms": percentile(ordered, 95.0),
        "max_ms": ordered[-1],
        "stdev_ms": float(statistics.pstdev(ordered)),
    }


def jitter_summary(samples: Sequence[float]) -> Dict[str, Any]:
    """Jitter = absolute successive differences of RTT samples."""
    diffs = [abs(float(samples[i]) - float(samples[i - 1]))
             for i in range(1, len(samples))]
    return summarize(diffs)


def _empty_stats() -> Dict[str, Any]:
    return summarize([])


def _make_result(mode: str, passed: bool, failures: List[str],
                 threshold: Dict[str, Any], stats: Dict[str, Any],
                 details: Dict[str, Any], params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "schema": SCHEMA,
        "mode": mode,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "passed": bool(passed),
        "failures": list(failures),
        "threshold": dict(threshold),
        "params": dict(params or {}),
        "stats": stats,
        "details": details,
        "caveats": list(_CAVEATS.get(mode, [])),
    }


def error_result(mode: str, message: str) -> Dict[str, Any]:
    result = _make_result(
        mode, False, [message],
        {"metric": "none", "limit": None, "comparison": "none"},
        _empty_stats(),
        {"error": message},
        {"error": message},
    )
    result["error"] = message
    return result


# ---------------------------------------------------------------------------
# video: /api/state video_latency_ms sampling
# ---------------------------------------------------------------------------

def state_url(base_url: str) -> str:
    parsed = urllib.parse.urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if not path.endswith("/api/state"):
        path = (path + "/api/state") if path else "/api/state"
    return urllib.parse.urlunsplit(
        (parsed.scheme or "http", parsed.netloc, path, parsed.query, ""))


def fetch_state(url: str, timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(
        url, headers={"Accept": "application/json",
                      "User-Agent": "swarm-bench-latency/1"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("state response is not a JSON object")
    return data


def run_video(url: str = "http://127.0.0.1:8080", samples: int = 20,
              interval: float = 0.1, timeout: float = 2.0,
              threshold: float = VIDEO_P95_THRESHOLD_MS,
              min_samples: int = 1,
              fetch_fn: Optional[Callable[[str, float], Dict[str, Any]]] = None,
              sleep_fn: Callable[[float], None] = time.sleep) -> Dict[str, Any]:
    if samples <= 0:
        raise BenchmarkError("video: --samples must be > 0")
    endpoint = state_url(url)
    fetcher = fetch_fn or fetch_state
    latency_samples: List[float] = []
    api_rtts: List[float] = []
    by_drone: Dict[str, List[float]] = defaultdict(list)
    drones_seen = set()
    polls_ok = 0
    http_errors = 0
    active_frame_polls = 0
    error_messages: List[str] = []

    for index in range(samples):
        t0 = time.perf_counter()
        try:
            state = fetcher(endpoint, timeout)
        except Exception as exc:  # connection refused, timeout, bad JSON
            http_errors += 1
            if len(error_messages) < 5:
                error_messages.append(f"{type(exc).__name__}: {exc}")
        else:
            api_rtts.append((time.perf_counter() - t0) * 1000.0)
            polls_ok += 1
            poll_samples = 0
            any_frame = False
            drones = state.get("drones")
            if isinstance(drones, list):
                for drone in drones:
                    if not isinstance(drone, dict):
                        continue
                    did = str(drone.get("drone_id", "?"))
                    drones_seen.add(did)
                    if drone.get("has_frame"):
                        any_frame = True
                    lat = drone.get("video_latency_ms")
                    if isinstance(lat, (int, float)) and not isinstance(lat, bool):
                        value = float(lat)
                        latency_samples.append(value)
                        by_drone[did].append(value)
                        poll_samples += 1
            if poll_samples == 0:
                top = state.get("video_latency_ms")
                if isinstance(top, (int, float)) and not isinstance(top, bool):
                    value = float(top)
                    latency_samples.append(value)
                    by_drone["state"].append(value)
                    poll_samples += 1
            if any_frame:
                active_frame_polls += 1
        if interval > 0.0 and index + 1 < samples:
            sleep_fn(interval)

    if not latency_samples:
        detail = "; ".join(error_messages) or "no video_latency_ms values in /api/state"
        raise BenchmarkError(
            f"video: no latency samples from {endpoint} after {samples} poll(s) "
            f"({http_errors} HTTP error(s)); {detail}")

    stats = summarize(latency_samples)
    failures: List[str] = []
    if stats["count"] < max(1, int(min_samples)):
        failures.append(
            f"video samples {stats['count']} < min_samples {max(1, int(min_samples))}")
    if stats["p95_ms"] > threshold:
        failures.append(
            f"video p95 {stats['p95_ms']:.3f} ms > {threshold:.3f} ms")
    threshold_info = {
        "metric": "p95_ms",
        "limit": float(threshold),
        "comparison": "<=",
        "min_samples": max(1, int(min_samples)),
    }
    details = {
        "url": endpoint,
        "polls": samples,
        "polls_ok": polls_ok,
        "http_errors": http_errors,
        "errors": error_messages,
        "drones_seen": sorted(drones_seen),
        "active_frame_polls": active_frame_polls,
        "samples": stats["count"],
        "api_rtt": summarize(api_rtts),
        "by_drone": {did: summarize(vals) for did, vals in sorted(by_drone.items())},
    }
    params = {"url": endpoint, "samples": samples, "interval": interval,
              "timeout": timeout, "threshold": threshold,
              "min_samples": min_samples}
    return _make_result("video", not failures, failures, threshold_info,
                        stats, details, params)


# ---------------------------------------------------------------------------
# control/telemetry roundtrip (UDP loopback or deterministic dry-run)
# ---------------------------------------------------------------------------

_PROTOCOL_MODULE = None
_PROTOCOL_LOADED = False


def _load_protocol():
    global _PROTOCOL_MODULE, _PROTOCOL_LOADED
    if not _PROTOCOL_LOADED:
        _PROTOCOL_LOADED = True
        try:
            if str(_SHARED) not in sys.path:
                sys.path.insert(0, str(_SHARED))
            import protocol as proto  # type: ignore
            _PROTOCOL_MODULE = proto
        except Exception:
            _PROTOCOL_MODULE = None
    return _PROTOCOL_MODULE


def _auth_key(proto) -> bytes:
    raw = os.environ.get("SWARM_AUTH_KEY")
    if raw:
        return raw.encode("utf-8")
    return bytes(getattr(proto, "DEFAULT_AUTH_KEY", b""))


def _control_request(proto, key: bytes, seq: int, drone_id: int) -> bytes:
    if proto is not None:
        pkt = proto.ControlPacket(
            drone_id=int(drone_id),
            flags=proto.CTRL_FLAG_ARM,
            seq=int(seq) & 0xFFFF,
            timestamp_ms=int(time.monotonic() * 1000.0) & 0xFFFFFFFF,
        )
        body = pkt.pack()
        return body + proto.compute_auth_tag(key, body)
    return struct.pack("<III", 0x53574301, int(seq), int(drone_id))


def _control_reply(proto, key: bytes, data: bytes) -> Optional[bytes]:
    if proto is None:
        return data
    body_len = proto.CONTROL_STRUCT.size
    if len(data) != body_len + proto.SWARM_AUTH_TAG_LEN:
        return None
    body, tag = data[:body_len], data[body_len:]
    if not proto.verify_auth_tag(key, body, tag):
        return None
    try:
        ctrl = proto.ControlPacket.unpack(body)
    except Exception:
        return None
    if not ctrl.valid():
        return None
    did = ctrl.drone_id
    if did == 0xFF:
        did = 1
    telem = proto.TelemetryPacket(
        drone_id=did,
        seq=ctrl.seq,
        battery_mv=16000,
        timestamp_us=int(time.monotonic() * 1e6) & 0xFFFFFFFF,
    )
    return telem.pack()


def run_control_dry_run(samples: int = 200, base_ms: float = 2.0,
                        jitter_ms: float = 0.5, seed: int = 1,
                        threshold: float = CONTROL_RTT_P95_THRESHOLD_MS,
                        jitter_threshold: float = CONTROL_JITTER_P95_THRESHOLD_MS,
                        max_loss_rate: float = CONTROL_MAX_LOSS_RATE) -> Dict[str, Any]:
    if samples <= 0:
        raise BenchmarkError("control: --samples must be > 0")
    rng = random.Random(int(seed))
    rtts = [max(0.05, float(base_ms) + rng.uniform(-abs(jitter_ms), abs(jitter_ms)))
            for _ in range(samples)]
    details = {
        "mode": "dry-run",
        "synthetic": True,
        "base_ms": float(base_ms),
        "jitter_ms": float(jitter_ms),
        "seed": int(seed),
        "protocol": "synthetic",
        "losses": 0,
        "total": samples,
    }
    return _analyze_control(rtts, losses=0, total=samples,
                            threshold=threshold,
                            jitter_threshold=jitter_threshold,
                            max_loss_rate=max_loss_rate,
                            details=details,
                            params={"mode": "dry-run", "samples": samples,
                                    "base_ms": base_ms, "jitter_ms": jitter_ms,
                                    "seed": seed, "threshold": threshold,
                                    "jitter_threshold": jitter_threshold,
                                    "max_loss_rate": max_loss_rate})


def run_control_loopback(samples: int = 100, interval: float = 0.0,
                         timeout: float = 0.5, drone_id: int = 1,
                         threshold: float = CONTROL_RTT_P95_THRESHOLD_MS,
                         jitter_threshold: float = CONTROL_JITTER_P95_THRESHOLD_MS,
                         max_loss_rate: float = CONTROL_MAX_LOSS_RATE) -> Dict[str, Any]:
    if samples <= 0:
        raise BenchmarkError("control: --samples must be > 0")
    proto = _load_protocol()
    key = _auth_key(proto) if proto is not None else b""

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server_sock.bind(("127.0.0.1", 0))
    server_sock.settimeout(0.05)
    port = int(server_sock.getsockname()[1])
    stop_event = threading.Event()

    def serve() -> None:
        while not stop_event.is_set():
            try:
                data, addr = server_sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            reply = _control_reply(proto, key, data)
            if reply is not None:
                try:
                    server_sock.sendto(reply, addr)
                except OSError:
                    break

    thread = threading.Thread(target=serve, name="bench-udp-echo", daemon=True)
    thread.start()
    client_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client_sock.bind(("127.0.0.1", 0))
    client_sock.settimeout(timeout)
    target = ("127.0.0.1", port)
    rtts: List[float] = []
    losses = 0
    try:
        for index in range(samples):
            seq = index & 0xFFFF
            request = _control_request(proto, key, seq, drone_id)
            t0 = time.perf_counter_ns()
            try:
                client_sock.sendto(request, target)
                reply, _addr = client_sock.recvfrom(2048)
                elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
            except (socket.timeout, TimeoutError, OSError):
                losses += 1
                continue
            valid = True
            if proto is not None:
                try:
                    telem = proto.TelemetryPacket.unpack(reply)
                    valid = bool(telem.valid() and telem.seq == seq)
                except Exception:
                    valid = False
            if not valid:
                losses += 1
                continue
            rtts.append(elapsed_ms)
            if interval > 0.0 and index + 1 < samples:
                time.sleep(interval)
    finally:
        stop_event.set()
        try:
            client_sock.close()
        except OSError:
            pass
        try:
            server_sock.close()
        except OSError:
            pass
        thread.join(timeout=1.0)

    if not rtts:
        raise BenchmarkError(
            f"control: no loopback replies on 127.0.0.1:{port} "
            f"({losses}/{samples} lost/timeouts)")

    details = {
        "mode": "loopback",
        "synthetic": False,
        "endpoint": f"127.0.0.1:{port}",
        "protocol": ("swarm.ControlPacket+HMAC/TelemetryPacket"
                     if proto is not None else "raw-datagram-echo"),
        "losses": losses,
        "total": samples,
    }
    return _analyze_control(rtts, losses=losses, total=samples,
                            threshold=threshold,
                            jitter_threshold=jitter_threshold,
                            max_loss_rate=max_loss_rate,
                            details=details,
                            params={"mode": "loopback", "samples": samples,
                                    "interval": interval, "timeout": timeout,
                                    "drone_id": drone_id, "threshold": threshold,
                                    "jitter_threshold": jitter_threshold,
                                    "max_loss_rate": max_loss_rate})


def _analyze_control(rtts: Sequence[float], losses: int, total: int,
                     threshold: float, jitter_threshold: float,
                     max_loss_rate: float, details: Dict[str, Any],
                     params: Dict[str, Any]) -> Dict[str, Any]:
    stats = summarize(rtts)
    jitter = jitter_summary(rtts)
    loss_rate = (float(losses) / float(total)) if total > 0 else 1.0
    failures: List[str] = []
    if stats["count"] > 0:
        if stats["p95_ms"] > threshold:
            failures.append(
                f"control roundtrip p95 {stats['p95_ms']:.3f} ms > {threshold:.3f} ms")
        if jitter["count"] > 0 and jitter["p95_ms"] > jitter_threshold:
            failures.append(
                f"control jitter p95 {jitter['p95_ms']:.3f} ms > "
                f"{jitter_threshold:.3f} ms")
    if loss_rate > max_loss_rate:
        failures.append(
            f"control loss rate {loss_rate:.4f} > {max_loss_rate:.4f} "
            f"({losses}/{total})")
    details = dict(details)
    details.update({
        "jitter": jitter,
        "loss_rate": loss_rate,
        "max_loss_rate": float(max_loss_rate),
        "rtt_samples": stats["count"],
    })
    threshold_info = {
        "metric": "p95_ms",
        "limit": float(threshold),
        "comparison": "<=",
        "jitter_p95_ms": float(jitter_threshold),
        "max_loss_rate": float(max_loss_rate),
    }
    return _make_result("control", not failures, failures, threshold_info,
                        stats, details, params)


# ---------------------------------------------------------------------------
# espnow_hop: serial log parser + deterministic 3-hop simulation
# ---------------------------------------------------------------------------

_HOP_TOKEN_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(-?\d+(?:\.\d+)?)")


def parse_hop_log(lines: Iterable[str], default_unit: str = "ms"
                  ) -> Tuple[Dict[int, List[float]], Dict[str, int]]:
    """Parse canonical ESP-NOW hop timestamp lines into per-hop latencies.

    Each line carries ``msg``/``msg_id``, ``hop`` (0 = origin TX, k = receive
    at relay k) and a timestamp key (``ts_us``, ``ts_ms``, ``ts_s`` or bare
    ``ts``/``t`` interpreted with ``default_unit``).  Optional ``origin``
    separates messages with the same id from different senders.
    """
    groups: Dict[Tuple[str, int], List[Tuple[int, float]]] = defaultdict(list)
    meta = {"lines": 0, "parsed_lines": 0, "skipped_lines": 0,
            "invalid_deltas": 0}
    for line in lines:
        meta["lines"] += 1
        text = str(line).strip()
        if not text:
            meta["skipped_lines"] += 1
            continue
        tokens = {m.group(1).lower(): float(m.group(2))
                  for m in _HOP_TOKEN_RE.finditer(text)}
        msg_val = None
        for key in ("msg", "msg_id", "msgid", "id"):
            if key in tokens:
                msg_val = int(round(tokens[key]))
                break
        hop_val = None
        for key in ("hop", "hops", "hop_id"):
            if key in tokens:
                hop_val = int(round(tokens[key]))
                break
        ts_ms = None
        for key in ("ts_us", "timestamp_us", "t_us", "us"):
            if key in tokens:
                ts_ms = tokens[key] / 1000.0
                break
        if ts_ms is None:
            for key in ("ts_s", "timestamp_s", "t_s"):
                if key in tokens:
                    ts_ms = tokens[key] * 1000.0
                    break
        if ts_ms is None:
            for key in ("ts_ms", "timestamp_ms", "t_ms", "ms"):
                if key in tokens:
                    ts_ms = tokens[key]
                    break
        if ts_ms is None:
            for key in ("ts", "t", "timestamp", "time"):
                if key in tokens:
                    value = tokens[key]
                    if default_unit == "us":
                        ts_ms = value / 1000.0
                    elif default_unit == "s":
                        ts_ms = value * 1000.0
                    else:
                        ts_ms = value
                    break
        if msg_val is None or hop_val is None or ts_ms is None:
            meta["skipped_lines"] += 1
            continue
        origin = ""
        for key in ("origin", "origin_id", "src", "src_id"):
            if key in tokens:
                origin = str(int(round(tokens[key])))
                break
        groups[(origin, msg_val)].append((hop_val, ts_ms))
        meta["parsed_lines"] += 1

    samples: Dict[int, List[float]] = defaultdict(list)
    for entries in groups.values():
        by_hop: Dict[int, float] = {}
        for hop, ts_ms in entries:
            by_hop[hop] = ts_ms
        for hop in sorted(by_hop):
            if hop <= 0:
                continue
            prev = hop - 1
            if prev not in by_hop:
                continue
            delta = by_hop[hop] - by_hop[prev]
            if delta < 0.0:
                meta["invalid_deltas"] += 1
                continue
            samples[hop].append(delta)
    return {hop: list(vals) for hop, vals in sorted(samples.items())}, meta


def synthesize_hop_samples(messages: int = 40, hops: int = 3,
                           base_ms: float = 1.4, jitter_ms: float = 0.35,
                           seed: int = 7) -> Dict[int, List[float]]:
    if messages <= 0 or hops <= 0:
        raise BenchmarkError("espnow_hop: --messages and --hops must be > 0")
    rng = random.Random(int(seed))
    samples: Dict[int, List[float]] = {hop: [] for hop in range(1, hops + 1)}
    for _ in range(messages):
        for hop in range(1, hops + 1):
            value = float(base_ms) + rng.uniform(-abs(jitter_ms), abs(jitter_ms))
            samples[hop].append(max(0.05, value))
    return samples


def analyze_espnow(samples_by_hop: Dict[int, Sequence[float]],
                   threshold: float = ESPNOW_HOP_THRESHOLD_MS,
                   source: str = "synthetic",
                   extra: Optional[Dict[str, Any]] = None
                   ) -> Dict[str, Any]:
    cleaned = {int(h): [float(v) for v in vals]
               for h, vals in samples_by_hop.items() if len(vals) > 0}
    if not cleaned:
        raise BenchmarkError(
            "espnow_hop: no per-hop latency samples "
            "(expected lines with msg=<id> hop=<0..N> ts_us=<us>)")
    max_hop = max(cleaned)
    all_values: List[float] = []
    failures: List[str] = []
    hop_entries: List[Dict[str, Any]] = []
    for hop in range(1, max_hop + 1):
        vals = cleaned.get(hop, [])
        if not vals:
            failures.append(f"missing samples for hop {hop}")
            continue
        stats = summarize(vals)
        hop_passed = stats["max_ms"] < threshold
        if not hop_passed:
            failures.append(
                f"hop {hop} max {stats['max_ms']:.3f} ms >= {threshold:.3f} ms")
        hop_entries.append({"hop": hop, "stats": stats, "passed": hop_passed})
        all_values.extend(vals)
    overall = summarize(all_values)
    threshold_info = {
        "metric": "max_ms",
        "limit": float(threshold),
        "comparison": "<",
        "per_hop": True,
    }
    details: Dict[str, Any] = dict(extra or {})
    details.update({
        "source": source,
        "hops": hop_entries,
        "hop_count": max_hop,
        "samples_per_hop": {str(hop): len(vals)
                            for hop, vals in sorted(cleaned.items())},
    })
    params = dict(extra or {})
    params["source"] = source
    params["threshold"] = threshold
    return _make_result("espnow_hop", not failures, failures,
                        threshold_info, overall, details, params)


def run_espnow_simulate(messages: int = 40, hops: int = 3,
                        base_ms: float = 1.4, jitter_ms: float = 0.35,
                        seed: int = 7,
                        threshold: float = ESPNOW_HOP_THRESHOLD_MS) -> Dict[str, Any]:
    samples = synthesize_hop_samples(messages=messages, hops=hops,
                                     base_ms=base_ms, jitter_ms=jitter_ms,
                                     seed=seed)
    return analyze_espnow(samples, threshold=threshold, source="synthetic",
                          extra={"messages": messages, "hops": hops,
                                 "base_ms": base_ms, "jitter_ms": jitter_ms,
                                 "seed": seed})


def read_log_lines(path: str) -> List[str]:
    if path == "-":
        return sys.stdin.read().splitlines()
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise BenchmarkError(f"cannot read log file {path}: {exc}") from exc


def run_espnow_log(lines: Iterable[str], threshold: float = ESPNOW_HOP_THRESHOLD_MS,
                   default_unit: str = "ms", source: str = "log") -> Dict[str, Any]:
    samples, meta = parse_hop_log(lines, default_unit=default_unit)
    return analyze_espnow(samples, threshold=threshold, source=source,
                          extra={"parse": meta})


def run_espnow_live(port: str, baud: int = 115200, duration: float = 5.0,
                    threshold: float = ESPNOW_HOP_THRESHOLD_MS,
                    default_unit: str = "ms") -> Dict[str, Any]:
    try:
        import serial  # type: ignore
    except ImportError as exc:
        raise BenchmarkError(
            "espnow_hop live mode requires pyserial "
            "(pip install pyserial)") from exc
    if duration <= 0:
        raise BenchmarkError("espnow_hop: --duration must be > 0")
    try:
        ser = serial.Serial(port, int(baud), timeout=0.2)
    except Exception as exc:
        raise BenchmarkError(f"cannot open serial port {port}: {exc}") from exc
    lines: List[str] = []
    deadline = time.monotonic() + float(duration)
    try:
        while time.monotonic() < deadline:
            raw = ser.readline()
            if not raw:
                continue
            lines.append(raw.decode("utf-8", errors="replace"))
    finally:
        try:
            ser.close()
        except Exception:
            pass
    if not lines:
        raise BenchmarkError(f"espnow_hop: no serial data from {port}")
    return run_espnow_log(lines, threshold=threshold, default_unit=default_unit,
                          source=f"serial:{port}")


# ---------------------------------------------------------------------------
# rs485: serial echo/turnaround or deterministic dry-run
# ---------------------------------------------------------------------------

_CRC16_TABLE: Optional[List[int]] = None


def _crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    global _CRC16_TABLE
    if _CRC16_TABLE is None:
        table = []
        for i in range(256):
            value = i << 8
            for _ in range(8):
                value = (((value << 1) ^ 0x1021) & 0xFFFF
                         if value & 0x8000 else (value << 1) & 0xFFFF)
            table.append(value)
        _CRC16_TABLE = table
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC16_TABLE[((crc >> 8) ^ byte) & 0xFF]
    return crc & 0xFFFF


def build_uart_frame(payload: bytes, uart_type: int = 0x09) -> bytes:
    """Build ``AA 55 | type | len(2 LE) | payload | CRC16(2 LE)``."""
    if len(payload) > 128:
        raise ValueError("UART payload too large")
    header = b"\xAA\x55" + bytes([int(uart_type) & 0xFF]) + struct.pack(
        "<H", len(payload))
    body = header + bytes(payload)
    return body + struct.pack("<H", _crc16_ccitt(body))


def _rs485_test_frame() -> bytes:
    payload = bytes((i * 7 + 3) & 0xFF for i in range(36))  # MagUnifiedPacket size
    return build_uart_frame(payload, 0x09)


def _field_acceptance(length_m: float, verified: bool) -> Dict[str, Any]:
    return {
        "target_length_m": RS485_FIELD_LENGTH_M,
        "tested_length_m": float(length_m),
        "field_verified": bool(verified),
        "required": float(length_m) >= RS485_FIELD_LENGTH_M,
        "checks": [
            "twisted pair A/B + GND; 120 Ohm termination at both ends",
            "fail-safe bias at main post: 560 Ohm A->3.3V, 560 Ohm B->GND",
            "SP3485/MAX3485 (3.3V) or isolated ADM2582E/ADM2483 transceivers",
            "TVS SM712 + common-mode choke at the connector",
            "if 300 m link shows errors or marginal signal: install RS-485 "
            "repeater at midpoint and validate 150 m segments",
            "capture >=1000 frames at 300 m: error rate <=0.1% and turnaround "
            "p95 <=5 ms",
        ],
    }


def _analyze_rs485(latencies: Sequence[float], errors: int, total: int,
                   baud: int, frame_bytes: int, mode: str,
                   threshold: float, max_error_rate: float,
                   field_length_m: float, field_verified: bool,
                   details_extra: Optional[Dict[str, Any]] = None,
                   params_extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    stats = summarize(latencies)
    successes = int(stats["count"])
    error_rate = (float(errors) / float(total)) if total > 0 else 1.0
    failures: List[str] = []
    if successes == 0:
        failures.append("no successful RS-485 echo samples")
    elif stats["p95_ms"] > threshold:
        failures.append(
            f"rs485 turnaround p95 {stats['p95_ms']:.3f} ms > {threshold:.3f} ms")
    if error_rate > max_error_rate:
        failures.append(
            f"rs485 error rate {error_rate:.4f} > {max_error_rate:.4f} "
            f"({errors}/{total})")
    if (field_length_m >= RS485_FIELD_LENGTH_M and not field_verified):
        failures.append(
            "300 m field acceptance not verified: complete the physical link "
            "checks and pass --field-verified only after the field test")
    wire_ms = (frame_bytes * 10.0 / float(baud) * 1000.0) if baud > 0 else None
    details = {
        "mode": mode,
        "baud": int(baud),
        "frame_bytes": int(frame_bytes),
        "wire_ms_per_frame": wire_ms,
        "samples": int(total),
        "successes": successes,
        "errors": int(errors),
        "error_rate": error_rate,
        "max_error_rate": float(max_error_rate),
        "field_acceptance": _field_acceptance(field_length_m, field_verified),
    }
    if details_extra:
        details.update(details_extra)
    threshold_info = {
        "metric": "p95_ms",
        "limit": float(threshold),
        "comparison": "<=",
        "max_error_rate": float(max_error_rate),
    }
    params = {
        "mode": mode, "samples": int(total), "baud": int(baud),
        "threshold": threshold, "max_error_rate": max_error_rate,
        "field_length_m": field_length_m, "field_verified": field_verified,
    }
    if params_extra:
        params.update(params_extra)
    return _make_result("rs485", not failures, failures, threshold_info,
                        stats, details, params)


def run_rs485_dry_run(samples: int = 100, threshold: float = RS485_TURNAROUND_P95_THRESHOLD_MS,
                      max_error_rate: float = RS485_MAX_ERROR_RATE,
                      baud: int = 921600, seed: int = 3,
                      jitter_ms: float = 0.15, sim_errors: int = 0,
                      field_length_m: float = 0.0,
                      field_verified: bool = False) -> Dict[str, Any]:
    if samples <= 0:
        raise BenchmarkError("rs485: --samples must be > 0")
    frame_bytes = RS485_FRAME_BYTES
    wire_ms = frame_bytes * 10.0 / float(baud) * 1000.0 if baud > 0 else 0.0
    base_ms = 2.0 * wire_ms + 0.2  # echo: request TX + response RX + DE overhead
    rng = random.Random(int(seed))
    errors = max(0, min(int(samples), int(sim_errors)))
    successes = samples - errors
    latencies = [
        max(0.01, base_ms + rng.uniform(-abs(jitter_ms), abs(jitter_ms)))
        for _ in range(successes)
    ]
    return _analyze_rs485(
        latencies, errors=errors, total=samples, baud=baud,
        frame_bytes=frame_bytes, mode="dry-run", threshold=threshold,
        max_error_rate=max_error_rate, field_length_m=field_length_m,
        field_verified=field_verified,
        details_extra={"synthetic": True, "seed": int(seed),
                       "jitter_ms": float(jitter_ms),
                       "model": "2*wire_time + DE overhead + uniform jitter"},
        params_extra={"seed": int(seed), "sim_errors": errors,
                      "jitter_ms": jitter_ms},
    )


def run_rs485_live(port: str, baud: int = 921600, samples: int = 100,
                   timeout: float = 0.2,
                   threshold: float = RS485_TURNAROUND_P95_THRESHOLD_MS,
                   max_error_rate: float = RS485_MAX_ERROR_RATE,
                   field_length_m: float = 0.0,
                   field_verified: bool = False,
                   interval: float = 0.0) -> Dict[str, Any]:
    if samples <= 0:
        raise BenchmarkError("rs485: --samples must be > 0")
    try:
        import serial  # type: ignore
    except ImportError as exc:
        raise BenchmarkError(
            "rs485 live mode requires pyserial (pip install pyserial)") from exc
    frame = _rs485_test_frame()
    try:
        ser = serial.Serial(port, int(baud), timeout=float(timeout))
    except Exception as exc:
        raise BenchmarkError(f"cannot open serial port {port}: {exc}") from exc
    latencies: List[float] = []
    errors = 0
    try:
        for index in range(samples):
            try:
                ser.reset_input_buffer()
                t0 = time.perf_counter()
                ser.write(frame)
                ser.flush()
                received = bytearray()
                deadline = time.perf_counter() + float(timeout)
                while len(received) < len(frame) and time.perf_counter() < deadline:
                    chunk = ser.read(len(frame) - len(received))
                    if chunk:
                        received.extend(chunk)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            except Exception:
                errors += 1
                continue
            if bytes(received) == frame:
                latencies.append(elapsed_ms)
            else:
                errors += 1
            if interval > 0.0 and index + 1 < samples:
                time.sleep(interval)
    finally:
        try:
            ser.close()
        except Exception:
            pass
    return _analyze_rs485(
        latencies, errors=errors, total=samples, baud=baud,
        frame_bytes=len(frame), mode="serial", threshold=threshold,
        max_error_rate=max_error_rate, field_length_m=field_length_m,
        field_verified=field_verified,
        details_extra={"synthetic": False, "port": port, "timeout": timeout},
        params_extra={"port": port, "timeout": timeout, "interval": interval},
    )


# ---------------------------------------------------------------------------
# Reports (human table, JSON, CSV)
# ---------------------------------------------------------------------------

def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def format_human(result: Dict[str, Any]) -> str:
    mode = str(result.get("mode", "?"))
    lines = [f"SWARM latency benchmark: {mode}"]
    if result.get("error"):
        lines.append(f"ERROR: {result['error']}")
        lines.append("status: FAIL")
        return "\n".join(lines)
    stats = result.get("stats") or _empty_stats()
    if mode == "espnow_hop":
        limit = result.get("threshold", {}).get("limit")
        lines.append(
            f"{'hop':<8}{'count':>7}{'min_ms':>10}{'median_ms':>11}"
            f"{'p95_ms':>10}{'max_ms':>10}{'limit_ms':>10}  status")
        for entry in result.get("details", {}).get("hops", []):
            st = entry["stats"]
            lines.append(
                f"{'hop' + str(entry['hop']):<8}{st['count']:>7}"
                f"{_fmt(st['min_ms']):>10}{_fmt(st['median_ms']):>11}"
                f"{_fmt(st['p95_ms']):>10}{_fmt(st['max_ms']):>10}"
                f"{_fmt(limit):>10}  {'PASS' if entry['passed'] else 'FAIL'}")
        lines.append(
            f"{'overall':<8}{stats['count']:>7}{_fmt(stats['min_ms']):>10}"
            f"{_fmt(stats['median_ms']):>11}{_fmt(stats['p95_ms']):>10}"
            f"{_fmt(stats['max_ms']):>10}{_fmt(limit):>10}  "
            f"{'PASS' if result.get('passed') else 'FAIL'}")
    else:
        threshold_limit = result.get("threshold", {}).get("limit")
        if mode == "rs485":
            row_passed = (stats.get("count", 0) > 0 and threshold_limit is not None
                          and stats.get("p95_ms") is not None
                          and stats["p95_ms"] <= threshold_limit)
        else:
            row_passed = bool(result.get("passed"))
        lines.append(
            f"{'metric':<22}{'count':>7}{'min_ms':>10}{'median_ms':>11}"
            f"{'p95_ms':>10}{'max_ms':>10}  status")
        lines.append(
            f"{'latency':<22}{stats['count']:>7}{_fmt(stats['min_ms']):>10}"
            f"{_fmt(stats['median_ms']):>11}{_fmt(stats['p95_ms']):>10}"
            f"{_fmt(stats['max_ms']):>10}  "
            f"{'PASS' if row_passed else 'FAIL'}")
        if mode == "control":
            js = result.get("details", {}).get("jitter", _empty_stats())
            lines.append(
                f"{'jitter(|delta|)':<22}{js['count']:>7}{_fmt(js['min_ms']):>10}"
                f"{_fmt(js['median_ms']):>11}{_fmt(js['p95_ms']):>10}"
                f"{_fmt(js['max_ms']):>10}")
            details = result.get("details", {})
            lines.append(
                f"mode={details.get('mode')} losses={details.get('losses')}/"
                f"{details.get('total')} loss_rate={_fmt(details.get('loss_rate'), 4)}")
        if mode == "rs485":
            details = result.get("details", {})
            lines.append(
                f"mode={details.get('mode')} errors={details.get('errors')}/"
                f"{details.get('samples')} error_rate="
                f"{_fmt(details.get('error_rate'), 4)} "
                f"(limit {_fmt(details.get('max_error_rate'), 4)})")
            field = details.get("field_acceptance", {})
            lines.append(
                f"field_acceptance: tested_length_m={_fmt(field.get('tested_length_m'))} "
                f"target={_fmt(field.get('target_length_m'))} "
                f"verified={'yes' if field.get('field_verified') else 'no'}")
        thr = result.get("threshold", {})
        lines.append(
            f"threshold: {thr.get('metric')} {thr.get('comparison', '')} "
            f"{_fmt(thr.get('limit'))} ms")
    lines.append("status: PASS" if result.get("passed") else
                 "status: FAIL: " + "; ".join(result.get("failures") or ["failed"]))
    return "\n".join(lines)


def result_to_json(result: Dict[str, Any]) -> str:
    return json.dumps(result, indent=2, ensure_ascii=False) + "\n"


def _csv_row(schema: str, mode: str, scope: str, stats: Dict[str, Any],
             threshold_ms: Any, passed: bool, error_rate: Any = None,
             max_error_rate: Any = None, note: str = "") -> Dict[str, Any]:
    return {
        "schema": schema,
        "mode": mode,
        "scope": scope,
        "count": stats.get("count", 0),
        "min_ms": _fmt(stats.get("min_ms"), 4),
        "median_ms": _fmt(stats.get("median_ms"), 4),
        "mean_ms": _fmt(stats.get("mean_ms"), 4),
        "p95_ms": _fmt(stats.get("p95_ms"), 4),
        "max_ms": _fmt(stats.get("max_ms"), 4),
        "stdev_ms": _fmt(stats.get("stdev_ms"), 4),
        "threshold_ms": _fmt(threshold_ms, 4),
        "error_rate": _fmt(error_rate, 6),
        "max_error_rate": _fmt(max_error_rate, 6),
        "passed": "true" if passed else "false",
        "note": note,
    }


def result_to_csv_rows(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    schema = str(result.get("schema", SCHEMA))
    mode = str(result.get("mode", ""))
    if result.get("error"):
        return [_csv_row(schema, mode, mode, _empty_stats(), None, False,
                         note=str(result["error"]))]
    threshold = result.get("threshold", {}) or {}
    limit = threshold.get("limit")
    if mode == "espnow_hop":
        rows = []
        for entry in result.get("details", {}).get("hops", []):
            rows.append(_csv_row(
                schema, mode, f"hop{entry['hop']}", entry["stats"], limit,
                bool(entry["passed"]),
                note="max_ms < limit per hop"))
        rows.append(_csv_row(
            schema, mode, "overall", result.get("stats", _empty_stats()),
            limit, bool(result.get("passed")),
            note="; ".join(result.get("failures") or [])))
        return rows
    scope = {"video": "video", "control": "control_roundtrip",
             "rs485": "rs485_echo"}.get(mode, mode)
    details = result.get("details", {}) or {}
    error_rate = details.get("error_rate") if mode == "rs485" else None
    max_error_rate = details.get("max_error_rate") if mode == "rs485" else None
    note = "; ".join(result.get("failures") or [])
    if mode == "video":
        note = details.get("url", "") if not note else note
    elif mode == "control":
        note = (f"mode={details.get('mode')}; jitter_p95="
                f"{_fmt((details.get('jitter') or {}).get('p95_ms'), 3)}")
    elif mode == "rs485":
        field = details.get("field_acceptance", {})
        note = (f"mode={details.get('mode')}; field_verified="
                f"{bool(field.get('field_verified'))}")
    return [_csv_row(schema, mode, scope, result.get("stats", _empty_stats()),
                     limit, bool(result.get("passed")), error_rate=error_rate,
                     max_error_rate=max_error_rate, note=note)]


def result_to_csv(result: Dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in result_to_csv_rows(result):
        writer.writerow(row)
    return buf.getvalue()


def _write_text(path: str, text: str) -> None:
    if path == "-":
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def emit_outputs(args: argparse.Namespace, result: Dict[str, Any]) -> None:
    json_path = getattr(args, "json", None)
    csv_path = getattr(args, "csv", None)
    to_stdout = (json_path == "-") or (csv_path == "-")
    if not getattr(args, "quiet", False):
        human = format_human(result)
        if to_stdout:
            print(human, file=sys.stderr)
        else:
            print(human)
    if json_path:
        _write_text(json_path, result_to_json(result))
    if csv_path:
        _write_text(csv_path, result_to_csv(result))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_report_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json", nargs="?", const="-", default=None, metavar="PATH",
        help="write JSON report to PATH (use '-' for stdout)")
    parser.add_argument(
        "--csv", nargs="?", const="-", default=None, metavar="PATH",
        help="write CSV report to PATH (use '-' for stdout)")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress the human-readable table")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench_latency.py",
        description="SWARM latency benchmark harness (TD-7): video, "
                    "control/telemetry roundtrip, ESP-NOW hop and RS-485.",
        epilog="Exit codes: 0 = pass, 1 = threshold failure, 2 = data/IO error.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_video = sub.add_parser(
        "video", help="sample /api/state video_latency_ms and check <=60 ms p95")
    p_video.add_argument("--url", default="http://127.0.0.1:8080",
                         help="server base URL or full /api/state URL")
    p_video.add_argument("--samples", type=int, default=20,
                         help="number of /api/state polls (default 20)")
    p_video.add_argument("--interval", type=float, default=0.1,
                         help="seconds between polls (default 0.1)")
    p_video.add_argument("--timeout", type=float, default=2.0,
                         help="per-request HTTP timeout seconds (default 2.0)")
    p_video.add_argument("--threshold", type=float,
                         default=VIDEO_P95_THRESHOLD_MS,
                         help="video p95 threshold in ms (default 60)")
    p_video.add_argument("--min-samples", type=int, default=1,
                         help="minimum latency samples required (default 1)")
    _add_report_options(p_video)

    p_control = sub.add_parser(
        "control", help="measure control/telemetry roundtrip RTT and jitter")
    p_control.add_argument("--mode", choices=("dry-run", "loopback"),
                           default="dry-run",
                           help="dry-run deterministic simulation or real UDP "
                                "loopback (default dry-run)")
    p_control.add_argument("--samples", type=int, default=200)
    p_control.add_argument("--interval", type=float, default=0.0,
                           help="delay between loopback samples in seconds")
    p_control.add_argument("--timeout", type=float, default=0.5,
                           help="UDP reply timeout seconds (default 0.5)")
    p_control.add_argument("--drone-id", type=int, default=1)
    p_control.add_argument("--threshold", type=float,
                           default=CONTROL_RTT_P95_THRESHOLD_MS,
                           help="RTT p95 threshold in ms (default 60)")
    p_control.add_argument("--jitter-threshold", type=float,
                           default=CONTROL_JITTER_P95_THRESHOLD_MS,
                           help="jitter p95 threshold in ms (default 15)")
    p_control.add_argument("--max-loss-rate", type=float,
                           default=CONTROL_MAX_LOSS_RATE,
                           help="maximum lost reply ratio (default 0.01)")
    p_control.add_argument("--base-ms", type=float, default=2.0,
                           help="dry-run mean RTT in ms (default 2.0)")
    p_control.add_argument("--jitter-ms", type=float, default=0.5,
                           help="dry-run uniform RTT jitter amplitude in ms")
    p_control.add_argument("--seed", type=int, default=1,
                           help="dry-run deterministic seed (default 1)")
    _add_report_options(p_control)

    p_hop = sub.add_parser(
        "espnow_hop", help="measure per-hop ESP-NOW latency (<3 ms/hop)")
    source = p_hop.add_mutually_exclusive_group()
    source.add_argument("--log", metavar="PATH",
                        help="parse serial log lines (canonical key=value "
                             "format; '-' reads stdin)")
    source.add_argument("--simulate", action="store_true",
                        help="simulate 3-hop relay timestamps (default when no "
                             "log/live source is given)")
    source.add_argument("--live", action="store_true",
                        help="open a serial port and read log lines for "
                             "--duration (requires --port and pyserial)")
    p_hop.add_argument("--port", default=None,
                       help="serial port for --live (explicit opt-in)")
    p_hop.add_argument("--baud", type=int, default=115200)
    p_hop.add_argument("--duration", type=float, default=5.0,
                       help="live capture duration seconds (default 5)")
    p_hop.add_argument("--threshold", type=float, default=ESPNOW_HOP_THRESHOLD_MS,
                       help="per-hop max threshold in ms (default 3.0)")
    p_hop.add_argument("--log-ts-unit", choices=("ms", "us", "s"), default="ms",
                       help="unit for bare ts/t keys in logs (default ms)")
    p_hop.add_argument("--messages", type=int, default=40,
                       help="synthetic messages per hop (default 40)")
    p_hop.add_argument("--hops", type=int, default=3,
                       help="synthetic relay hops (default 3)")
    p_hop.add_argument("--base-ms", type=float, default=1.4,
                       help="synthetic per-hop mean latency ms (default 1.4)")
    p_hop.add_argument("--jitter-ms", type=float, default=0.35,
                       help="synthetic uniform jitter amplitude ms (default 0.35)")
    p_hop.add_argument("--seed", type=int, default=7,
                       help="synthetic deterministic seed (default 7)")
    _add_report_options(p_hop)

    p_rs = sub.add_parser(
        "rs485", help="RS-485 echo/turnaround latency and error-rate test")
    p_rs.add_argument("--port", default=None,
                      help="serial port for live echo test (explicit opt-in); "
                           "without it a dry-run model is used")
    p_rs.add_argument("--dry-run", action="store_true",
                      help="force dry-run even if --port is given")
    p_rs.add_argument("--baud", type=int, default=921600)
    p_rs.add_argument("--samples", type=int, default=100)
    p_rs.add_argument("--timeout", type=float, default=0.2,
                      help="echo timeout seconds per frame (default 0.2)")
    p_rs.add_argument("--interval", type=float, default=0.0,
                      help="delay between live frames in seconds")
    p_rs.add_argument("--threshold", type=float,
                      default=RS485_TURNAROUND_P95_THRESHOLD_MS,
                      help="turnaround p95 threshold in ms (default 5.0)")
    p_rs.add_argument("--max-error-rate", type=float,
                      default=RS485_MAX_ERROR_RATE,
                      help="maximum echo error rate (default 0.001)")
    p_rs.add_argument("--seed", type=int, default=3,
                      help="dry-run deterministic seed (default 3)")
    p_rs.add_argument("--jitter-ms", type=float, default=0.15,
                      help="dry-run uniform jitter amplitude ms (default 0.15)")
    p_rs.add_argument("--sim-errors", type=int, default=0,
                      help="dry-run injected echo errors (self-test knob)")
    p_rs.add_argument("--field-length-m", type=float, default=0.0,
                      help="field link length in metres; >=300 requires "
                           "--field-verified and field checks")
    p_rs.add_argument("--field-verified", action="store_true",
                      help="attest that physical 300 m field acceptance checks "
                           "were completed")
    _add_report_options(p_rs)

    return parser


def dispatch(args: argparse.Namespace) -> Dict[str, Any]:
    cmd = args.command
    if cmd == "video":
        return run_video(url=args.url, samples=args.samples,
                         interval=args.interval, timeout=args.timeout,
                         threshold=args.threshold,
                         min_samples=args.min_samples)
    if cmd == "control":
        if args.mode == "loopback":
            return run_control_loopback(
                samples=args.samples, interval=args.interval,
                timeout=args.timeout, drone_id=args.drone_id,
                threshold=args.threshold, jitter_threshold=args.jitter_threshold,
                max_loss_rate=args.max_loss_rate)
        return run_control_dry_run(
            samples=args.samples, base_ms=args.base_ms,
            jitter_ms=args.jitter_ms, seed=args.seed,
            threshold=args.threshold, jitter_threshold=args.jitter_threshold,
            max_loss_rate=args.max_loss_rate)
    if cmd == "espnow_hop":
        if args.log:
            return run_espnow_log(read_log_lines(args.log),
                                  threshold=args.threshold,
                                  default_unit=args.log_ts_unit,
                                  source=f"log:{args.log}")
        if args.live:
            if not args.port:
                raise BenchmarkError("espnow_hop --live requires --port")
            return run_espnow_live(args.port, baud=args.baud,
                                   duration=args.duration,
                                   threshold=args.threshold,
                                   default_unit=args.log_ts_unit)
        return run_espnow_simulate(
            messages=args.messages, hops=args.hops, base_ms=args.base_ms,
            jitter_ms=args.jitter_ms, seed=args.seed, threshold=args.threshold)
    if cmd == "rs485":
        if args.port and not args.dry_run:
            return run_rs485_live(
                args.port, baud=args.baud, samples=args.samples,
                timeout=args.timeout, threshold=args.threshold,
                max_error_rate=args.max_error_rate,
                field_length_m=args.field_length_m,
                field_verified=args.field_verified, interval=args.interval)
        return run_rs485_dry_run(
            samples=args.samples, threshold=args.threshold,
            max_error_rate=args.max_error_rate, baud=args.baud,
            seed=args.seed, jitter_ms=args.jitter_ms,
            sim_errors=args.sim_errors, field_length_m=args.field_length_m,
            field_verified=args.field_verified)
    raise BenchmarkError(f"unknown command: {cmd}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "command", None) == "espnow_hop" and args.port and not args.live:
        parser.error("espnow_hop: --port requires the explicit --live flag")
    try:
        result = dispatch(args)
    except BenchmarkError as exc:
        result = error_result(str(getattr(args, "command", "unknown")), str(exc))
        emit_outputs(args, result)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    emit_outputs(args, result)
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
