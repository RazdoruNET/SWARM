"""Video chunk reassembly and JPEG decoding for the swarm server."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, Optional, Tuple

try:
    from . import config as _config_module
except ImportError:  # script mode: python server/main.py
    import config as _config_module

from protocol import (
    SWARM_VIDEO_CHUNK_MAX,
    VideoChunkHeader,
)

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - dependencies are in requirements.txt
    cv2 = None
    np = None


@dataclass
class AssembledFrame:
    drone_id: int
    frame_id: int
    jpeg: bytes
    image: object  # numpy.ndarray BGR or None if cv2 unavailable
    flags: int
    chunk_count: int
    addr: Tuple[str, int] = ("", 0)
    received_at: float = field(default_factory=time.monotonic)
    cam_ms: int = 0


@dataclass
class _Assembly:
    drone_id: int
    frame_id: int
    chunk_count: int
    frame_len: int
    flags: int
    addr: Tuple[str, int]
    started: float
    updated: float
    cam_ms: int = 0
    chunks: Dict[int, bytes] = field(default_factory=dict)


class FrameAssembler:
    """Groups chunks by ``(drone_id, frame_id)`` and drops stale frames.

    Each chunk ``VideoChunkHeader`` is validated against its CRC16 before it is
    accepted. A frame is decoded only when every chunk is present, the sum of
    payload lengths equals ``frame_len`` and all chunks agree on metadata.
    """

    def __init__(
        self,
        timeout_s: float = 0.25,
        max_pending_frames: int = 64,
        max_frame_bytes: int = 512 * 1024,
    ) -> None:
        self.timeout_s = timeout_s
        self.max_pending_frames = max_pending_frames
        self.max_frame_bytes = max_frame_bytes
        self._pending: Dict[Tuple[int, int], _Assembly] = {}

        self.chunks_received = 0
        self.chunks_bad = 0
        self.frames_completed = 0
        self.frames_dropped_timeout = 0
        self.frames_dropped_overlap = 0
        self.frames_decode_errors = 0
        self.bytes_dropped = 0

    def pending_count(self) -> int:
        return len(self._pending)

    def _drop_assembly(self, key: Tuple[int, int]) -> None:
        a = self._pending.pop(key, None)
        if a is not None:
            self.bytes_dropped += sum(len(c) for c in a.chunks.values())

    def expire(self, now: Optional[float] = None) -> int:
        """Drop incomplete frames older than the configured timeout."""
        if now is None:
            now = time.monotonic()
        expired = [
            key for key, a in self._pending.items()
            if (now - a.started) > self.timeout_s
        ]
        for key in expired:
            self._drop_assembly(key)
            self.frames_dropped_timeout += 1
        return len(expired)

    def feed(self, datagram: bytes, addr: Optional[Tuple[str, int]] = None,
             now: Optional[float] = None,
             decode: bool = True) -> Optional[AssembledFrame]:
        if now is None:
            now = time.monotonic()
        if addr is None:
            addr = ("", 0)
        self.expire(now)

        try:
            hdr, payload = VideoChunkHeader.unpack(datagram)
        except Exception:
            self.chunks_bad += 1
            return None

        if len(datagram) != 22 + hdr.payload_len:
            self.chunks_bad += 1
            return None
        if not hdr.valid(payload):
            self.chunks_bad += 1
            return None
        if hdr.chunk_count == 0 or hdr.chunk_idx >= hdr.chunk_count:
            self.chunks_bad += 1
            return None
        if hdr.payload_len > SWARM_VIDEO_CHUNK_MAX:
            self.chunks_bad += 1
            return None
        if hdr.frame_len <= 0 or hdr.frame_len > self.max_frame_bytes:
            self.chunks_bad += 1
            return None

        flags = int(hdr.flags) & 0x01
        cam_ms = ((((int(hdr.reserved) & 0xFF) << 7) |
                   ((int(hdr.flags) >> 1) & 0x7F)) * 4) & 0x1FFFF
        self.chunks_received += 1
        key = (hdr.drone_id, hdr.frame_id)
        assembly = self._pending.get(key)

        if assembly is not None:
            meta_mismatch = (
                assembly.chunk_count != hdr.chunk_count
                or assembly.frame_len != hdr.frame_len
            )
            if meta_mismatch or (hdr.chunk_idx == 0 and assembly.chunks and
                                 assembly.flags != flags):
                self._drop_assembly(key)
                self.frames_dropped_overlap += 1
                assembly = None

        if assembly is None:
            # Bound memory: drop the oldest incomplete frame if needed.
            while len(self._pending) >= self.max_pending_frames:
                oldest_key = min(self._pending, key=lambda k: self._pending[k].started)
                self._drop_assembly(oldest_key)
                self.frames_dropped_timeout += 1
            assembly = _Assembly(
                drone_id=hdr.drone_id,
                frame_id=hdr.frame_id,
                chunk_count=hdr.chunk_count,
                frame_len=hdr.frame_len,
                flags=flags,
                addr=addr,
                started=now,
                updated=now,
                cam_ms=cam_ms,
            )
            self._pending[key] = assembly
        else:
            assembly.updated = now
            assembly.cam_ms = cam_ms

        # Duplicate chunk: keep the first copy, do not double-count length.
        if hdr.chunk_idx in assembly.chunks:
            return None
        assembly.chunks[hdr.chunk_idx] = bytes(payload)

        if len(assembly.chunks) < assembly.chunk_count:
            return None

        # Complete frame; verify all indices and total length.
        self._pending.pop(key, None)
        total_len = sum(len(c) for c in assembly.chunks.values())
        if total_len != assembly.frame_len:
            self.chunks_bad += 1
            self.bytes_dropped += total_len
            return None
        try:
            jpeg = b"".join(assembly.chunks[i] for i in range(assembly.chunk_count))
        except KeyError:
            self.chunks_bad += 1
            return None
        if len(jpeg) != assembly.frame_len:
            self.chunks_bad += 1
            return None

        image = self.decode_jpeg(jpeg) if decode else None
        if image is None and decode and cv2 is not None:
            self.frames_decode_errors += 1
        self.frames_completed += 1
        return AssembledFrame(
            drone_id=assembly.drone_id,
            frame_id=assembly.frame_id,
            jpeg=jpeg,
            image=image,
            flags=assembly.flags,
            chunk_count=assembly.chunk_count,
            addr=assembly.addr,
            received_at=now,
            cam_ms=assembly.cam_ms,
        )

    @staticmethod
    def decode_jpeg(jpeg: bytes):
        if cv2 is None or np is None:
            return None
        try:
            arr = np.frombuffer(jpeg, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception:
            return None

    def stats(self) -> Dict[str, int]:
        return {
            "pending": len(self._pending),
            "chunks_received": self.chunks_received,
            "chunks_bad": self.chunks_bad,
            "frames_completed": self.frames_completed,
            "frames_dropped_timeout": self.frames_dropped_timeout,
            "frames_dropped_overlap": self.frames_dropped_overlap,
            "frames_decode_errors": self.frames_decode_errors,
        }
