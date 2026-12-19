"""Unit tests for radar channel packets and UART framing."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SHARED = _ROOT / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from protocol import (  # noqa: E402
    RadarStatusPacket,
    RadarTrackPacket,
    SWARM_UART_TYPE_RADAR_STATUS,
    SWARM_UART_TYPE_RADAR_TRACK,
    UartFrameParser,
    pack_uart_frame,
)


class RadarProtocolTests(unittest.TestCase):
    def test_track_roundtrip_and_uart_frame(self):
        pkt = RadarTrackPacket(
            source=2,
            node_id=21,
            flags=0x0C,
            target_class=2,
            target_id=7,
            confidence=88,
            seq=3,
            timestamp_ms=123456,
            range_mm=25000,
            azimuth_mdeg=-12345,
            elevation_mdeg=5000,
            velocity_mm_s=-1200,
            snr_db_x10=185,
            extra_x10=3400,
            extra_y_x10=0,
            zone_mask=5,
        )
        raw = pkt.pack()
        self.assertEqual(len(raw), 50)
        parsed = RadarTrackPacket.unpack(raw)
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.range_mm, 25000)
        self.assertEqual(parsed.azimuth_mdeg, -12345)
        self.assertEqual(parsed.velocity_mm_s, -1200)

        frame = pack_uart_frame(SWARM_UART_TYPE_RADAR_TRACK, raw)
        parser = UartFrameParser()
        got = [r for r in (parser.feed(b) for b in frame) if r]
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0], (SWARM_UART_TYPE_RADAR_TRACK, raw))

    def test_status_roundtrip_and_bad_crc(self):
        pkt = RadarStatusPacket(
            source=2,
            node_id=21,
            state=4,
            flags=0x07,
            target_count=1,
            seq=9,
            timestamp_ms=555,
            pan_mdeg=-45000,
            tilt_mdeg=15000,
            breath_bpm_x10=160,
            heart_bpm_x10=720,
            vital_confidence=77,
            noise_floor_db_x10=-850,
            uptime_ms=99999,
        )
        raw = pkt.pack()
        self.assertEqual(len(raw), 42)
        parsed = RadarStatusPacket.unpack(raw)
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.heart_bpm_x10, 720)
        self.assertEqual(parsed.noise_floor_db_x10, -850)

        corrupted = bytearray(raw)
        corrupted[10] ^= 0x01
        self.assertFalse(RadarStatusPacket.unpack(bytes(corrupted)).valid())

        frame = pack_uart_frame(SWARM_UART_TYPE_RADAR_STATUS, raw)
        parser = UartFrameParser()
        got = [r for r in (parser.feed(b) for b in frame) if r]
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0][0], SWARM_UART_TYPE_RADAR_STATUS)
        self.assertTrue(RadarStatusPacket.unpack(got[0][1]).valid())


if __name__ == "__main__":
    unittest.main()
