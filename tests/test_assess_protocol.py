"""AssessmentPacket wire format: roundtrip, CRC16 and state helpers."""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SHARED = _ROOT / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

from protocol import (  # noqa: E402
    ASSESS_STRUCT,
    AssessmentPacket,
    SWARM_ASSESS_FLAG_RE_ARM,
    SWARM_ASSESS_FLAG_SURRENDER,
    SWARM_ASSESS_FLAG_TARGET_FOUND,
    SWARM_ASSESS_FLAG_VALID,
    SWARM_ASSESS_STATE_ARMED,
    SWARM_ASSESS_STATE_CIVILIAN,
    SWARM_ASSESS_STATE_DROPPED_WEAPON,
    SWARM_ASSESS_STATE_UNKNOWN,
    SWARM_ASSESS_STATE_WHITE_FLAG,
    SWARM_MAGIC_ASSESS,
    SWARM_UDP_PORT_ASSESS,
    SWARM_UDP_PORT_TELEM,
    TARGET_TYPE_CNN_FLAG,
    TARGET_TYPE_WEAPON_SHAPE,
    SWARM_VERSION,
    assess_is_non_threat,
    assess_state_name,
    crc16_ccitt,
)


class AssessmentProtocolTests(unittest.TestCase):
    def _packet(self, **kw):
        base = dict(
            drone_id=3,
            state=SWARM_ASSESS_STATE_WHITE_FLAG,
            target_type=TARGET_TYPE_CNN_FLAG,
            flags=(SWARM_ASSESS_FLAG_VALID | SWARM_ASSESS_FLAG_TARGET_FOUND |
                   SWARM_ASSESS_FLAG_SURRENDER),
            confidence=87,
            seq=42,
            timestamp_ms=1234567,
            err_x_milli=-250,
            err_y_milli=120,
            dist_mm=1450,
            bbox_x=10,
            bbox_y=20,
            bbox_w=30,
            bbox_h=40,
        )
        base.update(kw)
        return AssessmentPacket(**base)

    def test_roundtrip_and_size(self):
        pkt = self._packet()
        raw = pkt.pack()
        self.assertEqual(len(raw), 34)
        self.assertEqual(ASSESS_STRUCT.size, 34)
        self.assertEqual(int.from_bytes(raw[:4], "little"), SWARM_MAGIC_ASSESS)
        parsed = AssessmentPacket.unpack(raw)
        self.assertTrue(parsed.valid())
        self.assertNotEqual(parsed.crc16, 0)
        for field in ("magic", "version", "drone_id", "state", "target_type",
                      "flags", "confidence", "seq", "timestamp_ms",
                      "err_x_milli", "err_y_milli", "dist_mm", "bbox_x",
                      "bbox_y", "bbox_w", "bbox_h", "reserved0", "reserved1"):
            self.assertEqual(getattr(parsed, field), getattr(pkt, field), field)
        self.assertTrue(parsed.non_threat)
        self.assertEqual(parsed.target_type, TARGET_TYPE_CNN_FLAG)
        self.assertEqual(parsed.err_x_milli, -250)

    def test_crc_rejects_corruption_magic_and_version(self):
        raw = self._packet().pack()
        crc = int.from_bytes(raw[-2:], "little")
        self.assertEqual(crc, crc16_ccitt(raw[:-2]))

        for index in (4, 6, 10, 12, 18, 25, 33):
            corrupted = bytearray(raw)
            corrupted[index] ^= 0x01
            self.assertFalse(AssessmentPacket.unpack(bytes(corrupted)).valid(),
                             f"corruption at byte {index} was accepted")

        bad_magic = self._packet(magic=0x53574150)
        self.assertFalse(bad_magic.valid())
        bad_version = self._packet(version=SWARM_VERSION + 1)
        self.assertFalse(bad_version.valid())

    def test_state_helpers_cover_all_verdicts(self):
        self.assertEqual(assess_state_name(SWARM_ASSESS_STATE_ARMED), "armed")
        self.assertEqual(assess_state_name(SWARM_ASSESS_STATE_WHITE_FLAG),
                         "white_flag")
        self.assertEqual(assess_state_name(SWARM_ASSESS_STATE_DROPPED_WEAPON),
                         "dropped_weapon")
        self.assertEqual(assess_state_name(SWARM_ASSESS_STATE_CIVILIAN),
                         "civilian")
        self.assertEqual(assess_state_name(SWARM_ASSESS_STATE_UNKNOWN),
                         "unknown")
        self.assertEqual(assess_state_name(99), "unknown")

        self.assertFalse(assess_is_non_threat(SWARM_ASSESS_STATE_ARMED))
        self.assertFalse(assess_is_non_threat(SWARM_ASSESS_STATE_UNKNOWN))
        for state in (SWARM_ASSESS_STATE_WHITE_FLAG,
                      SWARM_ASSESS_STATE_DROPPED_WEAPON,
                      SWARM_ASSESS_STATE_CIVILIAN):
            self.assertTrue(assess_is_non_threat(state))
            self.assertTrue(self._packet(state=state).non_threat)

    def test_shares_telemetry_uplink_and_flags(self):
        self.assertEqual(SWARM_UDP_PORT_ASSESS, SWARM_UDP_PORT_TELEM)
        pkt = self._packet(state=SWARM_ASSESS_STATE_ARMED,
                           target_type=TARGET_TYPE_WEAPON_SHAPE,
                           flags=SWARM_ASSESS_FLAG_VALID |
                                 SWARM_ASSESS_FLAG_TARGET_FOUND |
                                 SWARM_ASSESS_FLAG_RE_ARM)
        raw = pkt.pack()
        self.assertEqual(struct.unpack_from("<H", raw, 10)[0], 42)
        parsed = AssessmentPacket.unpack(raw)
        self.assertFalse(parsed.non_threat)
        self.assertTrue(parsed.flags & SWARM_ASSESS_FLAG_RE_ARM)


if __name__ == "__main__":
    unittest.main()
