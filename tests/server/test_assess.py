"""Server-side ASSESS ingest, claim release/re-arm and HMAC responses."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SERVER = _ROOT / "server"
_SHARED = _ROOT / "shared"
for _p in (str(_SERVER), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as config_module  # noqa: E402
from net_udp import NetworkEngine  # noqa: E402
from protocol import (  # noqa: E402
    AssessmentPacket,
    CTRL_FLAG_TARGET_FOUND,
    ControlPacket,
    MissionTargetPacket,
    SWARM_ASSESS_FLAG_RE_ARM,
    SWARM_ASSESS_FLAG_SURRENDER,
    SWARM_ASSESS_FLAG_TARGET_FOUND,
    SWARM_ASSESS_FLAG_VALID,
    SWARM_ASSESS_STATE_ARMED,
    SWARM_ASSESS_STATE_CIVILIAN,
    SWARM_ASSESS_STATE_DROPPED_WEAPON,
    SWARM_ASSESS_STATE_WHITE_FLAG,
    SWARM_AUTH_TAG_LEN,
    SWARM_MAGIC_CTRL,
    SWARM_MAGIC_MISSION_TARGET,
    SWARM_STATE_ARMED,
    TARGET_CFG_FLAG_TARGET_ALERT,
    TARGET_TYPE_CNN_FLAG,
    TARGET_TYPE_WEAPON_SHAPE,
    verify_auth_tag,
)
from swarm_coordinator import SwarmCoordinator  # noqa: E402
from vision_engine import TargetDetection  # noqa: E402


class CoordinatorAssessTests(unittest.TestCase):
    AUTH_KEY = b"assess-test-key"

    def setUp(self):
        self.now = 100.0
        self.cfg = config_module.Config()
        self.cfg.auth_key = self.AUTH_KEY
        self.cfg.mission_lease_period_s = 10.0
        self.sent = []
        self.coord = SwarmCoordinator(
            self.cfg, send_datagram=lambda ip, d: self.sent.append((ip, d)))
        for did, ip in ((1, "10.0.0.11"), (2, "10.0.0.12")):
            d = self.coord._ensure_drone(did, ip)
            d.ip = ip
            d.last_packet_time = self.now
            d.last_telemetry_time = self.now
            d.last_mission_time = self.now
            d.last_cam_config_time = self.now
            d.last_lease_time = self.now
            d.phase = "ARMED"
            d.state = SWARM_STATE_ARMED

    def _assess(self, state, seq, *, drone=1, target_type=TARGET_TYPE_WEAPON_SHAPE,
                confidence=90, flags=SWARM_ASSESS_FLAG_VALID |
                SWARM_ASSESS_FLAG_TARGET_FOUND, now=None):
        if now is None:
            now = self.now + 0.1
        pkt = AssessmentPacket(
            drone_id=drone,
            state=state,
            target_type=target_type,
            flags=flags,
            confidence=confidence,
            seq=seq,
            timestamp_ms=1234,
            err_x_milli=100,
            err_y_milli=-50,
            dist_mm=900,
            bbox_x=10,
            bbox_y=20,
            bbox_w=30,
            bbox_h=40,
        )
        pkt = AssessmentPacket.unpack(pkt.pack())
        ip = "10.0.0.11" if drone == 1 else "10.0.0.12"
        return self.coord.ingest_assessment(pkt, ip, now)

    def _decode_signed_sent(self):
        controls = {}
        missions = {}
        for _ip, data in self.sent:
            body, tag = data[:-SWARM_AUTH_TAG_LEN], data[-SWARM_AUTH_TAG_LEN:]
            self.assertTrue(verify_auth_tag(self.AUTH_KEY, body, tag))
            magic = int.from_bytes(body[:4], "little")
            if magic == SWARM_MAGIC_CTRL:
                pkt = ControlPacket.unpack(body)
                self.assertTrue(pkt.valid())
                controls[pkt.drone_id] = pkt
            elif magic == SWARM_MAGIC_MISSION_TARGET:
                pkt = MissionTargetPacket.unpack(body)
                self.assertTrue(pkt.valid())
                missions[pkt.drone_id] = pkt
        return controls, missions

    def test_white_flag_releases_shared_contact_and_claims(self):
        now = self.now
        self.coord.update_detection(
            1, TargetDetection(found=True, confidence=0.8, distance_mm=900), now)
        self.assertTrue(self.coord.shared_contact_active(now))
        self.assertTrue(self.coord.drones[1].target_found)

        info = self._assess(
            SWARM_ASSESS_STATE_WHITE_FLAG, 1,
            target_type=TARGET_TYPE_CNN_FLAG,
            flags=(SWARM_ASSESS_FLAG_VALID |
                   SWARM_ASSESS_FLAG_TARGET_FOUND |
                   SWARM_ASSESS_FLAG_SURRENDER))
        self.assertIsNotNone(info)
        self.assertEqual(info["label"], "white_flag")
        self.assertTrue(info["non_threat"])
        self.assertTrue(info["released"])
        self.assertFalse(info["rearmed"])
        self.assertFalse(self.coord.shared_contact_active(now + 0.1))
        self.assertIsNone(self.coord.shared_contact_source)
        self.assertIsNone(self.coord.active_tracker_id)
        for drone in self.coord.drones.values():
            self.assertFalse(drone.target_found)

        status = self.coord.status_summary(now + 0.1)[1]
        self.assertEqual(status["assessment_state"], "white_flag")
        self.assertTrue(status["assessment_non_threat"])
        self.assertTrue(status["assessment_fresh"])
        self.assertEqual(status["contact_assessment"], "white_flag")
        self.assertEqual(status["assessment_confidence"], 90)

        # Periodic repeat of the same verdict does not re-release/log again.
        repeat = self._assess(
            SWARM_ASSESS_STATE_WHITE_FLAG, 2,
            target_type=TARGET_TYPE_CNN_FLAG,
            flags=(SWARM_ASSESS_FLAG_VALID |
                   SWARM_ASSESS_FLAG_TARGET_FOUND |
                   SWARM_ASSESS_FLAG_SURRENDER),
            now=now + 0.25)
        self.assertFalse(repeat["released"])
        self.assertFalse(repeat["changed"])

        self.sent.clear()
        self.coord.tick(now + 0.2)
        controls, missions = self._decode_signed_sent()
        self.assertIn(1, controls)
        self.assertFalse(controls[1].flags & CTRL_FLAG_TARGET_FOUND)
        self.assertIn(1, missions)
        self.assertFalse(missions[1].flags & TARGET_CFG_FLAG_TARGET_ALERT)

    def test_white_mask_detection_cannot_rearm_during_suppression(self):
        now = self.now
        self.coord.update_detection(
            1, TargetDetection(found=True, confidence=0.8), now)
        self._assess(
            SWARM_ASSESS_STATE_WHITE_FLAG, 1,
            target_type=TARGET_TYPE_CNN_FLAG,
            flags=(SWARM_ASSESS_FLAG_VALID |
                   SWARM_ASSESS_FLAG_TARGET_FOUND |
                   SWARM_ASSESS_FLAG_SURRENDER))
        # Server classic white-mask vision may keep reporting "found"; the
        # fresh surrender verdict must keep the contact released.
        self.coord.update_detection(
            1, TargetDetection(found=True, confidence=0.9), now + 0.3)
        self.assertFalse(self.coord.drones[1].target_found)
        self.assertFalse(self.coord.shared_contact_active(now + 0.3))

    def test_armed_assessment_rearms_after_surrender(self):
        now = self.now
        self.coord.update_detection(
            1, TargetDetection(found=True, confidence=0.8), now)
        self._assess(
            SWARM_ASSESS_STATE_WHITE_FLAG, 1,
            target_type=TARGET_TYPE_CNN_FLAG,
            flags=(SWARM_ASSESS_FLAG_VALID |
                   SWARM_ASSESS_FLAG_TARGET_FOUND |
                   SWARM_ASSESS_FLAG_SURRENDER))
        self.assertFalse(self.coord.shared_contact_active(now + 0.1))

        info = self._assess(
            SWARM_ASSESS_STATE_ARMED, 2,
            target_type=TARGET_TYPE_WEAPON_SHAPE,
            flags=(SWARM_ASSESS_FLAG_VALID |
                   SWARM_ASSESS_FLAG_TARGET_FOUND |
                   SWARM_ASSESS_FLAG_RE_ARM),
            now=now + 0.4)
        self.assertIsNotNone(info)
        self.assertEqual(info["label"], "armed")
        self.assertTrue(info["rearmed"])
        self.assertFalse(info["non_threat"])
        self.assertTrue(self.coord.shared_contact_active(now + 0.4))
        self.assertTrue(self.coord.drones[1].target_found)
        self.assertEqual(self.coord.drones[1].detection.label, "weapon")
        self.assertEqual(self.coord.active_tracker_id, 1)

        status = self.coord.status_summary(now + 0.4)[1]
        self.assertEqual(status["assessment_state"], "armed")
        self.assertFalse(status["assessment_non_threat"])
        self.assertEqual(status["contact_assessment"], "armed")

        self.sent.clear()
        self.coord.tick(now + 0.5)
        controls, missions = self._decode_signed_sent()
        self.assertIn(1, controls)
        self.assertTrue(controls[1].flags & CTRL_FLAG_TARGET_FOUND)
        self.assertIn(1, missions)
        self.assertTrue(missions[1].flags & TARGET_CFG_FLAG_TARGET_ALERT)

    def test_civilian_and_dropped_weapon_also_release(self):
        for state in (SWARM_ASSESS_STATE_CIVILIAN,
                      SWARM_ASSESS_STATE_DROPPED_WEAPON):
            self.setUp()
            now = self.now
            self.coord.update_detection(
                1, TargetDetection(found=True, confidence=0.7), now)
            info = self._assess(
                state, 1,
                flags=(SWARM_ASSESS_FLAG_VALID |
                       SWARM_ASSESS_FLAG_TARGET_FOUND |
                       SWARM_ASSESS_FLAG_SURRENDER))
            self.assertTrue(info["non_threat"])
            self.assertTrue(info["released"])
            self.assertFalse(self.coord.shared_contact_active(now + 0.1))
            self.assertFalse(self.coord.drones[1].target_found)
            self.assertEqual(
                self.coord.status_summary(now + 0.1)[1]["assessment_state"],
                {SWARM_ASSESS_STATE_CIVILIAN: "civilian",
                 SWARM_ASSESS_STATE_DROPPED_WEAPON: "dropped_weapon"}[state])

    def test_assessment_seq_replay_and_wrap(self):
        self.assertIsNotNone(self._assess(SWARM_ASSESS_STATE_ARMED, 5))
        # Exact duplicate and older seq are ignored.
        self.assertIsNone(self._assess(SWARM_ASSESS_STATE_WHITE_FLAG, 5))
        self.assertIsNone(self._assess(SWARM_ASSESS_STATE_WHITE_FLAG, 4))
        # Newer seq is accepted and releases the contact.
        info = self._assess(SWARM_ASSESS_STATE_WHITE_FLAG, 6)
        self.assertIsNotNone(info)
        self.assertTrue(info["released"])
        # 16-bit wrap: seq 0 follows 65535, stale 65534 is rejected.
        self.coord.drones[1].assessment_seq = 65535
        self.assertIsNotNone(self._assess(SWARM_ASSESS_STATE_ARMED, 0))
        self.assertIsNone(self._assess(SWARM_ASSESS_STATE_ARMED, 65534))

    def test_unknown_assessment_preserves_legacy_flow(self):
        now = self.now
        self.coord.update_detection(
            1, TargetDetection(found=True, confidence=0.8), now)
        self.assertTrue(self.coord.shared_contact_active(now))
        info = self._assess(0, 1, target_type=0, confidence=70,
                            now=now + 0.2)
        self.assertIsNotNone(info)
        self.assertEqual(info["label"], "unknown")
        self.assertFalse(info["released"])
        self.assertTrue(self.coord.shared_contact_active(now + 0.2))

    def test_net_udp_dispatches_assessment_packet(self):
        cfg = config_module.Config()
        got = []
        engine = NetworkEngine(
            cfg,
            on_video=lambda data, addr: None,
            on_telemetry=lambda pkt, addr, relayed: None,
            on_cam_status=lambda pkt, addr, relayed: None,
            on_assess=lambda pkt, addr: got.append((pkt, addr)),
        )
        pkt = AssessmentPacket(
            drone_id=1, state=SWARM_ASSESS_STATE_WHITE_FLAG,
            target_type=TARGET_TYPE_CNN_FLAG,
            flags=(SWARM_ASSESS_FLAG_VALID |
                   SWARM_ASSESS_FLAG_TARGET_FOUND |
                   SWARM_ASSESS_FLAG_SURRENDER),
            confidence=88, seq=3)
        engine._handle_telemetry(pkt.pack(), ("10.0.0.11", 5602))
        self.assertEqual(len(got), 1)
        parsed, addr = got[0]
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.state, SWARM_ASSESS_STATE_WHITE_FLAG)
        self.assertEqual(addr[0], "10.0.0.11")
        self.assertEqual(engine.packets_received_assess, 1)

    def test_server_app_emits_assess_event(self):
        from main import SwarmServerApp

        events = []

        class FakeWeb:
            def add_event(self, kind, text):
                events.append((kind, text))

        app = object.__new__(SwarmServerApp)
        app.coordinator = self.coord
        app.web = FakeWeb()
        pkt = AssessmentPacket(
            drone_id=1, state=SWARM_ASSESS_STATE_WHITE_FLAG,
            target_type=TARGET_TYPE_CNN_FLAG,
            flags=(SWARM_ASSESS_FLAG_VALID |
                   SWARM_ASSESS_FLAG_TARGET_FOUND |
                   SWARM_ASSESS_FLAG_SURRENDER),
            confidence=91, seq=1)
        pkt = AssessmentPacket.unpack(pkt.pack())
        app._on_assess(pkt, ("10.0.0.11", 5602))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], "assess")
        self.assertIn("ASSESS", events[0][1])
        self.assertIn("white_flag", events[0][1])


if __name__ == "__main__":
    unittest.main()
