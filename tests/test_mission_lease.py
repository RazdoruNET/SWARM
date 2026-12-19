"""MissionLeasePacket: wire format, server issue, SITL bridge/acceptance."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SERVER = _ROOT / "server"
_SHARED = _ROOT / "shared"
_SIM = _ROOT / "sim"
for _p in (str(_SERVER), str(_SHARED), str(_SIM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as config_module  # noqa: E402
from protocol import (  # noqa: E402
    MissionLeasePacket,
    SWARM_AUTH_TAG_LEN,
    SWARM_BATTERY_POLICY_LAST_PASS,
    SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
    SWARM_LEASE_FLAG_ACTIVE,
    SWARM_LEASE_FLAG_ATTACK_ONLY,
    SWARM_MAGIC_MISSION_LEASE,
    SWARM_UART_TYPE_MISSION_LEASE,
    SWARM_VERSION,
    UartFrameParser,
    compute_auth_tag,
    pack_uart_frame,
    verify_auth_tag,
)
from swarm_coordinator import SwarmCoordinator  # noqa: E402


class MissionLeaseProtocolTests(unittest.TestCase):
    def test_roundtrip_and_uart_frame(self):
        lease = MissionLeasePacket(
            drone_id=3, task_type=0, sector_id=3, backup_sector_id=4,
            flags=SWARM_LEASE_FLAG_ATTACK_ONLY | SWARM_LEASE_FLAG_ACTIVE,
            epoch=7, seq=12, altitude_layer_mm=500, lease_ttl_s=30,
            time_slot_period_s=2, issued_at_ms=123456, mission_id=42,
            time_slot=1, battery_policy=SWARM_BATTERY_POLICY_LAST_PASS)
        raw = lease.pack()
        self.assertEqual(len(raw), 32)
        parsed = MissionLeasePacket.unpack(raw)
        self.assertTrue(parsed.valid())
        self.assertEqual(parsed.epoch, 7)
        self.assertEqual(parsed.altitude_layer_mm, 500)
        self.assertTrue(parsed.attack_only)
        corrupted = bytearray(raw)
        corrupted[12] ^= 0x01
        self.assertFalse(MissionLeasePacket.unpack(bytes(corrupted)).valid())

        frame = pack_uart_frame(SWARM_UART_TYPE_MISSION_LEASE, raw)
        parser = UartFrameParser()
        got = [r for r in (parser.feed(b) for b in frame) if r]
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0], (SWARM_UART_TYPE_MISSION_LEASE, raw))


class MissionLeaseServerTests(unittest.TestCase):
    AUTH_KEY = b"lease-test-key"

    def setUp(self):
        self.cfg = config_module.Config()
        self.cfg.auth_key = self.AUTH_KEY
        self.cfg.mission_lease_enabled = True
        self.cfg.mission_lease_period_s = 0.0
        self.cfg.mission_id = 9
        self.cfg.altitude_layer_base_mm = 350
        self.cfg.altitude_layer_step_mm = 150
        self.cfg.battery_policy = SWARM_BATTERY_POLICY_RETURN_TO_CHARGE
        self.sent = []
        self.coordinator = SwarmCoordinator(
            self.cfg, send_datagram=lambda ip, d: self.sent.append((ip, d)))
        self.now = 50.0
        for did in (1, 2, 3):
            d = self.coordinator._ensure_drone(did, f"10.0.0.{did}")
            d.last_packet_time = self.now

    def _leases(self):
        out = []
        for ip, data in self.sent:
            if int.from_bytes(data[:4], "little") != SWARM_MAGIC_MISSION_LEASE:
                continue
            body, tag = data[:-SWARM_AUTH_TAG_LEN], data[-SWARM_AUTH_TAG_LEN:]
            self.assertTrue(verify_auth_tag(self.AUTH_KEY, body, tag))
            pkt = MissionLeasePacket.unpack(body)
            self.assertTrue(pkt.valid())
            out.append((ip, pkt))
        return out

    def test_lease_sent_with_sector_backup_and_altitude(self):
        self.sent.clear()
        self.coordinator.tick(self.now)
        leases = self._leases()
        self.assertEqual(len(leases), 3)
        by_ip = {ip: pkt for ip, pkt in leases}
        self.assertEqual(by_ip["10.0.0.2"].sector_id, 2)
        self.assertEqual(by_ip["10.0.0.2"].backup_sector_id, 3)
        self.assertEqual(by_ip["10.0.0.3"].backup_sector_id, 1)
        # altitude layer = 350 + (id % 3) * 150
        self.assertEqual(by_ip["10.0.0.1"].altitude_layer_mm, 500)
        self.assertEqual(by_ip["10.0.0.2"].altitude_layer_mm, 650)
        self.assertEqual(by_ip["10.0.0.2"].battery_policy,
                         SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)
        self.assertEqual(by_ip["10.0.0.2"].mission_id, 9)
        self.assertTrue(by_ip["10.0.0.2"].attack_only)

    def test_policy_change_bumps_epoch(self):
        self.sent.clear()
        self.coordinator.tick(self.now)
        old = {ip: pkt.epoch for ip, pkt in self._leases()}
        self.sent.clear()
        self.coordinator.set_battery_policy(SWARM_BATTERY_POLICY_LAST_PASS)
        self.coordinator.tick(self.now + 0.1)
        new = {ip: pkt for ip, pkt in self._leases()}
        for ip, pkt in new.items():
            self.assertEqual(pkt.epoch, old[ip] + 1)
            self.assertEqual(pkt.battery_policy, SWARM_BATTERY_POLICY_LAST_PASS)

    def test_signed_lease_parsed_by_sitl_bridge(self):
        import sim_net_bridge
        lease = MissionLeasePacket(drone_id=2, sector_id=2, epoch=5, seq=1)
        raw = lease.pack()
        raw += compute_auth_tag(self.AUTH_KEY, raw)
        orig = sim_net_bridge._AUTH_KEY
        try:
            sim_net_bridge._AUTH_KEY = self.AUTH_KEY
            parsed = sim_net_bridge._parse_server_packet(raw)
        finally:
            sim_net_bridge._AUTH_KEY = orig
        self.assertIsNotNone(parsed)
        kind, decoded = parsed
        self.assertEqual(kind, "mission_lease")
        self.assertTrue(decoded.valid())
        self.assertEqual(decoded.epoch, 5)


if __name__ == "__main__":
    unittest.main()
