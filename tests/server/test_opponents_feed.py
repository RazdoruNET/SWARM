"""Unit tests for the SITL opponent feed shown on the command-centre map."""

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
from protocol import pack_sim_opponents, unpack_sim_opponents  # noqa: E402
from swarm_coordinator import SwarmCoordinator  # noqa: E402


class SimOpponentsFeedTests(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        payload = pack_sim_opponents([
            (1, 1.25, -2.5, 1),
            (2, -0.5, 0.75, 2),
        ])
        items = unpack_sim_opponents(payload)
        self.assertEqual(items, [
            {"id": 1, "x": 1.25, "y": -2.5, "flags": 1},
            {"id": 2, "x": -0.5, "y": 0.75, "flags": 2},
        ])

    def test_unpack_rejects_bad_size(self):
        payload = pack_sim_opponents([(1, 1.0, 2.0, 0)])
        with self.assertRaises(ValueError):
            unpack_sim_opponents(payload[:-1])

    def test_coordinator_stores_and_expires_opponents(self):
        coord = SwarmCoordinator(config_module.Config())
        coord.update_opponents(
            [{"id": 1, "x": 2.0, "y": -1.0, "flags": 1}], now=10.0)
        self.assertEqual(coord.opponents[1]["x"], 2.0)
        coord.expire_opponents(11.0)
        self.assertIn(1, coord.opponents)
        coord.expire_opponents(12.0)
        self.assertEqual(coord.opponents, {})


if __name__ == "__main__":
    unittest.main()
