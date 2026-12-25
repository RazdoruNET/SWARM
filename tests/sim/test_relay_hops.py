"""Multi-hop relay default (site: configurable mesh relay)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _p in (str(_SIM), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protocol import SWARM_RELAY_DEFAULT_TTL, unpack_relay  # noqa: E402
from swarm_radio import SwarmRadio  # noqa: E402


class RelayHopTests(unittest.TestCase):
    def test_default_reaches_three_hops(self):
        self.assertEqual(SWARM_RELAY_DEFAULT_TTL, 16)
        deliveries = []
        radio = SwarmRadio(range_m=1.5, ir_enabled=False,
                           send_to_server=lambda *args: deliveries.append(args))
        snaps = {
            1: {"position": (0.0, 0.0, 0.0)},
            2: {"position": (1.0, 0.0, 0.0)},
            3: {"position": (2.0, 0.0, 0.0)},
            4: {"position": (3.0, 0.0, 0.0)},
        }
        radio._originate_relay(1, 1, b"telemetry", snaps, 1.0)
        self.assertEqual(radio.stats["relay_max_hops"], 3)
        self.assertEqual(len(deliveries), 1)
        gateway, raw, relayed = deliveries[0]
        pkt = unpack_relay(raw)
        self.assertEqual(gateway, 4)
        self.assertEqual(pkt["hops"], 3)
        self.assertTrue(relayed)

    def test_default_supports_sixteen_hops(self):
        deliveries = []
        radio = SwarmRadio(range_m=1.5, ir_enabled=False,
                           send_to_server=lambda *args: deliveries.append(args))
        snaps = {
            i: {"position": (float(i - 1), 0.0, 0.0)}
            for i in range(1, 18)
        }
        radio._originate_relay(1, 1, b"telemetry", snaps, 1.0)
        self.assertEqual(radio.stats["relay_max_hops"], 16)
        gateway, raw, relayed = deliveries[0]
        pkt = unpack_relay(raw)
        self.assertEqual(gateway, 17)
        self.assertEqual(pkt["hops"], 16)
        self.assertTrue(relayed)


if __name__ == "__main__":
    unittest.main()
