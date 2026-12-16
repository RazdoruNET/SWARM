"""Tests for the guarded-owner raid scenario (real PyBullet bodies)."""

from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _p in (str(_SIM), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pybullet as p  # noqa: E402

from maze_builder import MazeBuilder  # noqa: E402
from raid_scenario import (  # noqa: E402
    MOTHERSHIP_SHOTS,
    SHOCK_STUN_S,
    RaidScenario,
)


class _FakeDrone:
    """Minimal stand-in for VirtualDrone in shock/dispatch checks."""

    def __init__(self, drone_id, pos, role="shock"):
        self.drone_id = drone_id
        self.position = pos
        self.velocity = (0.0, 0.0, 0.0)
        self.swarm_role = role
        self.forward = (1.0, 0.0, 0.0)
        self.training_target = None
        self.training_sprint = False
        self.training_assess = False
        self.training_chase = False
        self.payload_run = False


class RaidScenarioTest(unittest.TestCase):
    def setUp(self):
        self.client = p.connect(p.DIRECT)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client)
        p.setTimeStep(0.01, physicsClientId=self.client)
        self.maze = MazeBuilder(self.client).build(
            "apartment", seed=11, scale=1.0)
        rooms = [self.maze.point_to_cell(*c)
                 for c in self.maze.room_centers]
        self.owner_cell = max(
            rooms, key=lambda rc: self.maze.cell_center(*rc)[0]
            + self.maze.cell_center(*rc)[1])
        self.mothership_cell = min(
            rooms, key=lambda rc: self.maze.cell_center(*rc)[0]
            - self.maze.cell_center(*rc)[1])
        mx, my = self.maze.cell_center(*self.mothership_cell)
        self.saboteur_cell = min(
            [c for c in self._room_cells(self.mothership_cell)],
            key=lambda c: abs(math.hypot(
                self.maze.cell_center(*c)[0] - mx,
                self.maze.cell_center(*c)[1] - my) - 3.4))

    def tearDown(self):
        p.disconnect(physicsClientId=self.client)

    def _room_cells(self, cell):
        room = [cell]
        seen = {cell}
        stack = [cell]
        while stack:
            r, c = stack.pop()
            nbrs = []
            if c + 1 < self.maze.cols and self.maze.open_east[r][c]:
                nbrs.append((r, c + 1))
            if c - 1 >= 0 and self.maze.open_east[r][c - 1]:
                nbrs.append((r, c - 1))
            if r + 1 < self.maze.rows and self.maze.open_north[r][c]:
                nbrs.append((r + 1, c))
            if r - 1 >= 0 and self.maze.open_north[r - 1][c]:
                nbrs.append((r - 1, c))
            for nb in nbrs:
                if nb in self.maze.room_cells and nb not in seen:
                    seen.add(nb)
                    room.append(nb)
                    stack.append(nb)
        return room

    def _scenario(self, **kwargs):
        params = dict(
            rng=random.Random(7), assault_count=3, mannequin_speed=0.8,
            entry_delay_s=3.0, owner_cell=self.owner_cell,
            mothership_cell=self.mothership_cell,
            saboteur_post_cell=self.saboteur_cell, shooters=2)
        params.update(kwargs)
        return RaidScenario(self.client, self.maze, **params)

    # ------------------------------------------------------------- checks
    def test_intruders_are_inert_until_the_breach(self):
        sc = self._scenario()
        self.assertEqual(sc.threats_left(), 0)
        self.assertTrue(sc.entry_delay_s > 0.0)
        for _ in range(300):  # 3.0 s
            sc.update_motion(0.0, 0.01)
        self.assertEqual(sc.threats_left(), 0)
        # Breach: the assault team (not the saboteur) becomes a threat.
        sc.update_motion(sc.entry_delay_s + 0.01, 0.01)
        self.assertEqual(sc.threats_left(), 4)
        self.assertIsNot(sc.saboteur.mannequin_id, 1)

    def test_owner_patrols_then_flees(self):
        sc = self._scenario()
        owner = sc.owner
        self.assertIsNotNone(owner)
        self.assertEqual(owner.state, "patrol")
        start = (owner.x, owner.y)
        for _ in range(200):
            sc.update_raid(0.0, 0.01)
        self.assertEqual(owner.state, "patrol")
        self.assertNotAlmostEqual(owner.x, start[0], places=3)
        # Still patrolling at the breach until the update after the delay.
        for i in range(1, 40):
            sc.update_raid(sc.entry_delay_s + i * 0.01, 0.01)
        self.assertEqual(owner.state, "flee")

    def test_saboteur_destroys_the_mothership(self):
        sc = self._scenario(saboteur_fire_at=1.0)
        self.assertTrue(sc.mothership_alive)
        self.assertTrue(sc.mothership_online)
        t = 0.9
        while sc.mothership_alive and t < 6.0:
            t += 0.05
            sc.update_motion(t, 0.01)      # clears the pre-breach hold
            sc._update_mothership(t)
        self.assertFalse(sc.mothership_alive)
        self.assertFalse(sc.mothership_online)
        self.assertEqual(sc.mothership_shots, MOTHERSHIP_SHOTS)
        self.assertEqual(sc.mothership_parts, [])

    def test_shock_stun_freezes_but_keeps_threat(self):
        sc = self._scenario()
        sc.update_motion(sc.entry_delay_s + 0.01, 0.01)
        mq = [m for m in sc.mannequins if m.mannequin_id != sc.saboteur_id][0]
        drone = _FakeDrone(4, (mq.x - 1.0, mq.y, 0.55))
        sc._update_shock(4.0, [drone])
        self.assertEqual(sc.shock_zaps, 1)
        self.assertAlmostEqual(sc.stunned_until[mq.mannequin_id],
                               4.0 + SHOCK_STUN_S, places=5)
        self.assertTrue(sc.is_threat(mq))  # still a target for the rammers
        pos = (mq.x, mq.y)
        for i in range(30):  # 0.3 s of stunned walking
            sc.update_motion(4.05 + i * 0.01, 0.01)
        self.assertAlmostEqual(mq.x, pos[0], places=3)
        self.assertAlmostEqual(mq.y, pos[1], places=3)
        # Cooldown prevents an immediate second zap.
        sc._update_shock(4.2, [drone])
        self.assertEqual(sc.shock_zaps, 1)

    def test_neutralisation_is_permanent(self):
        sc = self._scenario()
        drone = _FakeDrone(1, (0.0, 0.0, 0.5), role="ram")
        for mq in list(sc.mannequins):
            sc._register_hit(drone, mq, 5.0, 1.2, 0.3, source="RAM")
        self.assertEqual(sc.pending_enemies(), 0)
        self.assertTrue(sc.all_neutralized())
        for mq in sc.mannequins:
            self.assertFalse(sc.is_threat(mq))
            self.assertGreater(mq.down_until, 1e9)
        # A second hit on an already downed intruder is ignored.
        sc._register_hit(drone, sc.mannequins[0], 6.0, 1.2, 0.3, source="RAM")
        self.assertEqual(sc.armed_hits, len(sc.mannequins))

    def test_saboteur_holds_post_then_retreats(self):
        sc = self._scenario(saboteur_fire_at=1.0)
        self.assertEqual((sc.saboteur.row, sc.saboteur.col),
                         sc.saboteur_post_cell)
        self.assertEqual(len(sc.saboteur.path), 0)
        t = 0.5
        while sc.mothership_alive and t < 6.0:
            t += 0.05
            sc.update_motion(t, 0.01)
            sc._update_mothership(t)
        self.assertTrue(sc._saboteur_retreat)
        self.assertGreater(len(sc.saboteur.path), 0)


if __name__ == "__main__":
    unittest.main()
