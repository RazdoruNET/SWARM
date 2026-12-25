"""Unit tests for the attack-first resilient tasking (DRT) layer."""

from __future__ import annotations

import math
import sys
import unittest
from collections import deque
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _p in (str(_SIM), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protocol import (  # noqa: E402
    SWARM_BATTERY_POLICY_LAST_PASS,
    SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
    SWARM_ROLE_AUTONOMOUS_SEARCH,
    SWARM_STATE_EMERGENCY_LAND,
)
from resilient_tasking import (  # noqa: E402
    DegradationLevel,
    FSM_ENGAGE,
    FSM_EVADE,
    FSM_EXECUTE,
    FSM_LAND,
    FSM_SEARCH,
    MissionLease,
    ResilientTasking,
    sign_lease,
)
from swarm_intellect import SwarmConfig, SwarmMind  # noqa: E402
from swarm_radio import SwarmRadio  # noqa: E402


class FakeMaze:
    def __init__(self, rows=3, cols=3, cell_size=1.7):
        self.rows = rows
        self.cols = cols
        self.cell_size = cell_size
        self.x0 = -cols * cell_size * 0.5
        self.y0 = -rows * cell_size * 0.5
        self.start_center = self.cell_center(rows // 2, cols // 2)
        self.open_east = [[c + 1 < cols for c in range(cols)]
                          for _ in range(rows)]
        self.open_north = [[r + 1 < rows for _ in range(cols)]
                           for r in range(rows)]

    def cell_center(self, row, col):
        return (self.x0 + (col + 0.5) * self.cell_size,
                self.y0 + (row + 0.5) * self.cell_size)

    def point_to_cell(self, x, y):
        col = int(math.floor((x - self.x0) / self.cell_size))
        row = int(math.floor((y - self.y0) / self.cell_size))
        return (row, col)


@dataclass
class FakeMannequin:
    mannequin_id: int
    x: float
    y: float
    body_id: int = -1
    surrendered: bool = False


class FakeScenario:
    def __init__(self, maze, mannequins):
        self.maze = maze
        self.mannequins = list(mannequins)
        self.objective_xy = maze.start_center
        self.reachable_cells = {
            (r, c) for r in range(maze.rows) for c in range(maze.cols)}

    def is_threat(self, mq):
        return not mq.surrendered

    def bfs_path(self, a, b):
        if a == b:
            return [a]
        queue = deque([a])
        parent = {a: None}
        while queue:
            cell = queue.popleft()
            if cell == b:
                break
            r, c = cell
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
                if nb not in parent:
                    parent[nb] = cell
                    queue.append(nb)
        if b not in parent:
            return []
        path = []
        cur = b
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def update_payload_attack(self, drone, mq, now):
        pass

    def update_attack_sprint(self, drone, mq):
        pass


class FakeDrone:
    def __init__(self, drone_id, x, y, yaw_cw_deg=0.0):
        self.drone_id = drone_id
        self.position = (x, y, 0.5)
        self.yaw_cw_deg = yaw_cw_deg
        self.battery_mv = 8000
        self.dead_hand = True
        self.autonomous_role = 0
        self.training_assess = False
        self.training_chase = False
        self.training_sprint = False
        self.payload_run = False
        self.training_target = None


def _mind(maze, mannequins, drone_ids=(1,), **cfg):
    scenario = FakeScenario(maze, mannequins)
    config = SwarmConfig(**cfg) if cfg else SwarmConfig()
    return SwarmMind(maze, scenario, list(drone_ids),
                     launch_xy=maze.cell_center(1, 1), config=config)


class ResilienceUnitTests(unittest.TestCase):
    def test_lease_epoch_is_monotonic(self):
        rt = ResilientTasking([1])
        lease = MissionLease("m1", 2, "assault", 1, 0, 1)
        self.assertTrue(rt.issue_lease(lease, 0.0))
        self.assertFalse(rt.issue_lease(
            MissionLease("m1", 1, "assault", 1, 0, 1), 0.1))
        self.assertFalse(rt.issue_lease(
            MissionLease("m1", 2, "assault", 1, 0, 1), 0.2))
        self.assertEqual(rt.lease_epoch(1), 2)

    def test_expired_lease_is_rejected_and_removed(self):
        rt = ResilientTasking([1])
        lease = MissionLease("m1", 2, "assault", 1, 0, 1,
                             lease_ttl_s=0.5, issued_at=10.0)
        self.assertTrue(rt.issue_lease(lease, 10.0))
        self.assertIsNotNone(rt.lease_for(1))
        rt._last_now = 10.6
        self.assertIsNone(rt.lease_for(1))
        self.assertEqual(rt.lease_epoch(1), -1)

    def test_lease_signature_is_verified_when_key_is_configured(self):
        key = b"unit-test-lease-key"
        rt = ResilientTasking([1], lease_auth_key=key)
        lease = MissionLease("m1", 2, "assault", 1, 0, 1)
        self.assertFalse(rt.issue_lease(lease, 0.0))
        sign_lease(lease, key)
        self.assertTrue(rt.issue_lease(lease, 0.1))
        bad = MissionLease("m1", 3, "assault", 1, 0, 1, signature="00" * 16)
        self.assertFalse(rt.issue_lease(bad, 0.2))
        self.assertEqual(rt.lease_epoch(1), 2)

    def test_degradation_hysteresis_and_physical_failsafe(self):
        rt = ResilientTasking([1], degrade_hold_s=0.5, recover_hold_s=3.0)
        kw = dict(mothership_online=False, rf_link=False, ir_link=False,
                  battery_mv=8000, active_swarm=1, total_swarm=1)
        self.assertEqual(rt.evaluate(1, 0.0, **kw),
                         DegradationLevel.NOMINAL)
        self.assertEqual(rt.evaluate(1, 0.6, **kw),
                         DegradationLevel.ISOLATED)
        # Channel recovers: recovery needs the 3 s hysteresis.
        kw["rf_link"] = True
        self.assertEqual(rt.evaluate(1, 1.0, **kw),
                         DegradationLevel.ISOLATED)
        self.assertEqual(rt.evaluate(1, 3.0, **kw),
                         DegradationLevel.ISOLATED)
        self.assertEqual(rt.evaluate(1, 4.1, **kw),
                         DegradationLevel.DEGRADED)
        # Physical incapacity is immediate and final.
        self.assertEqual(rt.evaluate(1, 4.2, physical_ok=False, **kw),
                         DegradationLevel.FAILSAFE)

    def test_fsm_engage_search_evade_and_land(self):
        rt = ResilientTasking([1], search_timeout_s=5.0, evade_hold_s=1.5)
        rt.note_target(1, 0.0, 1.0, 2.0)
        self.assertEqual(rt.update_fsm(1, 0.1, target_visible=True),
                         FSM_ENGAGE)
        self.assertEqual(rt.update_fsm(1, 0.2, target_visible=False),
                         FSM_SEARCH)
        self.assertEqual(rt.update_fsm(1, 0.3, target_visible=False,
                                       under_fire=True), FSM_EVADE)
        self.assertEqual(rt.update_fsm(1, 0.4, target_visible=True),
                         FSM_EVADE)
        self.assertEqual(rt.update_fsm(1, 2.0, target_visible=True),
                         FSM_ENGAGE)
        # Reaching search timeout falls back to the sector task.
        rt.update_fsm(1, 2.1, target_visible=False)
        self.assertEqual(rt.update_fsm(1, 7.5, target_visible=False),
                         FSM_EXECUTE)
        # FAILSAFE always forces landing.
        rt.evaluate(1, 8.0, mothership_online=False, rf_link=False,
                    ir_link=False, battery_mv=8000, physical_ok=False,
                    active_swarm=1, total_swarm=1)
        self.assertEqual(rt.update_fsm(1, 8.1, target_visible=True),
                         FSM_LAND)

    def test_sector_takeover_ring(self):
        rt = ResilientTasking([1, 2, 3])
        out = rt.sector_takeover({1, 3})
        self.assertEqual(out[3], [2])
        self.assertEqual(out[1], [])
        out = rt.sector_takeover({2})
        self.assertEqual(out[2], [1, 3])

    def test_rf_jammed_ir_fallback_link(self):
        radio = SwarmRadio(ir_enabled=True, ir_range_m=5.0)
        radio.set_rf_jammed(True, 0.0)
        a, b = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
        self.assertFalse(radio.link_ok(a, b))
        self.assertTrue(radio.resilient_link_ok(a, b, 0.0))
        self.assertFalse(radio.resilient_link_ok(a, (10.0, 0.0, 0.0), 0.0))


class AttackFirstIntegrationTests(unittest.TestCase):
    def test_low_battery_default_returns_to_charge(self):
        maze = FakeMaze()
        mind = _mind(maze, [], drone_ids=(1,), rtb_battery_mv=7250.0)
        drone = FakeDrone(1, *maze.cell_center(0, 0)[:2])
        drone.battery_mv = 7000
        mind.update(1.0, 0.1, {1: drone}, None)
        self.assertEqual(mind.mode[1], "RTB")
        self.assertEqual(drone.autonomous_role, 8)  # SWARM_ROLE_AUTONOMOUS_RTB
        self.assertIsNotNone(drone.training_target)
        self.assertEqual(mind.stats["rtb"], 1)
        mind.update(2.0, 0.1, {1: drone}, None)
        self.assertEqual(mind.degradation_level(1),
                         DegradationLevel.CRITICAL)
        self.assertEqual(mind.mode[1], "RTB")
        self.assertEqual(mind.stats["rtb"], 1)
        self.assertFalse(mind.resilience.attack_continues(1))

    def test_low_battery_at_home_enters_charge(self):
        maze = FakeMaze()
        mind = _mind(maze, [], drone_ids=(1,), rtb_battery_mv=7250.0,
                     rtb_arrive_m=0.8)
        home = maze.cell_center(1, 1)
        drone = FakeDrone(1, *home[:2])
        drone.battery_mv = 7000
        mind.update(1.0, 0.1, {1: drone}, None)
        self.assertEqual(mind.mode[1], "CHARGE")

    def test_low_battery_operator_override_last_pass(self):
        maze = FakeMaze()
        mind = _mind(maze, [], drone_ids=(1,), rtb_battery_mv=7250.0,
                     battery_policy=SWARM_BATTERY_POLICY_LAST_PASS)
        drone = FakeDrone(1, *maze.cell_center(1, 1)[:2])
        drone.battery_mv = 7000
        mind.update(1.0, 0.1, {1: drone}, None)
        self.assertEqual(mind.mode[1], "PATROL")
        mind.update(2.0, 0.1, {1: drone}, None)
        self.assertEqual(mind.degradation_level(1),
                         DegradationLevel.CRITICAL)
        self.assertTrue(mind.resilience.attack_continues(1))

    def test_physical_failure_lands_only_then(self):
        maze = FakeMaze()
        mind = _mind(maze, [], drone_ids=(1,))
        drone = FakeDrone(1, *maze.cell_center(1, 1)[:2])
        drone.state = SWARM_STATE_EMERGENCY_LAND
        mind.update(1.0, 0.1, {1: drone}, None)
        self.assertEqual(mind.fsm_state(1), FSM_LAND)
        self.assertEqual(mind.mode[1], "LAND")
        self.assertIsNone(drone.training_target)
        self.assertFalse(mind.resilience.attack_continues(1))

    def test_lost_target_triggers_search_then_patrol(self):
        maze = FakeMaze()
        mq = FakeMannequin(1, *maze.cell_center(1, 2))
        mind = _mind(maze, [mq], drone_ids=(1,), search_timeout_s=5.0)
        drone = FakeDrone(1, *maze.cell_center(1, 1)[:2], yaw_cw_deg=0.0)
        mind.update(1.0, 0.1, {1: drone}, None)
        self.assertEqual(mind.mode[1], "ENGAGE")
        mind.scenario.mannequins.clear()
        mind.contacts.clear()
        mind.update(2.0, 0.1, {1: drone}, None)
        self.assertEqual(mind.fsm_state(1), FSM_SEARCH)
        self.assertEqual(mind.mode[1], "SEARCH")
        self.assertEqual(drone.autonomous_role, SWARM_ROLE_AUTONOMOUS_SEARCH)
        self.assertIsNotNone(drone.training_target)
        mind.update(7.5, 0.1, {1: drone}, None)
        self.assertEqual(mind.fsm_state(1), FSM_EXECUTE)
        self.assertEqual(mind.mode[1], "PATROL")

    def test_under_fire_evade_overlay_and_return_to_attack(self):
        maze = FakeMaze()
        mq = FakeMannequin(1, *maze.cell_center(1, 2))
        mind = _mind(maze, [mq], drone_ids=(1,), evade_hold_s=1.5)
        drone = FakeDrone(1, *maze.cell_center(1, 1)[:2], yaw_cw_deg=0.0)
        mind.update(1.0, 0.1, {1: drone}, None)
        self.assertEqual(mind.mode[1], "ENGAGE")
        drone.evading_until = 2.0
        mind.update(1.2, 0.1, {1: drone}, None)
        self.assertEqual(mind.fsm_state(1), FSM_EVADE)
        self.assertEqual(mind.mode[1], "EVADE")
        drone.evading_until = -1e9
        mind.update(2.8, 0.1, {1: drone}, None)
        self.assertEqual(mind.fsm_state(1), FSM_ENGAGE)
        self.assertEqual(mind.mode[1], "ENGAGE")

    def test_lost_drone_sector_is_taken_over_by_ring(self):
        maze = FakeMaze()
        mind = _mind(maze, [], drone_ids=(1, 2, 3))
        d1 = FakeDrone(1, *maze.cell_center(1, 0)[:2])
        d3 = FakeDrone(3, *maze.cell_center(1, 2)[:2])
        mind.update(1.0, 0.1, {1: d1, 3: d3}, None)
        self.assertEqual(len(mind._sector_cells(1)), 3)
        self.assertEqual(len(mind._sector_cells(3)), 6)
        self.assertEqual(len(set(mind._sector_cells(3))), 6)

    def test_accept_lease_newer_epoch_controls_altitude(self):
        maze = FakeMaze()
        mind = _mind(maze, [], drone_ids=(1,))
        lease = MissionLease("m1", 5, "assault", 1, 0, 0,
                             altitude_layer_mm=650)
        self.assertTrue(mind.accept_lease(lease, 1.0))
        self.assertFalse(mind.accept_lease(
            MissionLease("m1", 4, "assault", 1, 0, 0), 1.1))
        drone = FakeDrone(1, *maze.cell_center(1, 1)[:2])
        drone.altitude_layer_mm = 350
        mind.update(1.2, 0.1, {1: drone}, None)
        self.assertEqual(drone.altitude_layer_mm, 650)

    def test_lease_battery_policy_override(self):
        maze = FakeMaze()
        mind = _mind(maze, [], drone_ids=(1,), rtb_battery_mv=7250.0)
        lease = MissionLease("m1", 2, "assault", 1, 0, 0,
                             battery_policy=SWARM_BATTERY_POLICY_LAST_PASS)
        self.assertTrue(mind.accept_lease(lease, 1.0))
        self.assertEqual(mind.battery_policy_for(1),
                         SWARM_BATTERY_POLICY_LAST_PASS)
        drone = FakeDrone(1, *maze.cell_center(1, 1)[:2])
        drone.battery_mv = 7000
        mind.update(1.2, 0.1, {1: drone}, None)
        self.assertEqual(mind.mode[1], "PATROL")
        self.assertTrue(mind.resilience.attack_continues(1))
        # Invalid policy is rejected and does not advance the epoch.
        bad = MissionLease("m1", 3, "assault", 1, 0, 0, battery_policy=99)
        self.assertFalse(mind.accept_lease(bad, 2.0))
        self.assertEqual(mind.resilience.lease_epoch(1), 2)


if __name__ == "__main__":
    unittest.main()
