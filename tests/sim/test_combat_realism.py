"""Regression tests for physical collisions, mothership loss and EW effects."""

from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "sim"), str(_ROOT / "shared")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pybullet as p  # noqa: E402

from maze_builder import MazeBuilder  # noqa: E402
from swarm_intellect import SwarmConfig, SwarmMind  # noqa: E402
from training_scenario import TrainingScenario  # noqa: E402
from virtual_drone import (  # noqa: E402
    DRONE_HULL_HP,
    VirtualDrone,
    assign_mixed_roles,
)


class _ImpactDrone:
    """Minimal drone for collision registration."""

    def __init__(self, drone_id=1):
        self.drone_id = drone_id
        self.body_id = -1
        self.position = (0.0, 0.0, 0.6)
        self.velocity = (0.0, 0.0, 0.0)
        self.swarm_role = "ram"
        self.collisions = 0

    def register_collision(self, now):
        self.collisions += 1


class CombatRealismTests(unittest.TestCase):
    def setUp(self):
        self.client = p.connect(p.DIRECT)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client)
        p.setTimeStep(0.01, physicsClientId=self.client)

    def tearDown(self):
        p.disconnect(physicsClientId=self.client)

    def _maze(self, scale=1.0):
        return MazeBuilder(self.client).build("apartment", seed=11, scale=scale)

    def _scenario(self, maze=None, **kwargs):
        maze = maze or self._maze()
        params = dict(rng=random.Random(3), count=2, armed_ratio=1.0,
                      mannequin_speed=0.55, shooters=0)
        params.update(kwargs)
        return TrainingScenario(self.client, maze, **params)

    def test_ram_staggers_human_instead_of_teleporting(self):
        sc = self._scenario()
        mq = sc.mannequins[0]
        drone = _ImpactDrone()
        drone.position = (mq.x - 0.4, mq.y, 0.55)
        old_pos = (mq.x, mq.y)
        sc._register_hit(drone, mq, 1.0, 1.4, 0.5 * 0.42 * 1.4 * 1.4,
                         source="RAM")
        self.assertEqual(drone.collisions, 1)
        self.assertFalse(mq.down)
        self.assertTrue(sc.is_threat(mq))
        self.assertEqual(sc.armed_hits, 1)
        self.assertGreater(mq.stagger_until, 1.0)
        self.assertGreater(mq.stagger_vx, 0.0)  # pushed away from the drone
        for i in range(1, 6):
            sc.update_motion(1.0 + i * 0.01, 0.01)
        self.assertGreater(mq.x, old_pos[0])
        self.assertNotAlmostEqual(mq.x, old_pos[0], places=3)
        # Still a live threat, not collapsed or respawned at the entry.
        self.assertTrue(sc.is_threat(mq))
        self.assertEqual((mq.row, mq.col), sc.maze.point_to_cell(mq.x, mq.y))

    def test_attacker_reaching_mothership_destroys_it_without_killing_him(self):
        maze = self._maze()
        sc = self._scenario(maze=maze, assault=True, assault_headstart=0.0)
        mq = sc.mannequins[0]
        mq.x, mq.y = sc.objective_xy
        mq.row, mq.col = sc.objective_cell
        mq.path.clear()
        mq.stagger_until = mq.shock_until = 0.0
        mq.down = False
        entry = mq.entry_cell
        sc.update_motion(2.0, 0.01)
        self.assertTrue(sc.mothership_destroyed)
        self.assertFalse(sc.mothership_alive)
        self.assertFalse(sc.mothership_online)
        self.assertEqual(sc.breaches, 1)
        self.assertTrue(mq.mothership_kill_done)
        self.assertTrue(sc.is_threat(mq))
        self.assertNotEqual((mq.row, mq.col), entry)
        self.assertAlmostEqual(mq.x, sc.objective_xy[0], places=2)
        self.assertAlmostEqual(mq.y, sc.objective_xy[1], places=2)
        # A second attacker cannot score a second mothership kill.
        other = sc.mannequins[1]
        other.x, other.y = sc.objective_xy
        other.row, other.col = sc.objective_cell
        other.path.clear()
        sc.update_motion(2.1, 0.01)
        self.assertEqual(sc.breaches, 1)

    def test_enemy_fire_damages_and_shoots_down_drones(self):
        sc = self._scenario(shooters=1)
        mq = sc.mannequins[0]
        mq.shooter = True
        mq.track_id = 1
        fake = SimpleNamespace(
            drone_id=1, body_id=-1, position=(mq.x + 4.0, mq.y, 1.0),
            velocity=(0.0, 0.0, 0.0), hull_hp=DRONE_HULL_HP,
            shot_down=False, training_target=None, training_sprint=False,
            training_chase=False, training_assess=False)
        calls = []

        def apply_damage(amount, now):
            calls.append(amount)
            fake.hull_hp = max(0.0, fake.hull_hp - amount)
            if fake.hull_hp <= 0.0:
                fake.shot_down = True
                return True
            return False

        fake.apply_damage = apply_damage
        dummy = SimpleNamespace(evade_enabled=True, suppress_until=0.0,
                                training_evade_until=0.0, training_evade_dir=(0, 0),
                                evasion_triggers=0)
        sc._suppress_drone = lambda d, m, t: setattr(dummy, "suppress_until", t)
        sc.rng = SimpleNamespace(gauss=lambda *a: 0.0)
        now = 5.0
        for _ in range(4):
            fake.position = (mq.x + 4.0, mq.y, 1.0)
            mq.track_hist = [(now, fake.position, (0.0, 0.0, 0.0))]
            sc._fire_shot(mq, now, [fake])
            now += 0.05
        self.assertEqual(len(calls), 4)
        self.assertEqual(sc.gun_hits, 4)
        self.assertTrue(fake.shot_down)
        self.assertEqual(sc.drone_losses, 1)
        # No further damage after the drone is down.
        sc._fire_shot(mq, now, [fake])
        self.assertEqual(len(calls), 4)

    def test_flash_and_smoke_disable_optics_then_fallback_recovers(self):
        drone = VirtualDrone(1, self.client, (0.0, 0.0, 0.55))
        self.assertTrue(drone.optics_available(0.0))
        drone.apply_flash(1.0, 2.5)
        self.assertFalse(drone.optics_available(1.2))
        self.assertTrue(drone.backup_sensors_active(1.2))
        self.assertEqual(drone.sensor_failures, 1)
        # A second effect during blindness does not double-count the failure.
        drone.apply_smoke(1.5, 3.0)
        self.assertEqual(drone.sensor_failures, 1)
        self.assertFalse(drone.optics_available(4.0))
        self.assertTrue(drone.optics_available(4.6))
        self.assertFalse(drone.backup_sensors_active(4.6))

        drone.apply_damage(DRONE_HULL_HP, 5.0)
        self.assertTrue(drone.shot_down)
        self.assertFalse(drone.optics_available(20.0))
        self.assertFalse(drone.backup_sensors_active(20.0))

    def test_training_role_mix_is_three_pyro_ram_shock(self):
        class FakeDrone:
            def __init__(self, i):
                self.drone_id = i
                self.pyro_payload = False

            def install_pyro_payload(self):
                self.pyro_payload = True

        drones = [FakeDrone(i) for i in range(1, 6)]
        assigned = assign_mixed_roles(drones)
        self.assertEqual(list(assigned.values()).count("ram"), 1)
        self.assertEqual(list(assigned.values()).count("pyro"), 3)
        self.assertEqual(list(assigned.values()).count("shock"), 1)
        self.assertEqual(list(assigned.values()).count("scout"), 0)
        pyros = [d for d in drones if d.swarm_role == "pyro"]
        self.assertEqual(len(pyros), 3)
        self.assertTrue(all(d.pyro_payload for d in pyros))

    def test_larger_location_scale_and_direct_intercept_route(self):
        small = self._maze(scale=1.0)
        large = self._maze(scale=1.5)
        self.assertGreater(large.cols, small.cols)
        self.assertGreater(large.rows, small.rows)
        sc = self._scenario(maze=large, assault=True)
        start = sc.objective_cell
        goal = max(sc.reachable_cells,
                   key=lambda c: math.hypot(
                       large.cell_center(*c)[0] - sc.objective_xy[0],
                       large.cell_center(*c)[1] - sc.objective_xy[1]))
        fake = SimpleNamespace(position=(sc.objective_xy[0], sc.objective_xy[1], 0.5))
        wps = sc.fast_intercept_waypoints(fake, goal)
        self.assertTrue(wps)
        self.assertTrue(all(w.tactic == "intercept" for w in wps))
        self.assertTrue(all(w.hold_s == 0.0 for w in wps))
        self.assertTrue(all(w.speed_mps >= 1.5 for w in wps))

    def test_flashbang_is_thrown_explodes_and_kicks_the_drone(self):
        sc = self._scenario(shooters=0)
        mq = sc.mannequins[0]
        start = (mq.x + 2.4, mq.y + 0.4, 0.55)
        drone = VirtualDrone(1, self.client, start)
        drone._read_pose()
        p.resetBaseVelocity(drone.body_id, (0.0, 0.0, 0.0),
                            (0.0, 0.0, 0.0), physicsClientId=self.client)
        self.assertTrue(drone.optics_available(1.0))
        sc._throw_flash(mq, SimpleNamespace(position=drone.position,
                                            velocity=(0.0, 0.0, 0.0)),
                        [drone], 1.0)
        self.assertEqual(len(sc._flash_grenades), 1)
        g = sc._flash_grenades[0]
        self.assertLess(math.hypot(g["x"] - mq.x, g["y"] - mq.y), 0.6)
        self.assertEqual(sc.drone_blinds, 0)
        self.assertTrue(drone.optics_available(1.05))
        now = 1.0
        for _ in range(180):
            now += 0.01
            sc._update_grenades(now, [drone])
            if sc.flash_explosions:
                break
        self.assertEqual(sc.flash_explosions, 1)
        self.assertGreaterEqual(sc.flash_pushes, 1)
        self.assertFalse(drone.optics_available(now + 0.02))
        lin, _ = p.getBaseVelocity(drone.body_id, physicsClientId=self.client)
        self.assertGreater(math.sqrt(sum(v * v for v in lin)), 0.5)

    def test_flash_countermeasure_shortens_blindness_with_cooldown(self):
        drone = VirtualDrone(1, self.client, (0.0, 0.0, 0.55))
        drone.apply_flash(1.0, 2.8)
        self.assertEqual(drone.flash_countermeasures, 1)
        self.assertAlmostEqual(drone.optics_blind_until,
                               1.0 + 2.8 * 0.45, places=4)
        self.assertFalse(drone.optics_available(1.5))
        self.assertTrue(drone.optics_available(2.5))
        drone.apply_flash(3.0, 2.8)
        self.assertEqual(drone.flash_countermeasures, 1)  # cooldown active
        self.assertAlmostEqual(drone.optics_blind_until, 3.0 + 2.8, places=4)

    def test_blinded_drone_continues_attack_via_em_and_swarm(self):
        sc = self._scenario(shooters=0)
        mq = sc.mannequins[0]
        cand = None
        for cell in sc.reachable_cells:
            x, y = sc.maze.cell_center(*cell)
            d = math.hypot(x - mq.x, y - mq.y)
            if 1.5 <= d <= 4.5:
                cand = (x, y)
                break
        self.assertIsNotNone(cand)
        drone = VirtualDrone(1, self.client, (cand[0], cand[1], 0.55))
        drone._read_pose()
        drone.apply_flash(0.0, 10.0)
        self.assertFalse(drone.optics_available(1.0))
        self.assertTrue(drone.electromagnetic_available(1.0))
        mind = SwarmMind(sc.maze, sc, [1], launch_xy=sc.maze.start_center,
                         config=SwarmConfig())
        self.assertFalse(mind._can_see(drone, mq.x, mq.y, 1.0, mq.body_id))
        self.assertTrue(mind._em_detect(drone, mq, 1.0))
        mind._local_detect({1: drone}, 1.0)
        self.assertIn(mq.mannequin_id, mind.contacts)
        self.assertEqual(mind.contacts[mq.mannequin_id].get("sensor"), "em")
        assignment = mind._assign({1: drone}, 1.0)
        self.assertEqual(assignment.get(1), mq.mannequin_id)

    def test_unstable_policy_weights_fall_back_to_heuristic(self):
        import numpy as np
        from policy_runtime import combat_weights_in_trust_region
        from train_policy import default_policy_weights

        drone = VirtualDrone(1, self.client, (0.0, 0.0, 0.55))
        drone._read_pose()
        bad = np.full((3, 10), 39.0)
        bad[2, :] = 260.0
        self.assertFalse(combat_weights_in_trust_region(bad))
        self.assertTrue(combat_weights_in_trust_region(default_policy_weights()))
        drone.policy_weights = bad
        roll, pitch, yaw, throttle = drone._training_guidance(
            0.01, (1.0, 0.0, 0.55))
        for value in (roll, pitch, yaw, throttle):
            self.assertTrue(math.isfinite(value))
        self.assertTrue(drone._unstable_policy_reported)

    def test_collision_impact_damps_spin(self):
        drone = VirtualDrone(1, self.client, (0.0, 0.0, 0.55))
        p.resetBaseVelocity(drone.body_id, (0.0, 0.0, 0.0),
                            (0.0, 0.0, 5.0), physicsClientId=self.client)
        drone.register_collision(1.0)
        _lin, ang = p.getBaseVelocity(drone.body_id,
                                      physicsClientId=self.client)
        self.assertLess(abs(ang[2]), 2.0)
        self.assertFalse(drone.training_sprint)

    def test_hunt_uses_direct_intercept_not_room_sweep(self):
        maze = self._maze()
        sc = self._scenario(maze=maze, count=2, assault=False,
                            shooters=0, robot_dogs=0)
        spawn = maze.spawn_positions(1)[0]
        drone = VirtualDrone(1, self.client, spawn)
        drone.force_autonomous(0.0)
        sc.guide_drone(drone, 0.0)
        state = sc._guidance.get(1)
        self.assertIsNotNone(state)
        self.assertEqual(state.get("cqb_tactic"), "intercept")
        self.assertTrue(all(w.tactic == "intercept"
                            for w in state.get("waypoints", [])))

    def test_robot_dogs_are_armed_automatic_and_never_surrender(self):
        sc = self._scenario(robot_dogs=2)
        dogs = [m for m in sc.mannequins if m.is_robot]
        self.assertEqual(len(dogs), 2)
        self.assertTrue(sc.enemy_fire_enabled)
        human_speed = sc.mannequins[0].speed
        for dog in dogs:
            self.assertTrue(dog.armed)
            self.assertTrue(dog.shooter)
            self.assertTrue(dog.rifle_auto)
            self.assertFalse(dog.can_surrender)
            self.assertGreater(dog.speed, human_speed)
            self.assertFalse(sc.surrender_mannequin(dog, 1.0))
            self.assertTrue(sc.is_threat(dog))
        dog = dogs[0]
        # A thrown flashbang explodes and blinds the robot dog's rifle sight.
        sc._throw_flash(sc.mannequins[0],
                        SimpleNamespace(position=(dog.x, dog.y, 0.6)),
                        [], 1.0)
        self.assertEqual(len(sc._flash_grenades), 1)
        sc._flash_grenades[0].update(x=dog.x, y=dog.y, z=0.5)
        sc._explode_flash(sc._flash_grenades[0], 1.2, [])
        self.assertGreater(dog.optics_blind_until, 1.2)
        # A ram staggers the heavy quadruped without destroying it.
        drone = _ImpactDrone()
        drone.position = (dog.x - 0.4, dog.y, 0.55)
        sc._register_hit(drone, dog, 2.0, 1.5, 0.5, source="RAM")
        self.assertTrue(sc.is_threat(dog))
        self.assertFalse(dog.down)
        self.assertEqual(drone.collisions, 1)
        # Muzzle sits at the back-mounted rifle height, not human chest height.
        self.assertLess(sc._muzzle_pos(dog)[2], 0.9)

    def test_enemies_hear_noisy_drone_and_move_toward_sound(self):
        sc = self._scenario(shooters=0)
        mq = sc.mannequins[0]
        cand = []
        for cell in sc.reachable_cells:
            x, y = sc.maze.cell_center(*cell)
            d = math.hypot(x - mq.x, y - mq.y)
            if 4.0 <= d <= 8.0:
                cand.append((d, x, y))
        self.assertTrue(cand)
        _d, x, y = min(cand)
        fake = SimpleNamespace(
            drone_id=1, body_id=-1, position=(x, y, 0.55),
            velocity=(0.0, 0.0, 0.0), motors_actual=[1900, 1900, 1900, 1900],
            shot_down=False)
        before = math.hypot(mq.x - x, mq.y - y)
        sc.update_fire(1.0, [fake])
        self.assertGreater(mq.heard_until, 1.0)
        self.assertGreater(sc.hearing_contacts, 0)
        for i in range(60):
            now = 1.0 + i * 0.01
            sc.update_fire(now, [fake])
            sc.update_motion(now, 0.01)
        after = math.hypot(mq.x - x, mq.y - y)
        self.assertTrue(mq.investigating)
        self.assertLess(after, before - 0.05)
        # Silent or shot-down drones are not heard.
        sc2 = self._scenario(shooters=0)
        fake.motors_actual = [0, 0, 0, 0]
        sc2.update_fire(1.0, [fake])
        self.assertEqual(sc2.hearing_contacts, 0)
        self.assertFalse(sc2.mannequins[0].investigating)
        fake.motors_actual = [1900, 1900, 1900, 1900]
        fake.shot_down = True
        sc2.update_fire(1.0, [fake])
        self.assertEqual(sc2.hearing_contacts, 0)


if __name__ == "__main__":
    unittest.main()
