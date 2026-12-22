"""Tests for STL frame physics, weather, racing, evasion, PVO and mag training."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p

_ROOT = Path(__file__).resolve().parents[1]
_SIM = _ROOT / "sim"
_SHARED = _ROOT / "shared"
for _p in (str(_SIM), str(_SHARED), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import frame_model  # noqa: E402
import mag_training  # noqa: E402
import racing  # noqa: E402
import racing_policy  # noqa: E402
import evasion_policy  # noqa: E402
import evasion_scenarios  # noqa: E402
import train_all_cycle  # noqa: E402
import virtual_drone  # noqa: E402
import weather  # noqa: E402
from evasion_scenarios import (  # noqa: E402
    ALL_ATTACK_TYPES,
    run_evasion_drone_episode,
    run_evasion_melee_episode,
)
from solo_pvo import run_solo_pvo_episode  # noqa: E402
from threat_senses import ThreatEntity, ThreatSensorSuite  # noqa: E402
from train_policy import default_policy_weights  # noqa: E402


def _floor_client():
    client = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=client)
    p.setTimeStep(0.01, physicsClientId=client)
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[40, 40, 0.05],
                                 physicsClientId=client)
    floor = p.createMultiBody(0, col, basePosition=[0, 0, -0.05],
                              physicsClientId=client)
    p.setCollisionFilterGroupMask(floor, -1, 1, 5, physicsClientId=client)
    return client


class FrameAndWeatherTests(unittest.TestCase):
    def test_stl_frame_geometry_matches_uploaded_models(self):
        # Outer dimensions come from the actual 180x180x24 mm STL shell.
        self.assertAlmostEqual(frame_model.FRAME.outer_size_m[0], 0.180, places=3)
        self.assertAlmostEqual(frame_model.FRAME.outer_size_m[1], 0.180, places=3)
        self.assertAlmostEqual(frame_model.FRAME.height_m, 0.024, places=3)
        self.assertAlmostEqual(frame_model.FRAME.motor_offset_x_m, 0.0471, places=3)
        self.assertAlmostEqual(frame_model.FRAME.motor_offset_y_m, 0.0481, places=3)
        self.assertAlmostEqual(frame_model.FRAME.duct_radius_m, 0.0424, places=3)
        self.assertGreater(len(frame_model.FRAME.stl_areas_cm2), 3)
        self.assertTrue(all(a > 50.0 for a in frame_model.FRAME.stl_areas_cm2))
        ixx, iyy, izz = frame_model.FRAME.inertia_diag_kg_m2
        self.assertGreater(ixx, 0.0)
        self.assertGreater(iyy, 0.0)
        self.assertGreater(izz, max(ixx, iyy))
        heavier = frame_model.frame_inertia_diagonal(0.70)
        self.assertGreaterEqual(heavier[0], ixx)

    def test_weather_is_deterministic_and_calm_indoors(self):
        for scene in ("labyrinth_1", "apartment", "stairwell",
                      "underground_parking", "entrance"):
            w = weather.weather_for_scene(scene, 11)
            self.assertEqual(w.name, "calm")
            self.assertEqual(w.wind_at(1.0), (0.0, 0.0, 0.0))
        names = {weather.weather_for_scene("outdoor", s).name for s in range(6)}
        self.assertGreaterEqual(len(names), 5)
        self.assertIn("storm", names)
        self.assertIn("rain", names)
        w1 = weather.weather_for_scene("outdoor", 11)
        w2 = weather.weather_for_scene("outdoor", 11)
        self.assertEqual(w1, w2)
        self.assertEqual(w1.wind_at(2.5), w2.wind_at(2.5))
        self.assertNotEqual(w1.wind_at(2.5), w1.wind_at(3.5))
        self.assertGreater(w1.tof_noise_scale(), 1.5)
        self.assertLess(w1.visual_range_factor(), 1.0)
        self.assertLess(w1.acoustic_range_factor(), 1.0)

    def test_drone_uses_stl_geometry_fixed_thrust_and_weather(self):
        client = _floor_client()
        try:
            d = virtual_drone.VirtualDrone(1, client, (0, 0, 0.55))
            self.assertAlmostEqual(d.motor_offset_x, frame_model.FRAME.motor_offset_x_m)
            self.assertAlmostEqual(d.duct_radius, frame_model.FRAME.duct_radius_m)
            self.assertAlmostEqual(d.duct_height, frame_model.FRAME.duct_height_m)
            d.set_mass(0.68)
            # Propulsion hardware does not get stronger with payload.
            self.assertAlmostEqual(d.max_total_thrust,
                                   2.0 * frame_model.BASE_MASS_KG * 9.81)
            d.set_weather(weather.CALM)
            d.force_autonomous(0.0)
            d.training_target = (8.0, 0.0, 0.55)
            for i in range(350):
                t = (i + 1) * 0.01
                d.step_control(t, 0.01, None, d.training_target)
                p.stepSimulation(physicsClientId=client)
                d._read_pose()
            # Heavy airframe remains airborne via mass-compensated throttle.
            self.assertGreater(d.position[2], 0.25)
            self.assertGreater(d.nav.last_throttle, 600.0)
            # Switching to storm weather injects real wind into the physics.
            d.set_weather(weather.weather_for_scene("outdoor", 11))
            for i in range(10):
                t = 3.5 + (i + 1) * 0.01
                d.step_control(t, 0.01, None, d.training_target)
                p.stepSimulation(physicsClientId=client)
            self.assertGreater(math.hypot(*d.last_wind[:2]), 0.5)
        finally:
            p.disconnect(physicsClientId=client)


class RacingTests(unittest.TestCase):
    def test_racing_policy_shape_and_feature_contract(self):
        self.assertEqual(racing_policy.RACING_SHAPE, (3, 12))
        w = racing_policy.default_racing_weights()
        self.assertEqual(np.asarray(w).shape, (3, 12))
        feats = racing_policy.racing_features(
            t_fwd_m=2.0, t_right_m=-1.0, v_fwd_mps=3.0, v_right_mps=0.0,
            front_mm=1400, left_mm=800, right_mm=500, down_mm=520,
            yaw_err_deg=-15.0, mass_kg=0.56, turn_ahead=0.5)
        self.assertEqual(len(feats), 12)
        vf, vr, yaw, pitch, roll = racing_policy.racing_apply(
            racing_policy.default_racing_weights(), feats)
        self.assertGreater(vf, 0.0)
        self.assertLessEqual(abs(yaw), racing_policy.YAW_MAX_DPS + 1e-6)
        self.assertLessEqual(abs(pitch), racing_policy.TILT_MAX_DEG + 1e-6)
        self.assertLessEqual(abs(roll), racing_policy.TILT_MAX_DEG + 1e-6)
        clipped = racing_policy.clip_racing_weights(np.full((3, 12), 1e6))
        self.assertTrue(np.all(np.asarray(clipped) <= 320.0))

    def test_race_course_route_and_weighted_weather_episode(self):
        client = p.connect(p.DIRECT)
        try:
            maze = racing._ensure_scene(client, "labyrinth_1", 7)
            course = racing.RaceCourse.build(maze)
            self.assertGreaterEqual(len(course.cells), 4)
            # Consecutive route cells are open maze neighbours.
            for a, b in zip(course.cells, course.cells[1:]):
                self.assertIn(b, racing._cell_neighbors(maze, a))
        finally:
            p.disconnect(physicsClientId=client)
        r1 = racing.run_race_episode(
            racing_policy.default_racing_weights(),
            {"scene": "outdoor", "seed": 11}, duration=2.5)
        r2 = racing.run_race_episode(
            racing_policy.default_racing_weights(),
            {"scene": "outdoor", "seed": 11}, duration=2.5)
        self.assertEqual(r1["weather"], "storm")
        self.assertAlmostEqual(r1["race_mass_kg"], r2["race_mass_kg"])
        self.assertIn(r1["race_mass_kg"], racing.RACE_MASSES)
        self.assertIn("race_gates", r1)
        self.assertIn("race_top_speed", r1)
        self.assertGreaterEqual(r1["race_gates"] + r1["race_progress_m"], 0.0)
        self.assertTrue(math.isfinite(r1["reward"]))
        # Different seeds cover different mass/weather configs.
        masses = set()
        for seed in (0, 1, 2, 3, 4, 5):
            ep = racing.run_race_episode(
                racing_policy.default_racing_weights(),
                {"scene": "outdoor", "seed": seed}, duration=1.2)
            masses.add(ep["race_mass_kg"])
        self.assertGreaterEqual(len(masses), 4)


class SensesEvasionAndPvoTests(unittest.TestCase):
    def test_sensor_fusion_uses_mag_visual_acoustic(self):
        client = _floor_client()
        try:
            d = virtual_drone.VirtualDrone(1, client, (0, 0, 0.6))
            d.force_autonomous(0.0)
            enemy = ThreatEntity("e1", "drone_fpv", (2.0, 1.0, 0.9),
                                 magnetic_moment=1.0, mag_freq_hz=2150.0)
            suite = ThreatSensorSuite(client, occluders=set(), seed=1)
            for k in range(70):
                t = (k + 1) * 0.02
                d.step_control(t, 0.02)
                p.stepSimulation(physicsClientId=client)
                d._read_pose()
                tracks = suite.update(d, [enemy], t, 0.02, weather.CALM)
            self.assertGreater(suite.fusion.magnetic_observations, 0)
            self.assertGreater(suite.fusion.acoustic_observations, 0)
            self.assertGreater(len(tracks), 0)
            tr = suite.fusion.most_urgent(d.position, 1.4)
            self.assertIsNotNone(tr)
            px, py, pz = tr.position_at(1.4)
            self.assertLess(math.hypot(px - 2.0, py - 1.0), 1.6)
            self.assertIn("magnetic", tr.sources)
            self.assertIn("acoustic", tr.sources)
        finally:
            p.disconnect(physicsClientId=client)

    def test_evasion_drone_scenario_smoke(self):
        client = p.connect(p.DIRECT)
        try:
            maze = racing._ensure_scene(client, "labyrinth_1", 7)
            path = evasion_scenarios._bfs_path(maze, (0, maze.cols),
                                               (maze.rows, 0))
            self.assertTrue(path)
            for r, c in path:
                self.assertTrue(0 <= r < maze.rows and 0 <= c < maze.cols)
        finally:
            p.disconnect(physicsClientId=client)
        spec = SimpleNamespace(attackers=2)
        r = run_evasion_drone_episode(
            spec, evasion_policy.default_evasion_weights(),
            {"scene": "labyrinth_1", "seed": 7}, duration=2.5)
        self.assertGreater(r["sensor_mag_obs"], 0)
        self.assertGreater(r["sensor_audio_obs"], 0)
        self.assertEqual(r["evade_runs"], r["evade_hits"] + r["evade_dodges"] +
                         r["evade_strikes"])
        self.assertIn("evade_strikes", r)
        self.assertTrue(math.isfinite(r["reward"]))

    def test_evasion_default_policy_counterattacks_in_open_scene(self):
        spec = SimpleNamespace(attackers=2)
        r = run_evasion_drone_episode(
            spec, evasion_policy.default_evasion_weights(),
            {"scene": "outdoor", "seed": 44}, duration=8.0)
        self.assertGreaterEqual(r["evade_strikes"], 1.0)
        self.assertEqual(r["evade_runs"], r["evade_hits"] + r["evade_dodges"] +
                         r["evade_strikes"])

    def test_evasion_melee_covers_all_attack_types(self):
        self.assertEqual(set(ALL_ATTACK_TYPES),
                         {"stick", "club", "pipe", "stone", "brick", "fist", "leg"})
        spec = SimpleNamespace(attackers=3)
        r = run_evasion_melee_episode(
            spec, evasion_policy.default_evasion_weights(),
            {"scene": "labyrinth_1", "seed": 7}, duration=8.0)
        self.assertGreater(r["evade_attacks"], 5)
        self.assertEqual(int(r["evade_types"]), len(ALL_ATTACK_TYPES))
        self.assertGreater(r["sensor_audio_obs"], 0)
        self.assertGreaterEqual(r["evade_dodges"], 0)
        self.assertTrue(math.isfinite(r["reward"]))

    def test_solo_pvo_onboard_and_perimeter_modes(self):
        weights = default_policy_weights()
        for mode in ("onboard", "perimeter"):
            spec = SimpleNamespace(attackers=2, detection_mode=mode)
            r = run_solo_pvo_episode(
                spec, weights, {"scene": "labyrinth_1", "seed": 7},
                duration=3.0)
            self.assertGreater(r["sensor_mag_obs"], 0)
            self.assertGreater(r["sensor_audio_obs"], 0)
            self.assertTrue(math.isfinite(r["reward"]))
            if mode == "perimeter":
                self.assertGreater(r["perimeter_fixes"], 0)
                self.assertGreater(r["sensor_perimeter_obs"], 0)
                self.assertEqual(r["perimeter_nodes"], 6.0)
                self.assertGreater(r["perimeter_error_m"], 0.0)
        # Solo PVO must actually intercept, not just orbit the asset.
        spec = SimpleNamespace(attackers=2, detection_mode="onboard")
        r = run_solo_pvo_episode(
            spec, weights, {"scene": "labyrinth_1", "seed": 7},
            duration=5.0)
        self.assertGreaterEqual(r["solo_intercepts"], 1)
        self.assertEqual(r["solo_breaches"], 0)
        self.assertEqual(r["victory"], 1.0)


class TrainingCycleExtensionTests(unittest.TestCase):
    def test_existing_scenario_order_preserved_and_new_appended(self):
        keys = [s.key for s in train_all_cycle.SCENARIOS]
        self.assertEqual(keys[:7], [
            "assault_guided", "assault_autonomous", "assault_fire",
            "assault_payload", "hunt_guided", "hunt_autonomous", "pvo"])
        for k in ("solo_pvo_onboard", "solo_pvo_perimeter", "mag_detector",
                  "evade_drone", "evade_melee", "race_maze"):
            self.assertIn(k, keys)
        by_key = {s.key: s for s in train_all_cycle.SCENARIOS}
        self.assertEqual(by_key["solo_pvo_onboard"].detection_mode, "onboard")
        self.assertEqual(by_key["solo_pvo_perimeter"].detection_mode, "perimeter")
        self.assertEqual(by_key["race_maze"].policy_profile, "racing")
        self.assertEqual(by_key["evade_melee"].policy_profile, "evasion")

    def test_cycle_locations_include_robot_dogs_and_dog_assault(self):
        self.assertIn("dog_assault",
                      {s.key for s in train_all_cycle.SCENARIOS})
        dog_spec = [s for s in train_all_cycle.SCENARIOS
                    if s.key == "dog_assault"][0]
        self.assertGreaterEqual(int(dog_spec.robot_dogs or 0), 1)
        for loc in train_all_cycle.LOCATIONS:
            self.assertGreaterEqual(int(loc.get("robot_dogs", 0)), 1,
                                    loc["name"])

    def test_pvo_tuning_is_trainable_and_stage_writes_policy(self):
        from air_defense import PvoScenario, PVO_TUNING_DEFAULT, PVO_TUNING_HIGH
        import train_all_cycle

        client = p.connect(p.DIRECT)
        try:
            from maze_builder import MazeBuilder
            maze = MazeBuilder(client).build("apartment", seed=11, scale=1.0)
            tuned = list(PVO_TUNING_DEFAULT)
            tuned[4] = 24.0
            pvo = PvoScenario(client, maze, tuning=tuned)
            self.assertAlmostEqual(pvo.missile_speed, 24.0, places=3)
            self.assertLessEqual(pvo.fuse_radius_m, PVO_TUNING_HIGH[6])
        finally:
            p.disconnect(physicsClientId=client)

        spec = [s for s in train_all_cycle.SCENARIOS if s.key == "pvo"][0]
        cond = dict([c for c in train_all_cycle.LOCATIONS
                     if c["name"] == "apartment"][0])
        cond["pvo_seconds"] = 8.0
        args = SimpleNamespace(seed=31, population=2, elites=1,
                               pvo_enemies=2, episode_seconds=1.0)
        with tempfile.TemporaryDirectory() as td:
            md = Path(td)
            res = train_all_cycle.run_pvo_stage(
                spec, cond, args, lambda: 0.0, md)
            self.assertIsNotNone(res)
            self.assertEqual(int(res["row"]["generation"]), 1)
            self.assertIn("train_best", res["row"])
            self.assertTrue((md / "cycle" / "checkpoint_pvo.npz").exists())
            self.assertTrue((md / "cycle" / "policy_pvo.npz").exists())
            ck = np.load(str(md / "cycle" / "checkpoint_pvo.npz"))
            self.assertEqual(ck["policy_weights"].shape[0], 8)

    def test_profile_checkpoints_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            md = Path(td)
            for profile in ("combat", "racing", "evasion"):
                base = train_all_cycle.default_profile_weights(profile)
                sigma = train_all_cycle.default_profile_sigma(profile)
                path = md / f"checkpoint_{profile}.npz"
                train_all_cycle.save_npz_atomic(
                    path, mean=base, sigma=sigma, generation=np.array(3),
                    best_weights=base, best_reward=np.array(1.0),
                    policy_weights=base, policy_val_reward=np.array(0.5))
                ckpt = train_all_cycle.load_scenario_checkpoint(path, profile)
                self.assertIsNotNone(ckpt, profile)
                self.assertEqual(ckpt["mean"].shape,
                                 train_all_cycle.profile_shape(profile))
                self.assertEqual(ckpt["generation"], 3)

    def test_checkpoint_outside_trust_region_resets_to_prior(self):
        with tempfile.TemporaryDirectory() as td:
            bad = np.full((3, 10), 39.0)
            bad[2, :] = 260.0
            path = Path(td) / "checkpoint_combat.npz"
            train_all_cycle.save_npz_atomic(
                path, mean=bad, sigma=np.ones((3, 10)),
                generation=np.array(5), best_weights=bad,
                best_reward=np.array(100.0), policy_weights=bad,
                policy_val_reward=np.array(10.0))
            ckpt = train_all_cycle.load_scenario_checkpoint(path, "combat")
            self.assertIsNotNone(ckpt)
            self.assertEqual(ckpt["generation"], 5)
            self.assertTrue(np.allclose(
                ckpt["policy_weights"],
                train_all_cycle.default_profile_weights("combat")))
            self.assertTrue(
                train_all_cycle.combat_weights_in_trust_region(ckpt["mean"]))

    def test_saturated_evasion_checkpoint_resets_to_prior(self):
        with tempfile.TemporaryDirectory() as td:
            bad = np.full((4, 15), 60.0)
            path = Path(td) / "checkpoint_evasion.npz"
            train_all_cycle.save_npz_atomic(
                path, mean=bad, sigma=np.ones((4, 15)),
                generation=np.array(7), best_weights=bad,
                best_reward=np.array(100.0), policy_weights=bad,
                policy_val_reward=np.array(10.0))
            ckpt = train_all_cycle.load_scenario_checkpoint(path, "evasion")
            self.assertIsNotNone(ckpt)
            self.assertEqual(ckpt["generation"], 7)
            self.assertTrue(np.allclose(
                ckpt["policy_weights"],
                train_all_cycle.default_profile_weights("evasion")))
            self.assertTrue(
                evasion_policy.evasion_weights_in_trust_region(ckpt["mean"]))

    def test_history_migration_adds_new_fields(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "history.csv"
            old_fields = ["timestamp", "step", "scenario"]
            path.write_text("timestamp,step,scenario\n"
                            "2026-01-01 00:00:00,1,assault_guided\n",
                            encoding="utf-8")
            train_all_cycle._migrate_history(path)
            header = path.read_text(encoding="utf-8").splitlines()[0]
            fields = header.split(",")
            self.assertEqual(fields, train_all_cycle.HISTORY_FIELDS)
            self.assertIn("weather", fields)
            self.assertIn("race_mass_kg", fields)
            self.assertIn("sensor_mag_obs", fields)
            body = path.read_text(encoding="utf-8").splitlines()[1]
            self.assertIn("assault_guided", body)

    def test_mag_training_generation_saves_tuning(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "mag_tuned.json"
            res = mag_training.train_mag_generation(
                None, gen=1, population=2, elites=1, seed=31,
                tuning_path=tp)
            self.assertTrue(tp.exists())
            self.assertGreater(res["metrics"]["generation"], 0)
            self.assertTrue(math.isfinite(res["metrics"]["train_best"]))
            loaded = mag_training.load_tuning(tp)
            for variant in ("onboard", "perimeter"):
                self.assertGreater(loaded[variant]["threshold_db"], 0.0)
                self.assertGreater(loaded[variant]["alert_min_conf"], 0.0)


if __name__ == "__main__":
    unittest.main()
