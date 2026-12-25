"""Training scenarios: drone swarm vs armed mannequins.

Two behaviours share the same mannequin bodies and white-flag logic:

* patrol/hunt (``--training``): drones fly through the maze and ram armed
  mannequins that patrol random BFS routes;
* building assault (``assault=True`` / ``--assault``): mannequins emulate an
  assault on the building core (the maze launch room).  Attackers spawn at
  far perimeter cells and advance along BFS paths toward the objective; the
  mixed-role drone swarm must intercept them before they breach.  Breaches
  and interceptions are counted and attackers keep coming in waves.

Unarmed decoys are visual-only (collision group mask is zero), so drones
physically impact only armed mannequins and maze geometry.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import pybullet as p

from cqb_tactics import (
    CqbPlanner,
    CqbWaypoint,
    advance_waypoints,
    apply_waypoint,
)
from swarm_vision import DEFAULT_HALF_FOV_DEG, in_camera_cone

# One-way ramming sprint: enabled only on the short final straight leg while
# the target is inside a narrow forward cone and line of sight is clear.
RAM_SPRINT_MIN_M = 0.6
RAM_SPRINT_MAX_M = 5.0
RAM_SPRINT_KEEP_MAX_M = 6.5
RAM_SPRINT_LAUNCH_CONE_DEG = 15.0
RAM_SPRINT_KEEP_CONE_DEG = 35.0
RAM_SPRINT_Z_MIN = 0.25
RAM_SPRINT_Z_MAX = 1.30

# Special pyrotechnic payload delivery ("firecracker" toss).  The drone only
# uses it when the load is installed (--payload pyro).
PYRO_LAUNCH_MIN_M = 1.0
PYRO_LAUNCH_MAX_M = 5.5
PYRO_LAUNCH_CONE_DEG = 30.0
PYRO_KEEP_CONE_DEG = 45.0
PYRO_LOOP_TRIGGER_M = 2.4
PYRO_LOOP_TRIGGER_CONE_DEG = 15.0
PYRO_LOOP_TRIGGER_MIN_SPEED = 1.2
PYRO_LOOP_Z_MIN = 0.60
PYRO_LOOP_Z_MAX = 1.70
PYRO_DETONATE_NEAR_M = 0.9
PYRO_DETONATE_PLANE_M = 0.12
PYRO_FLIGHT_TIMEOUT_S = 2.5
PYRO_BLAST_RADIUS_M = 1.6

# Enemy gunfire suppression (--shooters N): some armed mannequins fire bursts
# at the drones; incoming rounds are detected as suppression which triggers
# evasive manoeuvring on the targeted drone.
GUN_RANGE_M = 14.0
GUN_BURST_SHOTS = 4
GUN_SHOT_INTERVAL_S = 0.11
GUN_BURST_COOLDOWN_S = 1.5
GUN_ROUND_SPEED_MPS = 180.0
GUN_DISPERSION_M = 0.24
GUN_HIT_RADIUS_M = 0.17
GUN_SUPPRESS_NEAR_M = 1.6
GUN_TRACK_TAU_S = 0.42
GUN_OBS_DELAY_S = 0.65
# Counter-attack under fire: alert hold, team split and rear-envelopment
# geometry (see VirtualDrone._counterattack_guidance).
COUNTER_ALERT_HOLD_S = 3.0
COUNTER_REAR_OFFSET_M = 1.8
TRACER_LIFE_S = 0.16

# Realistic physical collision / special-forces tactics.
STAGGER_TIME_S = 0.9
STAGGER_SPEED_MPS = 1.9
STAGGER_DECEL_MPS2 = 2.2
SHOCK_RANGE_M = 3.5
SHOCK_STUN_S = 1.7
SHOCK_COOLDOWN_S = 1.5
FLASH_RANGE_M = 7.0
FLASH_RADIUS_M = 4.2
FLASH_DURATION_S = 2.8
FLASH_COOLDOWN_S = 7.5
FLASH_FUSE_S = 1.05
FLASH_BLAST_IMPULSE_NS = 1.65
FLASH_BLAST_DAMAGE = 12.0
SMOKE_RANGE_M = 9.5
SMOKE_RADIUS_M = 3.8
SMOKE_DURATION_S = 6.0
SMOKE_COOLDOWN_S = 10.0
DRONE_GUN_DAMAGE = 15.0
# Hybrid electromagnetic accelerator drone: 15-shot magazine, then recharge.
COILGUN_AMMO_MAX = 3
COILGUN_HITS_PER_SHOT = 5  # hypervelocity coilgun round counts as 5 hits
TASER_HITS_PER_ZAP = 3
PYRO_HITS_PER_ENEMY = 3
EMAG_AMMO_MAX = COILGUN_AMMO_MAX
EMAG_RANGE_M = 14.0
EMAG_COOLDOWN_S = 0.30
EMAG_STANDOFF_M = 4.2
EMAG_TRACER_LIFE_S = 0.14
EMAG_PROJECTILE_SPEED_MPS = 22.0
COILGUN_KAMIKAZE_DIST_M = 2.0
TASER_CHARGES = 15
# Forward base / armory: payloads are picked up only by landing on the pad.
BASE_RADIUS_M = 0.60
BASE_PICKUP_ALT_M = 0.42
BASE_OPEN_DELAY_S = 0.15
BASE_STOCK_ORDER = ("coilgun", "taser", "pyro", "pyro", "pyro")
# Enemy morale/durability: humans run after 4-5 drone hits, robot dogs are
# destroyed after 9-10 hits.
ENEMY_FLEE_HITS_MIN = 4
ENEMY_FLEE_HITS_MAX = 5
ENEMY_KILL_HITS_MIN = 9
ENEMY_KILL_HITS_MAX = 10
ROBOT_DOG_DAMAGE = 12.0
ROBOT_DOG_BURST_SHOTS = 6
ROBOT_DOG_BURST_COOLDOWN_S = 1.1
ROBOT_DOG_BLIND_SCALE = 0.75
HEARING_RANGE_HUMAN_M = 14.0
HEARING_RANGE_DOG_M = 17.0
HEARING_HOLD_S = 1.4
HEARING_REPATH_S = 0.55
HEARING_WALL_ATTEN = 0.45
TACTIC_BOUND_PERIOD_S = 1.6
TACTIC_HOLD_FRACTION = 0.22


def _wrap_angle(angle: float) -> float:
    while angle > 180.0:
        angle -= 360.0
    while angle <= -180.0:
        angle += 360.0
    return angle


ARMED_TORSO_RGBA = (0.78, 0.12, 0.08, 1.0)
ARMED_WEAPON_RGBA = (0.10, 0.10, 0.12, 1.0)
ARMED_HEAD_RGBA = (0.72, 0.56, 0.42, 1.0)
UNARMED_TORSO_RGBA = (0.32, 0.42, 0.52, 1.0)
UNARMED_HEAD_RGBA = (0.62, 0.55, 0.48, 1.0)
LEG_RGBA = (0.20, 0.22, 0.28, 1.0)
WHITE_FLAG_RGBA = (1.0, 1.0, 1.0, 1.0)
FLAG_POLE_RGBA = (0.16, 0.16, 0.18, 1.0)


@dataclass
class Mannequin:
    mannequin_id: int
    armed: bool
    body_id: int
    row: int
    col: int
    x: float
    y: float
    yaw_rad: float = 0.0
    speed: float = 0.55
    path: Deque[Tuple[int, int]] = field(default_factory=deque)
    hits: int = 0
    cooldown_until: float = 0.0
    can_surrender: bool = False
    surrendered: bool = False
    recognized: bool = False
    surrender_time: float = 0.0
    recognized_time: float = 0.0
    weapon_body_id: int = -1
    flag_body_id: int = -1
    entry_cell: Optional[Tuple[int, int]] = None
    start_dist_m: float = 0.0
    down: bool = False
    down_until: float = 0.0
    dead: bool = False
    fleeing: bool = False
    escaped: bool = False
    flee_time: float = 0.0
    escape_cell: Optional[Tuple[int, int]] = None
    flee_threshold: int = 0
    kill_threshold: int = 10
    shooter: bool = False
    fire_cooldown: float = 0.0
    burst_left: int = 0
    burst_next: float = 0.0
    track_id: int = 0
    track_x: float = 0.0
    track_y: float = 0.0
    track_z: float = 0.0
    track_vx: float = 0.0
    track_vy: float = 0.0
    track_vz: float = 0.0
    track_time: float = 0.0
    track_hist: List[Tuple[float, Tuple[float, float, float],
                           Tuple[float, float, float]]] = field(default_factory=list)
    stagger_until: float = 0.0
    stagger_vx: float = 0.0
    stagger_vy: float = 0.0
    stagger_repath: bool = False
    shock_until: float = 0.0
    mothership_kill_done: bool = False
    flash_left: int = 0
    smoke_left: int = 0
    flash_cooldown: float = 0.0
    smoke_cooldown: float = 0.0
    cover_until: float = 0.0
    bound_offset: float = 0.0
    is_robot: bool = False
    rifle_auto: bool = False
    optics_blind_until: float = 0.0
    heard_x: float = 0.0
    heard_y: float = 0.0
    heard_until: float = 0.0
    hearing_level: float = 0.0
    investigate_cell: Optional[Tuple[int, int]] = None
    investigating: bool = False
    hear_repath_at: float = 0.0
    hear_target_id: int = 0


class TrainingScenario:
    """Moves mannequins and generates waypoint guidance for the drone."""

    def __init__(self, client: int, maze, rng: Optional[random.Random] = None,
                 count: int = 3, armed_ratio: float = 0.67,
                 mannequin_speed: float = 0.55,
                 surrender_distance: float = 2.0,
                 assault: bool = False,
                 assault_headstart: float = 0.35,
                 ram_sprint: bool = True,
                 shooters: int = 0,
                 evade: bool = True,
                 endless: bool = False,
                 spawn_radius_m: float = 0.0,
                 robot_dogs: int = 0) -> None:
        self.client = client
        self.maze = maze
        self.rng = rng or random.Random(4242)
        self.mannequin_speed = float(mannequin_speed)
        self.surrender_distance = float(surrender_distance)
        self.assault = bool(assault)
        self.endless = bool(endless)
        self.spawn_radius_m = float(max(0.0, spawn_radius_m))
        self.assault_headstart = float(max(0.0, min(0.8, assault_headstart)))
        self.ram_sprint = bool(ram_sprint)
        self.sprint_launches = 0
        self.last_hit_speed = 0.0
        self.max_hit_speed = 0.0
        self.pyro_launches = 0
        self.pyro_detonations = 0
        self.pyro_hits = 0
        self.emag_shots = 0
        self.emag_hits = 0
        self.emag_recharges = 0
        self.taser_hits = 0
        self.taser_zaps = 0
        self.payload_pickups = 0
        self.payload_lost = 0
        self.kamikaze_rams = 0
        self.emag_tracers: List[Tuple[Tuple[float, float, float],
                                      Tuple[float, float, float], float]] = []
        self.enemies_dead = 0
        self.enemies_fled = 0
        self._blasts: List[Tuple[int, float]] = []
        self.evade_enabled = bool(evade)
        robot_dogs = max(0, min(6, int(robot_dogs)))
        self.robot_dog_count = robot_dogs
        self.robot_dogs_spawned = 0
        self.enemy_fire_enabled = int(shooters) > 0 or robot_dogs > 0
        self.shooter_count = max(0, int(shooters))
        self.gun_shots = 0
        self.gun_hits = 0
        self.suppressed_events = 0
        self.evasions = 0
        self._counter_shooter: Optional[Mannequin] = None
        self._counter_alert_until = -1e9
        self.tracers: List[Tuple[Tuple[float, float, float],
                                 Tuple[float, float, float], float]] = []
        self.mothership_online = True
        self.patrol_paused = False
        self.armed_hits = 0
        self.intercepted = 0
        self.breaches = 0
        self.assault_waves = 0
        self.white_flag_recognitions = 0
        self.white_flag_false_positives = 0
        self.swarm_task_active = False
        self.last_hit_time = -1e9
        self.last_breach_time = -1e9
        self.last_hit_text = ""
        self.last_white_flag_text = ""
        # Mothership / attrition / electronic-warfare counters.
        self.mothership_alive = True
        self.mothership_destroyed = False
        self.mothership_destroy_time = 0.0
        self.mothership_body_ids: List[int] = []
        self.mothership_wreck_ids: List[int] = []
        self.drone_losses = 0
        self.shock_zaps = 0
        self.flashbangs = 0
        self.smokes = 0
        self.drone_blinds = 0
        self.stagger_events = 0
        self.hearing_contacts = 0
        self.flash_explosions = 0
        self.flash_pushes = 0
        self.flash_countermeasures = 0
        self._effects: List[Tuple[int, float]] = []
        self._smoke_clouds: List[dict] = []
        self._flash_grenades: List[dict] = []

        count = max(1, min(12, int(count)))
        total_count = count + robot_dogs
        armed_count = max(1, int(round(count * max(0.0, min(1.0, armed_ratio)))))
        armed_flags = [True] * armed_count + [False] * (count - armed_count)
        self.rng.shuffle(armed_flags)

        start_cell = maze.point_to_cell(*maze.start_center)
        self.reachable_cells: Set[Tuple[int, int]] = self._reachable_from(start_cell)
        self.cqb = CqbPlanner(maze, self.reachable_cells,
                              launch_xy=getattr(maze, "start_center", None))
        self.objective_cell: Tuple[int, int] = start_cell
        self.objective_xy: Tuple[float, float] = maze.start_center
        self.objective_marker_id: int = -1
        self.entry_cells: List[Tuple[int, int]] = []
        self.entry_groups: List[List[Tuple[int, int]]] = []
        self._assault_group_cursor = 0
        self.assault_span: float = 1.0
        if self.assault:
            self._init_assault_geometry(total_count)

        used: set = set()
        self.mannequins: List[Mannequin] = []
        surrender_assigned = False
        for i in range(count):
            if self.assault:
                cell = self._assault_entry_cell(occupied=used)
            else:
                cell = self._pick_cell(start_cell, used, min_dist_cells=2,
                                       near_xy=maze.start_center,
                                       max_dist_m=self.spawn_radius_m)
            used.add(cell)
            cx, cy = maze.cell_center(*cell)
            body_id = self._create_mannequin_body(armed_flags[i], cx, cy)
            can_surrender = bool(armed_flags[i] and not surrender_assigned and
                                 not self.endless)
            if can_surrender:
                surrender_assigned = True
            mq = Mannequin(
                mannequin_id=i + 1,
                armed=armed_flags[i],
                body_id=body_id,
                row=cell[0],
                col=cell[1],
                x=cx,
                y=cy,
                speed=self.mannequin_speed,
                can_surrender=can_surrender,
                entry_cell=cell,
                start_dist_m=self._dist_to_objective(cx, cy),
                flee_threshold=self.rng.randint(ENEMY_FLEE_HITS_MIN,
                                                 ENEMY_FLEE_HITS_MAX),
                kill_threshold=self.rng.randint(ENEMY_KILL_HITS_MIN,
                                                ENEMY_KILL_HITS_MAX),
            )
            if armed_flags[i]:
                mq.weapon_body_id = self._create_weapon_body(cx, cy, 0.0)
                # Only a couple of squad members carry each grenade type.
                mq.flash_left = 1 if (i % 3 == 0) else 0
                mq.smoke_left = 1 if (i % 4 == 0) else 0
                mq.flash_cooldown = 1.0 + 0.55 * i
                mq.smoke_cooldown = 2.5 + 0.7 * i
                mq.bound_offset = (i * 0.37) % TACTIC_BOUND_PERIOD_S
            mq.flag_body_id = self._create_flag_body()
            self._sync_accessories(mq)
            if self.assault:
                self._route_to_objective(mq)
                self._apply_headstart(mq)
            self.mannequins.append(mq)

        # Quadruped combat robots with a back-mounted automatic rifle.
        for i in range(robot_dogs):
            if self.assault:
                cell = self._assault_entry_cell(occupied=used)
            else:
                cell = self._pick_cell(start_cell, used, min_dist_cells=2,
                                       near_xy=maze.start_center,
                                       max_dist_m=self.spawn_radius_m)
            used.add(cell)
            cx, cy = maze.cell_center(*cell)
            body_id = self._create_robot_dog_body(cx, cy)
            mq = Mannequin(
                mannequin_id=count + i + 1,
                armed=True,
                body_id=body_id,
                row=cell[0],
                col=cell[1],
                x=cx,
                y=cy,
                speed=self.mannequin_speed * 1.25,
                can_surrender=False,
                entry_cell=cell,
                is_robot=True,
                rifle_auto=True,
                shooter=True,
                start_dist_m=self._dist_to_objective(cx, cy),
                flee_threshold=0,
                kill_threshold=self.rng.randint(ENEMY_KILL_HITS_MIN,
                                                ENEMY_KILL_HITS_MAX),
            )
            mq.weapon_body_id = self._create_dog_rifle_body(cx, cy)
            mq.flag_body_id = -1
            mq.bound_offset = (i * 0.41) % TACTIC_BOUND_PERIOD_S
            self._sync_accessories(mq)
            if self.assault:
                self._route_to_objective(mq)
                self._apply_headstart(mq)
            self.mannequins.append(mq)
            self.robot_dogs_spawned += 1

        if self.assault:
            self._create_objective_marker()
        self.base_xy = tuple(self.objective_xy)
        self.base_radius_m = BASE_RADIUS_M
        self.base_open_time = BASE_OPEN_DELAY_S
        self.base_body_ids: List[int] = []
        self.payload_stock: List[Dict[str, object]] = []
        for kind in BASE_STOCK_ORDER:
            if kind == "coilgun":
                self.payload_stock.append(
                    {"kind": "coilgun", "ammo": COILGUN_AMMO_MAX})
            elif kind == "taser":
                self.payload_stock.append(
                    {"kind": "taser", "charges": TASER_CHARGES})
            else:
                self.payload_stock.append({"kind": "pyro"})
        self._create_base_marker()
        if self.shooter_count > 0:
            armed = [m for m in self.mannequins if m.armed and not m.is_robot]
            for mq in armed[:self.shooter_count]:
                mq.shooter = True
        self._guidance: Dict[int, Dict[str, object]] = {}
        self._selected = 0

    # ------------------------------------------------------------- assault
    def _dist_to_objective(self, x: float, y: float) -> float:
        return math.hypot(x - self.objective_xy[0], y - self.objective_xy[1])

    def _init_assault_geometry(self, count: int) -> None:
        groups: List[List[Tuple[int, int]]] = []
        for grp in getattr(self.maze, "entry_groups", None) or []:
            valid = [c for c in grp
                     if c in self.reachable_cells and c != self.objective_cell]
            if valid:
                groups.append(valid)
        if groups:
            self.entry_groups = groups
            self.entry_cells = []
            for i in range(max(len(g) for g in groups)):
                for grp in groups:
                    cell = grp[i % len(grp)]
                    if cell not in self.entry_cells:
                        self.entry_cells.append(cell)
                if len(self.entry_cells) >= max(count + 2, 6):
                    break
        else:
            cells = [(r, c) for r in range(self.maze.rows)
                     for c in range(self.maze.cols)
                     if (r, c) != self.objective_cell and
                     (r, c) in self.reachable_cells]
            cells.sort(key=lambda rc: self._dist_to_objective(
                *self.maze.cell_center(*rc)), reverse=True)
            self.entry_cells = cells[:max(count + 2, 6)]
            self.entry_groups = [self.entry_cells] if self.entry_cells else []
        far_cells = [c for grp in self.entry_groups for c in grp] or self.entry_cells
        far = max(far_cells, key=lambda rc: self._dist_to_objective(
            *self.maze.cell_center(*rc))) if far_cells else self.objective_cell
        self.assault_span = max(1.0, self._dist_to_objective(
            *self.maze.cell_center(*far)))

    def _route_to_objective(self, mq: Mannequin) -> None:
        path = self.bfs_path((mq.row, mq.col), self.objective_cell)
        mq.path = deque(path[1:]) if len(path) > 1 else deque()

    def _apply_headstart(self, mq: Mannequin) -> None:
        """Advance an attacker part-way along its route so the assault is
        already in progress at simulator start (and after R reset)."""
        if self.assault_headstart <= 0.0 or not mq.path:
            return
        path = list(mq.path)
        # Never place attackers closer than 4 cells to the core, otherwise
        # the drones cannot react before an immediate breach.
        k = min(int(len(path) * self.assault_headstart),
                max(0, len(path) - 4))
        if k <= 0:
            return
        r, c = path[k]
        cx, cy = self.maze.cell_center(r, c)
        mq.row, mq.col = r, c
        mq.x, mq.y = cx, cy
        mq.path = deque(path[k + 1:])
        if mq.path:
            nr, nc = mq.path[0]
            nx, ny = self.maze.cell_center(nr, nc)
            mq.yaw_rad = math.atan2(ny - cy, nx - cx)
        p.resetBasePositionAndOrientation(
            mq.body_id, (cx, cy, 0.0),
            p.getQuaternionFromEuler((0.0, 0.0, mq.yaw_rad)),
            physicsClientId=self.client)
        self._sync_accessories(mq)

    def _create_base_marker(self) -> None:
        """Visible loadout pad at the launch/defended core."""
        bx, by = self.base_xy
        try:
            pad = p.createVisualShape(
                p.GEOM_CYLINDER, radius=0.30, length=0.03,
                rgbaColor=(0.10, 0.48, 0.30, 0.85),
                physicsClientId=self.client)
            body = p.createMultiBody(
                baseMass=0.0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=pad, basePosition=[bx, by, 0.025],
                physicsClientId=self.client)
            self.base_body_ids.append(body)
            for i, kind in enumerate(("coilgun", "taser", "pyro")):
                ang = 2.0 * math.pi * i / 3.0
                col = ((0.75, 0.45, 0.95, 1.0) if kind == "coilgun"
                       else (0.25, 0.80, 0.95, 1.0) if kind == "taser"
                       else (0.95, 0.35, 0.12, 1.0))
                vis = p.createVisualShape(
                    p.GEOM_BOX, halfExtents=(0.055, 0.055, 0.045),
                    rgbaColor=list(col), physicsClientId=self.client)
                crate = p.createMultiBody(
                    baseMass=0.0, baseCollisionShapeIndex=-1,
                    baseVisualShapeIndex=vis,
                    basePosition=[bx + 0.24 * math.cos(ang),
                                  by + 0.24 * math.sin(ang), 0.06],
                    physicsClientId=self.client)
                self.base_body_ids.append(crate)
        except Exception:
            pass

    def _create_objective_marker(self) -> None:
        """Create the defended mothership node at the objective cell."""
        cx, cy = self.objective_xy
        self.mothership_body_ids = []
        vis = p.createVisualShape(
            p.GEOM_CYLINDER, radius=0.30, length=0.04,
            rgbaColor=[0.10, 0.45, 0.95, 1.0], physicsClientId=self.client)
        self.objective_marker_id = p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis, basePosition=[cx, cy, 0.03],
            physicsClientId=self.client)
        self.mothership_body_ids.append(self.objective_marker_id)
        # Central command node + antenna so it reads as the mothership, not a
        # simple floor marker.
        node = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[0.20, 0.14, 0.16],
            rgbaColor=[0.12, 0.25, 0.62, 1.0], physicsClientId=self.client)
        self.mothership_body_ids.append(p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=node, basePosition=[cx, cy, 0.24],
            physicsClientId=self.client))
        mast = p.createVisualShape(
            p.GEOM_CYLINDER, radius=0.025, length=0.55,
            rgbaColor=[0.35, 0.55, 0.95, 1.0], physicsClientId=self.client)
        self.mothership_body_ids.append(p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=mast, basePosition=[cx, cy, 0.65],
            physicsClientId=self.client))
        for bid in self.mothership_body_ids:
            try:
                p.setCollisionFilterGroupMask(
                    bid, -1, 0, 0, physicsClientId=self.client)
            except Exception:
                pass

    def _route_to_exit(self, mq: Mannequin) -> None:
        goal = mq.entry_cell
        if goal is None or goal == self.objective_cell:
            goal = self._assault_entry_cell(avoid_xy=(mq.x, mq.y))
            mq.entry_cell = goal
        path = self.bfs_path((mq.row, mq.col), goal)
        mq.path = deque(path[1:]) if len(path) > 1 else deque()

    def _destroy_mothership(self, mq: Mannequin, sim_now: float) -> None:
        """An attacker reached the node: destroy it and switch the swarm to
        autonomous (dead-hand) mode instead of teleporting the attacker."""
        if self.mothership_destroyed:
            return
        self.mothership_alive = False
        self.mothership_destroyed = True
        self.mothership_online = False
        self.mothership_destroy_time = sim_now
        self.breaches += 1
        self.last_breach_time = sim_now
        cx, cy = self.objective_xy
        for bid in self.mothership_body_ids:
            try:
                p.removeBody(bid, physicsClientId=self.client)
            except Exception:
                pass
        self.mothership_body_ids = []
        # Wreckage + fire/smoke visual.
        wreck_cols = [(0.18, 0.18, 0.20, 1.0), (0.45, 0.12, 0.08, 1.0),
                      (1.0, 0.45, 0.08, 0.45)]
        for dx, dy, dz, rad, col in (
                (0.0, 0.0, 0.16, 0.28, wreck_cols[0]),
                (0.22, 0.10, 0.12, 0.18, wreck_cols[1]),
                (-0.18, -0.12, 0.12, 0.16, wreck_cols[1]),
                (0.0, 0.0, 0.55, 0.30, wreck_cols[2])):
            vis = p.createVisualShape(
                p.GEOM_SPHERE, radius=rad, rgbaColor=list(col),
                physicsClientId=self.client)
            bid = p.createMultiBody(
                baseMass=0.0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis,
                basePosition=[cx + dx, cy + dy, dz],
                physicsClientId=self.client)
            self.mothership_wreck_ids.append(bid)
            try:
                p.setCollisionFilterGroupMask(bid, -1, 0, 0,
                                              physicsClientId=self.client)
            except Exception:
                pass
        mq.mothership_kill_done = True
        mq.path.clear()
        for other in self.mannequins:
            other.mothership_kill_done = True
            other.investigating = False
            other.investigate_cell = None
            other.path.clear()
            if self.is_threat(other):
                self._route_to_exit(other)
        for st in self._guidance.values():
            st["replan_at"] = -1e9
        self.last_hit_text = (
            f"MOTHERSHIP DESTROYED by attacker #{mq.mannequin_id} "
            f"at t={sim_now:.1f}s -> AUTONOMOUS MODE")
        print(f"[TRAINING] {self.last_hit_text}", flush=True)

    def _assault_entry_cell(self, avoid_xy: Optional[Tuple[float, float]] = None,
                            occupied: Optional[set] = None) -> Tuple[int, int]:
        if occupied is None:
            occupied = {(m.row, m.col) for m in self.mannequins}
        groups = self.entry_groups or ([self.entry_cells] if self.entry_cells
                                       else [[self.objective_cell]])
        candidates: List[Tuple[int, int]] = []
        n = len(groups)
        for _ in range(n):
            grp = groups[self._assault_group_cursor % n]
            self._assault_group_cursor = (self._assault_group_cursor + 1) % n
            free = [c for c in grp if c not in occupied]
            if free:
                candidates = free
                break
        if not candidates:
            candidates = self.entry_cells or [self.objective_cell]
        if avoid_xy is not None:
            def far(c: Tuple[int, int]) -> float:
                cx, cy = self.maze.cell_center(*c)
                return math.hypot(cx - avoid_xy[0], cy - avoid_xy[1])
            candidates = sorted(candidates, key=far, reverse=True)[:3]
        return self.rng.choice(candidates)

    def _respawn_attacker(self, mq: Mannequin, sim_now: float,
                          avoid_xy: Optional[Tuple[float, float]] = None,
                          count_wave: bool = True) -> None:
        cell = self._assault_entry_cell(avoid_xy=avoid_xy)
        mq.surrendered = False
        mq.recognized = False
        mq.surrender_time = 0.0
        mq.recognized_time = 0.0
        mq.down = False
        mq.down_until = 0.0
        mq.entry_cell = cell
        self._place_mannequin(mq, cell)
        self._route_to_objective(mq)
        mq.start_dist_m = self._dist_to_objective(mq.x, mq.y)
        if count_wave:
            self.assault_waves += 1
        for st in self._guidance.values():
            st["replan_at"] = -1e9

    def reset_assault(self, sim_now: float) -> None:
        """Restart the assault wave from the perimeter (hotkey R)."""
        used: set = set()
        for mq in self.mannequins:
            cell = self._assault_entry_cell(occupied=used)
            used.add(cell)
            mq.entry_cell = cell
            mq.surrendered = False
            mq.recognized = False
            mq.surrender_time = 0.0
            mq.recognized_time = 0.0
            mq.down = False
            mq.down_until = 0.0
            mq.dead = False
            mq.fleeing = False
            mq.escaped = False
            mq.flee_time = 0.0
            mq.escape_cell = None
            mq.flee_threshold = 0
            mq.hits = 0
            mq.cooldown_until = 0.0
            mq.fire_cooldown = 0.0
            mq.burst_left = 0
            mq.burst_next = 0.0
            mq.track_id = 0
            mq.track_x = 0.0
            mq.track_y = 0.0
            mq.track_z = 0.0
            mq.track_vx = 0.0
            mq.track_vy = 0.0
            mq.track_vz = 0.0
            mq.track_time = 0.0
            mq.track_hist.clear()
            mq.flash_left = 0
            mq.smoke_left = 0
            mq.stagger_until = 0.0
            mq.stagger_vx = 0.0
            mq.stagger_vy = 0.0
            mq.shock_until = 0.0
            mq.optics_blind_until = 0.0
            mq.heard_until = 0.0
            mq.investigating = False
            mq.investigate_cell = None
            mq.hear_target_id = 0
            mq.mothership_kill_done = False
            mq.flash_cooldown = 1.0 + 0.4 * mq.mannequin_id
            mq.smoke_cooldown = 2.5 + 0.5 * mq.mannequin_id
            try:
                p.setCollisionFilterGroupMask(
                    mq.body_id, -1, 2, 4 if mq.armed else 0,
                    physicsClientId=self.client)
            except Exception:
                pass
            self._place_mannequin(mq, cell)
            self._route_to_objective(mq)
            mq.start_dist_m = self._dist_to_objective(mq.x, mq.y)
        self.breaches = 0
        self.intercepted = 0
        self.armed_hits = 0
        self.stagger_events = 0
        self.hearing_contacts = 0
        self.drone_losses = 0
        self.shock_zaps = 0
        self.flashbangs = 0
        self.smokes = 0
        self.drone_blinds = 0
        self.assault_waves = 0
        self.mothership_alive = True
        self.mothership_destroyed = False
        self.mothership_destroy_time = 0.0
        for bid in self.mothership_wreck_ids:
            try:
                p.removeBody(bid, physicsClientId=self.client)
            except Exception:
                pass
        self.mothership_wreck_ids = []
        if self.assault and not self.mothership_body_ids:
            self._create_objective_marker()
        for bid, _ in self._effects:
            try:
                p.removeBody(bid, physicsClientId=self.client)
            except Exception:
                pass
        for g in self._flash_grenades:
            try:
                p.removeBody(g["body_id"], physicsClientId=self.client)
            except Exception:
                pass
        self._effects = []
        self._smoke_clouds = []
        self._flash_grenades = []
        self.flash_explosions = 0
        self.flash_pushes = 0
        self.flash_countermeasures = 0
        self.sprint_launches = 0
        self.last_hit_speed = 0.0
        self.max_hit_speed = 0.0
        self.pyro_launches = 0
        self.pyro_detonations = 0
        self.pyro_hits = 0
        self.gun_shots = 0
        self.gun_hits = 0
        self.suppressed_events = 0
        self.evasions = 0
        self._counter_shooter = None
        self._counter_alert_until = -1e9
        self.tracers.clear()
        for mq in self.mannequins:
            mq.burst_left = 0
            mq.fire_cooldown = 0.0
            mq.track_id = 0
        for body_id, _ in self._blasts:
            try:
                p.removeBody(body_id, physicsClientId=self.client)
            except Exception:
                pass
        self._blasts.clear()
        self.swarm_task_active = False
        for st in self._guidance.values():
            st["replan_at"] = -1e9

    # ------------------------------------------------------------- geometry
    def _reachable_from(self, start: Tuple[int, int]) -> Set[Tuple[int, int]]:
        """Cells reachable from start through the scene's open grid edges."""
        seen: Set[Tuple[int, int]] = {start}
        queue: Deque[Tuple[int, int]] = deque([start])
        while queue:
            cell = queue.popleft()
            for nb in self._cell_neighbors(cell):
                if 0 <= nb[0] < self.maze.rows and 0 <= nb[1] < self.maze.cols \
                        and nb not in seen:
                    seen.add(nb)
                    queue.append(nb)
        return seen

    def _cell_neighbors(self, cell: Tuple[int, int]) -> List[Tuple[int, int]]:
        r, c = cell
        nbrs: List[Tuple[int, int]] = []
        if c + 1 < self.maze.cols and self.maze.open_east[r][c]:
            nbrs.append((r, c + 1))
        if c - 1 >= 0 and self.maze.open_east[r][c - 1]:
            nbrs.append((r, c - 1))
        if r + 1 < self.maze.rows and self.maze.open_north[r][c]:
            nbrs.append((r + 1, c))
        if r - 1 >= 0 and self.maze.open_north[r - 1][c]:
            nbrs.append((r - 1, c))
        return nbrs

    def bfs_path(self, start: Tuple[int, int], goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        if self.reachable_cells and start not in self.reachable_cells:
            # A drone hovering over a parked car / blocked cell still needs a
            # route: snap the start to the nearest navigable cell.
            start = min(self.reachable_cells,
                        key=lambda c: (abs(c[0] - start[0]) + abs(c[1] - start[1]), c))
        if start == goal:
            return [start]
        queue: Deque[Tuple[int, int]] = deque([start])
        parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
        while queue:
            cell = queue.popleft()
            if cell == goal:
                break
            for nb in self._cell_neighbors(cell):
                if nb not in parent:
                    parent[nb] = cell
                    queue.append(nb)
        if goal not in parent:
            return []
        path: List[Tuple[int, int]] = []
        cur: Optional[Tuple[int, int]] = goal
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def _pick_cell(self, avoid_cell: Optional[Tuple[int, int]], used: set,
                   min_dist_cells: int = 0,
                   avoid_xy: Optional[Tuple[float, float]] = None,
                   min_dist_m: float = 0.0,
                   near_xy: Optional[Tuple[float, float]] = None,
                   max_dist_m: float = 0.0) -> Tuple[int, int]:
        candidates = []
        for r in range(self.maze.rows):
            for c in range(self.maze.cols):
                if (r, c) in used:
                    continue
                if self.reachable_cells and (r, c) not in self.reachable_cells:
                    continue
                if avoid_cell is not None:
                    if abs(r - avoid_cell[0]) + abs(c - avoid_cell[1]) < min_dist_cells:
                        continue
                if avoid_xy is not None:
                    cx, cy = self.maze.cell_center(r, c)
                    if math.hypot(cx - avoid_xy[0], cy - avoid_xy[1]) < min_dist_m:
                        continue
                if near_xy is not None and max_dist_m > 0.0:
                    cx, cy = self.maze.cell_center(r, c)
                    if math.hypot(cx - near_xy[0], cy - near_xy[1]) > max_dist_m:
                        continue
                candidates.append((r, c))
        if not candidates:
            candidates = [c for c in self.reachable_cells if c not in used]
        if not candidates:
            candidates = list(self.reachable_cells or {(0, 0)})
        return self.rng.choice(candidates)

    # ------------------------------------------------------------- PyBullet
    def _create_mannequin_body(self, armed: bool, x: float, y: float) -> int:
        # Compound humanoid: torso, head, 2 legs, 2 arms (+ weapon if armed).
        positions = [
            (0.0, 0.0, 1.05),      # torso
            (0.0, 0.0, 1.50),      # head
            (0.0, 0.075, 0.40),    # left leg
            (0.0, -0.075, 0.40),   # right leg
            (0.0, 0.21, 1.05),     # left arm
            (0.0, -0.21, 1.05),    # right arm
        ]
        shape_types = [p.GEOM_BOX, p.GEOM_SPHERE,
                       p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX]
        half_extents = [
            (0.11, 0.18, 0.28), (0, 0, 0),
            (0.055, 0.06, 0.39), (0.055, 0.06, 0.39),
            (0.045, 0.05, 0.27), (0.045, 0.05, 0.27),
        ]
        radii = [0.0, 0.105, 0.0, 0.0, 0.0, 0.0]
        lengths = [0.0] * 6
        colors = [
            ARMED_TORSO_RGBA if armed else UNARMED_TORSO_RGBA,
            ARMED_HEAD_RGBA if armed else UNARMED_HEAD_RGBA,
            LEG_RGBA, LEG_RGBA, LEG_RGBA, LEG_RGBA,
        ]

        orientations = [(0.0, 0.0, 0.0, 1.0)] * len(positions)
        col = p.createCollisionShapeArray(
            shapeTypes=shape_types,
            radii=radii,
            lengths=lengths,
            halfExtents=half_extents,
            collisionFramePositions=positions,
            collisionFrameOrientations=orientations,
            physicsClientId=self.client,
        )
        vis = p.createVisualShapeArray(
            shapeTypes=shape_types,
            radii=radii,
            lengths=lengths,
            halfExtents=half_extents,
            rgbaColors=colors,
            visualFramePositions=positions,
            visualFrameOrientations=orientations,
            physicsClientId=self.client,
        )
        body = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[x, y, 0.0],
            physicsClientId=self.client,
        )
        # group 2 = mannequins, group 4 = drones, group 1 = maze geometry.
        # Unarmed decoys get mask 0 => no physical collision with the drone.
        try:
            p.setCollisionFilterGroupMask(
                body, -1, 2, 4 if armed else 0, physicsClientId=self.client)
        except Exception:
            pass
        try:
            p.changeDynamics(body, -1, restitution=0.1, lateralFriction=0.4,
                             physicsClientId=self.client)
        except Exception:
            pass
        return body

    def _create_robot_dog_body(self, x: float, y: float) -> int:
        # Quadruped chassis: body, head, 4 legs, tail antenna, red optic.
        positions = [
            (0.0, 0.0, 0.48), (0.34, 0.0, 0.58), (0.45, 0.0, 0.60),
            (0.22, 0.14, 0.24), (0.22, -0.14, 0.24),
            (-0.22, 0.14, 0.24), (-0.22, -0.14, 0.24),
            (-0.36, 0.0, 0.62),
        ]
        shape_types = [p.GEOM_BOX, p.GEOM_BOX, p.GEOM_SPHERE,
                       p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX,
                       p.GEOM_BOX]
        half_extents = [
            (0.30, 0.16, 0.11), (0.10, 0.10, 0.08), (0, 0, 0),
            (0.045, 0.045, 0.22), (0.045, 0.045, 0.22),
            (0.045, 0.045, 0.22), (0.045, 0.045, 0.22),
            (0.035, 0.02, 0.02),
        ]
        radii = [0.0, 0.0, 0.045, 0.0, 0.0, 0.0, 0.0, 0.0]
        lengths = [0.0] * len(positions)
        colors = [
            (0.16, 0.18, 0.20, 1.0), (0.13, 0.15, 0.18, 1.0),
            (1.0, 0.15, 0.05, 1.0),
            (0.22, 0.24, 0.26, 1.0), (0.22, 0.24, 0.26, 1.0),
            (0.22, 0.24, 0.26, 1.0), (0.22, 0.24, 0.26, 1.0),
            (0.55, 0.12, 0.08, 1.0),
        ]
        orientations = [(0.0, 0.0, 0.0, 1.0)] * len(positions)
        col = p.createCollisionShapeArray(
            shapeTypes=shape_types, radii=radii, lengths=lengths,
            halfExtents=half_extents,
            collisionFramePositions=positions,
            collisionFrameOrientations=orientations,
            physicsClientId=self.client)
        vis = p.createVisualShapeArray(
            shapeTypes=shape_types, radii=radii, lengths=lengths,
            halfExtents=half_extents, rgbaColors=colors,
            visualFramePositions=positions,
            visualFrameOrientations=orientations,
            physicsClientId=self.client)
        body = p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis, basePosition=[x, y, 0.0],
            physicsClientId=self.client)
        try:
            p.setCollisionFilterGroupMask(body, -1, 2, 4,
                                          physicsClientId=self.client)
        except Exception:
            pass
        try:
            p.changeDynamics(body, -1, restitution=0.25,
                             lateralFriction=0.55,
                             physicsClientId=self.client)
        except Exception:
            pass
        return body

    def _create_dog_rifle_body(self, x: float, y: float) -> int:
        rot_y = p.getQuaternionFromEuler((0.0, math.pi / 2.0, 0.0))
        positions = [(0.0, 0.0, 0.0), (0.40, 0.0, 0.02),
                     (0.10, 0.0, -0.11), (0.04, 0.0, 0.09)]
        shape_types = [p.GEOM_BOX, p.GEOM_CYLINDER,
                       p.GEOM_BOX, p.GEOM_BOX]
        half_extents = [(0.22, 0.035, 0.055), (0, 0, 0),
                        (0.062, 0.045, 0.11), (0.10, 0.025, 0.025)]
        radii = [0.0, 0.022, 0.0, 0.0]
        lengths = [0.0, 0.55, 0.0, 0.0]
        colors = [(0.10, 0.10, 0.12, 1.0), (0.08, 0.08, 0.09, 1.0),
                  (0.12, 0.12, 0.14, 1.0), (0.16, 0.18, 0.20, 1.0)]
        orientations = [(0.0, 0.0, 0.0, 1.0), rot_y,
                        (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)]
        vis = p.createVisualShapeArray(
            shapeTypes=shape_types, halfExtents=half_extents,
            radii=radii, lengths=lengths, rgbaColors=colors,
            visualFramePositions=positions,
            visualFrameOrientations=orientations,
            physicsClientId=self.client)
        return p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis, basePosition=[x, y, 0.67],
            physicsClientId=self.client)

    def _create_weapon_body(self, x: float, y: float, yaw: float) -> int:
        vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=(0.30, 0.028, 0.035),
            rgbaColor=list(ARMED_WEAPON_RGBA), physicsClientId=self.client)
        return p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis, basePosition=[x, y, 1.02],
            physicsClientId=self.client)

    def _create_flag_body(self) -> int:
        # White "cross" cloth + pole.  Two crossed cloth panels keep the
        # white flag visible from every viewing angle of the FPV camera.
        positions = [
            (0.0, 0.0, 1.35),
            (0.24, 0.0, 1.52),
            (0.0, 0.24, 1.52),
        ]
        shape_types = [p.GEOM_BOX, p.GEOM_BOX, p.GEOM_BOX]
        half_extents = [(0.018, 0.018, 0.45), (0.24, 0.012, 0.16),
                        (0.012, 0.24, 0.16)]
        colors = [FLAG_POLE_RGBA, WHITE_FLAG_RGBA, WHITE_FLAG_RGBA]
        vis = p.createVisualShapeArray(
            shapeTypes=shape_types,
            halfExtents=half_extents,
            rgbaColors=colors,
            visualFramePositions=positions,
            physicsClientId=self.client,
        )
        body = p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis, basePosition=[0.0, 0.0, -20.0],
            physicsClientId=self.client)
        try:
            p.setCollisionFilterGroupMask(body, -1, 0, 0, physicsClientId=self.client)
        except Exception:
            pass
        return body

    @staticmethod
    def _local_to_world(mq: Mannequin, lx: float, ly: float) -> Tuple[float, float]:
        c, s = math.cos(mq.yaw_rad), math.sin(mq.yaw_rad)
        return (mq.x + lx * c - ly * s, mq.y + lx * s + ly * c)

    def _sync_accessories(self, mq: Mannequin) -> None:
        if mq.is_robot:
            if mq.weapon_body_id >= 0:
                p.resetBasePositionAndOrientation(
                    mq.weapon_body_id, (mq.x, mq.y, 0.67),
                    p.getQuaternionFromEuler((0.0, 0.0, mq.yaw_rad)),
                    physicsClientId=self.client)
            return
        if mq.weapon_body_id >= 0:
            if mq.surrendered:
                wx, wy = self._local_to_world(mq, 0.42, -0.28)
                p.resetBasePositionAndOrientation(
                    mq.weapon_body_id, (wx, wy, 0.04),
                    p.getQuaternionFromEuler((0.0, 0.0, mq.yaw_rad + 0.7)),
                    physicsClientId=self.client)
            else:
                wx, wy = self._local_to_world(mq, 0.28, -0.16)
                p.resetBasePositionAndOrientation(
                    mq.weapon_body_id, (wx, wy, 1.02),
                    p.getQuaternionFromEuler((0.0, 0.0, mq.yaw_rad)),
                    physicsClientId=self.client)
        if mq.flag_body_id >= 0:
            if mq.surrendered:
                p.resetBasePositionAndOrientation(
                    mq.flag_body_id, (mq.x, mq.y, 0.0),
                    p.getQuaternionFromEuler((0.0, 0.0, mq.yaw_rad)),
                    physicsClientId=self.client)
            else:
                p.resetBasePositionAndOrientation(
                    mq.flag_body_id, (mq.x, mq.y, -20.0),
                    (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)

    def _place_mannequin(self, mq: Mannequin, cell: Tuple[int, int]) -> None:
        mq.row, mq.col = cell
        mq.x, mq.y = self.maze.cell_center(*cell)
        mq.path.clear()
        p.resetBasePositionAndOrientation(
            mq.body_id, (mq.x, mq.y, 0.0),
            p.getQuaternionFromEuler((0.0, 0.0, mq.yaw_rad)),
            physicsClientId=self.client,
        )
        self._sync_accessories(mq)

    # ------------------------------------------------------------- movement
    def _choose_mannequin_destination(self, mq: Mannequin) -> None:
        cell = (mq.row, mq.col)
        if self.assault:
            self._route_to_objective(mq)
            return
        for _ in range(12):
            dest = self._pick_cell(None, set(), 0)
            if dest == cell:
                continue
            path = self.bfs_path(cell, dest)
            if len(path) > 1:
                mq.path = deque(path[1:])
                return
        mq.path.clear()

    def _advance_stagger(self, mq: Mannequin, sim_now: float, dt: float) -> None:
        """Move a struck human backwards; they stagger, never vanish."""
        speed = math.hypot(mq.stagger_vx, mq.stagger_vy)
        if speed > 1e-4:
            nx = mq.x + mq.stagger_vx * dt
            ny = mq.y + mq.stagger_vy * dt
            cell = self.maze.point_to_cell(nx, ny)
            if cell in self.reachable_cells:
                mq.x, mq.y = nx, ny
                mq.row, mq.col = cell
            else:
                mq.stagger_vx = 0.0
                mq.stagger_vy = 0.0
                speed = 0.0
            new_speed = max(0.0, speed - STAGGER_DECEL_MPS2 * dt)
            if speed > 1e-5 and new_speed > 0.0:
                scale = new_speed / speed
                mq.stagger_vx *= scale
                mq.stagger_vy *= scale
            else:
                mq.stagger_vx = 0.0
                mq.stagger_vy = 0.0
        p.resetBasePositionAndOrientation(
            mq.body_id, (mq.x, mq.y, 0.0),
            p.getQuaternionFromEuler((0.0, 0.0, mq.yaw_rad)),
            physicsClientId=self.client)
        self._sync_accessories(mq)
        if sim_now >= mq.stagger_until:
            mq.stagger_until = 0.0
            mq.stagger_vx = 0.0
            mq.stagger_vy = 0.0
            if mq.stagger_repath:
                mq.stagger_repath = False
                if self.mothership_destroyed or mq.mothership_kill_done:
                    self._route_to_exit(mq)
                elif self.assault:
                    self._route_to_objective(mq)
                else:
                    self._choose_mannequin_destination(mq)

    def _drone_noise(self, drone) -> float:
        if getattr(drone, "shot_down", False):
            return 0.0
        motors = getattr(drone, "motors_actual", None)
        if not motors:
            return 0.0
        try:
            avg = sum(float(m) for m in motors) / max(1, len(motors))
        except Exception:
            return 0.0
        if avg <= 1.0:
            return 0.0
        return max(0.0, min(1.5, avg / 1000.0))

    def em_signature(self, mq: Mannequin) -> float:
        """Electromagnetic/magnetic signature used when optics are blinded."""
        if mq.is_robot:
            return 1.0
        if mq.armed and not mq.surrendered:
            return 0.55
        return 0.0

    def update_hearing(self, sim_now: float, drones) -> None:
        """Enemies hear noisy drone motors, attenuate through walls, and move
        to investigate the sound even without a line of sight."""
        drones = [d for d in drones if not getattr(d, "shot_down", False)]
        if not drones:
            return
        for mq in self.mannequins:
            if not self.is_threat(mq):
                continue
            base_range = (HEARING_RANGE_DOG_M if mq.is_robot
                          else HEARING_RANGE_HUMAN_M)
            best = None
            best_score = 0.0
            for d in drones:
                noise = self._drone_noise(d)
                if noise <= 0.15:
                    continue
                dx = d.position[0] - mq.x
                dy = d.position[1] - mq.y
                dist = math.hypot(dx, dy)
                clear = True
                if dist > 0.2:
                    try:
                        res = p.rayTest([mq.x, mq.y, 0.75],
                                        list(d.position),
                                        physicsClientId=self.client)
                        if (res and res[0][0] >= 0 and
                                res[0][0] != getattr(d, "body_id", -1)):
                            clear = False
                    except Exception:
                        clear = True
                eff = base_range * min(1.35, max(0.25, noise))
                if not clear:
                    eff *= HEARING_WALL_ATTEN
                if dist > eff:
                    continue
                score = (noise * (1.0 if clear else 0.55)) / (dist + 1.0)
                if score > best_score:
                    best_score = score
                    best = (d, dist, noise, clear)
            if best is None:
                continue
            d, dist, noise, clear = best
            first = (mq.hear_target_id != int(d.drone_id) or
                     sim_now >= mq.heard_until)
            mq.heard_x = float(d.position[0])
            mq.heard_y = float(d.position[1])
            mq.hearing_level = noise
            mq.heard_until = sim_now + HEARING_HOLD_S
            mq.hear_target_id = int(d.drone_id)
            if first:
                self.hearing_contacts += 1
                who = "robot-dog" if mq.is_robot else "mannequin"
                through = "" if clear else " through wall"
                print(f"[HEAR] {who} #{mq.mannequin_id} hears "
                      f"d{d.drone_id} at {dist:.1f} m{through} "
                      f"(noise={noise:.2f}) -> investigating", flush=True)

    def update_motion(self, sim_now: float, dt: float) -> None:
        if self.patrol_paused:
            return
        for mq in self.mannequins:
            if mq.dead:
                continue
            if mq.fleeing:
                self._advance_fleeing(mq, sim_now, dt)
                continue
            if mq.surrendered:
                continue
            if sim_now < mq.shock_until:
                continue
            if sim_now < mq.stagger_until:
                self._advance_stagger(mq, sim_now, dt)
                continue
            if mq.stagger_repath:
                mq.stagger_repath = False
                if self.mothership_destroyed or mq.mothership_kill_done:
                    self._route_to_exit(mq)
                elif self.assault:
                    self._route_to_objective(mq)
                else:
                    self._choose_mannequin_destination(mq)
            if mq.investigating and sim_now >= mq.heard_until:
                mq.investigating = False
                mq.investigate_cell = None
                mq.path.clear()
                if self.mothership_destroyed or mq.mothership_kill_done:
                    self._route_to_exit(mq)
                elif self.assault:
                    self._route_to_objective(mq)
                else:
                    self._choose_mannequin_destination(mq)
            if sim_now < mq.heard_until:
                hc = self.maze.point_to_cell(mq.heard_x, mq.heard_y)
                if hc not in self.reachable_cells:
                    hc = mq.investigate_cell or (mq.row, mq.col)
                if (hc != mq.investigate_cell or
                        sim_now >= mq.hear_repath_at or not mq.path):
                    path = self.bfs_path((mq.row, mq.col), hc)
                    if len(path) > 1:
                        mq.path = deque(path[1:])
                    mq.investigate_cell = hc
                    mq.investigating = True
                    mq.hear_repath_at = sim_now + HEARING_REPATH_S
            if mq.down:
                if sim_now >= mq.down_until:
                    mq.down = False
                    if self.mothership_destroyed or mq.mothership_kill_done:
                        self._route_to_exit(mq)
                    elif self.assault:
                        self._route_to_objective(mq)
                    else:
                        self._choose_mannequin_destination(mq)
                else:
                    continue
            if self.assault and self.mothership_destroyed:
                mq.mothership_kill_done = True
                if not mq.path:
                    self._route_to_exit(mq)
            step = mq.speed * dt
            if mq.investigating:
                step *= 1.10
            elif self.assault:
                if self.mothership_destroyed:
                    step *= 1.35  # exfiltration after the node is destroyed
                elif mq.is_robot and (mq.burst_left > 0 or
                                      sim_now < mq.cover_until):
                    step *= 0.65   # robot dog keeps advancing while firing
                elif mq.burst_left > 0 or sim_now < mq.cover_until:
                    step *= 0.12   # crouch/aim or throw grenade
                else:
                    phase = ((sim_now + mq.bound_offset) %
                             TACTIC_BOUND_PERIOD_S)
                    if phase < TACTIC_BOUND_PERIOD_S * TACTIC_HOLD_FRACTION:
                        step *= 0.12
                    else:
                        step *= 1.55
            else:
                step *= 1.15
            # Walk along the cached cell-centre path (max 3 cells per tick).
            for _ in range(3):
                if not mq.path:
                    self._choose_mannequin_destination(mq)
                    if not mq.path:
                        break
                nr, nc = mq.path[0]
                tx, ty = self.maze.cell_center(nr, nc)
                dx, dy = tx - mq.x, ty - mq.y
                dist = math.hypot(dx, dy)
                if dist <= step:
                    mq.x, mq.y = tx, ty
                    mq.row, mq.col = nr, nc
                    mq.path.popleft()
                    step -= dist
                    if step <= 1e-6:
                        break
                else:
                    mq.yaw_rad = math.atan2(dy, dx)
                    mq.x += dx / dist * step
                    mq.y += dy / dist * step
                    mq.row = int(math.floor((mq.y - self.maze.y0) / self.maze.cell_size))
                    mq.col = int(math.floor((mq.x - self.maze.x0) / self.maze.cell_size))
                    break
            p.resetBasePositionAndOrientation(
                mq.body_id, (mq.x, mq.y, 0.0),
                p.getQuaternionFromEuler((0.0, 0.0, mq.yaw_rad)),
                physicsClientId=self.client,
            )
            self._sync_accessories(mq)
            if (self.assault and not self.mothership_destroyed and
                    self.is_threat(mq) and
                    (mq.row, mq.col) == self.objective_cell and not mq.path):
                self._destroy_mothership(mq, sim_now)

    def _advance_fleeing(self, mq: Mannequin, sim_now: float,
                         dt: float) -> None:
        """A routed human flees along the shortest route away from the core."""
        if mq.escaped:
            return
        if mq.escape_cell is None:
            self._route_flee(mq)
        if not mq.path:
            if (mq.escape_cell is not None and
                    (mq.row, mq.col) == mq.escape_cell):
                mq.escaped = True
                try:
                    p.resetBasePositionAndOrientation(
                        mq.body_id, (mq.x, mq.y, -10.0),
                        (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
                    if mq.weapon_body_id >= 0:
                        p.resetBasePositionAndOrientation(
                            mq.weapon_body_id, (mq.x, mq.y, -10.0),
                            (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
                    if mq.flag_body_id >= 0:
                        p.resetBasePositionAndOrientation(
                            mq.flag_body_id, (mq.x, mq.y, -20.0),
                            (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
                except Exception:
                    pass
            return
        step = max(0.05, mq.speed * 1.9) * dt
        for _ in range(4):
            if not mq.path:
                break
            nr, nc = mq.path[0]
            tx, ty = self.maze.cell_center(nr, nc)
            dx, dy = tx - mq.x, ty - mq.y
            dist = math.hypot(dx, dy)
            if dist <= step:
                mq.x, mq.y = tx, ty
                mq.row, mq.col = nr, nc
                mq.path.popleft()
                step -= dist
                if step <= 1e-6:
                    break
            else:
                mq.yaw_rad = math.atan2(dy, dx)
                mq.x += dx / dist * step
                mq.y += dy / dist * step
                mq.row = int(math.floor((mq.y - self.maze.y0) / self.maze.cell_size))
                mq.col = int(math.floor((mq.x - self.maze.x0) / self.maze.cell_size))
                break
        try:
            p.resetBasePositionAndOrientation(
                mq.body_id, (mq.x, mq.y, 0.0),
                p.getQuaternionFromEuler((0.0, 0.0, mq.yaw_rad)),
                physicsClientId=self.client)
            self._sync_accessories(mq)
        except Exception:
            pass

    def _route_flee(self, mq: Mannequin) -> None:
        candidates = [c for c in self.reachable_cells
                      if c != self.objective_cell]
        if not candidates:
            mq.escape_cell = (mq.row, mq.col)
            return
        goal = max(candidates, key=lambda c: self._dist_to_objective(
            *self.maze.cell_center(*c)))
        mq.escape_cell = goal
        path = self.bfs_path((mq.row, mq.col), goal)
        mq.path = deque(path[1:]) if len(path) > 1 else deque()

    def _rout_mannequin(self, mq: Mannequin, sim_now: float) -> None:
        if mq.dead or mq.fleeing or mq.surrendered:
            return
        mq.fleeing = True
        mq.flee_time = sim_now
        mq.shooter = False
        mq.burst_left = 0
        mq.investigating = False
        mq.down = False
        mq.path.clear()
        self.enemies_fled += 1
        self._route_flee(mq)
        print(f"[ROUT] enemy #{mq.mannequin_id} flees after "
              f"{mq.hits} drone hits", flush=True)

    def _kill_mannequin(self, mq: Mannequin, sim_now: float) -> None:
        if mq.dead:
            return
        mq.dead = True
        mq.down = True
        mq.fleeing = False
        mq.shooter = False
        mq.burst_left = 0
        mq.path.clear()
        self.enemies_dead += 1
        try:
            p.resetBasePositionAndOrientation(
                mq.body_id, (mq.x, mq.y, -10.0),
                (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
            if mq.weapon_body_id >= 0:
                p.resetBasePositionAndOrientation(
                    mq.weapon_body_id, (mq.x, mq.y, -10.0),
                    (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
            if mq.flag_body_id >= 0:
                p.resetBasePositionAndOrientation(
                    mq.flag_body_id, (mq.x, mq.y, -20.0),
                    (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
        except Exception:
            pass
        print(f"[KILL] enemy #{mq.mannequin_id} destroyed after "
              f"{mq.hits} drone hits", flush=True)

    def teleport_mannequin(self, mq: Mannequin, cell: Tuple[int, int]) -> None:
        self._place_mannequin(mq, cell)
        self._choose_mannequin_destination(mq)

    @staticmethod
    def is_threat(mq: Mannequin) -> bool:
        return bool(mq.armed and not mq.surrendered and not mq.down and
                    not mq.dead and not mq.fleeing and not mq.escaped)

    @staticmethod
    def is_neutralized(mq: Mannequin) -> bool:
        """Permanently out of the fight (dead, routed, escaped or surrendered)."""
        return bool(mq.dead or mq.fleeing or mq.escaped or mq.surrendered)

    def adversaries_left(self) -> int:
        return sum(1 for m in self.mannequins
                   if m.armed and not self.is_neutralized(m))

    def has_adversaries(self) -> bool:
        return self.adversaries_left() > 0

    def surrender_mannequin(self, mq: Mannequin, sim_now: float,
                            reason: str = "manual") -> bool:
        if mq.is_robot or not self.is_threat(mq):
            return False
        mq.surrendered = True
        mq.surrender_time = sim_now
        mq.path.clear()
        try:
            # A surrendered mannequin is no longer a physical threat/obstacle.
            p.setCollisionFilterGroupMask(
                mq.body_id, -1, 2, 0, physicsClientId=self.client)
        except Exception:
            pass
        self._sync_accessories(mq)
        print(f"[TRAINING] mannequin #{mq.mannequin_id} DROPS WEAPON to floor "
              f"and raises WHITE FLAG ({reason})", flush=True)
        return True

    def surrender_nearest_armed(self, drone_pos: Tuple[float, float, float],
                                sim_now: float) -> Optional[Mannequin]:
        candidates = [m for m in self.mannequins if self.is_threat(m)]
        if not candidates:
            return None
        mq = min(candidates, key=lambda m: math.hypot(m.x - drone_pos[0],
                                                       m.y - drone_pos[1]))
        self.surrender_mannequin(mq, sim_now, reason="key W")
        for st in self._guidance.values():
            st["replan_at"] = -1e9
        return mq

    def surrender_next_armed(self, sim_now: float) -> Optional[Mannequin]:
        threats = [m for m in self.mannequins if self.is_threat(m)]
        if not threats:
            return None
        mq = threats[self._selected % len(threats)]
        self._selected = (self._selected + 1) % max(1, len(threats))
        self.surrender_mannequin(mq, sim_now, reason="key W")
        for st in self._guidance.values():
            st["replan_at"] = -1e9
        return mq

    def _auto_surrender_near(self, drone, sim_now: float) -> bool:
        if self.endless or self.surrender_distance <= 0.0:
            return False
        happened = False
        for mq in self.mannequins:
            if (mq.can_surrender and self.is_threat(mq) and
                    math.hypot(mq.x - drone.position[0],
                               mq.y - drone.position[1]) <= self.surrender_distance):
                if self.surrender_mannequin(mq, sim_now, reason="close approach"):
                    happened = True
        return happened

    def update_surrender(self, sim_now: float, drones) -> None:
        """Proximity-triggered white-flag surrender for all drones (used when
        the central mothership guidance is offline and SwarmMind takes over)."""
        for drone in drones:
            if self._auto_surrender_near(drone, sim_now):
                for st in self._guidance.values():
                    st["replan_at"] = -1e9

    def teleport_next_random(self, avoid_xy: Optional[Tuple[float, float]] = None) -> Mannequin:
        mq = self.mannequins[self._selected % len(self.mannequins)]
        self._selected = (self._selected + 1) % len(self.mannequins)
        cell = self._pick_cell(None, set(), 0, avoid_xy=avoid_xy, min_dist_m=2.5)
        self.teleport_mannequin(mq, cell)
        return mq

    def scatter_all(self, avoid_xy: Optional[Tuple[float, float]] = None) -> None:
        used: set = set()
        for mq in self.mannequins:
            cell = self._pick_cell(None, used, 0, avoid_xy=avoid_xy, min_dist_m=2.0)
            used.add(cell)
            self.teleport_mannequin(mq, cell)

    # -------------------------------------------------------------- guidance
    def _choose_armed_target(self, drone_pos: Tuple[float, float, float],
                             drone_cell: Tuple[int, int]) -> Tuple[Optional[Mannequin], List[Tuple[int, int]]]:
        best_mq = None
        best_path: List[Tuple[int, int]] = []
        best_len = 10**9
        for mq in self.mannequins:
            if not self.is_threat(mq):
                continue
            path = self.bfs_path(drone_cell, (mq.row, mq.col))
            if not path:
                continue
            score = len(path) * 1000.0 + math.hypot(mq.x - drone_pos[0], mq.y - drone_pos[1])
            if score < best_len:
                best_len = score
                best_mq = mq
                best_path = path
        return best_mq, best_path

    def observe_white_flag(self, drone, sim_now: float) -> bool:
        """Use the drone's onboard FPV white-flag detector to assess surrender."""
        det = getattr(drone, "white_flag", None)
        if det is None or not det.found:
            return False
        if (sim_now - det.timestamp) > 0.8:
            return False
        pending = [m for m in self.mannequins
                   if m.surrendered and not m.recognized]
        if not pending:
            # A previously recognized white flag is still visible: not a
            # false positive, just already-assessed non-threat.
            if not any(m.surrendered for m in self.mannequins):
                self.white_flag_false_positives += 1
            return False
        mq = min(pending, key=lambda m: math.hypot(m.x - drone.position[0],
                                                    m.y - drone.position[1]))
        mq.recognized = True
        mq.recognized_time = sim_now
        self.white_flag_recognitions += 1
        self.last_white_flag_text = (
            f"WHITE FLAG recognized mannequin #{mq.mannequin_id} "
            f"conf={det.confidence:.2f} -> NON-THREAT")
        print(f"[TRAINING] {self.last_white_flag_text}", flush=True)
        drone.training_assess = False
        if self.endless and self.assault:
            self._respawn_attacker(mq, sim_now, count_wave=True)
        for st in self._guidance.values():
            st["replan_at"] = -1e9
        return True

    def has_line_of_sight(self, start, end, ignore_body_id: int = -1) -> bool:
        """Raycast between two world points; walls/obstacles block the view."""
        try:
            res = p.rayTest(list(start), list(end), physicsClientId=self.client)
        except Exception:
            return True
        if not res:
            return True
        return res[0][0] in (-1, ignore_body_id)

    def can_see_point(self, drone, x: float, y: float, z: float = 1.0, *,
                      range_m: float = 3.8,
                      half_fov_deg: float = DEFAULT_HALF_FOV_DEG,
                      ignore_body_id: int = -1) -> bool:
        """Visibility test for the shared swarm vision model.

        The point must be inside the forward camera cone and range, and the
        ray from the drone nose to it must not be blocked by geometry.
        """
        pos = drone.position
        yaw = float(getattr(drone, "yaw_cw_deg", 0.0))
        if not in_camera_cone(yaw, (pos[0], pos[1]), (x, y),
                              half_fov_deg, range_m):
            return False
        dx, dy = float(x) - pos[0], float(y) - pos[1]
        dist = math.hypot(dx, dy)
        fwd = getattr(drone, "forward", None)
        if fwd is None:
            psi = math.radians(yaw)
            fwd = (math.cos(psi), -math.sin(psi))
        offset = min(0.22, 0.5 * dist)
        start = (pos[0] + fwd[0] * offset,
                 pos[1] + fwd[1] * offset,
                 max(0.15, pos[2]))
        end = (float(x), float(y), float(z))
        return self.has_line_of_sight(start, end, ignore_body_id)

    def can_see(self, drone, mq: Mannequin, *,
                range_m: float = 3.8,
                half_fov_deg: float = DEFAULT_HALF_FOV_DEG) -> bool:
        return self.can_see_point(drone, mq.x, mq.y, 1.0,
                                  range_m=range_m,
                                  half_fov_deg=half_fov_deg,
                                  ignore_body_id=getattr(mq, "body_id", -1))

    def _clear_line(self, drone, mq: Mannequin) -> bool:
        """Raycast from the drone nose to the mannequin torso."""
        fwd = getattr(drone, "forward", (1.0, 0.0, 0.0))
        start = (drone.position[0] + fwd[0] * 0.22,
                 drone.position[1] + fwd[1] * 0.22,
                 max(0.15, drone.position[2]))
        end = (mq.x, mq.y, 1.0)
        try:
            res = p.rayTest(list(start), list(end), physicsClientId=self.client)
        except Exception:
            return True
        if not res:
            return True
        hit_id = res[0][0]
        return hit_id in (-1, mq.body_id)

    def update_attack_sprint(self, drone, mq: Optional[Mannequin]) -> None:
        """Arm the one-way ram sprint only on an aimed, unobstructed leg."""
        if getattr(drone, "swarm_role", "ram") in ("pyro", "scout",
                                                    "shock", "emag"):
            drone.training_sprint = False
            return
        if getattr(drone, "payload_installed", False):
            # A drone carrying the pyrotechnic load uses the toss attack only,
            # never the ram sprint (the charge is its one-way weapon).
            drone.training_sprint = False
            return
        if (not self.ram_sprint or mq is None or drone.training_assess or
                not self.is_threat(mq)):
            drone.training_sprint = False
            return
        dx = mq.x - drone.position[0]
        dy = mq.y - drone.position[1]
        dist = math.hypot(dx, dy)
        yaw_des = math.degrees(math.atan2(-dy, dx))
        yaw_err = abs(_wrap_angle(yaw_des - drone.yaw_cw_deg))
        if drone.training_sprint:
            drone.training_target = (mq.x, mq.y, 0.55)
            if (dist > RAM_SPRINT_KEEP_MAX_M or
                    yaw_err > RAM_SPRINT_KEEP_CONE_DEG or
                    not (0.1 <= drone.position[2] <= 1.9) or
                    not self._clear_line(drone, mq)):
                drone.training_sprint = False
            return
        if not (RAM_SPRINT_MIN_M <= dist <= RAM_SPRINT_MAX_M):
            return
        if yaw_err > RAM_SPRINT_LAUNCH_CONE_DEG:
            return
        if not (RAM_SPRINT_Z_MIN <= drone.position[2] <= RAM_SPRINT_Z_MAX):
            return
        if not self._clear_line(drone, mq):
            return
        drone.training_sprint = True
        drone.training_target = (mq.x, mq.y, 0.55)
        self.sprint_launches += 1
        print(f"[TRAINING] RAM-SPRINT d{drone.drone_id} -> mannequin "
              f"#{mq.mannequin_id} at {dist:.1f} m", flush=True)

    def update_payload_attack(self, drone, mq: Optional[Mannequin],
                              sim_now: float) -> None:
        """Guided delivery run for drones carrying the pyrotechnic payload."""
        if (not getattr(drone, "payload_installed", False) or
                getattr(drone, "swarm_role", "pyro") != "pyro"):
            drone.payload_run = False
            return
        if drone.payload_released or drone.payload_detonated:
            drone.payload_run = False
            return
        if drone.payload_loop_active:
            return
        if mq is None or drone.training_assess or not self.is_threat(mq):
            drone.payload_run = False
            return
        dx = mq.x - drone.position[0]
        dy = mq.y - drone.position[1]
        dist = math.hypot(dx, dy)
        yaw_des = math.degrees(math.atan2(-dy, dx))
        yaw_err = abs(_wrap_angle(yaw_des - drone.yaw_cw_deg))
        if not drone.payload_run:
            if not (PYRO_LAUNCH_MIN_M <= dist <= PYRO_LAUNCH_MAX_M):
                return
            if yaw_err > PYRO_LAUNCH_CONE_DEG:
                return
            if not (0.3 <= drone.position[2] <= 1.7):
                return
            if not self._clear_line(drone, mq):
                return
            drone.payload_run = True
            self.pyro_launches += 1
            print(f"[TRAINING] PYRO-RUN d{drone.drone_id} -> mannequin "
                  f"#{mq.mannequin_id} at {dist:.1f} m", flush=True)
        drone.training_target = (mq.x, mq.y, 0.55)
        if (dist > PYRO_LAUNCH_MAX_M or yaw_err > PYRO_KEEP_CONE_DEG or
                not self._clear_line(drone, mq)):
            drone.payload_run = False
            return
        speed = math.hypot(drone.velocity[0], drone.velocity[1])
        if (dist <= PYRO_LOOP_TRIGGER_M and
                yaw_err <= PYRO_LOOP_TRIGGER_CONE_DEG and
                speed >= PYRO_LOOP_TRIGGER_MIN_SPEED and
                PYRO_LOOP_Z_MIN <= drone.position[2] <= PYRO_LOOP_Z_MAX):
            drone.start_payload_loop(sim_now)
            print(f"[TRAINING] PYRO-LOOP d{drone.drone_id} at {dist:.1f} m "
                  f"v={speed:.1f} m/s", flush=True)

    def _muzzle_pos(self, mq: Mannequin) -> Tuple[float, float, float]:
        if mq.is_robot:
            wx, wy = self._local_to_world(mq, 0.70, 0.0)
            return (wx, wy, 0.72)
        wx, wy = self._local_to_world(mq, 0.46, -0.16)
        return (wx, wy, 1.05)

    def _assign_counter_teams(self, drones) -> Dict[int, str]:
        """Split the live swarm into a low charge team and a high envelopment team."""
        live = [d for d in drones if not getattr(d, "shot_down", False)]
        if not live:
            return {}
        n = len(live)
        low_target = max(1, (n + 1) // 2)
        low: List[object] = []
        high: List[object] = []
        pyro: List[object] = []
        for d in live:
            role = getattr(d, "swarm_role", "ram")
            if role in ("shock", "scout"):
                high.append(d)
            elif role == "pyro":
                pyro.append(d)
            else:
                low.append(d)
        while len(low) < low_target and pyro:
            low.append(pyro.pop(0))
        high.extend(pyro)
        if n >= 2 and not high and len(low) >= 2:
            high.append(low.pop())
        if not low and high:
            low.append(high.pop(0))
        out: Dict[int, str] = {}
        for d in low:
            out[id(d)] = "low"
        for d in high:
            out[id(d)] = "high"
        return out

    def _counter_rear_point(self, mq: Mannequin) -> Tuple[float, float]:
        """Point behind the shooter (opposite its weapon facing) for envelopment."""
        yaw = float(getattr(mq, "yaw_rad", 0.0))
        ux, uy = math.cos(yaw), math.sin(yaw)
        if abs(ux) + abs(uy) < 1e-3:
            vx = mq.x - self.objective_xy[0]
            vy = mq.y - self.objective_xy[1]
            n = math.hypot(vx, vy)
            if n > 1e-3:
                ux, uy = vx / n, vy / n
            else:
                ux, uy = 1.0, 0.0
        rx = mq.x - ux * COUNTER_REAR_OFFSET_M
        ry = mq.y - uy * COUNTER_REAR_OFFSET_M
        x0 = float(getattr(self.maze, "x0", -1e9))
        x1 = float(getattr(self.maze, "x1", 1e9))
        y0 = float(getattr(self.maze, "y0", -1e9))
        y1 = float(getattr(self.maze, "y1", 1e9))
        return (min(max(rx, x0 + 0.2), x1 - 0.2),
                min(max(ry, y0 + 0.2), y1 - 0.2))

    def _broadcast_counterattack(self, sim_now: float, drones) -> None:
        """Share the under-fire alert, team split and rear point with the swarm."""
        shooter = self._counter_shooter
        if shooter is None or sim_now >= self._counter_alert_until:
            for d in drones:
                active = getattr(d, "counterattack_active", None)
                if callable(active) and active(sim_now):
                    continue
                if (hasattr(d, "clear_counterattack") and
                        getattr(d, "counter_team", None) is not None):
                    d.clear_counterattack()
            return
        if not self.is_threat(shooter):
            for d in drones:
                if hasattr(d, "clear_counterattack"):
                    d.clear_counterattack()
            return
        live = [d for d in drones if not getattr(d, "shot_down", False)]
        teams = self._assign_counter_teams(live)
        rear = self._counter_rear_point(shooter)
        ceiling = None
        high_alt = 2.0
        if getattr(self.maze, "ceiling_collision_id", None) is not None:
            wh = float(getattr(self.maze, "wall_height", 0.0))
            if wh >= 2.0:
                ceiling = wh
            else:
                high_alt = max(0.75, wh - 0.25)
        for d in live:
            if not hasattr(d, "alert_counterattack"):
                continue
            d.alert_counterattack(
                sim_now, source_xy=(float(shooter.x), float(shooter.y)),
                duration=COUNTER_ALERT_HOLD_S,
                team=teams.get(id(d), "low"),
                target_id=int(shooter.mannequin_id),
                target_xy=(float(shooter.x), float(shooter.y)),
                rear_xy=rear, ceiling_z=ceiling, high_alt_m=high_alt,
                direct=False)

    def _suppress_drone(self, drone, mq: Mannequin, sim_now: float) -> None:
        """The drone detects incoming fire; it fights back instead of fleeing."""
        self.suppressed_events += 1
        if not self.evade_enabled:
            return
        self._counter_shooter = mq
        self._counter_alert_until = max(
            self._counter_alert_until, sim_now + COUNTER_ALERT_HOLD_S)
        fresh = False
        if hasattr(drone, "alert_counterattack"):
            fresh = drone.alert_counterattack(
                sim_now, source_xy=(float(mq.x), float(mq.y)),
                duration=COUNTER_ALERT_HOLD_S, direct=True)
        elif hasattr(drone, "trigger_evasion"):
            fresh = drone.trigger_evasion(
                sim_now, duration=COUNTER_ALERT_HOLD_S,
                source_xy=(float(mq.x), float(mq.y)))
        if fresh:
            self.evasions += 1
            print(f"[FIRE] d{getattr(drone, 'drone_id', '?')} under fire from "
                  f"#{mq.mannequin_id} -> COUNTER-ATTACK", flush=True)

    def _select_gun_target(self, mq: Mannequin, drones):
        best = None
        best_dist = 1e18
        mx, my, mz = self._muzzle_pos(mq)
        for d in drones:
            if getattr(d, "shot_down", False):
                continue
            dist = math.sqrt((d.position[0] - mx) ** 2 +
                             (d.position[1] - my) ** 2 +
                             (d.position[2] - mz) ** 2)
            if dist > GUN_RANGE_M or dist < 0.8:
                continue
            try:
                res = p.rayTest([mx, my, mz], list(d.position),
                                physicsClientId=self.client)
            except Exception:
                res = []
            if res and res[0][0] not in (-1, d.body_id):
                continue
            if dist < best_dist:
                best_dist = dist
                best = d
        return best, best_dist

    def _spawn_effect(self, pos: Sequence[float], radius: float,
                      color: Sequence[float], life_s: float) -> None:
        try:
            vis = p.createVisualShape(
                p.GEOM_SPHERE, radius=float(radius),
                rgbaColor=[float(c) for c in color],
                physicsClientId=self.client)
            bid = p.createMultiBody(
                baseMass=0.0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis, basePosition=list(pos),
                physicsClientId=self.client)
            try:
                p.setCollisionFilterGroupMask(bid, -1, 0, 0,
                                              physicsClientId=self.client)
            except Exception:
                pass
            self._effects.append((bid, float(life_s)))
        except Exception:
            pass

    def _throw_flash(self, mq: Mannequin, target, drones,
                     sim_now: float) -> None:
        """Throw a real flashbang projectile; it detonates after its fuse."""
        yaw = mq.yaw_rad
        sx = mq.x + math.cos(yaw) * 0.32
        sy = mq.y + math.sin(yaw) * 0.32
        sz = 1.15
        tvel = getattr(target, "velocity", (0.0, 0.0, 0.0))
        tx = float(target.position[0]) + float(tvel[0]) * 0.35
        ty = float(target.position[1]) + float(tvel[1]) * 0.35
        tz = max(0.25, float(target.position[2]))
        horiz = math.hypot(tx - sx, ty - sy)
        flight_t = max(0.55, min(1.05, horiz / 10.0 + 0.38))
        vx = (tx - sx) / flight_t
        vy = (ty - sy) / flight_t
        vz = (tz - sz) / flight_t + 0.5 * 9.81 * flight_t
        try:
            vis = p.createVisualShape(
                p.GEOM_SPHERE, radius=0.065,
                rgbaColor=[0.30, 0.32, 0.16, 1.0],
                physicsClientId=self.client)
            bid = p.createMultiBody(
                baseMass=0.0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis, basePosition=[sx, sy, sz],
                physicsClientId=self.client)
            try:
                p.setCollisionFilterGroupMask(bid, -1, 0, 0,
                                              physicsClientId=self.client)
            except Exception:
                pass
        except Exception:
            bid = -1
        self._flash_grenades.append({
            "body_id": bid, "x": sx, "y": sy, "z": sz,
            "vx": vx, "vy": vy, "vz": vz,
            "fuse_until": sim_now + FLASH_FUSE_S,
            "last_t": sim_now, "owner": mq.mannequin_id, "exploded": False,
        })
        self.flashbangs += 1
        mq.cover_until = sim_now + 0.75
        print(f"[FLASH] mannequin #{mq.mannequin_id} throws flashbang "
              f"at ({tx:+.1f},{ty:+.1f}) fuse={FLASH_FUSE_S:.1f}s",
              flush=True)

    def _explode_flash(self, g: dict, sim_now: float, drones) -> None:
        g["exploded"] = True
        try:
            if g["body_id"] >= 0:
                p.removeBody(g["body_id"], physicsClientId=self.client)
        except Exception:
            pass
        g["body_id"] = -1
        self.flash_explosions += 1
        point = (float(g["x"]), float(g["y"]), max(0.25, float(g["z"])))
        for ok, rad, col in (
                (0.22, 1.15, (1.0, 0.97, 0.80, 0.72)),
                (0.12, 0.65, (1.0, 0.70, 0.25, 0.80))):
            self._spawn_effect((point[0], point[1], point[2] + 0.25),
                               rad, col, sim_now + ok)
        affected = 0
        pushed = 0
        countered = 0
        for d in drones:
            if getattr(d, "shot_down", False):
                continue
            dist = math.sqrt(
                (d.position[0] - point[0]) ** 2 +
                (d.position[1] - point[1]) ** 2 +
                (d.position[2] - point[2]) ** 2)
            if dist > FLASH_RADIUS_M:
                continue
            falloff = max(0.0, 1.0 - dist / FLASH_RADIUS_M)
            before_cm = int(getattr(d, "flash_countermeasures", 0))
            fn = getattr(d, "apply_flash", None)
            if fn is not None:
                if fn(sim_now, FLASH_DURATION_S * (0.55 + 0.45 * falloff)):
                    affected += 1
            countered += max(0, int(getattr(d, "flash_countermeasures", 0))
                             - before_cm)
            blast_fn = getattr(d, "apply_blast", None)
            if blast_fn is not None:
                impulse = FLASH_BLAST_IMPULSE_NS * (0.30 + 0.70 * falloff)
                dmg = FLASH_BLAST_DAMAGE * max(0.0, 1.0 - dist / 1.8)
                if blast_fn(point, impulse, sim_now, dmg):
                    pushed += 1
        self.drone_blinds += affected
        self.flash_pushes += pushed
        self.flash_countermeasures += countered
        for other in self.mannequins:
            if not other.is_robot or not self.is_threat(other):
                continue
            od = math.hypot(other.x - point[0], other.y - point[1])
            if od <= FLASH_RADIUS_M * 1.25:
                other.optics_blind_until = max(
                    other.optics_blind_until,
                    sim_now + FLASH_DURATION_S * ROBOT_DOG_BLIND_SCALE)
                other.burst_left = 0
        owner = int(g.get("owner", 0))
        print(f"[FLASH-BOOM] #{owner} at ({point[0]:+.1f},"
              f"{point[1]:+.1f}) blinds={affected} pushed={pushed} "
              f"countermeasures={countered}", flush=True)

    def _deploy_smoke(self, mq: Mannequin, sim_now: float) -> None:
        ox, oy = self.objective_xy
        dx, dy = ox - mq.x, oy - mq.y
        n = math.hypot(dx, dy)
        px = mq.x + (dx / n) * 1.2 if n > 1e-3 else mq.x
        py = mq.y + (dy / n) * 1.2 if n > 1e-3 else mq.y
        self._smoke_clouds.append({
            "x": px, "y": py, "z": 1.0, "r": SMOKE_RADIUS_M,
            "until": sim_now + SMOKE_DURATION_S,
        })
        for off in ((0.0, 0.0, 1.0), (0.9, 0.4, 0.8), (-0.7, -0.5, 1.2)):
            self._spawn_effect((px + off[0], py + off[1], off[2]),
                               SMOKE_RADIUS_M * 0.72,
                               (0.35, 0.36, 0.38, 0.38),
                               sim_now + SMOKE_DURATION_S)
        self.smokes += 1
        mq.cover_until = sim_now + 0.7
        print(f"[SMOKE] mannequin #{mq.mannequin_id} deploys smoke at "
              f"({px:+.1f},{py:+.1f}) -> drones switch to backup sensors",
              flush=True)

    def _update_grenades(self, sim_now: float, drones) -> None:
        # Integrate thrown flashbangs with gravity and fuse/impact detonation.
        for g in list(self._flash_grenades):
            if g.get("exploded"):
                continue
            dt = max(0.004, min(0.05, sim_now - float(g.get("last_t", sim_now))))
            g["last_t"] = sim_now
            g["vz"] = float(g["vz"]) - 9.81 * dt
            g["x"] = float(g["x"]) + float(g["vx"]) * dt
            g["y"] = float(g["y"]) + float(g["vy"]) * dt
            g["z"] = float(g["z"]) + float(g["vz"]) * dt
            if g["z"] <= 0.07:
                g["z"] = 0.07
                if abs(float(g["vz"])) > 0.8:
                    g["vz"] = -float(g["vz"]) * 0.32
                    g["vx"] = float(g["vx"]) * 0.65
                    g["vy"] = float(g["vy"]) * 0.65
                else:
                    g["vz"] = 0.0
                    g["vx"] = float(g["vx"]) * 0.5
                    g["vy"] = float(g["vy"]) * 0.5
            if g["body_id"] >= 0:
                try:
                    p.resetBasePositionAndOrientation(
                        g["body_id"], [g["x"], g["y"], g["z"]],
                        (0.0, 0.0, 0.0, 1.0),
                        physicsClientId=self.client)
                except Exception:
                    pass
            trigger = sim_now >= float(g["fuse_until"])
            if not trigger:
                for d in drones:
                    if getattr(d, "shot_down", False):
                        continue
                    if math.sqrt((d.position[0] - g["x"]) ** 2 +
                                 (d.position[1] - g["y"]) ** 2 +
                                 (d.position[2] - g["z"]) ** 2) <= 0.42:
                        trigger = True
                        break
            if trigger:
                self._explode_flash(g, sim_now, drones)
        self._flash_grenades = [g for g in self._flash_grenades
                                if not g.get("exploded")]

        # Expire old visual effects and smoke clouds, and keep drones inside
        # an active cloud on degraded optical sensors.
        for bid, expire in list(self._effects):
            if sim_now >= expire:
                try:
                    p.removeBody(bid, physicsClientId=self.client)
                except Exception:
                    pass
                self._effects.remove((bid, expire))
        active_clouds = []
        for cloud in self._smoke_clouds:
            if sim_now >= float(cloud["until"]):
                continue
            active_clouds.append(cloud)
            for d in drones:
                if getattr(d, "shot_down", False):
                    continue
                dist = math.hypot(d.position[0] - cloud["x"],
                                  d.position[1] - cloud["y"])
                if dist <= float(cloud["r"]):
                    fn = getattr(d, "apply_smoke", None)
                    if fn is not None:
                        fn(sim_now, 0.4)
        self._smoke_clouds = active_clouds

        alive = [d for d in drones if not getattr(d, "shot_down", False)]
        if not alive:
            return
        for mq in self.mannequins:
            if not self.is_threat(mq):
                continue
            if mq.flash_left <= 0 and mq.smoke_left <= 0:
                continue
            if sim_now < mq.cover_until:
                continue
            mx, my, mz = self._muzzle_pos(mq)
            best, best_dist = None, 1e9
            for d in alive:
                dist = math.sqrt((d.position[0] - mx) ** 2 +
                                 (d.position[1] - my) ** 2 +
                                 (d.position[2] - mz) ** 2)
                if dist < best_dist:
                    best, best_dist = d, dist
            if best is None:
                continue
            if (mq.smoke_left > 0 and sim_now >= mq.smoke_cooldown and
                    best_dist <= SMOKE_RANGE_M):
                self._deploy_smoke(mq, sim_now)
                mq.smoke_left -= 1
                mq.smoke_cooldown = sim_now + SMOKE_COOLDOWN_S
                continue
            if (mq.flash_left > 0 and sim_now >= mq.flash_cooldown and
                    best_dist <= FLASH_RANGE_M):
                self._throw_flash(mq, best, alive, sim_now)
                mq.flash_left -= 1
                mq.flash_cooldown = sim_now + FLASH_COOLDOWN_S

    def update_fire(self, sim_now: float, drones) -> None:
        """Enemy gunfire, flashbangs, smoke and suppression detection."""
        if self.tracers:
            self.tracers = [t for t in self.tracers if t[2] >= sim_now]
        drones = list(drones)
        self._update_grenades(sim_now, drones)
        self.update_hearing(sim_now, drones)
        if not self.enemy_fire_enabled:
            return
        drones = [d for d in drones if not getattr(d, "shot_down", False)]
        if not drones:
            return
        for mq in self.mannequins:
            if not mq.shooter or not self.is_threat(mq):
                mq.burst_left = 0
                mq.track_id = 0
                mq.track_hist.clear()
                continue
            if mq.is_robot and sim_now < mq.optics_blind_until:
                mq.burst_left = 0
                continue
            # Continuous target tracking (also between bursts) so the gunner
            # has a full delayed-observation history when it fires.
            target = next((d for d in drones
                           if d.drone_id == mq.track_id), None)
            if target is not None and getattr(target, "shot_down", False):
                target = None
            if target is not None:
                mx, my, mz = self._muzzle_pos(mq)
                seen = False
                try:
                    res = p.rayTest([mx, my, mz], list(target.position),
                                    physicsClientId=self.client)
                    seen = (not res) or res[0][0] in (-1, target.body_id)
                except Exception:
                    seen = True
                dist = math.sqrt((target.position[0] - mx) ** 2 +
                                 (target.position[1] - my) ** 2 +
                                 (target.position[2] - mz) ** 2)
                if (not seen or dist > GUN_RANGE_M or dist < 0.8):
                    target = None
            if target is None:
                target, best_dist = self._select_gun_target(mq, drones)
                if target is None:
                    mq.track_id = 0
                    mq.burst_left = 0
                    mq.track_hist.clear()
                    continue
                mq.track_id = target.drone_id
                mq.track_hist.clear()
            else:
                best_dist = math.sqrt(
                    (target.position[0] - self._muzzle_pos(mq)[0]) ** 2 +
                    (target.position[1] - self._muzzle_pos(mq)[1]) ** 2 +
                    (target.position[2] - self._muzzle_pos(mq)[2]) ** 2)
            mq.track_hist.append((sim_now, tuple(target.position),
                                  tuple(target.velocity)))
            cutoff = sim_now - 1.5
            if mq.track_hist and mq.track_hist[0][0] < cutoff:
                mq.track_hist = [h for h in mq.track_hist if h[0] >= cutoff]
            if mq.burst_left > 0:
                if sim_now >= mq.burst_next:
                    self._fire_shot(mq, sim_now, drones)
                    mq.burst_left -= 1
                    mq.burst_next = sim_now + GUN_SHOT_INTERVAL_S
                    if mq.burst_left <= 0:
                        cooldown = (ROBOT_DOG_BURST_COOLDOWN_S
                                    if mq.rifle_auto else
                                    GUN_BURST_COOLDOWN_S)
                        mq.fire_cooldown = sim_now + cooldown
                continue
            if sim_now < mq.fire_cooldown:
                continue
            mq.yaw_rad = math.atan2(target.position[1] - mq.y,
                                    target.position[0] - mq.x)
            self._sync_accessories(mq)
            burst = (ROBOT_DOG_BURST_SHOTS if mq.rifle_auto
                     else GUN_BURST_SHOTS)
            cooldown = (ROBOT_DOG_BURST_COOLDOWN_S if mq.rifle_auto
                        else GUN_BURST_COOLDOWN_S)
            mq.burst_left = burst
            mq.burst_next = sim_now
            mq.fire_cooldown = (sim_now + burst * GUN_SHOT_INTERVAL_S
                                + cooldown)
            who = "robot-dog" if mq.is_robot else "mannequin"
            print(f"[FIRE] {who} #{mq.mannequin_id} opens fire on "
                  f"d{target.drone_id} at {best_dist:.1f} m", flush=True)
            self._suppress_drone(target, mq, sim_now)
        self._broadcast_counterattack(sim_now, drones)

    def _fire_shot(self, mq: Mannequin, sim_now: float, drones) -> None:
        target = next((d for d in drones if d.drone_id == mq.track_id), None)
        if target is None or getattr(target, "shot_down", False):
            mq.burst_left = 0
            return
        # Gunner extrapolates from a delayed observation: steady flight is
        # predicted correctly, but acceleration (jinking) over the reaction
        # delay turns into a growing aim error.
        obs_t = sim_now - GUN_OBS_DELAY_S
        sample = None
        for h in mq.track_hist:
            if h[0] <= obs_t:
                sample = h
            else:
                break
        if sample is None:
            sample = mq.track_hist[0] if mq.track_hist else (
                sim_now, tuple(target.position), tuple(target.velocity))
        sample_t, sample_pos, sample_vel = sample
        mx, my, mz = self._muzzle_pos(mq)
        dist = math.sqrt((target.position[0] - mx) ** 2 +
                         (target.position[1] - my) ** 2 +
                         (target.position[2] - mz) ** 2)
        horizon = max(0.0, sim_now - sample_t) + dist / GUN_ROUND_SPEED_MPS
        px = sample_pos[0] + sample_vel[0] * horizon
        py = sample_pos[1] + sample_vel[1] * horizon
        pz = sample_pos[2] + sample_vel[2] * horizon
        sigma = GUN_DISPERSION_M * (1.10 if mq.is_robot else 1.0) * (
            1.0 + dist / 30.0)
        px += self.rng.gauss(0.0, sigma)
        py += self.rng.gauss(0.0, sigma)
        pz += self.rng.gauss(0.0, sigma * 0.7)
        dx, dy, dz = px - mx, py - my, pz - mz
        norm = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        dirx, diry, dirz = dx / norm, dy / norm, dz / norm
        far = mx + dirx * 40.0, my + diry * 40.0, mz + dirz * 40.0
        end = None
        try:
            res = p.rayTest([mx, my, mz], list(far), physicsClientId=self.client)
            if res and res[0][0] >= 0 and res[0][0] != target.body_id:
                frac = float(res[0][2])
                end = (mx + dirx * 40.0 * frac, my + diry * 40.0 * frac,
                       mz + dirz * 40.0 * frac)
        except Exception:
            pass
        if end is None:
            end = (mx + dirx * GUN_RANGE_M, my + diry * GUN_RANGE_M,
                   mz + dirz * GUN_RANGE_M)
        self.gun_shots += 1
        self.tracers.append(((mx, my, mz), end, sim_now + TRACER_LIFE_S))
        for d in drones:
            if getattr(d, "shot_down", False):
                continue
            rx = d.position[0] - mx
            ry = d.position[1] - my
            rz = d.position[2] - mz
            along = rx * dirx + ry * diry + rz * dirz
            if along <= 0.0:
                continue
            miss = math.sqrt(max(0.0, rx * rx + ry * ry + rz * rz - along * along))
            if miss <= GUN_HIT_RADIUS_M:
                self.gun_hits += 1
                downed = False
                fn = getattr(d, "apply_damage", None)
                if fn is not None:
                    dmg = (ROBOT_DOG_DAMAGE if mq.is_robot
                           else DRONE_GUN_DAMAGE)
                    downed = bool(fn(dmg, sim_now))
                who = "robot-dog" if mq.is_robot else "mannequin"
                if downed:
                    self.drone_losses += 1
                    print(f"[FIRE] {who} #{mq.mannequin_id} HIT "
                          f"d{d.drone_id} (miss={miss:.2f} m) -> DRONE DOWN "
                          f"losses={self.drone_losses}", flush=True)
                else:
                    hull = int(round(float(getattr(d, "hull_hp", 0.0))))
                    print(f"[FIRE] {who} #{mq.mannequin_id} HIT "
                          f"d{d.drone_id} (miss={miss:.2f} m) hull={hull} "
                          f"total={self.gun_hits}", flush=True)
            if miss <= GUN_SUPPRESS_NEAR_M:
                self._suppress_drone(d, mq, sim_now)

    def debug_lines(self, sim_now: float):
        """Active tracers for the 3D debug-line renderer."""
        out = []
        for start, end, expire in self.tracers:
            if expire >= sim_now:
                out.append((start, end, (1.0, 0.55, 0.05)))
        return out

    def update_pyro(self, sim_now: float, drones) -> None:
        """Detonate released pyrotechnic payloads and expire blast visuals."""
        if self._blasts:
            for body_id, expire in list(self._blasts):
                if sim_now >= expire:
                    try:
                        p.removeBody(body_id, physicsClientId=self.client)
                    except Exception:
                        pass
                    self._blasts.remove((body_id, expire))
        for drone in drones:
            if (not getattr(drone, "payload_installed", False) or
                    not drone.payload_released or drone.payload_detonated or
                    drone.payload_body_id < 0):
                continue
            try:
                ppos, _ = p.getBasePositionAndOrientation(
                    drone.payload_body_id, physicsClientId=self.client)
            except Exception:
                continue
            age = sim_now - drone.payload_release_time
            trigger = None
            for mq in self.mannequins:
                if not self.is_threat(mq):
                    continue
                if (math.hypot(ppos[0] - mq.x, ppos[1] - mq.y) <=
                        PYRO_DETONATE_NEAR_M and -0.1 <= ppos[2] <= 2.0):
                    trigger = ppos
                    break
            if trigger is None:
                wall_hit = False
                try:
                    wall_hit = bool(p.getContactPoints(
                        bodyA=drone.payload_body_id,
                        physicsClientId=self.client))
                except Exception:
                    pass
                if (ppos[2] <= PYRO_DETONATE_PLANE_M or wall_hit or
                        age >= PYRO_FLIGHT_TIMEOUT_S):
                    trigger = ppos
            if trigger is None:
                continue
            self._detonate_pyro(drone, trigger, sim_now)

    def _detonate_pyro(self, drone, point, sim_now: float) -> None:
        drone.payload_detonated = True
        try:
            p.removeBody(drone.payload_body_id, physicsClientId=self.client)
        except Exception:
            pass
        drone.payload_body_id = -1
        drone.payload_constraint_id = -1
        drone.payload_run = False
        self.pyro_detonations += 1
        try:
            vis = p.createVisualShape(
                p.GEOM_SPHERE, radius=PYRO_BLAST_RADIUS_M,
                rgbaColor=(1.0, 0.55, 0.05, 0.35),
                physicsClientId=self.client)
            body = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis, basePosition=list(point),
                physicsClientId=self.client)
            self._blasts.append((body, sim_now + 0.35))
        except Exception:
            pass
        hit_count = 0
        for mq in list(self.mannequins):
            if not self.is_threat(mq):
                continue
            if math.hypot(point[0] - mq.x, point[1] - mq.y) <= PYRO_BLAST_RADIUS_M:
                hit_count += 1
                for _ in range(max(1, int(PYRO_HITS_PER_ENEMY))):
                    if not self.is_threat(mq):
                        break
                    self._register_hit(drone, mq, sim_now, 0.0, 0.0,
                                       source="PYRO")
        print(f"[TRAINING] PYRO-DETONATION d{drone.drone_id} at "
              f"({point[0]:+.2f},{point[1]:+.2f},{point[2]:.2f}) "
              f"blast={PYRO_BLAST_RADIUS_M:.1f}m hits={hit_count}", flush=True)
        self._consume_payload(drone, sim_now)

    def _cqb_contacts(self) -> List[Tuple[float, float]]:
        return [(m.x, m.y) for m in self.mannequins if self.is_threat(m)]

    def fast_intercept_waypoints(self, drone,
                                 goal_cell: Tuple[int, int],
                                 speed_mps: float = 2.4) -> List[CqbWaypoint]:
        """Direct full-speed route to meet an attacker; no room-clearing
        holds, so defending drones counter-attack instead of waiting."""
        start = self.maze.point_to_cell(drone.position[0], drone.position[1])
        start = (max(0, min(self.maze.rows - 1, start[0])),
                 max(0, min(self.maze.cols - 1, start[1])))
        goal = (max(0, min(self.maze.rows - 1, goal_cell[0])),
                max(0, min(self.maze.cols - 1, goal_cell[1])))
        path = self.bfs_path(start, goal)
        if len(path) <= 1:
            return []
        out: List[CqbWaypoint] = []
        for cell in path[1:]:
            cx, cy = self.maze.cell_center(*cell)
            out.append(CqbWaypoint(x=cx, y=cy, tactic="intercept",
                                   speed_mps=speed_mps, radius=0.36,
                                   hold_s=0.0))
        return out

    def _clear_drone_payload(self, drone) -> None:
        clear = getattr(drone, "clear_payload", None)
        if callable(clear):
            clear()
        else:
            for attr, value in (
                    ("payload_kind", None), ("payload_installed", False),
                    ("payload_released", False), ("payload_detonated", False),
                    ("payload_run", False), ("payload_loop_active", False),
                    ("emag_launcher_installed", False), ("emag_ammo", 0),
                    ("emag_recharging", False), ("emag_recharge_until", -1.0),
                    ("taser_installed", False), ("taser_charges", 0)):
                try:
                    setattr(drone, attr, value)
                except Exception:
                    pass
            drone.payload_body_id = -1
            drone.payload_constraint_id = -1
        drone.swarm_role = "ram"
        try:
            drone.base_return = False
            drone.training_land = False
            drone.kamikaze_mode = False
        except Exception:
            pass

    def payload_stock_text(self) -> str:
        coil = sum(1 for it in self.payload_stock if it.get("kind") == "coilgun")
        pyro = sum(1 for it in self.payload_stock if it.get("kind") == "pyro")
        taser = sum(int(it.get("charges", 0)) for it in self.payload_stock
                    if it.get("kind") == "taser")
        return f"C{coil} P{pyro} T{taser}"

    def _take_payload(self, drone, sim_now: float) -> None:
        if not self.payload_stock:
            drone.base_return = False
            drone.training_land = False
            return
        item = self.payload_stock.pop(0)
        kind = str(item.get("kind"))
        self._clear_drone_payload(drone)
        if kind == "coilgun":
            drone.install_emag_launcher(int(item.get("ammo", COILGUN_AMMO_MAX)))
            drone.swarm_role = "emag"
            label = f"coilgun({drone.emag_ammo})"
        elif kind == "taser":
            drone.install_taser(int(item.get("charges", TASER_CHARGES)))
            drone.swarm_role = "shock"
            label = f"taser({drone.taser_charges})"
        else:
            drone.install_pyro_payload()
            drone.swarm_role = "pyro"
            label = "pyrotechnic"
        drone.base_return = False
        drone.training_land = False
        drone.kamikaze_mode = False
        drone.training_chase = False
        try:
            drone.payload_pickups_done = True
        except Exception:
            pass
        self.payload_pickups += 1
        print(f"[BASE] d{drone.drone_id} took {label}; stock "
              f"{self.payload_stock_text()}", flush=True)

    def _consume_payload(self, drone, sim_now: float) -> None:
        kind = getattr(drone, "payload_kind", None)
        self._clear_drone_payload(drone)
        if kind:
            print(f"[PAYLOAD] d{drone.drone_id} spent {kind}", flush=True)

    def _update_payload_base(self, sim_now: float, drones) -> None:
        """Drone base/armory: land to take stock; spend -> RTB or ram."""
        bx, by = self.base_xy
        for drone in drones:
            if getattr(drone, "shot_down", False):
                if getattr(drone, "payload_kind", None) is not None:
                    print(f"[BASE] d{drone.drone_id} lost payload "
                          f"{drone.payload_kind}", flush=True)
                    self.payload_lost += 1
                    self._clear_drone_payload(drone)
                continue
            kind = getattr(drone, "payload_kind", None)
            if kind is None:
                if (not getattr(drone, "kamikaze_mode", False) and
                        self.payload_stock and
                        sim_now >= self.base_open_time):
                    d_base = math.hypot(drone.position[0] - bx,
                                        drone.position[1] - by)
                    if (d_base <= self.base_radius_m and
                            drone.position[2] <= BASE_PICKUP_ALT_M):
                        self._take_payload(drone, sim_now)
                        continue
                    urgent_core = False
                    if self.assault and getattr(
                            drone, "payload_pickups_done", False):
                        urgent_core = any(
                            self.is_threat(m) and
                            self._dist_to_objective(m.x, m.y) < 5.0
                            for m in self.mannequins)
                    if urgent_core:
                        drone.base_return = False
                        drone.training_land = False
                    else:
                        drone.base_return = True
                else:
                    drone.base_return = False
                    drone.training_land = False
            else:
                drone.base_return = False

    def update_role_actions(self, sim_now: float, drones) -> None:
        """Base pickup, per-role shock/coilgun/pyro effects."""
        if self.emag_tracers:
            self.emag_tracers = [tr for tr in self.emag_tracers
                                 if tr[2] > sim_now]
        self._update_payload_base(sim_now, drones)
        for drone in drones:
            if getattr(drone, "shot_down", False):
                continue
            role = getattr(drone, "swarm_role", "ram")
            if role == "emag":
                self._update_emag_drone(drone, sim_now)
                continue
            if role == "pyro":
                self.update_payload_attack(drone, None, sim_now)
                continue
            if role != "shock":
                continue
            if int(getattr(drone, "taser_charges", 0)) <= 0:
                continue
            if sim_now < getattr(drone, "shock_cooldown_until", -1e9):
                continue
            best = None
            best_d = SHOCK_RANGE_M
            for mq in self.mannequins:
                if not self.is_threat(mq):
                    continue
                dist = math.hypot(drone.position[0] - mq.x,
                                  drone.position[1] - mq.y)
                if dist > best_d or not (0.05 < drone.position[2] < 1.9):
                    continue
                if self._clear_line(drone, mq):
                    best, best_d = mq, dist
            if best is None:
                continue
            best.shock_until = max(best.shock_until, sim_now + SHOCK_STUN_S)
            best.cover_until = sim_now + SHOCK_STUN_S
            drone.shock_cooldown_until = sim_now + SHOCK_COOLDOWN_S
            drone.taser_charges = max(0, int(drone.taser_charges) - 1)
            self.taser_zaps += 1
            self.shock_zaps += 1
            self._spawn_effect((best.x, best.y, 1.0), 0.35,
                               (0.35, 0.75, 1.0, 0.65), sim_now + 0.22)
            for _ in range(max(1, int(TASER_HITS_PER_ZAP))):
                if not self.is_threat(best):
                    break
                self._register_hit(drone, best, sim_now, 0.0, 0.0,
                                   source="TASER")
            print(f"[TASER] d{drone.drone_id} zaps attacker "
                  f"#{best.mannequin_id} charges={drone.taser_charges} "
                  f"stun={SHOCK_STUN_S:.1f}s", flush=True)
            if int(drone.taser_charges) <= 0:
                self._consume_payload(drone, sim_now)

    def _update_emag_drone(self, drone, sim_now: float) -> None:
        """Coilgun shooter: 3 shots, then kamikaze ram or RTB swap loadout."""
        if not getattr(drone, "emag_launcher_installed", False):
            return
        if int(getattr(drone, "emag_ammo", 0)) <= 0:
            self._finish_coilgun(drone, sim_now)
            return
        if sim_now < float(getattr(drone, "emag_cooldown_until", -1e9)):
            return
        if not (0.05 < drone.position[2] < 2.0):
            return
        best = None
        best_d = EMAG_RANGE_M
        for mq in self.mannequins:
            if not self.is_threat(mq):
                continue
            dist = math.hypot(drone.position[0] - mq.x,
                              drone.position[1] - mq.y)
            if dist > best_d:
                continue
            if not self._clear_line(drone, mq):
                continue
            best, best_d = mq, dist
        if best is None:
            return
        drone.emag_ammo = max(0, int(drone.emag_ammo) - 1)
        drone.emag_shots_fired = int(getattr(drone, "emag_shots_fired", 0)) + 1
        drone.emag_cooldown_until = sim_now + EMAG_COOLDOWN_S
        self.emag_shots += 1
        start = (float(drone.position[0]), float(drone.position[1]),
                 float(drone.position[2]))
        end = (float(best.x), float(best.y), 0.85)
        self.emag_tracers.append((start, end, sim_now + EMAG_TRACER_LIFE_S))
        for _ in range(max(1, int(COILGUN_HITS_PER_SHOT))):
            if not self.is_threat(best):
                break
            self._register_hit(drone, best, sim_now, EMAG_PROJECTILE_SPEED_MPS,
                               55.0, source="EMAG")
        print(f"[COILGUN] d{drone.drone_id} shot -> #{best.mannequin_id} "
              f"ammo={drone.emag_ammo}", flush=True)
        if drone.emag_ammo <= 0:
            self._finish_coilgun(drone, sim_now)

    def _finish_coilgun(self, drone, sim_now: float) -> None:
        self._consume_payload(drone, sim_now)
        nearest = None
        for mq in self.mannequins:
            if not self.is_threat(mq):
                continue
            d = math.hypot(drone.position[0] - mq.x,
                           drone.position[1] - mq.y)
            if nearest is None or d < nearest:
                nearest = d
        if nearest is not None and (nearest <= COILGUN_KAMIKAZE_DIST_M or
                                    not self.payload_stock):
            drone.kamikaze_mode = True
            drone.swarm_role = "ram"
            print(f"[COILGUN] d{drone.drone_id} empty -> KAMIKAZE ram",
                  flush=True)
        else:
            drone.kamikaze_mode = False
            drone.swarm_role = "ram"
            print(f"[COILGUN] d{drone.drone_id} empty -> RTB swap loadout",
                  flush=True)

    def _kamikaze_ram(self, drone, mq: Mannequin, sim_now: float) -> None:
        self.kamikaze_rams += 1
        self._spawn_effect((mq.x, mq.y, 0.65), 0.8,
                           (1.0, 0.45, 0.08, 0.5), sim_now + 0.35)
        if not mq.dead:
            mq.hits = max(mq.hits, int(mq.kill_threshold or
                                       ENEMY_KILL_HITS_MAX))
            self._kill_mannequin(mq, sim_now)
        print(f"[KAMIKAZE] d{drone.drone_id} rammed enemy "
              f"#{mq.mannequin_id} (one-way)", flush=True)
        fn = getattr(drone, "apply_damage", None)
        if callable(fn):
            fn(1.0e6, sim_now)
        else:
            drone.shot_down = True
        self.drone_losses += 1
        self._clear_drone_payload(drone)
        drone.training_sprint = False
        drone.training_chase = False
        try:
            p.resetBasePositionAndOrientation(
                drone.body_id, (drone.position[0], drone.position[1], -10.0),
                (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
        except Exception:
            pass

    def _apply_role_attack(self, drone, mq: Optional[Mannequin],
                           sim_now: float, intercepting: bool) -> None:
        role = getattr(drone, "swarm_role", "ram")
        drone.training_intercept = bool(intercepting and role in
                                        ("ram", "shock", "scout", "emag"))
        if role == "pyro":
            drone.training_sprint = False
            self.update_payload_attack(drone, mq, sim_now)
            return
        if role in ("scout", "shock", "emag"):
            drone.training_sprint = False
            drone.payload_run = False
            if role == "shock":
                self.update_attack_sprint(drone, None)
            return
        self.update_payload_attack(drone, mq, sim_now)
        self.update_attack_sprint(drone, mq)

    def _guide_counterattack(self, drone, sim_now: float) -> bool:
        """Counter-attack target/waypoint: shooter focus, rear route for HIGH."""
        active = getattr(drone, "counterattack_active", None)
        if not callable(active) or not active(sim_now):
            return False
        tid = getattr(drone, "counter_target_id", None)
        mq = next((m for m in self.mannequins
                   if m.mannequin_id == tid), None)
        if mq is None or not self.is_threat(mq):
            return False
        did = int(drone.drone_id)
        state = self._guidance.get(did)
        if state is None:
            state = {
                "target_id": None, "target_cell": None,
                "waypoints": [], "wp_index": 0, "hold_until": 0.0,
                "cqb_tactic": "", "replan_at": -1e9,
            }
            self._guidance[did] = state
        team = getattr(drone, "counter_team", None) or "low"
        phase = getattr(drone, "counter_phase", "")
        high_ferry = (team == "high" and phase in (
            "idle", "", "dive", "high_climb", "high_flip",
            "high_transit", "high_rear_flip", "high_overfly"))
        if high_ferry:
            rear = getattr(drone, "counter_rear_xy", None)
            if rear is None:
                rear = (mq.x, mq.y)
            rr, cc = self.maze.point_to_cell(rear[0], rear[1])
            rr = max(0, min(self.maze.rows - 1, int(rr)))
            cc = max(0, min(self.maze.cols - 1, int(cc)))
            goal_cell = (rr, cc)
            chase_xy = (float(rear[0]), float(rear[1]))
        else:
            goal_cell = (mq.row, mq.col)
            chase_xy = (float(mq.x), float(mq.y))
        key = (goal_cell, -1 if high_ferry else mq.mannequin_id)
        if (state.get("ca_key") != key or
                sim_now >= float(state.get("ca_replan_at", -1e9))):
            state["ca_key"] = key
            state["ca_waypoints"] = self.fast_intercept_waypoints(
                drone, goal_cell)
            state["ca_wp_index"] = 0
            state["ca_replan_at"] = sim_now + 0.25
        idx, _hold, wp = advance_waypoints(
            state.get("ca_waypoints") or [],
            int(state.get("ca_wp_index", 0)),
            drone.position, sim_now, 0.0)
        state["ca_wp_index"] = idx
        if wp is not None:
            apply_waypoint(drone, wp, "intercept")
        else:
            drone.training_target = (chase_xy[0], chase_xy[1], 0.55)
            drone.training_chase = True
            try:
                drone.training_face = None
                drone.cqb_speed_mps = None
            except Exception:
                pass
        drone.training_assess = False
        if high_ferry:
            drone.training_sprint = False
            drone.payload_run = False
            if not getattr(drone, "payload_loop_active", False):
                self.update_payload_attack(drone, None, sim_now)
        else:
            self._apply_role_attack(drone, mq, sim_now, False)
        return True

    def guide_drone(self, drone, sim_now: float) -> None:
        """Set ``drone.training_target`` to the next waypoint / mannequin."""
        if getattr(drone, "shot_down", False):
            return
        did = drone.drone_id
        role = getattr(drone, "swarm_role", "ram")
        self.cqb.register_drone(did)
        state = self._guidance.get(did)
        if state is None:
            state = {
                "target_id": None,
                "target_cell": None,
                "waypoints": [],
                "wp_index": 0,
                "hold_until": 0.0,
                "cqb_tactic": "",
                "replan_at": -1e9,
            }
            self._guidance[did] = state
        if getattr(drone, "base_return", False) or getattr(
                drone, "training_land", False):
            bx, by = self.base_xy
            hx, hy = float(bx), float(by)
            gc = self.maze.point_to_cell(hx, hy)
            gc = (max(0, min(self.maze.rows - 1, int(gc[0]))),
                  max(0, min(self.maze.cols - 1, int(gc[1]))))
            key = ("base_return", gc)
            d_base = math.hypot(drone.position[0] - hx,
                                drone.position[1] - hy)
            if (state.get("base_goal") != key or
                    sim_now >= float(state.get("base_replan_at", -1e9))):
                state["base_goal"] = key
                state["base_waypoints"] = self.fast_intercept_waypoints(
                    drone, gc, speed_mps=1.6)
                state["base_wp_index"] = 0
                state["base_replan_at"] = sim_now + 0.25
            idx, _hold, wp = advance_waypoints(
                state.get("base_waypoints") or [],
                int(state.get("base_wp_index", 0)),
                drone.position, sim_now, 0.0)
            state["base_wp_index"] = idx
            drone.training_assess = False
            drone.training_sprint = False
            drone.payload_run = False
            drone.training_face = None
            drone.cqb_speed_mps = None
            drone.training_land = d_base <= 1.0
            if wp is not None:
                apply_waypoint(drone, wp, "base_return")
            else:
                drone.training_target = (hx, hy, 0.20)
                drone.training_chase = d_base > 0.30
                if d_base <= 0.85:
                    drone.cqb_speed_mps = 0.55
            state["target_id"] = None
            return
        if self._guide_counterattack(drone, sim_now):
            return

        # Automatically triggered white-flag mannequin: drops its weapon when
        # the drone gets close enough to engage it.
        if self._auto_surrender_near(drone, sim_now):
            state["replan_at"] = -1e9

        drone_cell = self.maze.point_to_cell(drone.position[0], drone.position[1])
        max_r, max_c = self.maze.rows - 1, self.maze.cols - 1
        drone_cell = (max(0, min(max_r, drone_cell[0])),
                      max(0, min(max_c, drone_cell[1])))

        current_tid = state.get("target_id")
        current_mq = next((m for m in self.mannequins
                           if m.mannequin_id == current_tid), None)
        if current_mq is not None and current_mq.surrendered:
            if not current_mq.recognized:
                # Abort the attack, keep standoff distance and inspect the
                # white flag visually before deciding mannequin is non-threat.
                drone.training_assess = True
                drone.training_chase = False
                drone.training_sprint = False
                drone.payload_run = False
                drone.training_target = (current_mq.x, current_mq.y, 0.55)
                self.swarm_task_active = False
                return
            state["replan_at"] = -1e9
            state["target_id"] = None

        need_replan = sim_now >= float(state["replan_at"])
        if need_replan:
            # Targets already assigned to other drones: spread the swarm so
            # each attacker is intercepted by a different drone.
            claimed: Dict[int, int] = {}
            for other_did, other_state in self._guidance.items():
                if other_did == did:
                    continue
                tid = other_state.get("target_id")
                if tid is not None:
                    claimed[int(tid)] = claimed.get(int(tid), 0) + 1
            # Prefer the current target (hysteresis) unless another one is
            # clearly closer.
            mq, path = None, []
            best_score = 1e18
            for cand in self.mannequins:
                if not self.is_threat(cand):
                    continue
                cpath = self.bfs_path(drone_cell, (cand.row, cand.col))
                if not cpath:
                    continue
                score = (len(cpath) * 1000.0 +
                         math.hypot(cand.x - drone.position[0],
                                    cand.y - drone.position[1]))
                if cand.mannequin_id == current_tid:
                    score -= 300.0
                if self.assault:
                    dist_obj = self._dist_to_objective(cand.x, cand.y)
                    if role == "scout":
                        # Scouts rush out to make early contact with the
                        # most distant (outer) attackers instead of waiting.
                        score -= 18.0 * dist_obj
                    else:
                        # Defenders counter-attack the most urgent threats,
                        # meeting them well before the mothership.  Threats
                        # inside the last few metres get a strong priority so
                        # one dog/attacker cannot slip through while the
                        # swarm is busy elsewhere.
                        score += 35.0 * dist_obj
                        if dist_obj < 4.5:
                            score -= 6000.0 * (4.5 - dist_obj)
                owners = claimed.get(cand.mannequin_id, 0)
                if owners > 0:
                    near_core = (self.assault and
                                 self._dist_to_objective(cand.x, cand.y) < 4.0)
                    score += (350.0 if near_core else 2200.0) * owners
                if cand.mannequin_id == current_tid:
                    # Keep our own claim; do not double-penalise ourselves.
                    score -= 2200.0 * owners
                if score < best_score:
                    best_score = score
                    mq = cand
                    path = cpath
            if mq is None:
                # No armed threats left: keep sweeping the whole map with
                # CQB clearing lanes at full speed (not random wandering).
                self.swarm_task_active = True
                drone.training_assess = False
                drone.training_chase = False
                drone.training_sprint = False
                drone.payload_run = False
                state["target_id"] = None
                state["target_cell"] = None
                idx, hold, wp = advance_waypoints(
                    state.get("waypoints") or [], int(state.get("wp_index", 0)),
                    drone.position, sim_now, float(state.get("hold_until", 0.0)))
                state["wp_index"] = idx
                state["hold_until"] = hold
                if wp is None:
                    order = self.cqb.next_sweep_order(
                        did, drone, sim_now, contacts=self._cqb_contacts())
                    if order is not None and order.waypoints:
                        state["waypoints"] = order.waypoints
                        state["wp_index"] = 0
                        state["hold_until"] = 0.0
                        state["cqb_tactic"] = order.tactic
                        idx, hold, wp = advance_waypoints(
                            order.waypoints, 0, drone.position, sim_now, 0.0)
                        state["wp_index"] = idx
                        state["hold_until"] = hold
                if wp is not None:
                    apply_waypoint(drone, wp, state.get("cqb_tactic", ""))
                else:
                    drone.training_target = None
                return
            self.swarm_task_active = False
            target_cell = (mq.row, mq.col)
            if (mq.mannequin_id != state.get("target_id") or
                    target_cell != state.get("target_cell")):
                state["target_id"] = mq.mannequin_id
                state["target_cell"] = target_cell
                # Direct full-speed pursuit of a (moving) armed target: room
                # clearing holds and decorative offsets are for empty-map
                # sweep, not for chasing a contact that keeps changing cells.
                wps = self.fast_intercept_waypoints(drone, target_cell)
                state["waypoints"] = wps
                state["wp_index"] = 0
                state["hold_until"] = 0.0
                state["cqb_tactic"] = "intercept"
            state["replan_at"] = sim_now + (0.2 if self.assault else 0.5)

        target_mq = next((m for m in self.mannequins
                          if m.mannequin_id == state.get("target_id")), None)
        if target_mq is None:
            drone.training_target = None
            drone.training_assess = False
            drone.training_chase = False
            drone.training_sprint = False
            drone.payload_run = False
            return

        drone.training_assess = False
        wp_index, hold_until, wp = advance_waypoints(
            state.get("waypoints") or [], int(state.get("wp_index", 0)),
            drone.position, sim_now, float(state.get("hold_until", 0.0)))
        state["wp_index"] = wp_index
        state["hold_until"] = hold_until
        if wp is not None:
            apply_waypoint(drone, wp, state.get("cqb_tactic", ""))
            if role in ("scout", "emag") and target_mq is not None:
                standoff = 2.2 if role == "scout" else EMAG_STANDOFF_M
                dx = drone.position[0] - target_mq.x
                dy = drone.position[1] - target_mq.y
                n = math.hypot(dx, dy) or 1.0
                drone.training_target = (
                    target_mq.x + dx / n * standoff,
                    target_mq.y + dy / n * standoff, 0.65)
                drone.training_chase = n > standoff + 1.0
            self._apply_role_attack(drone, target_mq, sim_now,
                                    state.get("cqb_tactic") == "intercept")
        else:
            # Final leg: chase the moving armed mannequin.  The physical
            # collision staggers the human; it does not remove them.
            if role in ("scout", "emag") and target_mq is not None:
                standoff = 2.2 if role == "scout" else EMAG_STANDOFF_M
                dx = drone.position[0] - target_mq.x
                dy = drone.position[1] - target_mq.y
                n = math.hypot(dx, dy) or 1.0
                drone.training_target = (
                    target_mq.x + dx / n * standoff,
                    target_mq.y + dy / n * standoff, 0.65)
                drone.training_chase = n > standoff + 1.0
            else:
                drone.training_target = (target_mq.x, target_mq.y, 0.55)
                drone.training_chase = True
            try:
                drone.training_face = None
                drone.cqb_speed_mps = None
            except Exception:
                pass
            self._apply_role_attack(drone, target_mq, sim_now, False)

    # ------------------------------------------------------------ hits/score
    def check_hits(self, drone, sim_now: float) -> None:
        if getattr(drone, "shot_down", False):
            return
        # Only RAM/PYRO airframes intentionally strike a human. Scout and shock
        # airframes keep stand-off and still collide physically in the sim, but
        # that contact is not scored as a ramming hit.
        if str(getattr(drone, "swarm_role", "ram")) in ("scout", "shock",
                                                         "emag"):
            return
        for mq in self.mannequins:
            if not self.is_threat(mq):
                continue
            if sim_now < mq.cooldown_until:
                continue
            dist_h = math.hypot(drone.position[0] - mq.x, drone.position[1] - mq.y)
            # Cheap distance pre-filter before querying contact points.
            if dist_h > 1.0:
                continue
            hit = False
            try:
                contacts = p.getContactPoints(
                    bodyA=drone.body_id, bodyB=mq.body_id,
                    physicsClientId=self.client)
                if contacts:
                    hit = True
            except Exception:
                pass
            if not hit:
                if dist_h < 0.28 and 0.05 < drone.position[2] < 1.9:
                    hit = True
            if not hit:
                continue
            hit_speed = math.sqrt(sum(v * v for v in drone.velocity))
            if hit_speed < 0.20:
                continue  # incidental contact while drifting, not an attack run
            hit_energy = 0.5 * float(getattr(drone, "mass", 0.42)) * hit_speed * hit_speed
            if getattr(drone, "kamikaze_mode", False):
                self._kamikaze_ram(drone, mq, sim_now)
                return
            self._register_hit(drone, mq, sim_now, hit_speed, hit_energy,
                               source="RAM")

    def _register_hit(self, drone, mq: Mannequin, sim_now: float,
                      hit_speed: float, hit_energy: float,
                      source: str = "RAM") -> None:
        self.armed_hits += 1
        mq.hits += 1
        self.last_hit_time = sim_now
        self.last_hit_speed = hit_speed
        self.max_hit_speed = max(self.max_hit_speed, hit_speed)
        dx = mq.x - drone.position[0]
        dy = mq.y - drone.position[1]
        dnorm = math.hypot(dx, dy) or 1.0
        ux, uy = dx / dnorm, dy / dnorm
        push_speed = min(3.2, max(0.9, 0.55 * hit_speed + 0.35))
        if mq.is_robot:
            push_speed *= 0.55  # heavy quadruped resists being knocked back
        tag = "robot-dog" if mq.is_robot else "mannequin"
        if source == "PYRO":
            self.pyro_hits += 1
            push_speed = min(4.0, push_speed * 1.4)
            mq.down = True
            mq.down_until = sim_now + (3.0 if mq.is_robot else 2.0)
            self.last_hit_text = (
                f"PYRO-STAGGERED {tag} #{mq.mannequin_id} "
                f"d{drone.drone_id} total={self.pyro_hits}")
        elif source == "EMAG":
            self.emag_hits += 1
            push_speed *= 0.35
            if self.assault:
                self.intercepted += 1
            self.last_hit_text = (
                f"EMAG-HIT {tag} #{mq.mannequin_id} "
                f"d{drone.drone_id} hits={mq.hits} total={self.emag_hits}")
        elif source == "TASER":
            self.taser_hits += 1
            push_speed = 0.0
            if self.assault:
                self.intercepted += 1
            self.last_hit_text = (
                f"TASER-HIT {tag} #{mq.mannequin_id} "
                f"d{drone.drone_id} hits={mq.hits} total={self.taser_hits}")
        elif self.assault:
            self.intercepted += 1
            self.last_hit_text = (
                f"STAGGERED attacker #{mq.mannequin_id} "
                f"d{drone.drone_id} v={hit_speed:.1f}m/s "
                f"E={hit_energy:.1f}J total={self.intercepted}")
        else:
            self.last_hit_text = (
                f"STAGGERED {tag} #{mq.mannequin_id} "
                f"d{drone.drone_id} v={hit_speed:.1f}m/s "
                f"E={hit_energy:.1f}J total={self.armed_hits}")
        self.stagger_events += 1
        mq.stagger_vx = ux * push_speed
        mq.stagger_vy = uy * push_speed
        mq.stagger_until = sim_now + STAGGER_TIME_S
        mq.stagger_repath = True
        mq.cover_until = max(mq.cover_until, sim_now + 0.25)
        mq.cooldown_until = sim_now + 0.55
        # Physical impact: the drone bounces/recover; the human staggers back
        # and remains a threat instead of vanishing or collapsing.
        reg = getattr(drone, "register_collision", None)
        if reg is not None and source != "EMAG":
            reg(sim_now)
        self._handle_enemy_hit_threshold(mq, sim_now, source)
        print(f"[TRAINING] {self.last_hit_text}", flush=True)

    def _handle_enemy_hit_threshold(self, mq: Mannequin, sim_now: float,
                                    source: str) -> None:
        if mq.dead:
            return
        if mq.is_robot:
            if mq.hits >= max(1, int(mq.kill_threshold or
                                     ENEMY_KILL_HITS_MAX)):
                self._kill_mannequin(mq, sim_now)
            return
        if mq.hits >= max(1, int(mq.kill_threshold or ENEMY_KILL_HITS_MAX)):
            self._kill_mannequin(mq, sim_now)
            return
        if (not mq.fleeing and not mq.surrendered and
                mq.flee_threshold > 0 and mq.hits >= mq.flee_threshold):
            self._rout_mannequin(mq, sim_now)

    def status_text(self) -> str:
        threats = sum(1 for m in self.mannequins if self.is_threat(m))
        surrendered = sum(1 for m in self.mannequins if m.surrendered)
        recognized = sum(1 for m in self.mannequins if m.recognized)
        if threats <= 0 and self.swarm_task_active:
            mode = "SWARM_TASK"
        elif any(m.surrendered and not m.recognized for m in self.mannequins):
            mode = "ASSESS"
        elif self.assault:
            mode = "DEFEND" if threats > 0 else "SECURE"
        elif threats > 0:
            mode = "HUNT"
        else:
            mode = "IDLE"
        text = (f"TRAINING mode={mode} mannequins={len(self.mannequins)} "
                f"threats={threats} surrendered={surrendered} "
                f"flag_recognized={recognized} hits={self.armed_hits} "
                f"sprints={self.sprint_launches} "
                f"hit_v={self.last_hit_speed:.1f}/"
                f"{self.max_hit_speed:.1f}mps "
                f"pyro={self.pyro_detonations}/{self.pyro_hits} "
                f"emag={self.emag_shots}/{self.emag_hits} "
                f"taser={self.taser_zaps} kamikaze={self.kamikaze_rams} "
                f"base[{self.payload_stock_text()}] "
                f"kills={self.enemies_dead} fled={self.enemies_fled} ")
        if self.assault:
            progress = 0.0
            for m in self.mannequins:
                if self.is_threat(m):
                    d = self._dist_to_objective(m.x, m.y)
                    progress = max(progress, 1.0 - d / self.assault_span)
            text += (f"assault=ON intercepted={self.intercepted} "
                     f"breached={self.breaches} waves={self.assault_waves} "
                     f"threat_progress={progress * 100.0:.0f}% ")
            if self.endless:
                text += "endless=ON "
            if len(self.entry_groups) > 1:
                text += f"directions={len(self.entry_groups)} "
        cqb_bits = self.cqb.stats_text()
        if cqb_bits:
            text += f"cqb[{cqb_bits}] "
        text += (f"mothership="
                 f"{'ON' if (self.mothership_alive and self.mothership_online) else 'OFFLINE'} ")
        text += f"patrol={'PAUSED' if self.patrol_paused else 'ON'}"
        if self.enemy_fire_enabled or self.gun_shots > 0:
            text += (f" fire={'ON' if self.enemy_fire_enabled else 'OFF'} "
                     f"shots={self.gun_shots} gun_hits={self.gun_hits} "
                     f"evades={self.evasions} losses={self.drone_losses}")
        if self.flashbangs or self.smokes or self.shock_zaps:
            text += (f" flash={self.flashbangs} booms={self.flash_explosions} "
                     f"push={self.flash_pushes} cm={self.flash_countermeasures} "
                     f"smoke={self.smokes} blinded={self.drone_blinds} "
                     f"shock={self.shock_zaps}")
        if self.hearing_contacts:
            heard = sum(1 for m in self.mannequins if m.investigating)
            text += f" heard={self.hearing_contacts} investigating={heard}"
        return text
