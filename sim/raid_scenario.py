"""Real-simulator "guarded owner raid" scenario.

Extends :class:`training_scenario.TrainingScenario` with the narrative used by
the battle recording:

* the objective is the guarded owner's room; the owner patrols the room and
  runs for cover as soon as the breach starts;
* the breach team waits at the perimeter entrance and only moves in after
  ``entry_delay_s``;
* one infiltrator (saboteur) stands next to the swarm mothership node (the
  real central control node) and destroys it with aimed shots -- the swarm
  then has to continue on dead-hand autonomy;
* a ``shock`` role drone stuns mannequins inside ``SHOCK_RANGE_M``;
* mannequins are neutralised permanently instead of respawning.

Everything else (movement, gunfire, ram sprint, pyro payload, guidance) is the
stock simulator logic, so the scenario runs on real PyBullet bodies and real
``VirtualDrone`` flight dynamics.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import pybullet as p

from training_scenario import Mannequin, TrainingScenario

SHOCK_RANGE_M = 1.6
SHOCK_STUN_S = 1.7
SHOCK_COOLDOWN_S = 1.5
MOTHERSHIP_SHOTS = 3
MOTHERSHIP_SHOT_INTERVAL_S = 0.42
OWNER_PATROL_SPEED = 0.6
OWNER_FLEE_SPEED = 1.45
OWNER_HIDE_DELAY_S = 1.2

MOTHERSHIP_RGBA = (0.78, 0.12, 0.62, 1.0)
MOTHERSHIP_EYE_RGBA = (1.0, 0.78, 0.15, 1.0)
MOTHERSHIP_LEG_RGBA = (0.45, 0.10, 0.40, 1.0)
WRECK_RGBA = (0.22, 0.20, 0.22, 1.0)


def _add_sphere(client: int, radius: float, pos: Sequence[float],
                rgba: Sequence[float]) -> int:
    vis = p.createVisualShape(p.GEOM_SPHERE, radius=radius,
                              rgbaColor=list(rgba), physicsClientId=client)
    return p.createMultiBody(0, -1, vis, basePosition=list(pos),
                             physicsClientId=client)


def _add_box(client: int, half: Sequence[float], pos: Sequence[float],
             rgba: Sequence[float]) -> int:
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=list(half),
                              rgbaColor=list(rgba), physicsClientId=client)
    return p.createMultiBody(0, -1, vis, basePosition=list(pos),
                             physicsClientId=client)


def _quat_from_z_to(d: Sequence[float]) -> Tuple[float, float, float, float]:
    n = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    if n < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    dx, dy, dz = d[0] / n, d[1] / n, d[2] / n
    dot = max(-1.0, min(1.0, dz))
    ax, ay = -dy, dx
    s = math.hypot(ax, ay)
    if s < 1e-7:
        if dot > 0:
            return (0.0, 0.0, 0.0, 1.0)
        return p.getQuaternionFromAxisAngle((1.0, 0.0, 0.0), math.pi)
    return p.getQuaternionFromAxisAngle((ax / s, ay / s, 0.0), math.acos(dot))


class RaidFx:
    """Short-lived visual effect bodies (tracers, arcs, blasts)."""

    def __init__(self, client: int) -> None:
        self.client = client
        self.items: List[Tuple[int, float]] = []

    def _track(self, body_id: int, expire: float) -> None:
        self.items.append((body_id, expire))

    def tracer(self, a: Sequence[float], b: Sequence[float], now: float,
               rgba: Sequence[float] = (1.0, 0.62, 0.12, 1.0),
               life: float = 0.13, radius: float = 0.035) -> None:
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length < 1e-3:
            return
        n = max(1, int(math.ceil(length / 0.85)))
        seg = length / n
        q = _quat_from_z_to((dx, dy, dz))
        for i in range(n):
            u = (i + 0.5) / n
            c = (a[0] + dx * u, a[1] + dy * u, a[2] + dz * u)
            bid = _add_box(self.client, (radius, radius, seg * 0.5), c, rgba)
            p.resetBasePositionAndOrientation(bid, list(c), q,
                                              physicsClientId=self.client)
            self._track(bid, now + life)

    def arc(self, a: Sequence[float], b: Sequence[float], now: float,
            seed: int = 1, life: float = 0.30, count: int = 9) -> None:
        rng = random.Random(seed)
        for i in range(count):
            u = (i + 0.5) / count
            x = a[0] + (b[0] - a[0]) * u
            y = a[1] + (b[1] - a[1]) * u
            z = a[2] + (b[2] - a[2]) * u
            jitter = 0.16 * math.sin(math.pi * u) if 0 < i < count - 1 else 0.0
            x += rng.uniform(-jitter, jitter)
            y += rng.uniform(-jitter, jitter)
            z += rng.uniform(-jitter, jitter)
            bid = _add_sphere(self.client, 0.055, (x, y, z),
                              (0.35, 0.85, 1.0, 1.0))
            self._track(bid, now + life)

    def blast(self, pos: Sequence[float], now: float, big: bool = True) -> None:
        radii = (0.30, 0.52, 0.78, 0.98) if big else (0.18, 0.32, 0.46)
        colors = [(1.0, 0.95, 0.5, 1.0), (1.0, 0.55, 0.1, 1.0),
                  (0.8, 0.18, 0.05, 1.0), (0.35, 0.32, 0.30, 1.0)]
        for i, r in enumerate(radii):
            col = colors[min(i, len(colors) - 1)]
            off = 0.16 * i
            bid = _add_sphere(self.client, r,
                              (pos[0], pos[1], pos[2] + off), col)
            self._track(bid, now + 0.30 + 0.07 * i)

    def update(self, now: float) -> None:
        keep: List[Tuple[int, float]] = []
        for body_id, expire in self.items:
            if now >= expire:
                try:
                    p.removeBody(body_id, physicsClientId=self.client)
                except Exception:
                    pass
            else:
                keep.append((body_id, expire))
        self.items = keep

    def clear(self) -> None:
        for body_id, _ in self.items:
            try:
                p.removeBody(body_id, physicsClientId=self.client)
            except Exception:
                pass
        self.items.clear()


@dataclass
class Owner:
    """Civilian ("owner of the premises") who patrols then runs for cover."""

    body_id: int
    x: float
    y: float
    yaw_rad: float = 0.0
    state: str = "patrol"
    patrol: List[Tuple[float, float]] = field(default_factory=list)
    patrol_idx: int = 0
    flee_xy: Tuple[float, float] = (0.0, 0.0)
    move_dir: Tuple[float, float] = (0.0, 0.0)

    def set_pose(self, client: int) -> None:
        p.resetBasePositionAndOrientation(
            self.body_id, (self.x, self.y, 0.0),
            p.getQuaternionFromEuler((0.0, 0.0, self.yaw_rad)),
            physicsClientId=client)


class RaidScenario(TrainingScenario):
    """Guarded-owner raid on real mannequin/drone mechanics."""

    def __init__(self, client: int, maze, *, rng: Optional[random.Random] = None,
                 assault_count: int = 3, mannequin_speed: float = 1.0,
                 entry_delay_s: float = 3.0, owner_cell: Optional[Tuple[int, int]] = None,
                 mothership_cell: Optional[Tuple[int, int]] = None,
                 saboteur_post_cell: Optional[Tuple[int, int]] = None,
                 saboteur_fire_at: float = 4.6, shooters: int = 2,
                 saboteur_retreat: bool = True,
                 saboteur_rendezvous: Optional[Tuple[int, int]] = None) -> None:
        super().__init__(
            client, maze, rng=rng or random.Random(4242),
            count=int(assault_count) + 1, armed_ratio=1.0,
            mannequin_speed=mannequin_speed, surrender_distance=0.0,
            assault=True, assault_headstart=0.0, ram_sprint=True,
            shooters=shooters, evade=False)
        self.entry_delay_s = float(entry_delay_s)
        self.owner: Optional[Owner] = None
        self.neutralized: Dict[int, float] = {}
        self.shock_zaps = 0
        self.mothership_shots = 0
        self.mothership_alive = False
        self.mothership_pos: Tuple[float, float] = (0.0, 0.0)
        self.mothership_parts: List[int] = []
        self.saboteur_fire_at = float(saboteur_fire_at)
        self._ms_next_shot = 1e9
        self._shock_ready: Dict[int, float] = {}
        self.stunned_until: Dict[int, float] = {}
        self.hold_spots: Dict[int, Tuple[float, float]] = {}
        self.saboteur_retreat = bool(saboteur_retreat)
        self.saboteur_rendezvous: Optional[Tuple[int, int]] = None
        self.fx = RaidFx(client)
        self._events: List[Tuple[float, str, str]] = []

        if owner_cell is not None:
            self.objective_cell = (int(owner_cell[0]), int(owner_cell[1]))
            self.objective_xy = maze.cell_center(*self.objective_cell)
            if self.objective_marker_id >= 0:
                p.resetBasePositionAndOrientation(
                    self.objective_marker_id,
                    (self.objective_xy[0], self.objective_xy[1], 0.03),
                    (0.0, 0.0, 0.0, 1.0), physicsClientId=client)

        # Recompute the perimeter entries relative to the guarded room.
        self._init_assault_geometry(len(self.mannequins))
        # After the sabotage the infiltrator goes back to the breach entry.
        self.saboteur_rendezvous = (
            saboteur_rendezvous if saboteur_rendezvous is not None
            else (self.entry_cells[0] if self.entry_cells else None))

        self.saboteur = self.mannequins[-1]
        self.saboteur_id = self.saboteur.mannequin_id
        self._saboteur_retreat = False
        self.saboteur_post_cell: Optional[Tuple[int, int]] = saboteur_post_cell

        team = self.mannequins[:-1]
        for i, mq in enumerate(team):
            cell = self.entry_cells[i % len(self.entry_cells)]
            self._place_mannequin(mq, cell)
            self._route_to_objective(mq)

        if saboteur_post_cell is not None:
            self._place_mannequin(self.saboteur, saboteur_post_cell)
        self._route_to_objective(self.saboteur)

        # The raid has no white-flag phase: an armed intruder stays a threat.
        # Nothing is a threat before the breach: the intruders hold outside
        # the perimeter until ``entry_delay_s`` (so the swarm is not drawn
        # toward them while the building is still quiet).
        for mq in self.mannequins:
            mq.can_surrender = False
            mq.surrendered = False
            mq.down = True
            mq.down_until = self.entry_delay_s
        for mq in self.mannequins:
            mq.shooter = False
        for mq in team[:max(0, int(shooters))]:
            mq.shooter = True

        if owner_cell is not None:
            self._init_owner(owner_cell)
        if mothership_cell is not None:
            mx, my = maze.cell_center(*mothership_cell)
            self.build_mothership((mx, my))

    # --------------------------------------------------------------- helpers
    def record_event(self, text: str, now: float) -> None:
        self._events.append((now, "info", text))

    def events(self) -> List[Tuple[float, str, str]]:
        return self._events

    def _room_cells_of(self, cell: Tuple[int, int]) -> List[Tuple[int, int]]:
        if cell not in self.maze.room_cells:
            return [cell]
        room: List[Tuple[int, int]] = []
        seen = {cell}
        stack = [cell]
        while stack:
            cur = stack.pop()
            room.append(cur)
            for nb in self._cell_neighbors(cur):
                if nb in self.maze.room_cells and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return room

    def _init_owner(self, owner_cell: Tuple[int, int]) -> None:
        cells = self._room_cells_of(owner_cell)
        xs = [self.maze.cell_center(*c)[0] for c in cells]
        ys = [self.maze.cell_center(*c)[1] for c in cells]
        half = 0.5 * self.maze.cell_size
        x0, x1 = min(xs) - half, max(xs) + half
        y0, y1 = min(ys) - half, max(ys) + half
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        hx, hy = 0.42 * (x1 - x0), 0.36 * (y1 - y0)
        patrol = [(cx - hx, cy - hy), (cx + hx, cy + hy)]
        # Run to the room corner farthest from where the breach team enters.
        ex = sum(self.maze.cell_center(*c)[0] for c in self.entry_cells[:3]) / 3.0
        ey = sum(self.maze.cell_center(*c)[1] for c in self.entry_cells[:3]) / 3.0
        corners = [(cx - hx, cy - hy), (cx + hx, cy - hy),
                   (cx - hx, cy + hy), (cx + hx, cy + hy)]
        flee = max(corners, key=lambda pt: math.hypot(pt[0] - ex, pt[1] - ey))
        ox, oy = patrol[0]
        body_id = self._create_mannequin_body(False, ox, oy)
        self.owner = Owner(body_id=body_id, x=ox, y=oy, patrol=patrol,
                           flee_xy=flee)
        self.owner.set_pose(self.client)

    # ------------------------------------------------------------ mothership
    def build_mothership(self, pos: Tuple[float, float]) -> None:
        """Create the visible swarm mothership node (central control node)."""
        x, y = pos
        self.mothership_pos = (x, y)
        self.mothership_alive = True
        self.mothership_shots = 0
        self._ms_next_shot = self.saboteur_fire_at
        parts: List[int] = []
        parts.append(_add_sphere(self.client, 0.55, (x, y, 0.85), MOTHERSHIP_RGBA))
        parts.append(_add_sphere(self.client, 0.24, (x, y, 1.30),
                                 MOTHERSHIP_EYE_RGBA))
        for sx in (-0.46, 0.46):
            for sy in (-0.34, 0.34):
                parts.append(_add_sphere(self.client, 0.20,
                                         (x + sx, y + sy, 0.30),
                                         MOTHERSHIP_LEG_RGBA))
        for i in range(6):
            ang = math.tau * i / 6.0
            parts.append(_add_sphere(
                self.client, 0.12,
                (x + 0.78 * math.cos(ang), y + 0.78 * math.sin(ang), 0.52),
                (0.95, 0.55, 0.85, 1.0)))
        parts.append(_add_box(self.client, (0.035, 0.035, 0.30),
                              (x, y, 1.72), MOTHERSHIP_EYE_RGBA))
        parts.append(_add_sphere(self.client, 0.10, (x, y, 2.02),
                                 (1.0, 0.20, 0.25, 1.0)))
        self.mothership_parts = parts

    def _destroy_mothership(self, now: float) -> None:
        if not self.mothership_alive:
            return
        self.mothership_alive = False
        self.mothership_online = False
        if self.saboteur_retreat:
            # The infiltrator rejoins the raid: he heads for the guarded room.
            self._saboteur_retreat = True
            self._route_to_objective(self.saboteur)
        x, y = self.mothership_pos
        for body_id in self.mothership_parts:
            try:
                p.removeBody(body_id, physicsClientId=self.client)
            except Exception:
                pass
        self.mothership_parts = []
        self.fx.blast((x, y, 0.75), now, big=True)
        # smouldering wreck
        for dx, dy, r in ((0.0, 0.0, 0.42), (0.42, -0.25, 0.24),
                          (-0.40, 0.28, 0.22)):
            self.mothership_parts.append(
                _add_sphere(self.client, r, (x + dx, y + dy, 0.30 + r * 0.4),
                            WRECK_RGBA))
        message = "MOTHERSHIP NODE DESTROYED by intruder gunfire -> dead hand"
        self.record_event(message, now)
        print(f"[RAID] {message}", flush=True)

    def _update_mothership(self, sim_now: float) -> None:
        if not self.mothership_alive:
            return
        if sim_now < self.saboteur_fire_at:
            return
        mq = self.saboteur
        if mq.mannequin_id in self.neutralized or mq.down:
            return
        if sim_now < self._ms_next_shot:
            return
        self._ms_next_shot = sim_now + MOTHERSHIP_SHOT_INTERVAL_S
        mx, my, mz = self._muzzle_pos(mq)
        core = (self.mothership_pos[0], self.mothership_pos[1], 0.92)
        mq.yaw_rad = math.atan2(core[1] - mq.y, core[0] - mq.x)
        self._sync_accessories(mq)
        self.fx.tracer((mx, my, mz), core, sim_now)
        self.mothership_shots += 1
        if self.mothership_shots >= MOTHERSHIP_SHOTS:
            self._destroy_mothership(sim_now)

    # ---------------------------------------------------------------- shock
    def _shock_target(self, drone) -> Optional[Mannequin]:
        best: Optional[Mannequin] = None
        best_d = 1e9
        pos = drone.position
        for mq in self.mannequins:
            if not self.is_threat(mq):
                continue
            dist = math.hypot(mq.x - pos[0], mq.y - pos[1])
            if dist > SHOCK_RANGE_M or dist >= best_d:
                continue
            if not (0.10 <= pos[2] <= 1.70):
                continue
            if not self._clear_line(drone, mq):
                continue
            best, best_d = mq, dist
        return best

    def _update_shock(self, sim_now: float, drones) -> None:
        for drone in drones:
            if getattr(drone, "swarm_role", "") != "shock":
                continue
            if sim_now < self._shock_ready.get(drone.drone_id, 0.0):
                continue
            mq = self._shock_target(drone)
            if mq is None:
                continue
            self.stunned_until[mq.mannequin_id] = sim_now + SHOCK_STUN_S
            self._shock_ready[drone.drone_id] = sim_now + SHOCK_COOLDOWN_S
            self.shock_zaps += 1
            a = (drone.position[0], drone.position[1], drone.position[2])
            self.fx.arc(a, (mq.x, mq.y, 1.05), sim_now,
                        seed=self.shock_zaps)
            self.record_event(
                f"ELECTROSHOCK d{drone.drone_id} stuns intruder "
                f"#{mq.mannequin_id}", sim_now)
            print(f"[RAID] ELECTROSHOCK d{drone.drone_id} stuns intruder "
                  f"#{mq.mannequin_id} for {SHOCK_STUN_S:.1f}s", flush=True)
            for st in self._guidance.values():
                st["replan_at"] = -1e9

    # ---------------------------------------------------------------- owner
    def _update_owner(self, sim_now: float, dt: float) -> None:
        owner = self.owner
        if owner is None:
            return
        if owner.state == "patrol":
            if sim_now >= self.entry_delay_s:
                owner.state = "flee"
                self.record_event("OWNER flees for cover", sim_now)
                print("[RAID] OWNER starts fleeing for cover", flush=True)
            else:
                tx, ty = owner.patrol[owner.patrol_idx % len(owner.patrol)]
                dx, dy = tx - owner.x, ty - owner.y
                dist = math.hypot(dx, dy)
                step = OWNER_PATROL_SPEED * dt
                if dist <= step:
                    owner.x, owner.y = tx, ty
                    owner.patrol_idx += 1
                elif dist > 1e-6:
                    owner.yaw_rad = math.atan2(dy, dx)
                    owner.x += dx / dist * step
                    owner.y += dy / dist * step
                owner.set_pose(self.client)
                self._place_objective_marker()
                return
        if owner.state == "flee":
            tx, ty = owner.flee_xy
            dx, dy = tx - owner.x, ty - owner.y
            dist = math.hypot(dx, dy)
            step = OWNER_FLEE_SPEED * dt
            if dist <= step:
                owner.x, owner.y = tx, ty
                owner.state = "cover"
                self.record_event("OWNER reaches cover", sim_now)
            elif dist > 1e-6:
                owner.yaw_rad = math.atan2(dy, dx)
                owner.x += dx / dist * step
                owner.y += dy / dist * step
            owner.set_pose(self.client)
            self._place_objective_marker()

    def _place_objective_marker(self) -> None:
        if self.objective_marker_id >= 0 and self.owner is not None:
            try:
                p.resetBasePositionAndOrientation(
                    self.objective_marker_id,
                    (self.owner.x, self.owner.y, 0.03),
                    (0.0, 0.0, 0.0, 1.0), physicsClientId=self.client)
            except Exception:
                pass

    # ------------------------------------------------------------- scenario
    def set_hold_spots(self, spots: Dict[int, Tuple[float, float]]) -> None:
        self.hold_spots = {int(k): (float(v[0]), float(v[1]))
                           for k, v in spots.items()}

    def guide_drone(self, drone, sim_now: float) -> None:
        if sim_now < self.entry_delay_s:
            spot = self.hold_spots.get(drone.drone_id)
            if spot is not None:
                drone.training_target = (spot[0], spot[1], 0.55)
                drone.training_chase = False
                drone.training_sprint = False
                drone.training_assess = False
                drone.payload_run = False
                return
        super().guide_drone(drone, sim_now)

    def update_raid(self, sim_now: float, dt: float, drones=None) -> None:
        """Per-tick narrative layer: owner, electroshock, mothership, effects."""
        self._update_owner(sim_now, dt)
        if drones is not None:
            self._update_shock(sim_now, drones)
        self._update_mothership(sim_now)
        self.fx.update(sim_now)

    def _stunned_ids(self, sim_now: float) -> set:
        return {mid for mid, until in self.stunned_until.items()
                if sim_now < until}

    def update_motion(self, sim_now: float, dt: float) -> None:
        if sim_now < self.entry_delay_s:
            return
        stunned = self._stunned_ids(sim_now)
        if not stunned:
            super().update_motion(sim_now, dt)
            return
        saved: Dict[int, float] = {}
        for mq in self.mannequins:
            if mq.mannequin_id in stunned:
                saved[mq.mannequin_id] = mq.speed
                mq.speed = 0.0
        try:
            super().update_motion(sim_now, dt)
        finally:
            for mq in self.mannequins:
                if mq.mannequin_id in saved:
                    mq.speed = saved[mq.mannequin_id]

    def update_fire(self, sim_now: float, drones) -> None:
        stunned = self._stunned_ids(sim_now)
        if not stunned:
            super().update_fire(sim_now, drones)
            return
        silenced = []
        for mq in self.mannequins:
            if mq.mannequin_id in stunned and mq.shooter:
                mq.shooter = False
                silenced.append(mq)
        try:
            super().update_fire(sim_now, drones)
        finally:
            for mq in silenced:
                mq.shooter = True

    def _route_to_objective(self, mq: Mannequin) -> None:
        goal = self.objective_cell
        if mq.mannequin_id == getattr(self, "saboteur_id", -1):
            if not self._saboteur_retreat:
                goal = self.saboteur_post_cell or (mq.row, mq.col)
            elif self.saboteur_rendezvous is not None:
                goal = self.saboteur_rendezvous
        path = self.bfs_path((mq.row, mq.col), goal)
        mq.path = deque(path[1:]) if len(path) > 1 else deque()

    def _choose_mannequin_destination(self, mq: Mannequin) -> None:
        if mq.mannequin_id == self.saboteur_id:
            if not self._saboteur_retreat or self.saboteur_rendezvous is not None:
                mq.path.clear()
                return
        super()._choose_mannequin_destination(mq)

    def update_attack_sprint(self, drone, mq: Optional[Mannequin]) -> None:
        if getattr(drone, "swarm_role", "") == "shock":
            # The shock drone keeps its stand-off and discharges instead of
            # diving into a one-way ram sprint.
            drone.training_sprint = False
            return
        super().update_attack_sprint(drone, mq)

    # ------------------------------------------------------------ hits/kill
    def _lay_down(self, mq: Mannequin) -> None:
        try:
            p.resetBasePositionAndOrientation(
                mq.body_id, (mq.x, mq.y, 0.20),
                p.getQuaternionFromEuler((math.pi / 2.0, 0.0, mq.yaw_rad)),
                physicsClientId=self.client)
        except Exception:
            pass
        if mq.weapon_body_id >= 0:
            wx, wy = self._local_to_world(mq, 0.30, -0.45)
            try:
                p.resetBasePositionAndOrientation(
                    mq.weapon_body_id, (wx, wy, 0.04),
                    p.getQuaternionFromEuler((0.0, 0.0, mq.yaw_rad + 0.6)),
                    physicsClientId=self.client)
            except Exception:
                pass

    def _register_hit(self, drone, mq: Mannequin, sim_now: float,
                      hit_speed: float, hit_energy: float,
                      source: str = "RAM") -> None:
        if mq.mannequin_id in self.neutralized:
            return
        self.armed_hits += 1
        mq.hits += 1
        self.intercepted += 1
        self.last_hit_time = sim_now
        self.last_hit_speed = hit_speed
        self.max_hit_speed = max(self.max_hit_speed, hit_speed)
        if source == "PYRO":
            self.pyro_hits += 1
        self.neutralized[mq.mannequin_id] = sim_now
        mq.down = True
        mq.down_until = 1e18
        mq.path.clear()
        self._lay_down(mq)
        self.last_hit_text = (
            f"{source}-NEUTRALISED intruder #{mq.mannequin_id} "
            f"d{drone.drone_id} total={len(self.neutralized)}")
        self.record_event(
            f"INTRUDER #{mq.mannequin_id} NEUTRALISED ({source})", sim_now)
        print(f"[RAID] {self.last_hit_text}", flush=True)
        for st in self._guidance.values():
            st["replan_at"] = -1e9

    # --------------------------------------------------------------- status
    def threats_left(self) -> int:
        return sum(1 for mq in self.mannequins if self.is_threat(mq))

    def pending_enemies(self) -> int:
        return sum(1 for mq in self.mannequins
                   if mq.mannequin_id not in self.neutralized)

    def all_neutralized(self) -> bool:
        return self.pending_enemies() == 0

    def raid_status_text(self, sim_now: float) -> str:
        mship = "ONLINE" if self.mothership_alive else "DESTROYED"
        if sim_now < self.entry_delay_s:
            phase = "QUIET"
        elif self.mothership_alive:
            phase = "BREACH / MOTHERSHIP GUIDANCE"
        else:
            phase = "DEAD HAND / SWARM AUTONOMY"
        return (f"{phase}  mothership={mship}  threats={self.threats_left()} "
                f"neutralised={len(self.neutralized)}")
