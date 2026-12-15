"""Training scenario: flying drone + patrolling armed mannequins.

The drone autonomously follows maze cell-centre waypoints to the nearest
*armed* mannequin and rams it.  Mannequins patrol through the maze; unarmed
mannequins are visual-only decoys and cannot be collided with (collision
group mask is zero), so the drone physically impacts only armed mannequins
(and the maze geometry).
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import pybullet as p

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


class TrainingScenario:
    """Moves mannequins and generates waypoint guidance for the drone."""

    def __init__(self, client: int, maze, rng: Optional[random.Random] = None,
                 count: int = 3, armed_ratio: float = 0.67,
                 mannequin_speed: float = 0.55,
                 surrender_distance: float = 2.0) -> None:
        self.client = client
        self.maze = maze
        self.rng = rng or random.Random(4242)
        self.mannequin_speed = float(mannequin_speed)
        self.surrender_distance = float(surrender_distance)
        self.patrol_paused = False
        self.armed_hits = 0
        self.white_flag_recognitions = 0
        self.white_flag_false_positives = 0
        self.swarm_task_active = False
        self.last_hit_time = -1e9
        self.last_hit_text = ""
        self.last_white_flag_text = ""

        count = max(1, min(12, int(count)))
        armed_count = max(1, int(round(count * max(0.0, min(1.0, armed_ratio)))))
        armed_flags = [True] * armed_count + [False] * (count - armed_count)
        self.rng.shuffle(armed_flags)

        start_cell = maze.point_to_cell(*maze.start_center)
        used: set = set()
        self.mannequins: List[Mannequin] = []
        surrender_assigned = False
        for i in range(count):
            cell = self._pick_cell(start_cell, used, min_dist_cells=2)
            used.add(cell)
            cx, cy = maze.cell_center(*cell)
            body_id = self._create_mannequin_body(armed_flags[i], cx, cy)
            can_surrender = bool(armed_flags[i] and not surrender_assigned)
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
            )
            if armed_flags[i]:
                mq.weapon_body_id = self._create_weapon_body(cx, cy, 0.0)
            mq.flag_body_id = self._create_flag_body()
            self._sync_accessories(mq)
            self.mannequins.append(mq)

        self._guidance: Dict[int, Dict[str, object]] = {}
        self._selected = 0

    # ------------------------------------------------------------- geometry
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
                   min_dist_m: float = 0.0) -> Tuple[int, int]:
        candidates = []
        for r in range(self.maze.rows):
            for c in range(self.maze.cols):
                if (r, c) in used:
                    continue
                if avoid_cell is not None:
                    if abs(r - avoid_cell[0]) + abs(c - avoid_cell[1]) < min_dist_cells:
                        continue
                if avoid_xy is not None:
                    cx, cy = self.maze.cell_center(r, c)
                    if math.hypot(cx - avoid_xy[0], cy - avoid_xy[1]) < min_dist_m:
                        continue
                candidates.append((r, c))
        if not candidates:
            candidates = [(r, c) for r in range(self.maze.rows)
                          for c in range(self.maze.cols)]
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
        for _ in range(12):
            dest = self._pick_cell(None, set(), 0)
            if dest == cell:
                continue
            path = self.bfs_path(cell, dest)
            if len(path) > 1:
                mq.path = deque(path[1:])
                return
        mq.path.clear()

    def update_motion(self, sim_now: float, dt: float) -> None:
        if self.patrol_paused:
            return
        for mq in self.mannequins:
            step = mq.speed * dt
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

    def teleport_mannequin(self, mq: Mannequin, cell: Tuple[int, int]) -> None:
        self._place_mannequin(mq, cell)
        self._choose_mannequin_destination(mq)

    @staticmethod
    def is_threat(mq: Mannequin) -> bool:
        return bool(mq.armed and not mq.surrendered)

    def surrender_mannequin(self, mq: Mannequin, sim_now: float,
                            reason: str = "manual") -> bool:
        if not self.is_threat(mq):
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
        for st in self._guidance.values():
            st["replan_at"] = -1e9
        return True

    def guide_drone(self, drone, sim_now: float) -> None:
        """Set ``drone.training_target`` to the next waypoint / mannequin."""
        did = drone.drone_id
        state = self._guidance.get(did)
        if state is None:
            state = {
                "target_id": None,
                "target_cell": None,
                "waypoints": [],
                "wp_index": 0,
                "replan_at": -1e9,
            }
            self._guidance[did] = state

        # Automatically triggered white-flag mannequin: drops its weapon when
        # the drone gets close enough to engage it.
        if self.surrender_distance > 0.0:
            for mq in self.mannequins:
                if (mq.can_surrender and self.is_threat(mq) and
                        math.hypot(mq.x - drone.position[0],
                                   mq.y - drone.position[1]) <= self.surrender_distance):
                    self.surrender_mannequin(mq, sim_now, reason="close approach")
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
                drone.training_target = (current_mq.x, current_mq.y, 0.55)
                self.swarm_task_active = False
                return
            state["replan_at"] = -1e9
            state["target_id"] = None

        need_replan = sim_now >= float(state["replan_at"])
        if need_replan:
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
                if score < best_score:
                    best_score = score
                    mq = cand
                    path = cpath
            if mq is None:
                # No armed threats left: hand control to the onboard swarm
                # exploration task (five ToF rangefinders, autonomous_nav).
                drone.training_target = None
                drone.training_assess = False
                drone.training_chase = False
                if not self.swarm_task_active:
                    self.swarm_task_active = True
                    print("[TRAINING] no armed threats remain -> SWARM_TASK "
                          "(autonomous maze exploration with 5x ToF)", flush=True)
                return
            self.swarm_task_active = False
            target_cell = (mq.row, mq.col)
            if (mq.mannequin_id != state.get("target_id") or
                    target_cell != state.get("target_cell")):
                state["target_id"] = mq.mannequin_id
                state["target_cell"] = target_cell
                # Build waypoint list from the current cell centre (if not
                # already there) through every cell on the BFS route.
                centers = [self.maze.cell_center(*cell) for cell in path]
                if centers and math.hypot(centers[0][0] - drone.position[0],
                                          centers[0][1] - drone.position[1]) < 0.35:
                    centers = centers[1:]
                state["waypoints"] = centers
                state["wp_index"] = 0
            state["replan_at"] = sim_now + 0.5

        target_mq = next((m for m in self.mannequins
                          if m.mannequin_id == state.get("target_id")), None)
        if target_mq is None:
            drone.training_target = None
            drone.training_assess = False
            drone.training_chase = False
            return

        drone.training_assess = False
        waypoints: List[Tuple[float, float]] = state.get("waypoints", [])  # type: ignore
        wp_index = int(state.get("wp_index", 0))
        while wp_index < len(waypoints):
            wx, wy = waypoints[wp_index]
            if math.hypot(wx - drone.position[0], wy - drone.position[1]) <= 0.30:
                wp_index += 1
            else:
                break
        state["wp_index"] = wp_index
        if wp_index < len(waypoints):
            wx, wy = waypoints[wp_index]
            drone.training_target = (wx, wy, 0.55)
            drone.training_chase = False
        else:
            # Final leg: chase the moving armed mannequin and ram it.
            drone.training_target = (target_mq.x, target_mq.y, 0.55)
            drone.training_chase = True

    # ------------------------------------------------------------ hits/score
    def check_hits(self, drone, sim_now: float) -> None:
        for mq in self.mannequins:
            if not self.is_threat(mq):
                continue
            if sim_now < mq.cooldown_until:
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
                dist_h = math.hypot(drone.position[0] - mq.x, drone.position[1] - mq.y)
                if dist_h < 0.28 and 0.05 < drone.position[2] < 1.9:
                    hit = True
            if not hit:
                continue
            self.armed_hits += 1
            mq.hits += 1
            self.last_hit_time = sim_now
            self.last_hit_text = f"HIT armed mannequin #{mq.mannequin_id} total={self.armed_hits}"
            print(f"[TRAINING] {self.last_hit_text}", flush=True)
            # Respawn the struck mannequin far from the drone so the next
            # target is a new armed mannequin.
            mq.cooldown_until = sim_now + 0.6
            cell = self._pick_cell(
                None, set(), 0,
                avoid_xy=(drone.position[0], drone.position[1]),
                min_dist_m=3.5,
            )
            self.teleport_mannequin(mq, cell)
            # Invalidate the guidance cache so the drone picks a new target.
            for st in self._guidance.values():
                st["replan_at"] = -1e9

    def status_text(self) -> str:
        threats = sum(1 for m in self.mannequins if self.is_threat(m))
        surrendered = sum(1 for m in self.mannequins if m.surrendered)
        recognized = sum(1 for m in self.mannequins if m.recognized)
        if threats <= 0 and self.swarm_task_active:
            mode = "SWARM_TASK"
        elif any(m.surrendered and not m.recognized for m in self.mannequins):
            mode = "ASSESS"
        elif threats > 0:
            mode = "HUNT"
        else:
            mode = "IDLE"
        return (f"TRAINING mode={mode} mannequins={len(self.mannequins)} "
                f"threats={threats} surrendered={surrendered} "
                f"flag_recognized={recognized} hits={self.armed_hits} "
                f"patrol={'PAUSED' if self.patrol_paused else 'ON'}")
