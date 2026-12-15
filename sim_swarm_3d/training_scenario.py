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


class TrainingScenario:
    """Moves mannequins and generates waypoint guidance for the drone."""

    def __init__(self, client: int, maze, rng: Optional[random.Random] = None,
                 count: int = 3, armed_ratio: float = 0.67,
                 mannequin_speed: float = 0.55) -> None:
        self.client = client
        self.maze = maze
        self.rng = rng or random.Random(4242)
        self.mannequin_speed = float(mannequin_speed)
        self.patrol_paused = False
        self.armed_hits = 0
        self.last_hit_time = -1e9
        self.last_hit_text = ""

        count = max(1, min(12, int(count)))
        armed_count = max(1, int(round(count * max(0.0, min(1.0, armed_ratio)))))
        armed_flags = [True] * armed_count + [False] * (count - armed_count)
        self.rng.shuffle(armed_flags)

        start_cell = maze.point_to_cell(*maze.start_center)
        used: set = set()
        self.mannequins: List[Mannequin] = []
        for i in range(count):
            cell = self._pick_cell(start_cell, used, min_dist_cells=2)
            used.add(cell)
            cx, cy = maze.cell_center(*cell)
            body_id = self._create_mannequin_body(armed_flags[i], cx, cy)
            mq = Mannequin(
                mannequin_id=i + 1,
                armed=armed_flags[i],
                body_id=body_id,
                row=cell[0],
                col=cell[1],
                x=cx,
                y=cy,
                speed=self.mannequin_speed,
            )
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
        if armed:
            positions.append((0.28, -0.16, 1.02))
            shape_types.append(p.GEOM_BOX)
            half_extents.append((0.30, 0.028, 0.035))
            radii.append(0.0)
            lengths.append(0.0)
            colors.append(ARMED_WEAPON_RGBA)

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

    def _place_mannequin(self, mq: Mannequin, cell: Tuple[int, int]) -> None:
        mq.row, mq.col = cell
        mq.x, mq.y = self.maze.cell_center(*cell)
        mq.path.clear()
        p.resetBasePositionAndOrientation(
            mq.body_id, (mq.x, mq.y, 0.0),
            p.getQuaternionFromEuler((0.0, 0.0, mq.yaw_rad)),
            physicsClientId=self.client,
        )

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

    def teleport_mannequin(self, mq: Mannequin, cell: Tuple[int, int]) -> None:
        self._place_mannequin(mq, cell)
        self._choose_mannequin_destination(mq)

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
            if not mq.armed:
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

        drone_cell = self.maze.point_to_cell(drone.position[0], drone.position[1])
        max_r, max_c = self.maze.rows - 1, self.maze.cols - 1
        drone_cell = (max(0, min(max_r, drone_cell[0])),
                      max(0, min(max_c, drone_cell[1])))

        current_tid = state.get("target_id")
        need_replan = sim_now >= float(state["replan_at"])
        if need_replan:
            # Prefer the current target (hysteresis) unless another one is
            # clearly closer.
            mq, path = None, []
            best_score = 1e18
            for cand in self.mannequins:
                if not cand.armed:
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
                drone.training_target = None
                return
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
            return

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
            if not mq.armed:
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
        armed = sum(1 for m in self.mannequins if m.armed)
        return (f"TRAINING mannequins={len(self.mannequins)} armed={armed} "
                f"hits={self.armed_hits} patrol={'PAUSED' if self.patrol_paused else 'ON'}")
