"""Decentralized swarm intelligence for mothership-offline combat sorties.

"Dead hand" mode: when the mothership / ground station is offline (server link
lost for more than ``DEAD_HAND_MS`` during a combat sortie, or triggered
manually), the swarm keeps fighting using only onboard sensors and ESP-NOW
radio.  No central planner is involved:

* every drone broadcasts a compact state message over the simulated ESP-NOW
  links (same RSSI/range model as :class:`swarm_radio.SwarmRadio`): locally
  detected threat contacts, its current claim, dead-hand flag, leader vote and
  battery;
* contacts are shared and flooded hop-by-hop through the mesh, so the swarm
  builds a common tactical picture even when the drones are out of range of
  each other;
* shared vision: a drone only sees what falls inside its forward camera cone
  and has a clear line of sight (walls block it), while ``SharedVisibility``
  fuses the cell views of every member into one common coverage map - a
  contact behind one drone still enters the picture through a neighbour;
* armed mannequins are assigned by a deterministic distributed auction run on
  every drone's merged inbox: each drone bids its BFS path length to the
  threat (with urgency bonus for attackers close to the building core and
  claim hysteresis); conflicts are resolved by ``(bid, drone_id)``;
* a leader (lowest id among connected armed drones) is elected and reported;
* with no known threats the swarm keeps a combat air patrol: every drone
  sweeps its own maze sector, routing with the onboard 5x ToF navigator;
* battery-aware RTB: below ``rtb_battery_mv`` the drone returns to the launch
  pad;
* white-flag protocol: an assigned attacker that surrenders is inspected from
  standoff distance and, once the flag is recognised, released from the claims.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from protocol import (
    SWARM_ROLE_AUTONOMOUS_PATROL,
    SWARM_ROLE_AUTONOMOUS_RTB,
    SWARM_ROLE_AUTONOMOUS_SEARCH,
    SWARM_ROLE_AUTONOMOUS_TRACK,
)
from swarm_vision import (
    DEFAULT_HALF_FOV_DEG,
    SharedVisibility,
    in_camera_cone,
    grid_line_of_sight,
)


@dataclass
class SwarmConfig:
    sensor_range_m: float = 3.8
    camera_half_fov_deg: float = DEFAULT_HALF_FOV_DEG
    msg_period_s: float = 0.2
    contact_ttl_s: float = 6.0
    visibility_ttl_s: float = 1.0
    vision_period_s: float = 0.25
    cost_w: float = 1.0
    urgency_w: float = 0.55
    hysteresis: float = 1.4
    rtb_battery_mv: float = 7250.0

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict) -> "SwarmConfig":
        cfg = SwarmConfig()
        for key, val in data.items():
            if hasattr(cfg, key):
                setattr(cfg, key, type(getattr(cfg, key))(val))
        return cfg

    @staticmethod
    def load(path: Optional[str], fallback: Optional["SwarmConfig"] = None) -> "SwarmConfig":
        cfg = fallback or SwarmConfig()
        if not path:
            return cfg
        p = Path(path)
        if not p.exists():
            return cfg
        try:
            data = np.load(str(p))
            d = {k: float(data[k]) for k in data.files if k in cfg.to_dict()}
            return SwarmConfig.from_dict(d)
        except Exception:
            return cfg

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(p), **{k: np.array(v) for k, v in self.to_dict().items()})


class SwarmMind:
    """Distributed combat coordination for the swarm without the mothership."""

    def __init__(self, maze, scenario, drone_ids: List[int],
                 launch_xy: Optional[Tuple[float, float]] = None,
                 config: Optional[SwarmConfig] = None) -> None:
        self.maze = maze
        self.scenario = scenario
        self.drone_ids = [int(d) for d in drone_ids]
        self.launch_xy = launch_xy or maze.start_center
        self.cfg = config or SwarmConfig()
        self.objective_xy = getattr(scenario, "objective_xy", maze.start_center)
        self._mq_by_id = {m.mannequin_id: m for m in scenario.mannequins}

        self.inboxes: Dict[int, List[dict]] = {d: [] for d in self.drone_ids}
        self.contacts: Dict[int, dict] = {}
        self._local_seen: Dict[int, Dict[int, dict]] = {d: {} for d in self.drone_ids}
        self._peer_msgs: Dict[int, Dict[int, dict]] = {d: {} for d in self.drone_ids}
        self.claims: Dict[int, Optional[int]] = {d: None for d in self.drone_ids}
        self.mode: Dict[int, str] = {d: "PATROL" for d in self.drone_ids}
        self.leader_id: Optional[int] = None
        self._routes: Dict[int, dict] = {}
        self._patrol_idx: Dict[int, int] = {d: 0 for d in self.drone_ids}
        self._sectors: Optional[Dict[int, List[Tuple[int, int]]]] = None
        self._next_msg = -1e9
        self._next_assign = -1e9
        self._next_vision = -1e9
        self._last_now = 0.0
        self.visibility = SharedVisibility(ttl_s=self.cfg.visibility_ttl_s)
        self._current_assignment: Dict[int, Optional[int]] = {
            d: None for d in self.drone_ids}
        self._len_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int] = {}
        self._last_links = 0
        self.stats = {
            "tx_messages": 0,
            "rx_messages": 0,
            "relayed_contacts": 0,
            "assignments": 0,
            "reassignments": 0,
            "leader_changes": 0,
            "patrol_cycles": 0,
            "rtb": 0,
            "shared_vision_cells": 0,
        }
        self._last_assignment: Dict[int, Optional[int]] = {}

    # ------------------------------------------------------------- helpers
    def reset(self) -> None:
        for inbox in self.inboxes.values():
            inbox.clear()
        self.contacts.clear()
        for d in self.drone_ids:
            self._local_seen[d].clear()
            self._peer_msgs[d].clear()
            self.claims[d] = None
            self.mode[d] = "PATROL"
            self._patrol_idx[d] = 0
        self._routes.clear()
        self._sectors = None
        self.leader_id = None
        self._next_assign = -1e9
        self._next_vision = -1e9
        self._last_now = 0.0
        self.visibility.reset()
        self._current_assignment = {d: None for d in self.drone_ids}

    def _clamp_cell(self, cell: Tuple[int, int]) -> Tuple[int, int]:
        r = max(0, min(self.maze.rows - 1, int(cell[0])))
        c = max(0, min(self.maze.cols - 1, int(cell[1])))
        return (r, c)

    def _sector_cells(self, did: int) -> List[Tuple[int, int]]:
        if self._sectors is None:
            cells = sorted(self.scenario.reachable_cells)
            n = max(1, len(self.drone_ids))
            k = len(cells)
            self._sectors = {}
            for i, d in enumerate(self.drone_ids):
                start = (i * k) // n
                end = ((i + 1) * k) // n
                block = cells[start:end]
                self._sectors[d] = block or list(cells)
        return self._sectors.get(did, [])

    def _path_len(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        key = (a, b)
        cached = self._len_cache.get(key)
        if cached is not None:
            return cached
        try:
            path = self.scenario.bfs_path(a, b)
        except Exception:
            path = []
        val = len(path) if path else 9999
        self._len_cache[key] = val
        return val

    # ------------------------------------------------------------- vision
    def _can_see(self, drone, x: float, y: float, z: float = 1.0,
                 ignore_body_id: int = -1) -> bool:
        """Limited-FOV, occlusion-aware visibility (shared swarm vision)."""
        fn = getattr(self.scenario, "can_see_point", None)
        if fn is not None:
            try:
                return bool(fn(drone, x, y, z,
                               range_m=self.cfg.sensor_range_m,
                               half_fov_deg=self.cfg.camera_half_fov_deg,
                               ignore_body_id=ignore_body_id))
            except TypeError:
                pass
        pos = drone.position
        yaw = float(getattr(drone, "yaw_cw_deg", 0.0))
        if not in_camera_cone(yaw, (pos[0], pos[1]), (x, y),
                              self.cfg.camera_half_fov_deg,
                              self.cfg.sensor_range_m):
            return False
        return grid_line_of_sight(self.maze, (pos[0], pos[1]), (x, y))

    def _update_visibility(self, drones: Dict[int, object], now: float) -> None:
        """Fuse every drone's camera cone + LOS into the shared coverage map."""
        if now < self._next_vision:
            return
        self._next_vision = now + self.cfg.vision_period_s
        cells = sorted(self.scenario.reachable_cells)
        for did, drone in drones.items():
            observed = []
            for cell in cells:
                cx, cy = self.maze.cell_center(*cell)
                if self._can_see(drone, cx, cy, 0.55):
                    observed.append(cell)
            self.visibility.update(did, observed, now)
        self.visibility.prune(now)
        self.stats["shared_vision_cells"] = self.visibility.coverage(now)

    # --------------------------------------------------------- messaging
    def _local_detect(self, drones: Dict[int, object], now: float) -> None:
        for did, drone in drones.items():
            seen = self._local_seen[did]
            visible_now = set()
            for mq in self.scenario.mannequins:
                if not (self.scenario.is_threat(mq) or mq.surrendered):
                    continue
                if not self._can_see(drone, mq.x, mq.y, 1.0,
                                     getattr(mq, "body_id", -1)):
                    continue
                visible_now.add(mq.mannequin_id)
                state = "surrendered" if mq.surrendered else "armed"
                seen[mq.mannequin_id] = {
                    "x": float(mq.x), "y": float(mq.y), "ts": now,
                    "state": state, "witness": did,
                    "witnesses": {did: now},
                }
                c = self.contacts.get(mq.mannequin_id)
                if c is None:
                    c = {"x": float(mq.x), "y": float(mq.y), "ts": now,
                         "state": state, "witnesses": {}}
                    self.contacts[mq.mannequin_id] = c
                c["x"] = float(mq.x)
                c["y"] = float(mq.y)
                c["ts"] = max(float(c.get("ts", 0.0)), now)
                c["state"] = state
                c.setdefault("witnesses", {})[did] = now
            for mqid in list(seen):
                if mqid not in visible_now:
                    seen.pop(mqid, None)

    def _compose(self, did: int, drone, now: float) -> dict:
        contacts = {}
        for mqid, c in self.contacts.items():
            if now - c["ts"] <= self.cfg.contact_ttl_s:
                contacts[mqid] = dict(c)
        for mqid, c in self._local_seen[did].items():
            if now - c["ts"] <= 2.0:
                contacts[mqid] = dict(c)
        return {
            "dead_hand": bool(getattr(drone, "dead_hand", False)),
            "leader_vote": did,
            "battery_mv": int(getattr(drone, "battery_mv", 0)),
            "pos": tuple(drone.position),
            "contacts": contacts,
            "claim": self.claims.get(did),
            "mode": self.mode.get(did, "PATROL"),
        }

    def _exchange(self, drones: Dict[int, object], radio, now: float) -> None:
        if now < self._next_msg:
            return
        self._next_msg = now + self.cfg.msg_period_s
        links = 0
        for src, sdrone in drones.items():
            msg = self._compose(src, sdrone, now)
            for dst, ddrone in drones.items():
                if dst == src:
                    continue
                if radio is not None:
                    try:
                        ok = radio.link_ok(sdrone.position, ddrone.position)
                    except Exception:
                        ok = False
                else:
                    ok = (math.dist(sdrone.position, ddrone.position) <= self.cfg.sensor_range_m)
                if not ok:
                    continue
                links += 1
                self.inboxes[dst].append({"src": src, "ts": now, "msg": msg})
                self.stats["tx_messages"] += 1
        self._last_links = links

        for did, inbox in self.inboxes.items():
            while inbox:
                item = inbox.pop(0)
                self.stats["rx_messages"] += 1
                msg = item["msg"]
                peer = self._peer_msgs[did].setdefault(item["src"], {})
                peer.update(msg)
                for mqid, c in msg.get("contacts", {}).items():
                    old = self.contacts.get(mqid)
                    if old is None:
                        self.contacts[mqid] = dict(c)
                        self.stats["relayed_contacts"] += 1
                        continue
                    merged = dict(old) if old["ts"] >= c["ts"] else dict(c)
                    merged["ts"] = max(old.get("ts", -1e9), c["ts"])
                    witnesses = dict(old.get("witnesses", {}))
                    for wid, ts in c.get("witnesses", {}).items():
                        witnesses[wid] = max(witnesses.get(wid, -1e9), ts)
                    if c.get("witness"):
                        witnesses[c["witness"]] = max(
                            witnesses.get(c["witness"], -1e9), c["ts"])
                    merged["witnesses"] = witnesses
                    self.contacts[mqid] = merged
                    self.stats["relayed_contacts"] += 1

    # -------------------------------------------------------- consensus
    def _elect_leader(self, drones: Dict[int, object], now: float) -> None:
        alive = []
        for did in self.drone_ids:
            peer = self._peer_msgs[did].get(did)
            own_dead = bool(getattr(drones[did], "dead_hand", False))
            peers_dead = [
                pid for pid, msg in self._peer_msgs[did].items()
                if msg.get("dead_hand", False)
            ]
            if own_dead or peers_dead:
                alive.append(did)
        if not alive:
            alive = list(self.drone_ids)
        leader = min(alive)
        if leader != self.leader_id:
            self.stats["leader_changes"] += 1
            self.leader_id = leader

    def _assign(self, drones: Dict[int, object], now: float) -> Dict[int, Optional[int]]:
        """Distributed auction over the merged contact picture."""
        candidates = []
        for mqid, c in self.contacts.items():
            if now - c["ts"] > self.cfg.contact_ttl_s:
                continue
            mq = self._mq_by_id.get(mqid)
            if mq is None:
                continue
            if not (self.scenario.is_threat(mq) or
                    (mq.surrendered and not mq.recognized)):
                continue
            cell = self._clamp_cell(self.maze.point_to_cell(c["x"], c["y"]))
            obj_cell = self._clamp_cell(
                self.maze.point_to_cell(self.objective_xy[0], self.objective_xy[1]))
            urgency_cells = self._path_len(cell, obj_cell)
            candidates.append((mqid, cell, urgency_cells))
        # Most urgent threats (closest to the core) are auctioned first.
        candidates.sort(key=lambda item: (item[2], item[0]))

        assignment: Dict[int, Optional[int]] = {d: None for d in self.drone_ids}
        free = set(self.drone_ids)
        drone_cells = {
            d: self._clamp_cell(self.maze.point_to_cell(
                drones[d].position[0], drones[d].position[1]))
            for d in self.drone_ids
        }
        for mqid, cell, urgency_cells in candidates:
            if not free:
                break
            best_d, best_cost = None, 1e9
            for did in sorted(free):
                cost = self.cfg.cost_w * self._path_len(drone_cells[did], cell)
                cost -= self.cfg.urgency_w * max(0.0, 10.0 - urgency_cells)
                if self.claims.get(did) == mqid:
                    cost -= self.cfg.hysteresis
                if cost < best_cost - 1e-9:
                    best_cost = cost
                    best_d = did
            if best_d is not None:
                assignment[best_d] = mqid
                free.discard(best_d)

        for did in self.drone_ids:
            old = self._last_assignment.get(did)
            new = assignment.get(did)
            if new is not None and new != old:
                if old is not None:
                    self.stats["reassignments"] += 1
                self.stats["assignments"] += 1
        self._last_assignment = dict(assignment)
        self.claims = dict(assignment)
        return assignment

    # --------------------------------------------------------- guidance
    def _navigate(self, did: int, drone, goal_cell: Tuple[int, int],
                  mq, now: float, allow_chase: bool) -> bool:
        st = self._routes.setdefault(did, {})
        cur = self._clamp_cell(self.maze.point_to_cell(
            drone.position[0], drone.position[1]))
        key = (goal_cell, mq.mannequin_id if mq is not None else None)
        if st.get("key") != key or now >= st.get("replan_at", 0.0):
            path = self.scenario.bfs_path(cur, goal_cell)
            centers = [self.maze.cell_center(*c) for c in path]
            if centers and math.hypot(centers[0][0] - drone.position[0],
                                      centers[0][1] - drone.position[1]) < 0.35:
                centers = centers[1:]
            st.update(key=key, waypoints=centers, wp_index=0,
                      replan_at=now + 0.6)
        wps: List[Tuple[float, float]] = st.get("waypoints", [])  # type: ignore
        idx = int(st.get("wp_index", 0))
        while idx < len(wps):
            wx, wy = wps[idx]
            if math.hypot(wx - drone.position[0], wy - drone.position[1]) <= 0.32:
                idx += 1
            else:
                break
        st["wp_index"] = idx
        if idx < len(wps):
            wx, wy = wps[idx]
            drone.training_target = (wx, wy, 0.55)
            drone.training_chase = False
            target_mq = mq if allow_chase else None
            self.scenario.update_payload_attack(drone, target_mq, now)
            self.scenario.update_attack_sprint(drone, target_mq)
            return False
        if mq is not None and allow_chase:
            drone.training_target = (mq.x, mq.y, 0.55)
            drone.training_chase = True
            self.scenario.update_payload_attack(drone, mq, now)
            self.scenario.update_attack_sprint(drone, mq)
        else:
            gx, gy = self.maze.cell_center(*goal_cell)
            drone.training_target = (gx, gy, 0.55)
            drone.training_chase = False
            drone.training_sprint = False
            self.scenario.update_payload_attack(drone, None, now)
        return True

    def _patrol(self, did: int, drone, now: float) -> None:
        cells = self._sector_cells(did)
        if not cells:
            cells = sorted(self.scenario.reachable_cells) or [(0, 0)]
        idx = self._patrol_idx.get(did, 0) % len(cells)
        goal = cells[idx]
        st = self._routes.setdefault(did, {})
        reached = self._navigate(did, drone, goal, None, now, allow_chase=False)
        if reached and st.get("arrived_goal") != goal:
            st["arrived_goal"] = goal
            self._patrol_idx[did] = (idx + 1) % len(cells)
            self.stats["patrol_cycles"] += 1

    def update(self, now: float, dt: float, drones: Dict[int, object], radio) -> None:
        """One control tick of the autonomous swarm (mothership offline)."""
        self._last_now = now
        self._local_detect(drones, now)
        self._update_visibility(drones, now)
        self._exchange(drones, radio, now)
        for mqid in list(self.contacts):
            c = self.contacts[mqid]
            witnesses = c.get("witnesses")
            if isinstance(witnesses, dict):
                for wid in list(witnesses):
                    if now - witnesses[wid] > self.cfg.contact_ttl_s:
                        witnesses.pop(wid, None)
            if now - c["ts"] > self.cfg.contact_ttl_s:
                self.contacts.pop(mqid, None)
        self._elect_leader(drones, now)
        if now >= self._next_assign:
            self._current_assignment = self._assign(drones, now)
            self._next_assign = now + self.cfg.msg_period_s
        assignment = self._current_assignment

        launch_cell = self._clamp_cell(
            self.maze.point_to_cell(self.launch_xy[0], self.launch_xy[1]))

        for did, drone in drones.items():
            mqid = assignment.get(did)
            if mqid is not None:
                mq = self._mq_by_id.get(mqid)
                if mq is not None and mq.surrendered and not mq.recognized:
                    # Abort engagement, hold standoff and inspect the flag.
                    drone.training_assess = True
                    drone.training_chase = False
                    drone.training_sprint = False
                    drone.payload_run = False
                    drone.training_target = (mq.x, mq.y, 0.55)
                    drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_TRACK
                    self.mode[did] = "ASSESS"
                    continue
                if mq is not None and self.scenario.is_threat(mq):
                    drone.training_assess = False
                    drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_TRACK
                    self.mode[did] = "ENGAGE"
                    cell = self._clamp_cell(self.maze.point_to_cell(mq.x, mq.y))
                    self._navigate(did, drone, cell, mq, now, allow_chase=True)
                    continue
                # Threat neutralised permanently (recognised white flag / down).
                self.claims[did] = None
            # No target: RTB on low battery, otherwise sector combat air patrol.
            battery = int(getattr(drone, "battery_mv", 0))
            if battery > 0 and battery <= self.cfg.rtb_battery_mv:
                drone.training_assess = False
                drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_RTB
                self.mode[did] = "RTB"
                self.stats["rtb"] += 1
                self._navigate(did, drone, launch_cell, None, now, allow_chase=False)
            else:
                drone.training_assess = False
                drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_PATROL
                self.mode[did] = "PATROL"
                self._patrol(did, drone, now)

    # ------------------------------------------------------------- status
    def status_text(self) -> str:
        engaged = sum(1 for m in self.mode.values() if m in ("ENGAGE", "ASSESS"))
        patrol = sum(1 for m in self.mode.values() if m == "PATROL")
        rtb = sum(1 for m in self.mode.values() if m == "RTB")
        now = self._last_now
        seen = sum(
            1 for c in self.contacts.values()
            if any(now - ts <= 1.0 for ts in c.get("witnesses", {}).values()))
        vis_cells = self.visibility.coverage(now) if now > 0.0 else 0
        return (f"SWARM-MIND mode=DEAD_HAND leader=d{self.leader_id} "
                f"links={self._last_links} contacts={len(self.contacts)} "
                f"seen={seen} vis_cells={vis_cells} "
                f"engaged={engaged} patrol={patrol} rtb={rtb} "
                f"msg tx={self.stats['tx_messages']} rx={self.stats['rx_messages']} "
                f"relay={self.stats['relayed_contacts']}")
