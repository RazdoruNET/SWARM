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
* optional pre-deployment map setup: a dedicated one-time sweep
  (``start_map_setup`` + ``update_mapping``) builds the common floor map and
  sector assignment for later sorties; it is not part of combat response and
  ``update`` never runs a mapping phase;
* link watchdog: a member missing from the swarm longer than
  ``drone_timeout_s`` is flagged lost; a free drone is dispatched to recon its
  last position (or the last contact it witnessed) until it returns or the
  task times out;
* armed mannequins are assigned by a deterministic distributed auction run on
  every drone's merged inbox: each drone bids its BFS path length to the
  threat (with urgency bonus for attackers close to the building core and
  claim hysteresis); conflicts are resolved by ``(bid, drone_id)``;
* a leader (lowest id among connected armed drones) is elected and reported;
* with no known threats the swarm keeps a combat air patrol: every drone
  sweeps its own maze sector, routing with the onboard 5x ToF navigator;
* attack-first resilience (``resilient_tasking`` layer): a per-drone
  ``MissionLease`` (epoch/sector/altitude/TTL), hysteresis degradation levels
  D0..D4, lost-target search and ring sector takeover.  Low battery is a
  "last pass" state - only a physically incapable airframe stops attacking
  (safe landing), there is no combat RTB;
* white-flag protocol: an assigned attacker that surrenders is inspected from
  standoff distance and, once the flag is recognised, released from the claims.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from protocol import (
    SWARM_ASSESS_STATE_ARMED,
    SWARM_BATTERY_POLICY_LAST_PASS,
    SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
    SWARM_ROLE_AUTONOMOUS_MAPPING,
    SWARM_ROLE_AUTONOMOUS_PATROL,
    SWARM_ROLE_AUTONOMOUS_RECON,
    SWARM_ROLE_AUTONOMOUS_RTB,
    SWARM_ROLE_AUTONOMOUS_SEARCH,
    SWARM_ROLE_AUTONOMOUS_TRACK,
    SWARM_STATE_CHARGING,
    SWARM_STATE_EMERGENCY_LAND,
    SWARM_STATE_ERROR,
    SWARM_STATE_FS_DESCEND,
    SWARM_STATE_FS_DISARM,
    SWARM_TOF_NONE,
    assess_is_non_threat,
)
from resilient_tasking import (
    DegradationLevel,
    FSM_ENGAGE,
    FSM_EVADE,
    FSM_EXECUTE,
    FSM_LAND,
    FSM_SEARCH,
    MissionLease,
    ResilientTasking,
)
from cqb_tactics import (
    CqbPlanner,
    advance_waypoints,
    apply_waypoint,
)
from swarm_vision import (
    DEFAULT_HALF_FOV_DEG,
    SharedVisibility,
    in_camera_cone,
    grid_line_of_sight,
)


SWARM_PVO_DEFAULT_MAX_ATTACKERS = 2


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
    rtb_battery_mv: float = 7250.0  # low-battery return / critical level threshold
    # Low-battery policy: default return-to-charge, operator override last-pass.
    battery_policy: int = SWARM_BATTERY_POLICY_RETURN_TO_CHARGE
    rtb_arrive_m: float = 0.8
    # Optional one-time pre-deployment map setup (separate from combat).
    map_setup_target_coverage: float = 0.85
    map_setup_timeout_s: float = 60.0
    # Link watchdog + recon dispatch for a lost swarm member.
    drone_timeout_s: float = 1.0
    recon_timeout_s: float = 15.0
    recon_arrive_m: float = 0.6
    # Attack-first resilience (DRT) layer.
    lease_ttl_s: float = 0.0          # 0 = lease valid for the whole sortie
    degrade_hold_s: float = 0.5
    recover_hold_s: float = 3.0
    search_timeout_s: float = 5.0
    evade_hold_s: float = 1.5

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
                 config: Optional[SwarmConfig] = None,
                 lease_auth_key: Optional[bytes] = None) -> None:
        self.maze = maze
        self.scenario = scenario
        self.drone_ids = [int(d) for d in drone_ids]
        self.launch_xy = launch_xy or maze.start_center
        self.cfg = config or SwarmConfig()
        self.lease_auth_key = lease_auth_key
        self.cqb = CqbPlanner(
            maze, getattr(scenario, "reachable_cells", None),
            launch_xy=self.launch_xy)
        for did in self.drone_ids:
            self.cqb.register_drone(did)
        self._sweep_state: Dict[int, dict] = {}
        self.objective_xy = getattr(scenario, "objective_xy", maze.start_center)
        self._mq_by_id = {int(m.mannequin_id): m
                          for m in (getattr(scenario, "mannequins", None) or [])}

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
        self.map_setup_mode = False
        self.mapping_done = True
        self.mapping_start = 0.0
        self.map_loaded = False
        self._prebuilt_sectors: Optional[Dict[int, List[Tuple[int, int]]]] = None
        self._map_seen: Set[Tuple[int, int]] = set()
        self._drone_last_seen: Dict[int, float] = {}
        self._drone_last_pos: Dict[int, Tuple[float, float]] = {}
        self._lost: Dict[int, dict] = {}
        self.recon_tasks: List[dict] = []
        self._recon_by_drone: Dict[int, int] = {}
        self._next_recon_id = 1
        self._current_assignment: Dict[int, Optional[int]] = {
            d: None for d in self.drone_ids}
        self._len_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int] = {}
        # PVO mode: the same swarm airframes are assigned to inbound attack
        # drones (a function of the swarm, not a separate drone type).
        self.pvo_mode = False
        self._pvo_target: Dict[int, int] = {
            d: 0 for d in self.drone_ids}
        self._pvo_routes: Dict[int, dict] = {}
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
            "mapping_cycles": 0,
            "lost_drones": 0,
            "recon_dispatched": 0,
            "recon_completed": 0,
            "assessments": 0,
            "surrenders": 0,
            "rearms": 0,
        }
        self._last_assignment: Dict[int, Optional[int]] = {}
        self._takeover: Dict[int, List[int]] = {}
        self._rtb_counted: Dict[int, int] = {}
        self.resilience = ResilientTasking(
            self.drone_ids,
            degrade_hold_s=self.cfg.degrade_hold_s,
            recover_hold_s=self.cfg.recover_hold_s,
            search_timeout_s=self.cfg.search_timeout_s,
            evade_hold_s=self.cfg.evade_hold_s,
            critical_battery_mv=self.cfg.rtb_battery_mv,
            battery_policy=self.cfg.battery_policy,
            lease_auth_key=self.lease_auth_key,
        )
        self._issue_default_leases()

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
        self._sectors = self._prebuilt_sectors
        self.leader_id = None
        self._next_assign = -1e9
        self._next_vision = -1e9
        self._last_now = 0.0
        self.visibility.reset()
        self.mapping_done = True
        self.mapping_start = 0.0
        self.map_setup_mode = False
        if not self.map_loaded:
            self._map_seen.clear()
        self._drone_last_seen.clear()
        self._drone_last_pos.clear()
        self._lost.clear()
        self.recon_tasks.clear()
        self._recon_by_drone.clear()
        self._next_recon_id = 1
        self._current_assignment = {d: None for d in self.drone_ids}
        self._pvo_target = {d: 0 for d in self.drone_ids}
        self._pvo_routes.clear()
        self.pvo_mode = False
        self._takeover = {}
        self._rtb_counted = {}
        if hasattr(self, "cqb"):
            self.cqb.reset()
        self._sweep_state = {}
        self.resilience = ResilientTasking(
            self.drone_ids,
            degrade_hold_s=self.cfg.degrade_hold_s,
            recover_hold_s=self.cfg.recover_hold_s,
            search_timeout_s=self.cfg.search_timeout_s,
            evade_hold_s=self.cfg.evade_hold_s,
            critical_battery_mv=self.cfg.rtb_battery_mv,
            battery_policy=self.cfg.battery_policy,
            lease_auth_key=self.lease_auth_key,
        )
        self._issue_default_leases()

    # ------------------------------------------------------------ leases
    def _issue_default_leases(self) -> None:
        mission_id = str(getattr(self.scenario, "mission_id", "sortie"))
        task_type = str(getattr(self.scenario, "task_type", "assault"))
        n = max(1, len(self.drone_ids))
        for i, did in enumerate(self.drone_ids):
            lease = MissionLease(
                mission_id=mission_id,
                epoch=1,
                task_type=task_type,
                drone_id=did,
                sector_id=i,
                backup_sector_id=(i + 1) % n,
                altitude_layer_mm=350 + (did % 3) * 150,
                time_slot=i,
                attack_only=True,
                lease_ttl_s=self.cfg.lease_ttl_s,
                issued_at=self._last_now,
                battery_policy=self.cfg.battery_policy,
            )
            self.resilience.issue_lease(lease, self._last_now)

    def accept_lease(self, lease: MissionLease, now: float) -> bool:
        """Apply a newer MissionLease (epoch monotonic; stale leases ignored)."""
        if int(lease.battery_policy) not in (
                SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
                SWARM_BATTERY_POLICY_LAST_PASS):
            return False
        ok = self.resilience.issue_lease(lease, now)
        if ok:
            self.resilience.set_battery_policy(lease.drone_id,
                                               lease.battery_policy)
        return ok

    def battery_policy_for(self, drone_id: int) -> int:
        lease = self.resilience.lease_for(drone_id)
        if lease is not None:
            return int(lease.battery_policy)
        return int(self.cfg.battery_policy)

    def apply_assessment(self, mannequin_id: int, state: int, now: float,
                         drone_id: Optional[int] = None,
                         confidence: int = 100) -> bool:
        """Apply a selectivity/ASSESS verdict to a mannequin and its claim.

        White flag / dropped weapon / civilian releases the claim immediately;
        a later ARMED verdict re-opens the contact so the swarm re-engages.
        """
        mq = self._mq_by_id.get(int(mannequin_id))
        if mq is None:
            return False
        state = int(state)
        self.stats["assessments"] = self.stats.get("assessments", 0) + 1
        contact = self.contacts.get(int(mannequin_id))
        if state == SWARM_ASSESS_STATE_ARMED:
            was_surrendered = bool(
                getattr(mq, "surrendered", False) or
                getattr(mq, "recognized", False))
            if hasattr(mq, "surrendered"):
                mq.surrendered = False
            if hasattr(mq, "recognized"):
                mq.recognized = False
            if contact is None:
                contact = {"x": float(mq.x), "y": float(mq.y), "ts": now,
                           "state": "armed", "witnesses": {}}
                self.contacts[int(mannequin_id)] = contact
            contact.update(x=float(mq.x), y=float(mq.y), ts=now, state="armed")
            if drone_id is not None:
                contact.setdefault("witnesses", {})[int(drone_id)] = now
            if was_surrendered:
                self.stats["rearms"] = self.stats.get("rearms", 0) + 1
            if drone_id is not None and self.mode.get(int(drone_id)) == "ASSESS":
                self.mode[int(drone_id)] = "SEARCH"
            self._next_assign = -1e9
            return True
        if assess_is_non_threat(state):
            if hasattr(mq, "surrendered"):
                mq.surrendered = True
            if hasattr(mq, "recognized"):
                mq.recognized = True
            released = False
            for did in self.drone_ids:
                if self.claims.get(did) == int(mannequin_id):
                    self.claims[did] = None
                    released = True
                if self._current_assignment.get(did) == int(mannequin_id):
                    self._current_assignment[did] = None
            if contact is None:
                contact = {"x": float(mq.x), "y": float(mq.y), "ts": now,
                           "state": "surrendered", "witnesses": {}}
                self.contacts[int(mannequin_id)] = contact
            else:
                contact.update(x=float(mq.x), y=float(mq.y), ts=now,
                               state="surrendered")
            if released:
                self.stats["surrenders"] = self.stats.get("surrenders", 0) + 1
            self._next_assign = -1e9
            return True
        # UNKNOWN leaves the existing threat/claim state untouched.
        return False

    def degradation_level(self, drone_id: int) -> DegradationLevel:
        return self.resilience.level(drone_id)

    def fsm_state(self, drone_id: int) -> str:
        return self.resilience.fsm(drone_id)

    def _clamp_cell(self, cell: Tuple[int, int]) -> Tuple[int, int]:
        r = max(0, min(self.maze.rows - 1, int(cell[0])))
        c = max(0, min(self.maze.cols - 1, int(cell[1])))
        return (r, c)

    def _sector_cells(self, did: int) -> List[Tuple[int, int]]:
        if self._sectors is None:
            # Order patrol cells outward from the launch point and deal them
            # round-robin so every drone starts sweeping near the launch area
            # instead of walking a contiguous strip from a far map corner.
            lx, ly = self.launch_xy
            cells = sorted(
                self.scenario.reachable_cells,
                key=lambda c: (math.hypot(
                    self.maze.cell_center(*c)[0] - lx,
                    self.maze.cell_center(*c)[1] - ly), c))
            n = max(1, len(self.drone_ids))
            self._sectors = {}
            for d in self.drone_ids:
                self._sectors[d] = []
            for i, cell in enumerate(cells):
                self._sectors[self.drone_ids[i % n]].append(cell)
            for d in self.drone_ids:
                if not self._sectors[d]:
                    self._sectors[d] = list(cells)
        cells_out = list(self._sectors.get(did, []))
        for taken in self._takeover.get(did, []):
            cells_out.extend(self._sectors.get(taken, []))
        return cells_out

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
        optics = getattr(drone, "optics_available", None)
        if optics is not None:
            now = float(getattr(drone, "_now", getattr(self, "_last_now", 0.0)))
            if not optics(now):
                return False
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

    def _em_detect(self, drone, mq, now: float) -> bool:
        """Electromagnetic/magnetic backup sensing used when optics are out.

        Robot dogs emit a strong motor/controller signature; armed humans a
        weaker metal-weapon signature.  EM sensing is omnidirectional, works
        through smoke/darkness and leaks through walls with attenuation.
        """
        fn = getattr(drone, "electromagnetic_available", None)
        if fn is not None:
            try:
                if not fn(now):
                    return False
            except Exception:
                pass
        sig_fn = getattr(self.scenario, "em_signature", None)
        if sig_fn is not None:
            try:
                signature = float(sig_fn(mq))
            except Exception:
                signature = 0.0
        else:
            signature = 1.0 if getattr(mq, "is_robot", False) else (
                0.55 if getattr(mq, "armed", False) else 0.0)
        if signature <= 0.0:
            return False
        rng_fn = getattr(drone, "em_detection_range", None)
        if rng_fn is not None:
            try:
                max_range = float(rng_fn(signature, now))
            except Exception:
                max_range = 0.0
        else:
            max_range = 11.0 * signature
        if max_range <= 0.0:
            return False
        dx = float(mq.x) - float(drone.position[0])
        dy = float(mq.y) - float(drone.position[1])
        dist = math.hypot(dx, dy)
        if dist > max_range:
            return False
        blocked = False
        try:
            a = (float(drone.position[0]), float(drone.position[1]),
                 float(drone.position[2]))
            b = (float(mq.x), float(mq.y), 0.9)
            client = getattr(self.scenario, "client", None)
            if client is None:
                raise RuntimeError("no physics client")
            res = p.rayTest(list(a), list(b), physicsClientId=client)
            if res and res[0][0] >= 0 and res[0][0] != getattr(
                    mq, "body_id", -1):
                if int(res[0][0]) in self.maze.wall_ids | self.maze.obstacle_ids:
                    blocked = True
        except Exception:
            blocked = False
        if blocked and dist > max_range * 0.60:
            return False
        self._last_em_contact = (int(getattr(drone, "drone_id", 0)),
                                 int(getattr(mq, "mannequin_id", 0)), float(now))
        return True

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
            self._map_seen.update(observed)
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
                optical = self._can_see(drone, mq.x, mq.y, 1.0,
                                        getattr(mq, "body_id", -1))
                em = False
                if not optical and self.scenario.is_threat(mq):
                    em = self._em_detect(drone, mq, now)
                    if em:
                        try:
                            drone.em_detections = int(
                                getattr(drone, "em_detections", 0)) + 1
                        except Exception:
                            pass
                if not (optical or em):
                    continue
                sensor = "optical" if optical else "em"
                visible_now.add(mq.mannequin_id)
                state = "surrendered" if mq.surrendered else "armed"
                seen[mq.mannequin_id] = {
                    "x": float(mq.x), "y": float(mq.y), "ts": now,
                    "state": state, "witness": did, "sensor": sensor,
                    "witnesses": {did: now},
                }
                c = self.contacts.get(mq.mannequin_id)
                if c is None:
                    c = {"x": float(mq.x), "y": float(mq.y), "ts": now,
                         "state": state, "sensor": sensor, "witnesses": {}}
                    self.contacts[mq.mannequin_id] = c
                c["x"] = float(mq.x)
                c["y"] = float(mq.y)
                c["ts"] = max(float(c.get("ts", 0.0)), now)
                c["state"] = state
                if em and not optical:
                    c["sensor"] = "em"
                elif optical:
                    c["sensor"] = "optical"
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
            "fsm": self.resilience.fsm(did),
            "degrade": int(self.resilience.level(did)),
            "lease_epoch": self.resilience.lease_epoch(did),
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
                        fn = getattr(radio, "resilient_link_ok", None)
                        if fn is not None:
                            ok = fn(sdrone.position, ddrone.position, now)
                        else:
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
            if did not in drones:
                continue
            own_dead = bool(getattr(drones[did], "dead_hand", False))
            peers_dead = [
                pid for pid, msg in self._peer_msgs[did].items()
                if msg.get("dead_hand", False)
            ]
            if own_dead or peers_dead:
                alive.append(did)
        if not alive:
            alive = [d for d in self.drone_ids if d in drones] or list(self.drone_ids)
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
        active_ids = [d for d in self.drone_ids
                      if d in drones and d not in self._recon_by_drone
                      and not getattr(drones[d], "shot_down", False)
                      and getattr(drones[d], "swarm_role", "") != "scout"]
        free = set(active_ids)
        drone_cells = {
            d: self._clamp_cell(self.maze.point_to_cell(
                drones[d].position[0], drones[d].position[1]))
            for d in active_ids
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
    def _cqb_contacts(self, now: float) -> List[Tuple[float, float]]:
        out: List[Tuple[float, float]] = []
        for c in self.contacts.values():
            if now - float(c.get("ts", 0.0)) <= self.cfg.contact_ttl_s:
                out.append((float(c["x"]), float(c["y"])))
        return out

    def _navigate(self, did: int, drone, goal_cell: Tuple[int, int],
                  mq, now: float, allow_chase: bool) -> bool:
        st = self._routes.setdefault(did, {})
        cur = self._clamp_cell(self.maze.point_to_cell(
            drone.position[0], drone.position[1]))
        key = (goal_cell, mq.mannequin_id if mq is not None else None)
        if st.get("key") != key or now >= st.get("replan_at", 0.0):
            if (mq is not None and allow_chase and
                    hasattr(self.scenario, "fast_intercept_waypoints")):
                wps = self.scenario.fast_intercept_waypoints(drone, goal_cell)
                st.update(key=key, waypoints=wps, wp_index=0,
                          hold_until=0.0, cqb_tactic="intercept",
                          replan_at=now + 0.2)
            else:
                order = self.cqb.route_order(
                    did, drone, goal_cell, now,
                    contacts=self._cqb_contacts(now),
                    goal_xy=((mq.x, mq.y) if mq is not None else None))
                st.update(key=key, waypoints=order.waypoints, wp_index=0,
                          hold_until=0.0, cqb_tactic=order.tactic,
                          replan_at=now + 0.6)
        wps = st.get("waypoints", [])
        idx, hold_until, wp = advance_waypoints(
            wps, int(st.get("wp_index", 0)), drone.position, now,
            float(st.get("hold_until", 0.0)))
        st["wp_index"] = idx
        st["hold_until"] = hold_until
        if wp is not None:
            apply_waypoint(drone, wp, st.get("cqb_tactic", ""))
            target_mq = mq if allow_chase else None
            intercept = st.get("cqb_tactic") == "intercept"
            role_attack = getattr(self.scenario, "_apply_role_attack", None)
            if role_attack is not None:
                role_attack(drone, target_mq, now, intercept)
            return False
        if mq is not None and allow_chase:
            drone.training_target = (mq.x, mq.y, 0.55)
            drone.training_chase = True
            try:
                drone.training_face = None
                drone.cqb_speed_mps = None
            except Exception:
                pass
            role_attack = getattr(self.scenario, "_apply_role_attack", None)
            if role_attack is not None:
                role_attack(drone, mq, now, False)
        else:
            gx, gy = self.maze.cell_center(*goal_cell)
            drone.training_target = (gx, gy, 0.55)
            drone.training_chase = False
            drone.training_sprint = False
            drone.training_intercept = False
            self.scenario.update_payload_attack(drone, None, now)
        return True

    def _patrol(self, did: int, drone, now: float) -> None:
        st = self._sweep_state.setdefault(did, {
            "waypoints": [], "wp_index": 0, "hold_until": 0.0,
            "cqb_tactic": ""})
        idx, hold_until, wp = advance_waypoints(
            st.get("waypoints") or [], int(st.get("wp_index", 0)),
            drone.position, now, float(st.get("hold_until", 0.0)))
        st["wp_index"] = idx
        st["hold_until"] = hold_until
        if wp is None:
            order = self.cqb.next_sweep_order(
                did, drone, now, contacts=self._cqb_contacts(now))
            if order is not None and order.waypoints:
                st["waypoints"] = order.waypoints
                st["wp_index"] = 0
                st["hold_until"] = 0.0
                st["cqb_tactic"] = order.tactic
                idx, hold_until, wp = advance_waypoints(
                    order.waypoints, 0, drone.position, now, 0.0)
                st["wp_index"] = idx
                st["hold_until"] = hold_until
                self.stats["patrol_cycles"] += 1
        if wp is not None:
            apply_waypoint(drone, wp, st.get("cqb_tactic", ""))
            drone.training_sprint = False
            drone.training_intercept = False
            role_attack = getattr(self.scenario, "_apply_role_attack", None)
            if role_attack is not None:
                role_attack(drone, None, now, False)
        else:
            # Fallback for degenerate maps: no navigation target
            drone.training_target = None

    # ------------------------------------------------------ mapping / recon
    def start_map_setup(self) -> None:
        """Enter the optional, standalone pre-deployment mapping sortie."""
        self.map_setup_mode = True
        self.mapping_done = False
        self.mapping_start = 0.0
        self.map_loaded = False
        self._prebuilt_sectors = None
        self._sectors = None
        self._map_seen.clear()
        self.visibility.reset()
        self._routes.clear()
        for did in self.drone_ids:
            self.mode[did] = "MAP"

    def mapping_progress(self) -> float:
        total = max(1, len(self.scenario.reachable_cells))
        return min(1.0, len(self._map_seen) / float(total))

    def _mapping_should_finish(self, now: float) -> bool:
        return (self.mapping_progress() >= self.cfg.map_setup_target_coverage or
                (now - self.mapping_start) >= self.cfg.map_setup_timeout_s)

    def _mapping_patrol(self, did: int, drone, now: float) -> None:
        unknown = sorted(self.scenario.reachable_cells - self._map_seen)
        if not unknown:
            unknown = sorted(self._sector_cells(did))
        if not unknown:
            unknown = sorted(self.scenario.reachable_cells) or [(0, 0)]
        own = set(self._sector_cells(did))
        pool = [c for c in unknown if c in own] or unknown
        cur = self._clamp_cell(self.maze.point_to_cell(
            drone.position[0], drone.position[1]))
        # A cell the drone is physically occupying is mapped even if its
        # centre lies outside the forward camera cone.
        self._map_seen.add(cur)
        goal = min(pool, key=lambda c: (self._path_len(cur, c), c))
        st = self._routes.setdefault(did, {})
        reached = self._navigate(did, drone, goal, None, now, allow_chase=False)
        if reached and st.get("arrived_goal") != goal:
            st["arrived_goal"] = goal
            self._map_seen.add(goal)
            self.stats["mapping_cycles"] += 1
        drone.training_assess = False
        drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_MAPPING
        self.mode[did] = "MAP"

    def update_mapping(self, now: float, dt: float,
                       drones: Dict[int, object], radio) -> bool:
        """One tick of the standalone map-setup sortie.

        Threat response is not involved: the swarm only sweeps the scene and
        records the common map. Returns True once the map setup is complete.
        """
        self._last_now = now
        if self.mapping_start == 0.0:
            self.mapping_start = now
        self._update_visibility(drones, now)
        self._elect_leader(drones, now)
        if not self.mapping_done:
            if self._mapping_should_finish(now):
                self.mapping_done = True
            else:
                for did, drone in drones.items():
                    self._mapping_patrol(did, drone, now)
        return self.mapping_done

    def _compute_sectors(self, cells: Set[Tuple[int, int]]
                         ) -> Dict[int, List[Tuple[int, int]]]:
        ordered = sorted(cells)
        n = max(1, len(self.drone_ids))
        k = len(ordered)
        out: Dict[int, List[Tuple[int, int]]] = {}
        for i, did in enumerate(self.drone_ids):
            start = (i * k) // n
            end = ((i + 1) * k) // n
            block = ordered[start:end]
            out[did] = block or list(ordered)
        return out

    def export_map(self) -> dict:
        """Serialisable snapshot of the map built during setup."""
        cells = set(self._map_seen)
        return {
            "cells": sorted(cells),
            "sectors": self._compute_sectors(cells),
            "coverage": self.mapping_progress(),
        }

    def load_prebuilt_map(self, data: dict) -> None:
        """Reuse a map built earlier (one-time setup) in a normal sortie."""
        cells = {
            (int(c[0]), int(c[1])) for c in data.get("cells", [])
        }
        if not cells:
            return
        self._map_seen = cells
        sectors: Dict[int, List[Tuple[int, int]]] = {}
        for key, raw in (data.get("sectors") or {}).items():
            try:
                sectors[int(key)] = [
                    (int(c[0]), int(c[1])) for c in raw
                ]
            except (TypeError, ValueError, IndexError):
                continue
        self._prebuilt_sectors = sectors or None
        self._sectors = self._prebuilt_sectors
        self.map_loaded = True
        self.mapping_done = True
        self.map_setup_mode = False

    def _update_link_watchdog(self, drones: Dict[int, object], now: float) -> None:
        for did in self.drone_ids:
            if did in drones:
                self._drone_last_seen[did] = now
                self._drone_last_pos[did] = (
                    float(drones[did].position[0]),
                    float(drones[did].position[1]))
                if did in self._lost:
                    self._on_drone_recovered(did, now)
        for did in self.drone_ids:
            if did in drones or did in self._lost:
                continue
            last = self._drone_last_seen.get(did)
            if last is None:
                self._drone_last_seen[did] = now
                continue
            if now - last > self.cfg.drone_timeout_s:
                self._on_drone_lost(did, now)
        for task in self.recon_tasks:
            if not task["done"] and now - task["created"] > self.cfg.recon_timeout_s:
                task["done"] = True
                assigned = task.get("assigned")
                if assigned is not None:
                    self._recon_by_drone.pop(assigned, None)

    def _on_drone_lost(self, did: int, now: float) -> None:
        pos = self._drone_last_pos.get(did, self.launch_xy)
        target = None
        for mqid, c in self.contacts.items():
            witnesses = c.get("witnesses", {})
            if did in witnesses or self.claims.get(did) == mqid:
                target = (float(c["x"]), float(c["y"]), mqid)
                break
        if target is None:
            target = (pos[0], pos[1], None)
        self._lost[did] = {
            "drone_id": did, "time": now, "x": pos[0], "y": pos[1],
        }
        self.recon_tasks.append({
            "id": self._next_recon_id, "x": target[0], "y": target[1],
            "contact_id": target[2], "source_drone": did, "created": now,
            "assigned": None, "done": False,
        })
        self._next_recon_id += 1
        self.stats["lost_drones"] += 1
        self.claims[did] = None

    def _on_drone_recovered(self, did: int, now: float) -> None:
        self._lost.pop(did, None)
        for task in self.recon_tasks:
            if task.get("source_drone") == did and not task["done"]:
                task["done"] = True
                assigned = task.get("assigned")
                if assigned is not None:
                    self._recon_by_drone.pop(assigned, None)

    def _assign_recon(self, drones: Dict[int, object], now: float) -> None:
        active = [d for d in self.drone_ids if d in drones]
        for task in self.recon_tasks:
            if task["done"] or task.get("assigned") is not None:
                continue
            candidates = [d for d in active if d not in self._recon_by_drone]
            if not candidates:
                return
            unclaimed = [d for d in candidates if self.claims.get(d) is None]
            free = unclaimed or candidates  # recon preempts a normal claim
            goal_cell = self._clamp_cell(
                self.maze.point_to_cell(task["x"], task["y"]))
            cells = {
                d: self._clamp_cell(self.maze.point_to_cell(
                    drones[d].position[0], drones[d].position[1]))
                for d in free
            }
            best = min(free, key=lambda d: (self._path_len(cells[d], goal_cell), d))
            task["assigned"] = best
            self._recon_by_drone[best] = task["id"]
            self.stats["recon_dispatched"] += 1

    def _recon_task_for(self, did: int) -> Optional[dict]:
        task_id = self._recon_by_drone.get(did)
        if task_id is None:
            return None
        for task in self.recon_tasks:
            if task["id"] == task_id:
                return task
        return None

    def _update_resilience(self, drones: Dict[int, object], radio,
                           now: float) -> None:
        """Evaluate degradation levels, leases and sector takeover (1 tick)."""
        jammed = False
        if radio is not None and hasattr(radio, "rf_jammed"):
            try:
                jammed = bool(radio.rf_jammed(now))
            except Exception:
                jammed = False
        physical_ids: List[int] = []
        for did, drone in drones.items():
            state = getattr(drone, "state", None)
            physical_ok = state not in (
                SWARM_STATE_EMERGENCY_LAND, SWARM_STATE_FS_DESCEND,
                SWARM_STATE_FS_DISARM, SWARM_STATE_ERROR,
                SWARM_STATE_CHARGING)
            if int(getattr(drone, "battery_mv", 0) or 0) <= 0:
                physical_ok = False
            if physical_ok:
                physical_ids.append(did)
        for did, drone in drones.items():
            physical_ok = did in physical_ids
            rf_link = False
            ir_link = bool(getattr(drone, "ir_fallback_active", False))
            if radio is not None:
                try:
                    if not jammed:
                        rf_link = bool(radio.neighbors_of(did, now, max_age=1.0))
                    if hasattr(radio, "ir_active"):
                        ir_link = ir_link or bool(radio.ir_active(did))
                except Exception:
                    pass
            else:
                rf_link = self._last_links > 0 and not jammed
            mothership_online = (
                bool(getattr(drone, "have_server", False)) and
                not bool(getattr(drone, "dead_hand", True)) and
                float(getattr(drone, "_server_age_s", 1e9)) <= 1.0)
            battery = int(getattr(drone, "battery_mv", 0) or 0)
            sensors_ok: Dict[str, bool] = {}
            tof = getattr(drone, "tof_mm", None)
            if tof is not None:
                try:
                    sensors_ok["tof"] = any(v != SWARM_TOF_NONE for v in tof)
                except TypeError:
                    sensors_ok["tof"] = True
            optics_fn = getattr(drone, "optics_available", None)
            if optics_fn is not None:
                try:
                    sensors_ok["optical"] = bool(optics_fn(now))
                except Exception:
                    pass
            em_fn = getattr(drone, "electromagnetic_available", None)
            if em_fn is not None:
                try:
                    sensors_ok["electromagnetic"] = bool(em_fn(now))
                except Exception:
                    pass
            sensors_ok["swarm"] = bool(rf_link or ir_link or
                                       len(physical_ids) > 1)
            self.resilience.evaluate(
                did, now,
                mothership_online=mothership_online,
                rf_link=rf_link,
                ir_link=ir_link,
                battery_mv=battery,
                sensors_ok=sensors_ok,
                physical_ok=physical_ok,
                active_swarm=len(physical_ids),
                total_swarm=len(self.drone_ids),
                battery_policy=self.battery_policy_for(did),
            )
        active_ids = [d for d in self.drone_ids
                      if d in physical_ids and d not in self._lost]
        self._takeover = self.resilience.sector_takeover(active_ids)
        for did, drone in drones.items():
            lease = self.resilience.lease_for(did)
            if lease is not None and hasattr(drone, "altitude_layer_mm"):
                drone.altitude_layer_mm = lease.altitude_layer_mm

    def update_pvo(self, now: float, dt: float, drones: Sequence[object],
                   scenario) -> None:
        """PVO mode: assign the same swarm airframes to intercept inbound drones.

        This is a function of the swarm rather than a separate interceptor
        class: ordinary :class:`VirtualDrone` members get fair target claims
        (one per inbound drone first, then backups) and BFS blocking routes to
        a lead intercept point.  The scenario only resolves the kamikaze
        contact and airframe relaunch.
        """
        self.pvo_mode = True
        self._last_now = now
        by_id = {int(getattr(d, "drone_id", -1)): d for d in drones}
        live_enemies = [e for e in getattr(scenario, "enemies", [])
                        if getattr(e, "alive", False)]
        live_ids = {int(e.enemy_id) for e in live_enemies}
        available = [
            did for did in self.drone_ids
            if did in by_id and not getattr(by_id[did], "shot_down", False)]
        for did in self.drone_ids:
            target_id = int(self._pvo_target.get(did, 0) or 0)
            if did not in available or target_id not in live_ids:
                self._pvo_target[did] = 0
                if did not in available or target_id not in live_ids:
                    self._pvo_routes.pop(did, None)
        claims: Dict[int, int] = {int(e.enemy_id): 0 for e in live_enemies}
        for did in available:
            tid = int(self._pvo_target.get(did, 0) or 0)
            if tid in claims:
                claims[tid] += 1
        asset_xy = getattr(scenario, "asset_xy", self.launch_xy)
        live_enemies.sort(key=lambda e: math.hypot(
            e.x - asset_xy[0], e.y - asset_xy[1]))
        max_per = int(getattr(
            scenario, "max_attackers_per_target",
            SWARM_PVO_DEFAULT_MAX_ATTACKERS))
        for e in live_enemies:
            if claims[int(e.enemy_id)] >= 1:
                continue
            free = [did for did in available
                    if int(self._pvo_target.get(did, 0) or 0) == 0]
            if not free:
                break
            did = min(free, key=lambda d: math.hypot(
                by_id[d].position[0] - e.x, by_id[d].position[1] - e.y))
            self._pvo_target[did] = int(e.enemy_id)
            claims[int(e.enemy_id)] += 1
        for e in live_enemies:
            while claims[int(e.enemy_id)] < max_per:
                free = [did for did in available
                        if int(self._pvo_target.get(did, 0) or 0) == 0]
                if not free:
                    break
                did = min(free, key=lambda d: math.hypot(
                    by_id[d].position[0] - e.x,
                    by_id[d].position[1] - e.y))
                self._pvo_target[did] = int(e.enemy_id)
                claims[int(e.enemy_id)] += 1

        enemies_by_id = {int(e.enemy_id): e for e in live_enemies}
        lead_gain = float(getattr(scenario, "lead_gain", 0.8))
        launch_positions = getattr(scenario, "pvo_launch_positions", {})
        for did in self.drone_ids:
            drone = by_id.get(did)
            if drone is None or getattr(drone, "shot_down", False):
                continue
            if hasattr(drone, "pvo_mode"):
                drone.pvo_mode = True
            if hasattr(drone, "swarm_role"):
                drone.swarm_role = "ram"
            if hasattr(drone, "kamikaze_mode"):
                drone.kamikaze_mode = False
            enemy = enemies_by_id.get(int(self._pvo_target.get(did, 0) or 0))
            if enemy is not None:
                lead = 0.12 * lead_gain
                px = float(enemy.x) + float(enemy.vx) * lead
                py = float(enemy.y) + float(enemy.vy) * lead
                target_cell = self._clamp_cell(
                    self.maze.point_to_cell(px, py))
                dcell = self._clamp_cell(self.maze.point_to_cell(
                    drone.position[0], drone.position[1]))
                st = self._pvo_routes.setdefault(did, {
                    "goal": None, "path": deque(), "replan_at": -1.0})
                if (st.get("goal") != target_cell or
                        now >= float(st.get("replan_at", -1.0)) or
                        not st.get("path")):
                    path = scenario.bfs_path(dcell, target_cell)
                    st["path"] = deque(path[1:]) if len(path) > 1 else deque()
                    st["goal"] = target_cell
                    st["replan_at"] = now + 0.12
                path = st["path"]
                while path and math.hypot(
                        self.maze.cell_center(*path[0])[0] - drone.position[0],
                        self.maze.cell_center(*path[0])[1] - drone.position[1]
                ) < 0.42:
                    path.popleft()
                if path:
                    wx, wy = self.maze.cell_center(*path[0])
                else:
                    wx, wy = px, py
                if hasattr(drone, "training_target"):
                    drone.training_target = (wx, wy, float(enemy.z))
                if hasattr(drone, "training_chase"):
                    drone.training_chase = True
                self.mode[did] = "PVO"
            else:
                launch = launch_positions.get(did)
                if launch is not None and hasattr(drone, "training_target"):
                    drone.training_target = (
                        float(launch[0]), float(launch[1]), 0.80)
                if hasattr(drone, "training_chase"):
                    drone.training_chase = False
                self.mode[did] = "PVO_HOLD"

    def update(self, now: float, dt: float, drones: Dict[int, object], radio) -> None:
        """One control tick of the autonomous swarm (mothership offline)."""
        self._last_now = now
        self.resilience._last_now = float(now)
        self._update_link_watchdog(drones, now)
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
        self._update_resilience(drones, radio, now)

        self._assign_recon(drones, now)
        if now >= self._next_assign:
            self._current_assignment = self._assign(drones, now)
            self._next_assign = now + self.cfg.msg_period_s
        assignment = self._current_assignment

        launch_cell = self._clamp_cell(
            self.maze.point_to_cell(self.launch_xy[0], self.launch_xy[1]))

        for did, drone in drones.items():
            if (getattr(drone, "base_return", False) or
                    getattr(drone, "training_land", False)):
                guide = getattr(self.scenario, "guide_drone", None)
                if callable(guide):
                    drone.training_assess = False
                    drone.training_chase = False
                    drone.training_sprint = False
                    drone.payload_run = False
                    guide(drone, now)
                    self.mode[did] = "BASE_PICKUP"
                    continue
            battery = int(getattr(drone, "battery_mv", 0) or 0)
            policy = self.battery_policy_for(did)
            state = getattr(drone, "state", None)
            physically_ok = state not in (
                SWARM_STATE_EMERGENCY_LAND, SWARM_STATE_FS_DESCEND,
                SWARM_STATE_FS_DISARM, SWARM_STATE_ERROR,
                SWARM_STATE_CHARGING)
            if state == SWARM_STATE_CHARGING:
                self.mode[did] = "CHARGE"
                continue
            low_battery = battery > 0 and battery <= self.cfg.rtb_battery_mv
            if (physically_ok and low_battery and
                    policy == SWARM_BATTERY_POLICY_RETURN_TO_CHARGE):
                drone.training_assess = False
                drone.training_chase = False
                drone.training_sprint = False
                drone.payload_run = False
                self.scenario.update_payload_attack(drone, None, now)
                drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_RTB
                self._navigate(did, drone, launch_cell, None, now,
                               allow_chase=False)
                dist_home = math.hypot(
                    drone.position[0] - self.launch_xy[0],
                    drone.position[1] - self.launch_xy[1])
                if dist_home <= self.cfg.rtb_arrive_m:
                    self.mode[did] = "CHARGE"
                else:
                    self.mode[did] = "RTB"
                    if self._rtb_counted.get(did) != policy:
                        self.stats["rtb"] += 1
                        self._rtb_counted[did] = policy
                continue
            recon_task = self._recon_task_for(did)
            if recon_task is not None:
                if recon_task["done"]:
                    self._recon_by_drone.pop(did, None)
                else:
                    goal_cell = self._clamp_cell(self.maze.point_to_cell(
                        recon_task["x"], recon_task["y"]))
                    drone.training_assess = False
                    drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_RECON
                    self.mode[did] = "RECON"
                    self._navigate(did, drone, goal_cell, None, now,
                                   allow_chase=False)
                    dist = math.hypot(drone.position[0] - recon_task["x"],
                                      drone.position[1] - recon_task["y"])
                    if dist <= self.cfg.recon_arrive_m:
                        recon_task["done"] = True
                        self._recon_by_drone.pop(did, None)
                        self.stats["recon_completed"] += 1
                    continue
            if getattr(drone, "swarm_role", "") == "scout":
                battery = int(getattr(drone, "battery_mv", 0))
                drone.training_assess = False
                drone.training_chase = False
                drone.training_sprint = False
                self.scenario.update_payload_attack(drone, None, now)
                self.mode[did] = "SCOUT"
                if battery > 0 and battery <= self.cfg.rtb_battery_mv:
                    drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_RTB
                    self._navigate(did, drone, launch_cell, None, now,
                                   allow_chase=False)
                else:
                    drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_PATROL
                    self._patrol(did, drone, now)
                continue

            mqid = assignment.get(did)
            mq = self._mq_by_id.get(mqid) if mqid is not None else None
            ca_active = False
            active_fn = getattr(drone, "counterattack_active", None)
            if callable(active_fn):
                ca_active = bool(active_fn(now))
            if ca_active:
                ctid = getattr(drone, "counter_target_id", None)
                cmq = self._mq_by_id.get(ctid) if ctid is not None else None
                if cmq is not None and self.scenario.is_threat(cmq):
                    mq = cmq
            target_available = mq is not None and (
                self.scenario.is_threat(mq) or
                (mq.surrendered and not mq.recognized))
            if target_available and mq is not None:
                self.resilience.note_target(did, now, mq.x, mq.y)
            under_fire = now < float(getattr(drone, "evading_until", -1e9))
            fsm = self.resilience.update_fsm(
                did, now, target_visible=bool(target_available),
                under_fire=under_fire)
            evading = fsm == FSM_EVADE
            if fsm == FSM_LAND:
                # Airframe physically unable to fly: let the FC failsafe land.
                drone.training_assess = False
                drone.training_chase = False
                drone.training_sprint = False
                self.mode[did] = "LAND"
                continue

            if mq is not None:
                if mq.surrendered and not mq.recognized:
                    # Abort engagement, hold standoff and inspect the flag.
                    drone.training_assess = True
                    drone.training_chase = False
                    drone.training_sprint = False
                    drone.payload_run = False
                    drone.training_target = (mq.x, mq.y, 0.55)
                    drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_TRACK
                    self.mode[did] = "ASSESS"
                    continue
                if self.scenario.is_threat(mq):
                    drone.training_assess = False
                    drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_TRACK
                    self.mode[did] = "EVADE" if evading else "ENGAGE"
                    goal_xy = (mq.x, mq.y)
                    team = getattr(drone, "counter_team", None)
                    phase = getattr(drone, "counter_phase", "")
                    if (ca_active and team == "high" and
                            phase in ("idle", "", "dive", "high_climb",
                                      "high_flip", "high_transit",
                                      "high_rear_flip", "high_overfly")):
                        rear = getattr(drone, "counter_rear_xy", None)
                        if rear is not None:
                            goal_xy = (rear[0], rear[1])
                    cell = self._clamp_cell(
                        self.maze.point_to_cell(goal_xy[0], goal_xy[1]))
                    self._navigate(did, drone, cell, mq, now, allow_chase=True)
                    continue
                # Threat neutralised permanently (recognised white flag / down).
                self.claims[did] = None

            if fsm == FSM_SEARCH:
                xy = self.resilience.search_target(did)
                if xy is not None:
                    cell = self._clamp_cell(
                        self.maze.point_to_cell(xy[0], xy[1]))
                    drone.training_assess = False
                    drone.training_chase = False
                    drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_SEARCH
                    self.mode[did] = "EVADE" if evading else "SEARCH"
                    self._navigate(did, drone, cell, None, now,
                                   allow_chase=False)
                    continue

            # LAST_PASS override: low battery keeps pressing the sector.
            # (The default RETURN_TO_CHARGE path is handled above.)
            drone.training_assess = False
            drone.autonomous_role = SWARM_ROLE_AUTONOMOUS_PATROL
            self.mode[did] = "EVADE" if evading else "PATROL"
            self._patrol(did, drone, now)

    # ------------------------------------------------------------- status
    def status_text(self) -> str:
        engaged = sum(1 for m in self.mode.values() if m in ("ENGAGE", "ASSESS"))
        patrol = sum(1 for m in self.mode.values() if m in ("PATROL", "SCOUT"))
        rtb = sum(1 for m in self.mode.values() if m == "RTB")
        now = self._last_now
        seen = sum(
            1 for c in self.contacts.values()
            if any(now - ts <= 1.0 for ts in c.get("witnesses", {}).values()))
        vis_cells = self.visibility.coverage(now) if now > 0.0 else 0
        phase = "MAP" if (self.map_setup_mode and not self.mapping_done) else "RUN"
        map_pct = int(round(self.mapping_progress() * 100.0))
        premap = 1 if self.map_loaded else 0
        recon = sum(1 for t in self.recon_tasks if not t["done"])
        deg = "".join(str(int(self.resilience.level(d)))
                      for d in self.drone_ids)
        fsm_counts = {
            FSM_SEARCH: sum(1 for s in self.resilience.drones.values()
                            if s.fsm == FSM_SEARCH),
            FSM_EVADE: sum(1 for s in self.resilience.drones.values()
                           if s.fsm == FSM_EVADE),
            FSM_LAND: sum(1 for s in self.resilience.drones.values()
                          if s.fsm == FSM_LAND),
            FSM_ENGAGE: sum(1 for s in self.resilience.drones.values()
                            if s.fsm == FSM_ENGAGE),
            FSM_EXECUTE: sum(1 for s in self.resilience.drones.values()
                             if s.fsm == FSM_EXECUTE),
        }
        return (f"SWARM-MIND mode=DEAD_HAND leader=d{self.leader_id} "
                f"phase={phase} map={map_pct}% premap={premap} lost={len(self._lost)} "
                f"recon={recon} links={self._last_links} "
                f"contacts={len(self.contacts)} "
                f"seen={seen} vis_cells={vis_cells} "
                f"engaged={engaged} patrol={patrol} rtb={rtb} "
                f"deg={deg} fsm[exec={fsm_counts[FSM_EXECUTE]} "
                f"eng={fsm_counts[FSM_ENGAGE]} "
                f"search={fsm_counts[FSM_SEARCH]} "
                f"evade={fsm_counts[FSM_EVADE]} "
                f"land={fsm_counts[FSM_LAND]}] "
                f"msg tx={self.stats['tx_messages']} rx={self.stats['rx_messages']} "
                f"relay={self.stats['relayed_contacts']} cqb[{self.cqb.stats_text()}]")
