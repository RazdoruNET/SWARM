"""Attack-first resilient tasking (DRT) for mothership-offline combat.

Implements the degraded-mode layer described in the project design:

* ``MissionLease`` — a versioned per-drone contract (mission, sector,
  backup sector, altitude layer, time slot, TTL, low-battery policy).  Higher
  ``epoch`` always wins, so replayed/stale packets cannot hijack an active
  drone.
* ``DegradationLevel`` D0..D4 with hysteresis.  Degradation changes only the
  tactics, never the mission goal.  The low-battery policy is explicit:
  default ``RETURN_TO_CHARGE``, operator override ``LAST_PASS`` keeps
  attacking while the airframe can still fly.
* A compact attack-first FSM per drone: EXECUTE_TASK -> ENGAGE ->
  SEARCH_LOST_TARGET, with EVADE as a temporary overlay and LAND only when
  the drone is physically incapable of flight (FAILSAFE).
* Sector takeover: the sector of a lost/incapable drone is re-assigned to the
  next healthy drone in a deterministic ring, so the remaining swarm keeps
  pressing the attack without waiting for a central planner.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

try:
    from protocol import (
        SWARM_AUTH_TAG_LEN,
        SWARM_BATTERY_POLICY_LAST_PASS,
        SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
    )
except ImportError:  # pragma: no cover
    SWARM_AUTH_TAG_LEN = 16
    SWARM_BATTERY_POLICY_RETURN_TO_CHARGE = 0
    SWARM_BATTERY_POLICY_LAST_PASS = 1


class DegradationLevel(IntEnum):
    NOMINAL = 0      # server + swarm + sensors healthy
    DEGRADED = 1     # mothership and/or a channel degraded, attack continues
    ISOLATED = 2     # no mothership and no swarm link: lease + sectors only
    CRITICAL = 3     # low battery / heavy losses / missing sensors: last pass
    FAILSAFE = 4     # airframe cannot fly: safe landing only


# FSM states (strings keep telemetry/status readable and JSON friendly).
FSM_EXECUTE = "EXECUTE_TASK"
FSM_ENGAGE = "ENGAGE"
FSM_SEARCH = "SEARCH_LOST_TARGET"
FSM_EVADE = "EVADE"
FSM_LAND = "LAND"


@dataclass
class MissionLease:
    mission_id: str
    epoch: int
    task_type: str
    drone_id: int
    sector_id: int
    backup_sector_id: int
    altitude_layer_mm: int = 350
    time_slot: int = 0
    time_slot_period_s: float = 0.0
    attack_only: bool = True
    lease_ttl_s: float = 0.0      # 0 = valid for the whole sortie
    issued_at: float = 0.0
    signature: str = ""
    battery_policy: int = SWARM_BATTERY_POLICY_RETURN_TO_CHARGE

    def is_active(self, now: float) -> bool:
        if self.lease_ttl_s <= 0.0:
            return True
        return (now - self.issued_at) <= self.lease_ttl_s

    def to_dict(self) -> dict:
        return {
            "mission_id": self.mission_id,
            "epoch": int(self.epoch),
            "task_type": self.task_type,
            "drone_id": int(self.drone_id),
            "sector_id": int(self.sector_id),
            "backup_sector_id": int(self.backup_sector_id),
            "altitude_layer_mm": int(self.altitude_layer_mm),
            "time_slot": int(self.time_slot),
            "time_slot_period_s": float(self.time_slot_period_s),
            "attack_only": bool(self.attack_only),
            "lease_ttl_s": float(self.lease_ttl_s),
            "issued_at": float(self.issued_at),
            "signature": str(self.signature),
            "battery_policy": int(self.battery_policy),
        }


def lease_signing_bytes(lease: "MissionLease") -> bytes:
    data = lease.to_dict()
    data.pop("signature", None)
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_lease(lease: "MissionLease", key: bytes) -> str:
    """Sign a lease in-place with a truncated HMAC-SHA256 tag (hex)."""
    digest = hmac.new(key, lease_signing_bytes(lease), hashlib.sha256).digest()
    lease.signature = digest[:SWARM_AUTH_TAG_LEN].hex()
    return lease.signature


def verify_lease_signature(lease: "MissionLease", key: bytes) -> bool:
    if not lease.signature:
        return False
    expected = hmac.new(key, lease_signing_bytes(lease), hashlib.sha256).digest()
    return hmac.compare_digest(lease.signature, expected[:SWARM_AUTH_TAG_LEN].hex())


@dataclass
class DroneResilience:
    level: DegradationLevel = DegradationLevel.NOMINAL
    fsm: str = FSM_EXECUTE
    last_target_xy: Optional[Tuple[float, float]] = None
    last_target_time: float = -1e9
    lost_since: float = -1e9
    evade_until: float = -1e9
    battery_low: bool = False
    battery_policy: int = SWARM_BATTERY_POLICY_RETURN_TO_CHARGE
    events: List[str] = field(default_factory=list)


class ResilientTasking:
    """Swarm-wide resilience state (one instance per ``SwarmMind``)."""

    def __init__(self, drone_ids, *, degrade_hold_s: float = 0.5,
                 recover_hold_s: float = 3.0,
                 search_timeout_s: float = 5.0,
                 evade_hold_s: float = 1.5,
                 critical_battery_mv: float = 7250.0,
                 battery_policy: int = SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
                 lease_auth_key: Optional[bytes] = None) -> None:
        self.drone_ids = [int(d) for d in drone_ids]
        self.degrade_hold_s = float(degrade_hold_s)
        self.recover_hold_s = float(recover_hold_s)
        self.search_timeout_s = float(search_timeout_s)
        self.evade_hold_s = float(evade_hold_s)
        self.critical_battery_mv = float(critical_battery_mv)
        self.battery_policy = int(battery_policy)
        self.lease_auth_key = lease_auth_key
        self.leases: Dict[int, MissionLease] = {}
        self._last_now = 0.0
        self.drones: Dict[int, DroneResilience] = {
            int(d): DroneResilience(battery_policy=self.battery_policy)
            for d in self.drone_ids}
        self._pending_level: Dict[int, Tuple[DegradationLevel, float]] = {}

    # ----------------------------------------------------------- leases
    def issue_lease(self, lease: MissionLease, now: float) -> bool:
        """Accept a lease only if signed (when configured) and epoch is newer."""
        if lease.epoch < 0:
            return False
        now = float(now)
        if lease.lease_ttl_s > 0.0 and not lease.is_active(now):
            return False
        if self.lease_auth_key is not None and not verify_lease_signature(
                lease, self.lease_auth_key):
            return False
        cur = self.leases.get(int(lease.drone_id))
        if cur is not None and lease.epoch <= cur.epoch:
            return False
        self._last_now = now
        self.leases[int(lease.drone_id)] = MissionLease(**lease.to_dict())
        return True

    def lease_for(self, drone_id: int) -> Optional[MissionLease]:
        lease = self.leases.get(int(drone_id))
        if lease is None:
            return None
        now = getattr(self, "_last_now", lease.issued_at)
        if not lease.is_active(float(now)):
            self.leases.pop(int(drone_id), None)
            return None
        return lease

    def lease_epoch(self, drone_id: int) -> int:
        lease = self.leases.get(int(drone_id))
        return int(lease.epoch) if lease is not None else -1

    def set_battery_policy(self, drone_id: int, policy: int) -> None:
        st = self.drones.setdefault(int(drone_id), DroneResilience())
        st.battery_policy = int(policy)

    def battery_policy_for(self, drone_id: int) -> int:
        st = self.drones.get(int(drone_id))
        return st.battery_policy if st is not None else self.battery_policy

    # ------------------------------------------------------ degradation
    def evaluate(self, drone_id: int, now: float, *,
                 mothership_online: bool,
                 rf_link: bool,
                 ir_link: bool,
                 battery_mv: float,
                 sensors_ok: Optional[Dict[str, bool]] = None,
                 physical_ok: bool = True,
                 active_swarm: int,
                 total_swarm: int,
                 battery_policy: Optional[int] = None) -> DegradationLevel:
        """Update and return the hysteresis-filtered degradation level."""
        did = int(drone_id)
        st = self.drones.setdefault(did, DroneResilience())
        missing_sensors = 0
        if sensors_ok:
            missing_sensors = sum(1 for ok in sensors_ok.values() if not ok)
        if battery_policy is not None:
            st.battery_policy = int(battery_policy)
        battery_low = battery_mv > 0 and battery_mv <= self.critical_battery_mv
        st.battery_low = bool(battery_low)

        if not physical_ok:
            want = DegradationLevel.FAILSAFE
        elif (missing_sensors >= 2 or battery_low or
              (total_swarm > 1 and active_swarm * 2 <= total_swarm)):
            want = DegradationLevel.CRITICAL
        elif not mothership_online and not (rf_link or ir_link):
            want = DegradationLevel.ISOLATED
        elif (not mothership_online) or (not rf_link) or missing_sensors > 0:
            want = DegradationLevel.DEGRADED
        else:
            want = DegradationLevel.NOMINAL

        cur = st.level
        if want == cur:
            self._pending_level.pop(did, None)
            return cur
        pending = self._pending_level.get(did)
        if pending is None or pending[0] != want:
            self._pending_level[did] = (want, now)
            if want == DegradationLevel.FAILSAFE:
                st.level = want
                st.events.append(f"{now:.2f}:D4")
            return st.level
        hold = (self.recover_hold_s if want < cur
                else self.degrade_hold_s)
        if want == DegradationLevel.FAILSAFE or (now - pending[1]) >= hold:
            st.level = want
            st.events.append(f"{now:.2f}:D{int(want)}")
            self._pending_level.pop(did, None)
        return st.level

    def level(self, drone_id: int) -> DegradationLevel:
        st = self.drones.get(int(drone_id))
        return st.level if st is not None else DegradationLevel.NOMINAL

    # -------------------------------------------------------------- FSM
    def note_target(self, drone_id: int, now: float, x: float, y: float) -> None:
        st = self.drones.setdefault(int(drone_id), DroneResilience())
        st.last_target_xy = (float(x), float(y))
        st.last_target_time = float(now)
        st.lost_since = -1e9

    def search_target(self, drone_id: int) -> Optional[Tuple[float, float]]:
        st = self.drones.get(int(drone_id))
        return st.last_target_xy if st is not None else None

    def update_fsm(self, drone_id: int, now: float, *,
                   target_visible: bool,
                   under_fire: bool = False) -> str:
        did = int(drone_id)
        st = self.drones.setdefault(did, DroneResilience())
        if st.level == DegradationLevel.FAILSAFE:
            st.fsm = FSM_LAND
            return st.fsm

        if under_fire:
            st.evade_until = max(st.evade_until, now + self.evade_hold_s)
            st.fsm = FSM_EVADE
            return st.fsm
        if st.fsm == FSM_EVADE and now < st.evade_until:
            return st.fsm

        if target_visible:
            st.fsm = FSM_ENGAGE
            st.lost_since = -1e9
            return st.fsm
        if st.fsm in (FSM_ENGAGE, FSM_EVADE):
            # Target just disappeared: press the last known position first.
            st.fsm = FSM_SEARCH
            st.lost_since = now
            return st.fsm
        if st.fsm == FSM_SEARCH:
            if st.last_target_xy is None:
                st.fsm = FSM_EXECUTE
            elif (now - st.lost_since) >= self.search_timeout_s:
                st.fsm = FSM_EXECUTE
                st.last_target_xy = None
            return st.fsm
        st.fsm = FSM_EXECUTE
        return st.fsm

    def fsm(self, drone_id: int) -> str:
        st = self.drones.get(int(drone_id))
        return st.fsm if st is not None else FSM_EXECUTE

    def attack_continues(self, drone_id: int) -> bool:
        """True while the mission remains attack-first.

        ``FAILSAFE`` always ends the attack.  A low battery ends it only under
        the default ``RETURN_TO_CHARGE`` policy; the operator may override the
        lease to ``LAST_PASS`` and keep attacking.
        """
        if self.level(drone_id) == DegradationLevel.FAILSAFE:
            return False
        st = self.drones.get(int(drone_id))
        if (st is not None and st.battery_low and
                st.battery_policy == SWARM_BATTERY_POLICY_RETURN_TO_CHARGE):
            return False
        return True

    # --------------------------------------------------- sector takeover
    def sector_takeover(self, active_ids) -> Dict[int, List[int]]:
        """Assign sectors of missing drones to the next active drone (ring)."""
        active = {int(d) for d in active_ids}
        out: Dict[int, List[int]] = {int(d): [] for d in self.drone_ids}
        n = len(self.drone_ids)
        if n == 0 or not active:
            return out
        for i, did in enumerate(self.drone_ids):
            if did in active:
                continue
            for step in range(1, n + 1):
                cand = self.drone_ids[(i + step) % n]
                if cand in active:
                    out[cand].append(did)
                    break
        return out
