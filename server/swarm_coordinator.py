"""Swarm registry, dynamic traffic shaping, guidance PID and operator control."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import math
import time
from typing import Callable, Deque, Dict, List, Optional, Tuple

try:
    from . import config as _config_module
    from .occupancy_map import OccupancyMap
except ImportError:
    import config as _config_module
    from occupancy_map import OccupancyMap

from protocol import (
    AssessmentPacket,
    CamConfigPacket,
    CamStatusPacket,
    SWARM_BATTERY_POLICY_LAST_PASS,
    SWARM_BATTERY_POLICY_MASK,
    SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
    ControlPacket,
    DockNavPacket,
    MissionLeasePacket,
    MissionTargetPacket,
    RadarInterceptPacket,
    TelemetryPacket,
    compute_auth_tag,
    SWARM_ASSESS_STATE_ARMED,
    SWARM_ASSESS_STATE_CIVILIAN,
    SWARM_ASSESS_STATE_DROPPED_WEAPON,
    SWARM_ASSESS_STATE_UNKNOWN,
    SWARM_ASSESS_STATE_WHITE_FLAG,
    SWARM_ASSESS_FLAG_RE_ARM,
    SWARM_TOF_NONE,
    SWARM_TOF_DOWN,
    SWARM_TOF_FRONT,
    SWARM_TOF_LEFT,
    SWARM_TOF_RIGHT,
    SWARM_TOF_REAR,
    SWARM_STATE_AUTONOMOUS_SWARM,
    SWARM_STATE_CHARGING,
    SWARM_STATE_DISARMED,
    SWARM_STATE_EMERGENCY_LAND,
    SWARM_STATE_ERROR,
    SWARM_STATE_FS_DESCEND,
    SWARM_STATE_FS_DISARM,
    SWARM_STATE_RETURN_TO_CHARGE,
    SWARM_DOCK_NAV_FLAG_VALID,
    SWARM_DOCK_NAV_FLAG_COORDS_VALID,
    SWARM_DOCK_NAV_FLAG_BEACON_VALID,
    SWARM_DOCK_NAV_FLAG_CHARGING,
    SWARM_DOCK_NAV_FLAG_FULL,
    SWARM_DOCK_RANGE_UNKNOWN,
    CTRL_FLAG_ARM,
    CTRL_FLAG_ANGLE_MODE,
    CTRL_FLAG_ALT_HOLD,
    CTRL_FLAG_ESTOP,
    CTRL_FLAG_RADAR_INTERCEPT,
    CTRL_FLAG_TARGET_FOUND,
    TARGET_CFG_FLAG_MAPPING,
    TARGET_CFG_FLAG_TARGET_ALERT,
    TARGET_TYPE_WEAPON_SHAPE,
    TARGET_TYPE_DRONE_CHARGE,
    SWARM_RADAR_INTERCEPT_FLAG_ENGAGE,
    SWARM_RADAR_INTERCEPT_FLAG_HUMAN,
    SWARM_RADAR_INTERCEPT_FLAG_UAV,
    SWARM_RADAR_INTERCEPT_FLAG_VALID,
    SWARM_LEASE_FLAG_ACTIVE,
    SWARM_LEASE_FLAG_ATTACK_ONLY,
    SWARM_LEASE_FLAG_CQB,
    SWARM_CTRL_RESERVED_CAM_ESTOP_RESET,
    SWARM_LEASE_TASK_ATTACK,
    SWARM_LEASE_TASK_PATROL,
    SWARM_LEASE_TASK_RECON,
    assess_is_non_threat,
    assess_state_name,
)

try:
    from .vision_engine import TargetDetection
except ImportError:
    from vision_engine import TargetDetection

log = logging.getLogger("coordinator")

SendDatagram = Callable[[str, bytes], None]


class Pid:
    """Simple PID with output and integral clamping + derivative on measurement."""

    def __init__(self, kp: float, ki: float, kd: float, limit: float,
                 integral_limit: Optional[float] = None) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.limit = abs(limit)
        self.integral_limit = abs(integral_limit) if integral_limit is not None else self.limit
        self.integral = 0.0
        self.prev_measurement: Optional[float] = None

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_measurement = None

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        if dt <= 0.0:
            return 0.0
        error = setpoint - measurement
        self.integral += error * dt
        if self.integral > self.integral_limit:
            self.integral = self.integral_limit
        elif self.integral < -self.integral_limit:
            self.integral = -self.integral_limit
        derivative = 0.0
        if self.prev_measurement is not None:
            derivative = (measurement - self.prev_measurement) / dt
        self.prev_measurement = measurement
        output = self.kp * error + self.ki * self.integral - self.kd * derivative
        if output > self.limit:
            output = self.limit
        elif output < -self.limit:
            output = -self.limit
        return output


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@dataclass
class DroneState:
    drone_id: int
    ip: str = ""
    last_packet_time: float = 0.0
    last_telemetry_time: float = 0.0
    last_cam_status_time: float = 0.0
    last_video_time: float = 0.0
    telemetry: Optional[TelemetryPacket] = None
    cam_status: Optional[CamStatusPacket] = None

    state: int = SWARM_STATE_DISARMED
    battery_mv: int = 0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    gyro_dps: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    dist_mm: Tuple[int, int, int, int, int] = (SWARM_TOF_NONE,) * 5
    altitude_m: float = -1.0
    link_age_ms: int = 0
    video_fps: float = 0.0
    _frame_times: Deque[float] = field(default_factory=deque)

    def fresh_video_fps(self, now: float, timeout_s: float = 2.5) -> float:
        """FPS to display: zero when the video stream has gone stale."""
        if self.last_video_time <= 0.0 or (now - self.last_video_time) > timeout_s:
            return 0.0
        return float(self.video_fps)

    def has_fresh_video(self, now: float, timeout_s: float = 2.5) -> bool:
        return (self.last_video_time > 0.0 and
                (now - self.last_video_time) <= timeout_s)

    detection: TargetDetection = field(default_factory=TargetDetection)
    detection_time: float = 0.0
    target_found: bool = False
    role: str = "SEARCHING"

    control_seq: int = 0
    cam_config_seq: int = 0
    mission_seq: int = 0

    phase: str = "DISARMED"      # DISARMED/RELEASE/ARMING/ARMED/LANDING
    phase_left: int = 0
    estop_hold: bool = False
    estop_pulse_left: int = 0
    force_autonomous: bool = False
    landing_start: float = 0.0
    landing_throttle: float = 0.0
    last_control_time: float = 0.0
    last_cam_config_time: float = 0.0
    last_cam_config_sig: int = -1
    last_mission_time: float = 0.0
    last_mission_alert: int = -1
    radar_intercept: Optional[object] = None
    radar_intercept_seq: int = 0
    last_radar_intercept_time: float = 0.0
    dock_seq: int = 0
    last_dock_nav_time: float = 0.0
    cam_estop_reset_pending: bool = False
    lease_epoch: int = 1
    lease_seq: int = 0
    last_lease_time: float = 0.0
    last_lease_policy: int = -1
    lease_altitude_mm: int = 0
    assessment_state: int = SWARM_ASSESS_STATE_UNKNOWN
    assessment_time: float = 0.0
    assessment_confidence: int = 0
    assessment_target_type: int = 0
    assessment_flags: int = 0
    assessment_seq: int = 0
    assessment_have_seq: bool = False
    recon_task_id: Optional[int] = None
    recon_target: Optional[Tuple[float, float]] = None
    recon_started: float = 0.0
    recon_assigned_at: float = 0.0
    mapping_active: bool = False
    mapping_goal: Optional[Tuple[float, float]] = None
    mapping_waypoints: List[Tuple[float, float]] = field(default_factory=list)
    mapping_wp_index: int = 0
    mapping_started: float = 0.0
    mapping_plan_time: float = 0.0
    mapping_done: bool = False

    pids: Dict[str, Pid] = field(default_factory=dict)

    def packets_age(self, now: float) -> float:
        return now - self.last_packet_time if self.last_packet_time else 1e9

    def status_label(self) -> str:
        if self.estop_hold or self.estop_pulse_left > 0:
            return "ESTOP"
        if self.phase == "LANDING":
            return "LAND"
        if self.recon_task_id is not None:
            return "RECON"
        if self.mapping_active:
            return "MAPPING"
        if self.force_autonomous:
            return "AUTONOMOUS"
        if self.phase in ("RELEASE", "ARMING"):
            return "ARMING"
        if self.state == SWARM_STATE_CHARGING:
            return "CHARGING"
        if self.state == SWARM_STATE_RETURN_TO_CHARGE:
            return "RETURN"
        if self.state == SWARM_STATE_AUTONOMOUS_SWARM:
            return "AUTONOMOUS"
        if self.state == SWARM_STATE_EMERGENCY_LAND or self.state == SWARM_STATE_FS_DESCEND:
            return "LAND"
        if self.state in (SWARM_STATE_FS_DISARM, SWARM_STATE_ERROR):
            return "ERROR"
        if self.phase == "ARMED":
            return "SERVER_GUIDED"
        return "DISARMED"


class SwarmCoordinator:
    def __init__(self, cfg: _config_module.Config,
                 send_datagram: Optional[SendDatagram] = None) -> None:
        self.cfg = cfg
        self.send_datagram = send_datagram
        self.drones: Dict[int, DroneState] = {}
        self.selected_drone_id: Optional[int] = None
        self.active_tracker_id: Optional[int] = None
        self._last_tick = time.monotonic()
        self.estop_all_latch = False
        # Fused swarm picture: a contact seen by any camera is shared with the
        # whole swarm (all drones are told TARGET_FOUND via ControlPacket).
        self.shared_contact: Optional[TargetDetection] = None
        self.shared_contact_time = 0.0
        self.shared_contact_source: Optional[int] = None
        self.shared_contact_ttl_s = 0.75
        # CAM target selectivity / ASSESS state (armed vs white flag/civilian).
        self.assessment_ttl_s = float(getattr(cfg, "assessment_ttl_s", 3.0))
        self.assessment_seq_timeout_s = 2.0
        self.contact_assessment_state = SWARM_ASSESS_STATE_UNKNOWN
        self.contact_assessment_time = 0.0
        self.contact_assessment_source: Optional[int] = None
        # Global map fused from telemetry ToF rays + dead reckoning.
        self.map: Optional[OccupancyMap] = None
        self.map_file: str = getattr(cfg, "map_file", "")
        self._map_dirty = False
        if getattr(cfg, "map_enabled", True):
            self.map = OccupancyMap(
                cell_m=getattr(cfg, "map_cell_m", 0.5),
                max_range_m=getattr(cfg, "map_range_m", 4.0),
                visibility_ttl_s=getattr(cfg, "map_visibility_ttl_s", 2.0))
            loaded = OccupancyMap.load(self.map_file) if self.map_file else None
            if loaded is not None:
                self.map = loaded
                log.info("Loaded prebuilt map %s: %d free / %d wall cells",
                         self.map_file, len(loaded.free_cells),
                         len(loaded.wall_cells))
        # Link watchdog: lost drones and pending recon requests.
        self.lost_drones: Dict[int, dict] = {}
        self.recon_requests: List[dict] = []
        self.recon_history: List[dict] = []
        self._next_recon_id = 1
        self._pending_events: List[Tuple[str, str]] = []
        # SITL scenario feed: opponent markers on the command-centre map.
        self.opponents: Dict[int, dict] = {}
        # Adaptive camera rate driven by measured capture->server latency.
        self.video_fps_override: Optional[int] = None

    # -------------------------------------------------------------- registry
    def _idle_role(self, d: DroneState) -> str:
        if d.recon_task_id is not None:
            return "RECON"
        if d.mapping_active:
            return "MAPPING"
        if d.target_found:
            return "TRACKING"
        return "SEARCHING"

    def _record_event(self, kind: str, text: str) -> None:
        self._pending_events.append((kind, text))

    def pop_events(self) -> List[Tuple[str, str]]:
        events = self._pending_events
        self._pending_events = []
        return events

    def _ensure_drone(self, drone_id: int, ip: str = "") -> DroneState:
        d = self.drones.get(drone_id)
        if d is None:
            d = DroneState(drone_id=drone_id)
            self.drones[drone_id] = d
            log.info("New drone %d registered from %s", drone_id, ip or "?")
        if ip and not d.ip:
            d.ip = ip
        return d

    def _resolve_drone(self, drone_id: int, ip: str,
                       now: float) -> Optional[DroneState]:
        """Bind each drone_id to its source IP; reject spoofed sources."""
        d = self.drones.get(drone_id)
        if d is not None and d.ip and ip and d.ip != ip:
            if (now - d.last_packet_time) <= self.cfg.drone_offline_timeout_s:
                log.warning(
                    "Dropping packet for drone %d from %s: pinned to %s",
                    drone_id, ip, d.ip)
                return None
            log.info("Reassigning drone %d source IP %s -> %s after timeout",
                     drone_id, d.ip, ip)
            d.ip = ip
        return self._ensure_drone(drone_id, ip)

    def on_telemetry(self, pkt: TelemetryPacket, ip: str,
                     now: float) -> Optional[DroneState]:
        d = self._resolve_drone(pkt.drone_id, ip, now)
        if d is None:
            return None
        d.telemetry = pkt
        if self.map is not None:
            self.map.update(pkt.drone_id, now, pkt.yaw_deg,
                            pkt.flow_vx_mps, pkt.flow_vy_mps, pkt.dist_mm)
            self._map_dirty = True
        d.last_packet_time = now
        d.last_telemetry_time = now
        d.state = pkt.state
        d.battery_mv = pkt.battery_mv
        d.roll_deg = pkt.roll_deg
        d.pitch_deg = pkt.pitch_deg
        d.yaw_deg = pkt.yaw_deg
        d.gyro_dps = tuple(pkt.gyro_dps)  # type: ignore
        d.dist_mm = tuple(pkt.dist_mm)  # type: ignore
        d.altitude_m = pkt.altitude_m
        d.link_age_ms = pkt.link_age_ms
        return d

    def on_cam_status(self, pkt: CamStatusPacket, ip: str,
                      now: float) -> Optional[DroneState]:
        d = self._resolve_drone(pkt.drone_id, ip, now)
        if d is None:
            return None
        d.cam_status = pkt
        d.last_packet_time = now
        d.last_cam_status_time = now
        return d

    def register_video(self, drone_id: int, ip: str,
                       now: float) -> Optional[DroneState]:
        d = self._resolve_drone(drone_id, ip, now)
        if d is None:
            return None
        d.last_packet_time = now
        d.last_video_time = now
        d._frame_times.append(now)
        while d._frame_times and (now - d._frame_times[0]) > 2.0:
            d._frame_times.popleft()
        if len(d._frame_times) >= 2:
            span = now - d._frame_times[0]
            # Ignore tiny bursts (e.g. queued frames arriving together) so
            # the UI does not show an absurd FPS spike; cameras cap at 30.
            if span >= 0.25:
                d.video_fps = min(30.0, (len(d._frame_times) - 1) / span)
        return d

    def _assessment_active(self, d: DroneState, now: float) -> bool:
        return (d.assessment_time > 0.0 and
                (now - d.assessment_time) <= self.assessment_ttl_s)

    def _assessment_non_threat(self, d: DroneState, now: float) -> bool:
        return (self._assessment_active(d, now) and
                assess_is_non_threat(d.assessment_state))

    def _contact_assessment_suppressed(self, now: float) -> bool:
        return (self.contact_assessment_source is not None and
                assess_is_non_threat(self.contact_assessment_state) and
                (now - self.contact_assessment_time) <= self.assessment_ttl_s)

    def contact_assessment_label(self, now: Optional[float] = None) -> str:
        if now is None:
            now = time.monotonic()
        if (self.contact_assessment_source is not None and
                (now - self.contact_assessment_time) <= self.assessment_ttl_s):
            return assess_state_name(self.contact_assessment_state)
        return assess_state_name(SWARM_ASSESS_STATE_UNKNOWN)

    def _accept_assessment_seq(self, d: DroneState, pkt: AssessmentPacket,
                               now: float) -> bool:
        seq = int(pkt.seq) & 0xFFFF
        if (not d.assessment_have_seq or
                (now - d.assessment_time) > self.assessment_seq_timeout_s):
            d.assessment_have_seq = True
            d.assessment_seq = seq
            return True
        delta = (seq - int(d.assessment_seq)) & 0xFFFF
        if delta == 0 or delta >= 0x8000:
            return False
        d.assessment_seq = seq
        return True

    def ingest_assessment(self, pkt: AssessmentPacket, ip: str,
                          now: float) -> Optional[dict]:
        """Ingest a CAM selectivity/ASSESS observation for a drone contact."""
        if not pkt.valid():
            return None
        d = self._resolve_drone(pkt.drone_id, ip, now)
        if d is None:
            return None
        if not self._accept_assessment_seq(d, pkt, now):
            return None
        d.last_packet_time = now
        prev_state = d.assessment_state
        state = int(pkt.state) & 0xFF
        if state not in (SWARM_ASSESS_STATE_UNKNOWN, SWARM_ASSESS_STATE_ARMED,
                         SWARM_ASSESS_STATE_WHITE_FLAG,
                         SWARM_ASSESS_STATE_DROPPED_WEAPON,
                         SWARM_ASSESS_STATE_CIVILIAN):
            state = SWARM_ASSESS_STATE_UNKNOWN
        d.assessment_state = state
        d.assessment_time = now
        d.assessment_confidence = int(pkt.confidence)
        d.assessment_target_type = int(pkt.target_type)
        d.assessment_flags = int(pkt.flags)

        label = assess_state_name(state)
        non_threat = assess_is_non_threat(state)
        released = False
        rearmed = False
        contact_was_active = self.shared_contact_active(now)

        if state == SWARM_ASSESS_STATE_ARMED:
            rearmed = bool(
                assess_is_non_threat(prev_state) or
                (int(pkt.flags) & SWARM_ASSESS_FLAG_RE_ARM) or
                (self.contact_assessment_source is not None and
                 self._contact_assessment_suppressed(now)))
            self.contact_assessment_state = SWARM_ASSESS_STATE_ARMED
            self.contact_assessment_time = now
            self.contact_assessment_source = int(pkt.drone_id)
            det = TargetDetection(
                found=True,
                err_x=max(-1.5, min(1.5, float(pkt.err_x_milli) / 1000.0)),
                err_y=max(-1.5, min(1.5, float(pkt.err_y_milli) / 1000.0)),
                bbox=(int(pkt.bbox_x), int(pkt.bbox_y),
                      int(pkt.bbox_w), int(pkt.bbox_h)),
                area_px=int(pkt.bbox_w) * int(pkt.bbox_h),
                confidence=max(0.0, min(1.0, float(pkt.confidence) / 100.0)),
                label=("drone_charge"
                       if int(pkt.target_type) == TARGET_TYPE_DRONE_CHARGE else
                       ("weapon" if int(pkt.target_type) == TARGET_TYPE_WEAPON_SHAPE
                        else "armed")),
                distance_mm=int(pkt.dist_mm),
            )
            self.update_detection(pkt.drone_id, det, now)
        elif non_threat:
            self.contact_assessment_state = state
            self.contact_assessment_time = now
            self.contact_assessment_source = int(pkt.drone_id)
            # Surrender/civilian: release shared contact and all attack claims.
            released = bool(contact_was_active or
                            self.active_tracker_id is not None or
                            any(drone.target_found
                                for drone in self.drones.values()))
            for drone in self.drones.values():
                if drone.target_found or drone.detection.found:
                    drone.target_found = False
                    drone.detection = TargetDetection()
                    drone.role = self._idle_role(drone)
            self.active_tracker_id = None
            self.shared_contact = None
            self.shared_contact_source = None
        else:
            # UNKNOWN preserves the legacy colour-target flow (armed vision).
            pass

        changed = bool(state != prev_state or released or rearmed)
        return {
            "drone_id": int(pkt.drone_id),
            "state": state,
            "label": label,
            "previous_state": prev_state,
            "changed": changed,
            "non_threat": non_threat,
            "released": released,
            "rearmed": rearmed,
            "contact_active": self.shared_contact_active(now),
            "confidence": int(pkt.confidence),
            "target_type": int(pkt.target_type),
        }

    def update_detection(self, drone_id: int, det: TargetDetection, now: float) -> None:
        d = self._ensure_drone(drone_id)
        suppressed = (self._contact_assessment_suppressed(now) or
                      self._assessment_non_threat(d, now))
        if det.found and suppressed:
            # Do not let a white-mask/legacy detection re-arm a surrendered
            # contact; an explicit ARMED assessment is required.
            if d.target_found:
                d.detection = TargetDetection()
                d.target_found = False
                d.role = self._idle_role(d)
        elif det.found:
            d.detection = det
            d.detection_time = now
            d.target_found = True
            d.role = "TRACKING"
        else:
            if (now - d.detection_time) > 0.6:
                d.detection = det
                d.target_found = False
                d.role = self._idle_role(d)

        # Choose the best recently-detecting drone as the primary tracker.
        best_id = None
        best_score = -1.0
        for did, drone in self.drones.items():
            if drone.target_found and (now - drone.detection_time) <= 0.75:
                score = drone.detection.confidence
                if did == self.selected_drone_id:
                    score += 0.05
                if score > best_score:
                    best_score = score
                    best_id = did
        self.active_tracker_id = best_id
        self._refresh_shared_contact(now)

    def _refresh_shared_contact(self, now: float) -> None:
        """Fuse detections of all drones into one shared contact."""
        if self._contact_assessment_suppressed(now):
            self.shared_contact = None
            self.shared_contact_source = None
            return
        best_id = None
        best_score = -1.0
        best_det: Optional[TargetDetection] = None
        best_time = 0.0
        for did, drone in self.drones.items():
            if (drone.target_found and
                    (now - drone.detection_time) <= self.shared_contact_ttl_s):
                score = drone.detection.confidence
                if score > best_score:
                    best_score = score
                    best_id = did
                    best_det = drone.detection
                    best_time = drone.detection_time
        if best_id is not None and best_det is not None:
            self.shared_contact = best_det
            self.shared_contact_time = best_time
            self.shared_contact_source = best_id
        elif now - self.shared_contact_time > self.shared_contact_ttl_s:
            self.shared_contact = None
            self.shared_contact_source = None

    def shared_contact_active(self, now: Optional[float] = None) -> bool:
        if now is None:
            now = time.monotonic()
        return (self.shared_contact is not None and
                (now - self.shared_contact_time) <= self.shared_contact_ttl_s)

    def expire_detections(self, now: float) -> None:
        changed = False
        suppressed = self._contact_assessment_suppressed(now)
        for d in self.drones.values():
            if d.target_found and (suppressed or self._assessment_non_threat(d, now)):
                d.target_found = False
                d.role = self._idle_role(d)
                d.detection = TargetDetection()
                changed = True
            elif d.target_found and (now - d.detection_time) > 0.75:
                d.target_found = False
                d.role = self._idle_role(d)
                d.detection = TargetDetection()
                changed = True
        if changed or self.active_tracker_id is not None:
            best_id = None
            best_score = -1.0
            for did, drone in self.drones.items():
                if drone.target_found and (now - drone.detection_time) <= 0.75:
                    score = drone.detection.confidence
                    if did == self.selected_drone_id:
                        score += 0.05
                    if score > best_score:
                        best_score = score
                        best_id = did
            self.active_tracker_id = best_id
        self._refresh_shared_contact(now)

    def mark_target_found_from_swarm(self, drone_id: int, target_dist_mm: int,
                                     confidence: int, now: float) -> None:
        d = self._ensure_drone(drone_id)
        d.last_packet_time = now
        if target_dist_mm != SWARM_TOF_NONE and confidence > 0:
            d.target_found = True
            d.detection_time = now
            d.role = "TRACKING"
            d.detection.found = True
            d.detection.confidence = confidence / 100.0
            d.detection.distance_mm = target_dist_mm
            self._refresh_shared_contact(now)

    def active_drones(self, now: Optional[float] = None) -> List[DroneState]:
        if now is None:
            now = time.monotonic()
        timeout = self.cfg.drone_offline_timeout_s
        return [
            d for d in self.drones.values()
            if d.last_packet_time and (now - d.last_packet_time) <= timeout
        ]

    def expire_links(self, now: Optional[float] = None) -> None:
        """Link watchdog: flag lost drones and manage recon task lifecycle."""
        if now is None:
            now = time.monotonic()
        timeout = self.cfg.drone_offline_timeout_s
        for did, d in list(self.drones.items()):
            if not d.last_packet_time:
                continue
            age = now - d.last_packet_time
            if age > timeout and did not in self.lost_drones:
                was_source = self.shared_contact_source == did
                pose = self.map.pose(did) if self.map is not None else (0.0, 0.0)
                if was_source:
                    reason = "lost_contact_witness"
                elif self.shared_contact_active(now):
                    reason = "lost_while_contact_active"
                elif bool(getattr(self.cfg, "recon_request", False)):
                    reason = "lost_drone"
                else:
                    reason = None
                entry = {
                    "drone_id": did,
                    "lost_at": now,
                    "was_shared_source": was_source,
                    "x": round(pose[0], 2),
                    "y": round(pose[1], 2),
                    "recon_request": reason is not None,
                }
                self.lost_drones[did] = entry
                if reason is not None:
                    self._new_recon_task(did, pose[0], pose[1], reason, now)
                log.info("Drone %d link lost (>%.1fs); recon request=%s",
                         did, timeout, reason is not None)
            elif age <= timeout and did in self.lost_drones:
                self.lost_drones.pop(did, None)
                log.info("Drone %d link recovered", did)
                self._complete_recon_for_source(did, now)
        self.update_recon(now)

    # ------------------------------------------------------ recon lifecycle
    def _recon_timeout_s(self) -> float:
        return max(0.1, float(getattr(self.cfg, "recon_timeout_s", 15.0)))

    def _recon_arrive_m(self) -> float:
        return max(0.05, float(getattr(self.cfg, "recon_arrive_m", 0.6)))

    def _new_recon_task(self, lost_id: int, x: float, y: float,
                        reason: str, now: float) -> dict:
        tx, ty = round(float(x), 2), round(float(y), 2)
        task = {
            "id": self._next_recon_id,
            "drone_id": int(lost_id),
            "time": now,
            "created": now,
            "x": tx,
            "y": ty,
            "target_x": tx,
            "target_y": ty,
            "reason": reason,
            "status": "pending",
            "assigned_drone_id": None,
            "assigned_at": None,
            "deadline": now + self._recon_timeout_s(),
            "resolved_at": None,
            "resolution": None,
        }
        self._next_recon_id += 1
        self.recon_requests.append(task)
        self._record_event(
            "recon",
            f"RECON: борт {lost_id} потерян ({reason}), цель "
            f"({tx:.1f}, {ty:.1f})")
        return task

    def _resolve_recon_task(self, task: dict, now: float, status: str,
                            resolution: str) -> None:
        if task in self.recon_requests:
            self.recon_requests.remove(task)
        task["status"] = status
        task["resolution"] = resolution
        task["resolved_at"] = now
        did = task.get("assigned_drone_id")
        if did is not None:
            d = self.drones.get(int(did))
            if d is not None and d.recon_task_id == task.get("id"):
                d.recon_task_id = None
                d.recon_target = None
                d.recon_started = 0.0
                d.recon_assigned_at = 0.0
                if d.role == "RECON":
                    d.role = self._idle_role(d)
                d.last_lease_time = 0.0
        self.recon_history.append(dict(task))
        if len(self.recon_history) > 100:
            del self.recon_history[:-100]
        self._record_event(
            "recon",
            f"RECON #{task.get('id')}: {status} ({resolution}), "
            f"борт-источник {task.get('drone_id')}, "
            f"исполнитель {did if did is not None else '-'}")
        log.info("Recon task %s %s (%s); source=%s assigned=%s",
                 task.get("id"), status, resolution, task.get("drone_id"), did)

    def _complete_recon_for_source(self, did: int, now: float) -> None:
        for task in list(self.recon_requests):
            if int(task.get("drone_id", -1)) == int(did):
                self._resolve_recon_task(task, now, "completed", "reconnected")

    def _pick_recon_drone(self, task: dict, now: float) -> Optional[int]:
        lost_id = int(task.get("drone_id", -1))
        active = self.active_drones(now)
        candidates = [
            d for d in active
            if d.drone_id != lost_id
            and d.drone_id not in self.lost_drones
            and d.recon_task_id is None
            and d.ip
            and not d.estop_hold
            and not d.force_autonomous
        ]
        if not candidates:
            return None
        tx = float(task.get("x", 0.0))
        ty = float(task.get("y", 0.0))

        def score(d: DroneState) -> Tuple[int, float, int]:
            pose = self.map.pose(d.drone_id) if self.map is not None else (0.0, 0.0)
            dist = math.hypot(pose[0] - tx, pose[1] - ty)
            return (1 if d.target_found else 0, dist, d.drone_id)

        return min(candidates, key=score).drone_id

    def _dispatch_recon(self, task: dict, drone_id: int, now: float) -> None:
        d = self.drones.get(int(drone_id))
        if d is None:
            return
        task["assigned_drone_id"] = int(drone_id)
        task["assigned_at"] = now
        task["status"] = "dispatched"
        d.recon_task_id = int(task["id"])
        d.recon_target = (float(task.get("x", 0.0)),
                          float(task.get("y", 0.0)))
        d.recon_started = now
        d.recon_assigned_at = now
        d.role = "RECON"
        d.last_lease_time = 0.0
        self._record_event(
            "recon",
            f"RECON: борт {drone_id} направлен к борту {task.get('drone_id')} "
            f"({d.recon_target[0]:.1f}, {d.recon_target[1]:.1f})")
        log.info("Recon task %s dispatched to drone %d",
                 task.get("id"), drone_id)

    def update_recon(self, now: Optional[float] = None) -> None:
        """Expire stale recon tasks, dispatch free drones and close on arrival."""
        if now is None:
            now = time.monotonic()
        for task in list(self.recon_requests):
            if task.get("status") in ("completed", "expired"):
                continue
            src = int(task.get("drone_id", -1))
            src_drone = self.drones.get(src)
            if (src not in self.lost_drones and src_drone is not None and
                    src_drone.last_packet_time and
                    (now - src_drone.last_packet_time) <=
                    self.cfg.drone_offline_timeout_s):
                self._resolve_recon_task(task, now, "completed", "reconnected")
                continue
            deadline = float(task.get("deadline",
                                      task.get("created", task.get("time", now)) +
                                      self._recon_timeout_s()))
            if now >= deadline:
                self._resolve_recon_task(task, now, "expired", "timeout")
        if bool(getattr(self.cfg, "recon_dispatch_enabled", True)):
            for task in list(self.recon_requests):
                if task.get("assigned_drone_id") is not None:
                    continue
                did = self._pick_recon_drone(task, now)
                if did is not None:
                    self._dispatch_recon(task, did, now)
        if self.map is not None:
            poses = self.map.poses()
            arrive = self._recon_arrive_m()
            for task in list(self.recon_requests):
                did = task.get("assigned_drone_id")
                if did is None:
                    continue
                pose = poses.get(int(did))
                if pose is None:
                    continue
                tx = float(task.get("x", 0.0))
                ty = float(task.get("y", 0.0))
                if math.hypot(pose[0] - tx, pose[1] - ty) <= arrive:
                    task["arrived"] = True
                    self._resolve_recon_task(task, now, "completed", "arrived")

    def update_opponents(self, items: List[dict], now: float) -> None:
        for item in items:
            try:
                oid = int(item.get("id", 0))
                self.opponents[oid] = {
                    "id": oid,
                    "x": float(item["x"]),
                    "y": float(item["y"]),
                    "flags": int(item.get("flags", 0)),
                    "ts": now,
                }
            except (KeyError, TypeError, ValueError):
                continue

    def expire_opponents(self, now: float, ttl_s: float = 1.5) -> None:
        for oid in [k for k, v in self.opponents.items()
                    if now - float(v.get("ts", 0.0)) > ttl_s]:
            self.opponents.pop(oid, None)

    def map_summary(self, now: Optional[float] = None) -> dict:
        if self.map is None:
            return {}
        out = self.map.summary(now)
        out["enemies"] = len(self.opponents)
        return out

    def save_map(self) -> bool:
        """Persist the map (e.g. after the one-time deployment setup)."""
        if self.map is None or not self.map_file:
            return False
        try:
            self.map.save(self.map_file)
            self._map_dirty = False
            return True
        except Exception as exc:
            log.warning("Failed to save map %s: %s", self.map_file, exc)
            return False

    def maybe_save_map(self) -> None:
        if self._map_dirty:
            self.save_map()

    def recon_summary(self, now: Optional[float] = None) -> List[dict]:
        out = []
        for task in self.recon_requests:
            item = dict(task)
            if now is not None:
                deadline = float(task.get("deadline",
                                          task.get("created", 0.0) +
                                          self._recon_timeout_s()))
                item["remaining_s"] = round(max(0.0, deadline - now), 2)
            out.append(item)
        return out

    def recon_stats(self) -> dict:
        completed = sum(1 for t in self.recon_history
                        if t.get("status") == "completed")
        expired = sum(1 for t in self.recon_history
                      if t.get("status") == "expired")
        return {
            "active": len(self.recon_requests),
            "pending": sum(1 for t in self.recon_requests
                           if t.get("assigned_drone_id") is None),
            "dispatched": sum(1 for t in self.recon_requests
                              if t.get("assigned_drone_id") is not None),
            "completed": completed,
            "expired": expired,
            "lost_drones": len(self.lost_drones),
            "history": [dict(t) for t in self.recon_history[-10:]],
        }

    # ------------------------------------------------------ mapping sortie
    def mapping_available_drones(self, now: Optional[float] = None) -> List[DroneState]:
        if now is None:
            now = time.monotonic()
        return [d for d in self.active_drones(now)
                if d.ip and d.drone_id not in self.lost_drones]

    def _plan_mapping_for_drone(self, d: DroneState, now: float) -> None:
        if self.map is None:
            d.mapping_waypoints = []
            d.mapping_wp_index = 0
            d.mapping_goal = None
            d.mapping_plan_time = now
            return
        pose = self.map.pose(d.drone_id)
        max_points = int(getattr(self.cfg, "map_mapping_waypoints", 6) or 6)
        waypoints = self.map.mapping_waypoints(
            pose[0], pose[1], max_points=max_points, now=now)
        d.mapping_waypoints = waypoints
        d.mapping_wp_index = 0
        d.mapping_goal = waypoints[0] if waypoints else None
        d.mapping_plan_time = now

    def assign_mapping(self, drone_ids: Optional[List[int]] = None,
                       now: Optional[float] = None) -> List[int]:
        """Assign the MAPPING role and generate navigation waypoints."""
        if now is None:
            now = time.monotonic()
        if drone_ids is None:
            targets = [d.drone_id for d in self.mapping_available_drones(now)
                       if not d.mapping_active]
        else:
            targets = [int(i) for i in drone_ids if int(i) in self.drones]
        assigned: List[int] = []
        for did in targets:
            d = self.drones[did]
            d.mapping_active = True
            d.mapping_done = False
            d.mapping_started = now
            if not d.target_found:
                d.role = "MAPPING"
            d.last_lease_time = 0.0
            self._plan_mapping_for_drone(d, now)
            assigned.append(did)
            goal = (f"({d.mapping_goal[0]:.1f}, {d.mapping_goal[1]:.1f})"
                    if d.mapping_goal else "нет")
            self._record_event(
                "mapping",
                f"MAPPING: борт {did} назначен, цель {goal}, "
                f"точек {len(d.mapping_waypoints)}")
            log.info("Mapping assigned to drone %d: %d waypoints, goal=%s",
                     did, len(d.mapping_waypoints), d.mapping_goal)
        return assigned

    def start_mapping(self, drone_ids: Optional[List[int]] = None,
                      now: Optional[float] = None) -> List[int]:
        return self.assign_mapping(drone_ids, now)

    def release_mapping(self, drone_ids: Optional[List[int]] = None,
                        now: Optional[float] = None,
                        reason: str = "released") -> List[int]:
        if now is None:
            now = time.monotonic()
        if drone_ids is None:
            ids = list(self.drones.keys())
        else:
            ids = [int(i) for i in drone_ids if int(i) in self.drones]
        released: List[int] = []
        for did in ids:
            d = self.drones[did]
            if not d.mapping_active:
                continue
            d.mapping_active = False
            d.mapping_done = True
            d.mapping_goal = None
            d.mapping_waypoints = []
            d.mapping_wp_index = 0
            d.mapping_plan_time = now
            if d.role == "MAPPING":
                d.role = self._idle_role(d)
            d.last_lease_time = 0.0
            released.append(did)
            self._record_event(
                "mapping", f"MAPPING: борт {did} снят с задачи ({reason})")
            log.info("Mapping released for drone %d (%s)", did, reason)
        return released

    def stop_mapping(self, drone_ids: Optional[List[int]] = None,
                     now: Optional[float] = None) -> List[int]:
        return self.release_mapping(drone_ids, now, "stopped")

    def update_mapping(self, now: Optional[float] = None) -> None:
        """Keep MAPPING roles/waypoints fresh and advance on arrival."""
        if now is None:
            now = time.monotonic()
        if bool(getattr(self.cfg, "mapping_mode", False)):
            if not any(d.mapping_active for d in self.drones.values()):
                available = [d.drone_id for d in self.mapping_available_drones(now)
                             if not d.mapping_active]
                if available:
                    self.assign_mapping(available, now)
        arrive = max(0.05, float(getattr(self.cfg, "map_mapping_arrive_m", 0.3)))
        for did, d in list(self.drones.items()):
            if not d.mapping_active:
                continue
            if d.last_packet_time:
                age = now - d.last_packet_time
                if age > self.cfg.drone_offline_timeout_s:
                    self.release_mapping([did], now, "link_lost")
                    continue
            if not d.target_found:
                d.role = "MAPPING"
            if not d.mapping_waypoints:
                self._plan_mapping_for_drone(d, now)
            if self.map is not None and d.mapping_waypoints:
                poses = self.map.poses()
                pose = poses.get(did)
                if pose is not None:
                    while d.mapping_wp_index < len(d.mapping_waypoints):
                        wx, wy = d.mapping_waypoints[d.mapping_wp_index]
                        if math.hypot(pose[0] - wx, pose[1] - wy) <= arrive:
                            d.mapping_wp_index += 1
                        else:
                            break
                    if d.mapping_wp_index >= len(d.mapping_waypoints):
                        self._plan_mapping_for_drone(d, now)
                    else:
                        d.mapping_goal = d.mapping_waypoints[d.mapping_wp_index]
            elif d.mapping_waypoints:
                d.mapping_goal = d.mapping_waypoints[
                    min(d.mapping_wp_index, len(d.mapping_waypoints) - 1)]

    def mapping_summary(self, now: Optional[float] = None) -> dict:
        if now is None:
            now = time.monotonic()
        assigned = [d.drone_id for d in self.drones.values() if d.mapping_active]
        map_info = self.map_summary(now) if self.map is not None else {}
        return {
            "enabled": bool(getattr(self.cfg, "mapping_mode", False)),
            "active": bool(assigned),
            "assigned_drones": assigned,
            "map_percent": map_info.get("map_percent", 0.0),
            "visible_percent": map_info.get("visible_percent", 0.0),
            "visible_cells": map_info.get("visible_cells", 0),
            "per_drone": {
                str(did): {
                    "goal": ([round(d.mapping_goal[0], 2),
                              round(d.mapping_goal[1], 2)]
                             if d.mapping_goal else None),
                    "waypoints": [[round(x, 2), round(y, 2)]
                                  for x, y in d.mapping_waypoints],
                    "wp_index": int(d.mapping_wp_index),
                }
                for did, d in sorted(self.drones.items()) if d.mapping_active
            },
        }

    def drone_ids(self) -> List[int]:
        return sorted(self.drones.keys())

    def get_drone(self, drone_id: int) -> Optional[DroneState]:
        return self.drones.get(drone_id)

    def set_selected_drone(self, drone_id: Optional[int]) -> None:
        if drone_id is not None and drone_id not in self.drones:
            return
        self.selected_drone_id = drone_id

    def select_by_index(self, index: int) -> Optional[int]:
        ids = self.drone_ids()
        if 0 <= index < len(ids):
            self.selected_drone_id = ids[index]
            return ids[index]
        return None

    def cycle_selected(self) -> Optional[int]:
        ids = self.drone_ids()
        if not ids:
            self.selected_drone_id = None
            return None
        if self.selected_drone_id not in ids:
            self.selected_drone_id = ids[0]
        else:
            idx = (ids.index(self.selected_drone_id) + 1) % len(ids)
            self.selected_drone_id = ids[idx]
        return self.selected_drone_id

    # ----------------------------------------------------- operator commands
    def _ids_for_scope(self, ids: Optional[List[int]]) -> List[int]:
        if ids is not None:
            return [i for i in ids if i in self.drones]
        if self.selected_drone_id is not None:
            return [self.selected_drone_id]
        return list(self.drones.keys())

    def arm(self, ids: Optional[List[int]] = None) -> None:
        for did in self._ids_for_scope(ids):
            d = self.drones[did]
            d.force_autonomous = False
            d.estop_hold = False
            d.estop_pulse_left = 0
            if d.phase != "ARMED":
                if d.phase in ("DISARMED", "LANDING"):
                    d.phase = "RELEASE"
                    d.phase_left = max(1, self.cfg.arm_release_cycles)
                else:
                    d.phase = "ARMING"
                    d.phase_left = max(1, self.cfg.arm_packet_cycles)
                self._reset_pids(d)
            log.info("ARM requested for drone %d", did)

    def arm_all(self) -> None:
        self.arm(ids=list(self.drones.keys()))

    def arm_selected_or_all(self) -> None:
        if self.selected_drone_id is not None:
            self.arm([self.selected_drone_id])
        else:
            self.arm_all()

    def disarm(self, ids: Optional[List[int]] = None) -> None:
        for did in self._ids_for_scope(ids):
            d = self.drones[did]
            d.phase = "DISARMED"
            d.force_autonomous = False
            d.estop_hold = False
            d.estop_pulse_left = 2
            d.phase_left = 0
            d.landing_throttle = 0.0
            self._reset_pids(d)
            log.info("DISARM requested for drone %d", did)

    def disarm_all(self) -> None:
        self.disarm(ids=list(self.drones.keys()))

    def toggle_selected_arm(self) -> None:
        did = self.selected_drone_id
        if did is None:
            if any(d.phase == "ARMED" for d in self.drones.values()):
                self.disarm_all()
            else:
                self.arm_all()
            return
        d = self.drones.get(did)
        if d is None:
            return
        if d.phase in ("ARMED", "ARMING", "RELEASE", "LANDING"):
            self.disarm([did])
        else:
            self.arm([did])

    def estop_all(self) -> None:
        self.estop_all_latch = True
        for did, d in self.drones.items():
            d.phase = "DISARMED"
            d.force_autonomous = False
            d.landing_throttle = 0.0
            d.estop_hold = True
            self._reset_pids(d)
            log.warning("ESTOP for drone %d", did)

    def land(self, ids: Optional[List[int]] = None) -> None:
        now = time.monotonic()
        for did in self._ids_for_scope(ids):
            d = self.drones[did]
            if d.phase == "ARMED":
                d.phase = "LANDING"
                d.landing_start = now
                d.landing_throttle = float(d.landing_throttle or self.cfg.hover_throttle)
                self._reset_pids(d)
                log.info("LAND requested for drone %d", did)
            elif d.phase in ("DISARMED", "RELEASE"):
                self.disarm([did])

    def land_all(self) -> None:
        self.land(ids=list(self.drones.keys()))

    def force_autonomous(self, ids: Optional[List[int]] = None) -> None:
        for did in self._ids_for_scope(ids):
            d = self.drones[did]
            d.force_autonomous = True
            d.estop_hold = False
            log.info("FORCE AUTONOMOUS for drone %d", did)

    def force_autonomous_all(self) -> None:
        self.force_autonomous(ids=list(self.drones.keys()))

    # ------------------------------------------------------------ PID helpers
    def _reset_pids(self, d: DroneState) -> None:
        for pid in d.pids.values():
            pid.reset()

    def _pid(self, d: DroneState, name: str, kp: float, ki: float, kd: float,
             limit: float) -> Pid:
        pid = d.pids.get(name)
        if pid is None:
            pid = Pid(kp, ki, kd, limit)
            d.pids[name] = pid
        return pid

    # ------------------------------------------------------------- control TX
    def _send(self, d: DroneState, packet) -> bool:
        if self.send_datagram is None or not d.ip:
            return False
        try:
            raw = packet.pack()
            raw += compute_auth_tag(self.cfg.auth_key, raw)
            self.send_datagram(d.ip, raw)
            return True
        except Exception as exc:
            log.debug("send to %s failed: %s", d.ip, exc)
            return False

    def battery_policy(self) -> int:
        policy = int(getattr(self.cfg, "battery_policy",
                             SWARM_BATTERY_POLICY_RETURN_TO_CHARGE))
        if policy not in (SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
                          SWARM_BATTERY_POLICY_LAST_PASS):
            return SWARM_BATTERY_POLICY_RETURN_TO_CHARGE
        return policy

    def set_battery_policy(self, policy: int) -> int:
        """Select low-battery policy: return-to-charge (default) or last pass."""
        try:
            value = int(policy)
        except (TypeError, ValueError) as exc:
            raise ValueError("battery policy must be 0 or 1") from exc
        if value not in (SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
                         SWARM_BATTERY_POLICY_LAST_PASS):
            raise ValueError("battery policy must be 0 or 1")
        self.cfg.battery_policy = value
        for d in self.drones.values():
            d.lease_epoch = (d.lease_epoch + 1) & 0xFFFF
            if d.lease_epoch == 0:
                d.lease_epoch = 1
            d.last_lease_time = 0.0
        log.info("Battery policy -> %s",
                 "LAST_PASS" if value == SWARM_BATTERY_POLICY_LAST_PASS
                 else "RETURN_TO_CHARGE")
        return value

    # ------------------------------------------------------------ dock nav
    def _send_dock_nav(self, d: DroneState, now: float) -> None:
        flags = SWARM_DOCK_NAV_FLAG_VALID | SWARM_DOCK_NAV_FLAG_COORDS_VALID
        if bool(getattr(self.cfg, "dock_beacon_enabled", False)):
            flags |= SWARM_DOCK_NAV_FLAG_BEACON_VALID
        if int(getattr(self.cfg, "dock_charge_current_ma", 0)) > 0:
            flags |= SWARM_DOCK_NAV_FLAG_CHARGING
        if bool(getattr(self.cfg, "dock_full", False)):
            flags |= SWARM_DOCK_NAV_FLAG_FULL
        pkt = DockNavPacket(
            drone_id=d.drone_id,
            flags=flags,
            dock_id=int(getattr(self.cfg, "dock_id", 1)) & 0xFF,
            seq=d.dock_seq,
            timestamp_ms=int(now * 1000.0) & 0xFFFFFFFF,
            x_cm=max(-32768, min(32767,
                                 int(getattr(self.cfg, "dock_x_cm", 0)))),
            y_cm=max(-32768, min(32767,
                                 int(getattr(self.cfg, "dock_y_cm", 0)))),
            z_cm=max(-32768, min(32767,
                                 int(getattr(self.cfg, "dock_z_cm", 0)))),
            beacon_bearing_cdeg=max(
                -32768, min(32767,
                            int(getattr(self.cfg, "dock_beacon_bearing_cdeg", 0)))),
            beacon_range_cm=max(
                0, min(65535,
                       int(getattr(self.cfg, "dock_beacon_range_cm",
                                   SWARM_DOCK_RANGE_UNKNOWN)))),
            beacon_rssi_dbm=0,
            pad_radius_cm=max(
                0, min(65535,
                       int(getattr(self.cfg, "dock_pad_radius_cm", 35)))),
            charge_voltage_mv=max(
                0, min(65535,
                       int(getattr(self.cfg, "dock_charge_voltage_mv", 0)))),
            charge_current_ma=max(
                0, min(65535,
                       int(getattr(self.cfg, "dock_charge_current_ma", 0)))),
        )
        d.dock_seq = (d.dock_seq + 1) & 0xFFFF
        d.last_dock_nav_time = now
        self._send(d, pkt)

    # ------------------------------------------------------- mission lease
    def _send_mission_lease(self, d: DroneState, now: float) -> None:
        ids = sorted(self.drones.keys())
        backup = d.drone_id
        if d.drone_id in ids and len(ids) > 1:
            backup = ids[(ids.index(d.drone_id) + 1) % len(ids)]
        layer = (int(getattr(self.cfg, "altitude_layer_base_mm", 350)) +
                 (d.drone_id % 3) * int(getattr(self.cfg, "altitude_layer_step_mm", 150)))
        policy = self.battery_policy()
        if d.recon_task_id is not None:
            task_type = SWARM_LEASE_TASK_RECON
            lease_flags = SWARM_LEASE_FLAG_ACTIVE
        elif d.mapping_active:
            task_type = SWARM_LEASE_TASK_PATROL
            lease_flags = SWARM_LEASE_FLAG_ACTIVE
        else:
            task_type = SWARM_LEASE_TASK_ATTACK
            lease_flags = SWARM_LEASE_FLAG_ATTACK_ONLY | SWARM_LEASE_FLAG_ACTIVE
        if bool(getattr(self.cfg, "cqb_enabled", False)):
            lease_flags |= SWARM_LEASE_FLAG_CQB
        pkt = MissionLeasePacket(
            drone_id=d.drone_id,
            task_type=task_type,
            sector_id=d.drone_id,
            backup_sector_id=backup,
            flags=lease_flags,
            epoch=d.lease_epoch,
            seq=d.lease_seq,
            altitude_layer_mm=max(0, min(65535, layer)),
            lease_ttl_s=max(0, int(getattr(self.cfg, "mission_lease_ttl_s", 0))),
            time_slot_period_s=0,
            issued_at_ms=int(now * 1000.0) & 0xFFFFFFFF,
            mission_id=max(0, int(getattr(self.cfg, "mission_id", 1))) & 0xFFFFFFFF,
            time_slot=d.drone_id & 0xFF,
            battery_policy=policy,
        )
        d.lease_seq = (d.lease_seq + 1) & 0xFFFF
        d.last_lease_time = now
        d.last_lease_policy = policy
        d.lease_altitude_mm = layer
        self._send(d, pkt)

    # ------------------------------------------------------- radar intercept
    def _radar_contact_active(self, d: DroneState, now: float) -> bool:
        c = d.radar_intercept
        if c is None:
            return False
        last_seen = float(getattr(c, "last_seen", 0.0))
        ttl = float(getattr(self.cfg, "radar_track_ttl_s", 2.0))
        return last_seen > 0.0 and (now - last_seen) <= ttl

    def apply_radar_assignments(self, assignments: Dict[int, object],
                                now: float) -> None:
        """Store/clear radar contacts assigned to interceptors."""
        if not bool(getattr(self.cfg, "radar_intercept_enabled", True)):
            for d in self.drones.values():
                d.radar_intercept = None
            return
        for did, d in self.drones.items():
            d.radar_intercept = assignments.get(int(did))

    def clear_radar_intercepts(self) -> None:
        for d in self.drones.values():
            d.radar_intercept = None

    def _send_radar_intercept(self, d: DroneState, now: float) -> None:
        c = d.radar_intercept
        if c is None:
            return
        flags = SWARM_RADAR_INTERCEPT_FLAG_VALID | SWARM_RADAR_INTERCEPT_FLAG_ENGAGE
        if bool(getattr(c, "is_uav", False)):
            flags |= SWARM_RADAR_INTERCEPT_FLAG_UAV
        if bool(getattr(c, "is_human", False)):
            flags |= SWARM_RADAR_INTERCEPT_FLAG_HUMAN
        x_cm = int(round(float(getattr(c, "x_m", 0.0)) * 100.0))
        y_cm = int(round(float(getattr(c, "y_m", 0.0)) * 100.0))
        z_cm = int(round(float(getattr(c, "z_m", 0.0)) * 100.0))
        vx_cm = int(round(float(getattr(c, "velocity_mps", 0.0)) * 100.0))
        pkt = RadarInterceptPacket(
            drone_id=d.drone_id,
            node_id=int(getattr(c, "node_id", 0)),
            target_id=int(getattr(c, "target_id", 0)) & 0xFF,
            flags=flags,
            target_class=int(getattr(c, "target_class", 0)),
            seq=d.radar_intercept_seq,
            timestamp_ms=int(now * 1000.0) & 0xFFFFFFFF,
            x_cm=max(-32768, min(32767, x_cm)),
            y_cm=max(-32768, min(32767, y_cm)),
            z_cm=max(-32768, min(32767, z_cm)),
            vx_cms=max(-32768, min(32767, vx_cm)),
            vy_cms=0,
            range_cm=max(0, min(65535, int(round(
                float(getattr(c, "range_m", 0.0)) * 100.0)))),
            confidence=max(0, min(100, int(round(
                float(getattr(c, "confidence", 0.0)) * 100.0)))),
        )
        d.radar_intercept_seq = (d.radar_intercept_seq + 1) & 0xFFFF
        d.last_radar_intercept_time = now
        self._send(d, pkt)

    def reset_cam_estop(self, ids: Optional[List[int]] = None) -> List[int]:
        """Pulse CAM red-button E-STOP reset bit for one or all drones."""
        targets = self._ids_for_scope(ids)
        for did in targets:
            self.drones[did].cam_estop_reset_pending = True
        log.info("CAM E-STOP reset requested for %s", targets)
        return targets

    def _send_control(self, d: DroneState, now: float, flags: int,
                      roll: float, pitch: float, yaw_rate: float,
                      throttle: float) -> None:
        if self._radar_contact_active(d, now):
            flags |= CTRL_FLAG_RADAR_INTERCEPT
        reserved = self.battery_policy() & SWARM_BATTERY_POLICY_MASK
        if d.cam_estop_reset_pending:
            reserved |= SWARM_CTRL_RESERVED_CAM_ESTOP_RESET
            d.cam_estop_reset_pending = False
        pkt = ControlPacket(
            drone_id=d.drone_id,
            flags=flags & 0xFF,
            reserved=reserved,
            seq=d.control_seq,
            timestamp_ms=int(now * 1000.0) & 0xFFFFFFFF,
            roll=int(_clamp(round(roll), -32768, 32767)),
            pitch=int(_clamp(round(pitch), -32768, 32767)),
            yaw_rate=int(_clamp(round(yaw_rate), -32768, 32767)),
            throttle=int(_clamp(round(throttle), 0, 1000)),
        )
        d.control_seq = (d.control_seq + 1) & 0xFFFF
        d.last_control_time = now
        self._send(d, pkt)

    def _altitude_target_mm(self, d: DroneState) -> float:
        if d.drone_id == self.active_tracker_id and d.target_found:
            return float(self.cfg.altitude_target_mm)
        layer = self.cfg.altitude_layer_base_mm + \
                (d.drone_id % 3) * self.cfg.altitude_layer_step_mm
        return float(layer)

    def _compute_altitude_throttle(self, d: DroneState, dt: float,
                                   target_alt_mm: float) -> float:
        down = d.dist_mm[SWARM_TOF_DOWN] if len(d.dist_mm) > SWARM_TOF_DOWN else SWARM_TOF_NONE
        if down == SWARM_TOF_NONE or down <= 0:
            return float(self.cfg.hover_throttle)
        measured = float(down)
        pid = self._pid(d, "alt", self.cfg.alt_kp, self.cfg.alt_ki,
                        self.cfg.alt_kd, 300.0)
        correction = pid.update(target_alt_mm, measured, dt)
        throttle = self.cfg.hover_throttle + correction
        if down < self.cfg.tof_floor_min_mm:
            throttle = max(throttle, self.cfg.hover_throttle + 150.0)
        return _clamp(throttle, max(0.0, float(self.cfg.throttle_min)),
                      float(self.cfg.throttle_max))

    def _apply_tof_safety(self, d: DroneState, roll_deg: float, pitch_deg: float,
                          throttle: float) -> Tuple[float, float, float]:
        """Keep the target command away from measured walls/floor."""
        if len(d.dist_mm) < 5:
            return roll_deg, pitch_deg, throttle
        down, front, left, right, rear = d.dist_mm[:5]
        warn = self.cfg.tof_side_warn_mm
        hard = self.cfg.tof_side_hard_mm

        if front != SWARM_TOF_NONE:
            if front < self.cfg.tof_front_stop_mm:
                pitch_deg = max(pitch_deg, 0.0)
            elif front < warn:
                pitch_deg = max(pitch_deg, 0.0)
            if front < hard:
                pitch_deg = max(pitch_deg, 8.0)
        if rear != SWARM_TOF_NONE:
            if rear < self.cfg.tof_rear_stop_mm:
                pitch_deg = min(pitch_deg, 0.0)
            if rear < hard:
                pitch_deg = min(pitch_deg, -6.0)
        if left != SWARM_TOF_NONE:
            if left < warn:
                roll_deg = max(roll_deg, 4.0)
            if left < hard:
                roll_deg = max(roll_deg, 10.0)
        if right != SWARM_TOF_NONE:
            if right < warn:
                roll_deg = min(roll_deg, -4.0)
            if right < hard:
                roll_deg = min(roll_deg, -10.0)
        if down != SWARM_TOF_NONE and down < self.cfg.tof_floor_min_mm:
            throttle = max(throttle, float(self.cfg.hover_throttle) + 100.0)
        return (_clamp(roll_deg, -self.cfg.max_roll_deg, self.cfg.max_roll_deg),
                _clamp(pitch_deg, -self.cfg.max_pitch_deg, self.cfg.max_pitch_deg),
                _clamp(throttle, float(self.cfg.throttle_min),
                       float(self.cfg.throttle_max)))

    def _compute_guidance(self, d: DroneState, now: float, dt: float) -> Tuple[float, float, float, float]:
        """Return (roll_field, pitch_field, yaw_rate_field, throttle).

        The fields depend on ``control_angle_mode``: centidegrees/rate or
        0.1 deg/s rate values. The outer loop maps image error to desired
        attitude; the inner loop maps attitude error to body rates.
        """
        tracking = (d.drone_id == self.active_tracker_id and d.target_found and
                    (now - d.detection_time) <= 0.75)
        err_x = 0.0
        err_y = 0.0
        det_distance = 0
        if tracking:
            det = d.detection
            err_x = det.err_x
            err_y = det.err_y
            det_distance = det.distance_mm

        outer_roll = self._pid(d, "outer_roll", self.cfg.outer_roll_kp,
                               self.cfg.outer_roll_ki, self.cfg.outer_roll_kd,
                               self.cfg.max_roll_deg)
        outer_pitch = self._pid(d, "outer_pitch", self.cfg.outer_pitch_kp,
                                self.cfg.outer_pitch_ki, self.cfg.outer_pitch_kd,
                                self.cfg.max_pitch_deg)
        outer_yaw = self._pid(d, "outer_yaw", self.cfg.outer_yaw_kp,
                              self.cfg.outer_yaw_ki, self.cfg.outer_yaw_kd,
                              self.cfg.max_yaw_rate_dps)

        # Target right (err_x > 0) -> roll right (+), and yaw right (+).
        desired_roll_deg = outer_roll.update(0.0, -err_x, dt) if tracking else 0.0
        # Target below (err_y > 0) -> nose down (negative pitch).
        desired_pitch_deg = outer_pitch.update(0.0, err_y, dt) if tracking else 0.0
        yaw_rate_dps = outer_yaw.update(0.0, -err_x, dt) if tracking else 0.0

        if tracking and det_distance > 0:
            dist_err_m = (float(det_distance) - float(self.cfg.distance_target_mm)) / 1000.0
            approach = -self.cfg.distance_approach_kp * dist_err_m
            desired_pitch_deg = _clamp(desired_pitch_deg + approach,
                                       -self.cfg.max_pitch_deg,
                                       self.cfg.max_pitch_deg)

        # Non-tracking drones hold their own altitude layer and stay safe.
        target_alt = self._altitude_target_mm(d)
        throttle = self._compute_altitude_throttle(d, dt, target_alt)
        desired_roll_deg, desired_pitch_deg, throttle = self._apply_tof_safety(
            d, desired_roll_deg, desired_pitch_deg, throttle)

        if not tracking and d.drone_id != self.active_tracker_id:
            # Gentle search/sector rotation only when not tracking; never while
            # a target is actively tracked by another drone.
            if self.active_tracker_id is not None:
                yaw_rate_dps = 0.0

        yaw_rate_dps = _clamp(yaw_rate_dps, -self.cfg.max_yaw_rate_dps,
                              self.cfg.max_yaw_rate_dps)

        if self.cfg.control_angle_mode:
            roll_field = desired_roll_deg * 100.0
            pitch_field = desired_pitch_deg * 100.0
            yaw_field = yaw_rate_dps * 10.0
        else:
            inner_roll = self._pid(d, "inner_roll", self.cfg.inner_roll_kp,
                                   self.cfg.inner_roll_ki, self.cfg.inner_roll_kd,
                                   self.cfg.max_rate_dps)
            inner_pitch = self._pid(d, "inner_pitch", self.cfg.inner_pitch_kp,
                                    self.cfg.inner_pitch_ki, self.cfg.inner_pitch_kd,
                                    self.cfg.max_rate_dps)
            roll_rate_dps = inner_roll.update(desired_roll_deg, d.roll_deg, dt)
            pitch_rate_dps = inner_pitch.update(desired_pitch_deg, d.pitch_deg, dt)
            roll_field = _clamp(roll_rate_dps, -self.cfg.max_rate_dps,
                                self.cfg.max_rate_dps) * 10.0
            pitch_field = _clamp(pitch_rate_dps, -self.cfg.max_rate_dps,
                                 self.cfg.max_rate_dps) * 10.0
            yaw_field = yaw_rate_dps * 10.0
        return roll_field, pitch_field, yaw_field, throttle

    def _send_cam_config(self, d: DroneState, now: float) -> None:
        tracking = (d.drone_id == self.active_tracker_id and d.target_found and
                    not d.force_autonomous)
        cfg = self.cfg.build_cam_config(d.drone_id, tracking)
        if self.video_fps_override is not None:
            cfg.target_fps = max(1, min(60, int(self.video_fps_override)))
        cfg.seq = d.cam_config_seq
        cfg.timestamp_ms = int(now * 1000.0) & 0xFFFFFFFF
        d.cam_config_seq = (d.cam_config_seq + 1) & 0xFFFF
        d.last_cam_config_time = now
        d.last_cam_config_sig = int(tracking)
        self._send(d, cfg)

    def _send_mission_target(self, d: DroneState, now: float) -> None:
        pkt = self.cfg.build_mission_target(d.drone_id)
        if d.mapping_active:
            pkt.flags |= TARGET_CFG_FLAG_MAPPING
        alert = self.shared_contact_active(now)
        if alert:
            # Keeps the CAM weapon alarm alive in phases that send no control.
            pkt.flags |= TARGET_CFG_FLAG_TARGET_ALERT
        pkt.seq = d.mission_seq
        pkt.timestamp_ms = int(now * 1000.0) & 0xFFFFFFFF
        d.mission_seq = (d.mission_seq + 1) & 0xFFFF
        d.last_mission_time = now
        d.last_mission_alert = int(alert)
        self._send(d, pkt)

    def tick(self, now: Optional[float] = None) -> None:
        if now is None:
            now = time.monotonic()
        dt = now - self._last_tick
        if dt <= 0.0:
            dt = 1.0 / max(1.0, self.cfg.control_hz)
        if dt > 0.2:
            dt = 0.2
        self._last_tick = now

        for d in list(self.drones.values()):
            if not d.ip:
                continue
            if d.packets_age(now) > self.cfg.drone_offline_timeout_s:
                continue

            # Dock guidance/beacon (CAM forwards to FC UART 0x0F).
            if bool(getattr(self.cfg, "dock_nav_enabled", True)):
                period = float(getattr(self.cfg, "dock_nav_period_s", 0.5))
                if (d.last_dock_nav_time == 0.0 or
                        (now - d.last_dock_nav_time) >= period):
                    self._send_dock_nav(d, now)

            # Mission Lease refresh (epoch/sector/altitude/TTL/policy).
            if bool(getattr(self.cfg, "mission_lease_enabled", True)):
                policy_now = self.battery_policy()
                period = float(getattr(self.cfg, "mission_lease_period_s", 2.0))
                if (d.last_lease_time == 0.0 or
                        (now - d.last_lease_time) >= period or
                        d.last_lease_policy != policy_now):
                    self._send_mission_lease(d, now)

            # Radar intercept orders go out independently of the manual
            # control phases; stale contacts are dropped after the TTL.
            if d.radar_intercept is not None:
                if self._radar_contact_active(d, now):
                    period = float(getattr(self.cfg, "radar_intercept_period_s", 0.2))
                    if (d.last_radar_intercept_time == 0.0 or
                            (now - d.last_radar_intercept_time) >= period):
                        self._send_radar_intercept(d, now)
                else:
                    d.radar_intercept = None

            # Sync the autonomous mission target and camera traffic policy.
            alert_sig = int(self.shared_contact_active(now))
            if (d.last_mission_time == 0.0 or
                    (now - d.last_mission_time) >= self.cfg.mission_sync_period_s or
                    d.last_mission_alert != alert_sig):
                self._send_mission_target(d, now)
            tracking_sig = int(d.drone_id == self.active_tracker_id and d.target_found
                               and not d.force_autonomous)
            if (d.last_cam_config_time == 0.0 or
                    (now - d.last_cam_config_time) >= self.cfg.cam_config_period_s or
                    d.last_cam_config_sig != tracking_sig):
                self._send_cam_config(d, now)

            if d.force_autonomous:
                # Stopping ControlPacket lets FC fall into AUTONOMOUS_SWARM
                # after its 200 ms server-link timeout.
                continue

            if d.estop_hold:
                self._send_control(d, now, CTRL_FLAG_ESTOP, 0, 0, 0, 0)
                continue

            # Shared vision: every drone knows the swarm sees a target.  The
            # flag rides on every phase so the CAM can blink its weapon alarm
            # LED even while the unit sits disarmed on the bench.
            alert_flag = CTRL_FLAG_TARGET_FOUND if self.shared_contact_active(now) else 0

            if d.phase in ("DISARMED", "RELEASE"):
                flags = alert_flag
                if d.estop_pulse_left > 0:
                    flags |= CTRL_FLAG_ESTOP
                    d.estop_pulse_left -= 1
                self._send_control(d, now, flags, 0, 0, 0, 0)
                if d.phase == "RELEASE":
                    d.phase_left -= 1
                    if d.phase_left <= 0:
                        d.phase = "ARMING"
                        d.phase_left = max(1, self.cfg.arm_packet_cycles)
                continue

            if d.phase == "ARMING":
                # FC requires >=10 ARM packets with throttle < 50.
                self._send_control(d, now, CTRL_FLAG_ARM | alert_flag, 0, 0, 0,
                                   float(self.cfg.arm_throttle_limit))
                d.phase_left -= 1
                if d.phase_left <= 0:
                    d.phase = "ARMED"
                    self._reset_pids(d)
                    log.info("Drone %d ARMED", d.drone_id)
                continue

            if d.phase == "LANDING":
                down = d.dist_mm[SWARM_TOF_DOWN] if len(d.dist_mm) > 0 else SWARM_TOF_NONE
                if d.landing_throttle <= 0.0:
                    d.landing_throttle = float(self.cfg.hover_throttle)
                d.landing_throttle -= 180.0 * dt
                if (down != SWARM_TOF_NONE and 0 < down < 80) or \
                        (now - d.landing_start) > 3.5:
                    d.phase = "DISARMED"
                    d.estop_pulse_left = 2
                    d.landing_throttle = 0.0
                    self._send_control(d, now, CTRL_FLAG_ESTOP, 0, 0, 0, 0)
                    log.info("Drone %d LANDED / DISARMED", d.drone_id)
                    continue
                throttle = max(0.0, d.landing_throttle)
                flags = CTRL_FLAG_ARM | CTRL_FLAG_ALT_HOLD | alert_flag
                self._send_control(d, now, flags, 0, 0, 0, throttle)
                continue

            if d.phase == "ARMED":
                roll_f, pitch_f, yaw_f, throttle = self._compute_guidance(d, now, dt)
                flags = CTRL_FLAG_ARM | CTRL_FLAG_ALT_HOLD | alert_flag
                if self.cfg.control_angle_mode:
                    flags |= CTRL_FLAG_ANGLE_MODE
                self._send_control(d, now, flags, roll_f, pitch_f, yaw_f, throttle)

    def status_summary(self, now: Optional[float] = None) -> Dict[int, Dict[str, object]]:
        if now is None:
            now = time.monotonic()
        out: Dict[int, Dict[str, object]] = {}
        for did, d in self.drones.items():
            out[did] = {
                "ip": d.ip,
                "status": d.status_label(),
                "phase": d.phase,
                "role": d.role,
                "battery_mv": d.battery_mv,
                "battery_policy": self.battery_policy(),
                "fps": round(d.fresh_video_fps(now), 1),
                "link_age_ms": int(max(0.0, (now - d.last_packet_time) * 1000.0))
                if d.last_packet_time else 999999,
                "tracking": did == self.active_tracker_id,
                "selected": did == self.selected_drone_id,
                "tof_mm": tuple(d.dist_mm),
                "target_found": d.target_found,
                "assessment_state": assess_state_name(d.assessment_state),
                "assessment_code": int(d.assessment_state),
                "assessment_confidence": int(d.assessment_confidence),
                "assessment_fresh": self._assessment_active(d, now),
                "assessment_non_threat": self._assessment_non_threat(d, now),
                "assessment_age_ms": (
                    int(max(0.0, now - d.assessment_time) * 1000.0)
                    if d.assessment_time else None),
                "contact_assessment": self.contact_assessment_label(now),
                "shared_contact_source": (
                    self.shared_contact_active(now) and
                    self.shared_contact_source == did),
                "link_lost": did in self.lost_drones,
                "recon": ({
                    "task_id": int(d.recon_task_id),
                    "target": [round(d.recon_target[0], 2),
                               round(d.recon_target[1], 2)],
                    "assigned_at": d.recon_assigned_at,
                    "timeout_s": self._recon_timeout_s(),
                    "remaining_s": round(max(
                        0.0, d.recon_assigned_at + self._recon_timeout_s() - now), 2),
                } if d.recon_task_id is not None and d.recon_target else None),
                "mapping": ({
                    "active": True,
                    "goal": ([round(d.mapping_goal[0], 2),
                              round(d.mapping_goal[1], 2)]
                             if d.mapping_goal else None),
                    "waypoints": [[round(x, 2), round(y, 2)]
                                  for x, y in d.mapping_waypoints],
                    "wp_index": int(d.mapping_wp_index),
                    "started": d.mapping_started,
                } if d.mapping_active else None),
                "radar_intercept": (
                    {
                        "node_id": int(getattr(d.radar_intercept, "node_id", 0)),
                        "target_id": int(getattr(d.radar_intercept, "target_id", 0)),
                        "range_m": round(float(getattr(d.radar_intercept, "range_m", 0.0)), 2),
                        "posts_used": int(getattr(d.radar_intercept, "posts_used", 1)),
                    } if self._radar_contact_active(d, now) else None),
                "lease_epoch": int(d.lease_epoch),
                "lease_altitude_mm": int(d.lease_altitude_mm),
                "lease_battery_policy": int(d.last_lease_policy),
            }
        return out
