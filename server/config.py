"""Server swarm configuration and shared protocol access.

Importing this module inserts ``../shared`` into ``sys.path`` so that every
other module can simply ``from protocol import ...``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import sys

_SHARED_DIR = Path(__file__).resolve().parent.parent / "shared"
if str(_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_DIR))

from protocol import (
    CamConfigPacket,
    DEFAULT_AUTH_KEY,
    MissionTargetPacket,
    SWARM_DRONE_ID_BROADCAST,
    SWARM_UDP_PORT_CTRL,
    SWARM_UDP_PORT_CSI,
    SWARM_UDP_PORT_RADAR,
    SWARM_UDP_PORT_TELEM,
    SWARM_UDP_PORT_VIDEO,
    SWARM_TOF_NONE,
    SWARM_VERSION,
    CAM_FRAME_SIZE_VGA,
    CAM_FRAME_SIZE_QVGA,
    TARGET_TYPE_HSV_COLOR,
    TARGET_TYPE_ARUCO,
    TARGET_TYPE_CNN_FLAG,
    TARGET_TYPE_WEAPON_SHAPE,
    TARGET_TYPE_DRONE_CHARGE,
    SWARM_BATTERY_POLICY_LAST_PASS,
    SWARM_BATTERY_POLICY_MASK,
    SWARM_BATTERY_POLICY_RETURN_TO_CHARGE,
    TARGET_CFG_FLAG_ENABLED,
    TARGET_CFG_FLAG_MAPPING,
)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_bytes(name: str, default: bytes) -> bytes:
    value = os.environ.get(name)
    return value.encode() if value else default


def _env_list(name: str) -> tuple:
    raw = os.environ.get(name, "")
    return tuple(item.strip() for item in raw.split(",") if item.strip())


_TARGET_TYPE_ALIASES = {
    "hsv": TARGET_TYPE_HSV_COLOR,
    "color": TARGET_TYPE_HSV_COLOR,
    "cnn": TARGET_TYPE_CNN_FLAG,
    "cnn_flag": TARGET_TYPE_CNN_FLAG,
    "white_flag": TARGET_TYPE_CNN_FLAG,
    "weapon": TARGET_TYPE_WEAPON_SHAPE,
    "weapon_shape": TARGET_TYPE_WEAPON_SHAPE,
    "shape": TARGET_TYPE_WEAPON_SHAPE,
    "silhouette": TARGET_TYPE_WEAPON_SHAPE,
    "charge": TARGET_TYPE_DRONE_CHARGE,
    "drone": TARGET_TYPE_DRONE_CHARGE,
    "drone_charge": TARGET_TYPE_DRONE_CHARGE,
}
_TARGET_TYPE = _TARGET_TYPE_ALIASES.get(
    os.environ.get("SWARM_TARGET_TYPE", "hsv").strip().lower(),
    TARGET_TYPE_HSV_COLOR)
_CNN_FLAG_TARGET = _TARGET_TYPE == TARGET_TYPE_CNN_FLAG


@dataclass
class Config:
    # ------------------------------------------------------------------ network
    # Secure default: listen on loopback only. Set SWARM_HOST=0.0.0.0 (or the
    # specific LAN interface address) for real hardware deployments.
    host: str = os.environ.get("SWARM_HOST", "127.0.0.1")
    video_port: int = _env_int("SWARM_VIDEO_PORT", SWARM_UDP_PORT_VIDEO)       # 5600
    telemetry_port: int = _env_int("SWARM_TELEM_PORT", SWARM_UDP_PORT_TELEM)  # 5601
    control_port: int = _env_int("SWARM_CTRL_PORT", SWARM_UDP_PORT_CTRL)      # 5602
    csi_port: int = _env_int("SWARM_CSI_PORT", SWARM_UDP_PORT_CSI)            # 5603
    radar_port: int = _env_int("SWARM_RADAR_PORT", SWARM_UDP_PORT_RADAR)      # 5604
    socket_rcvbuf: int = _env_int("SWARM_RCVBUF", 4 * 1024 * 1024)
    # Optional comma-separated allowlist of drone source IPs. When set, UDP
    # telemetry/video from any other address is dropped.
    allowed_drone_ips: tuple = _env_list("SWARM_ALLOWED_DRONE_IPS")
    # Shared HMAC-SHA256 key appended to all server->drone control packets.
    auth_key: bytes = _env_bytes("SWARM_AUTH_KEY", DEFAULT_AUTH_KEY)

    # ------------------------------------------------------------ frame assembler
    frame_timeout_s: float = _env_float("SWARM_FRAME_TIMEOUT", 0.25)
    max_pending_frames: int = _env_int("SWARM_MAX_PENDING_FRAMES", 64)
    max_frame_bytes: int = _env_int("SWARM_MAX_FRAME_BYTES", 512 * 1024)

    # ------------------------------------------------------------------- vision
    # "classic" (HSV/ArUco OpenCV) or "yolo" (ultralytics YOLOv8n/YOLO11n)
    vision_mode: str = os.environ.get("SWARM_VISION_MODE", "classic").lower()
    classic_mode: str = os.environ.get("SWARM_CLASSIC_MODE", "hsv").lower()

    # YOLO settings
    yolo_model: str = os.environ.get("SWARM_YOLO_MODEL", "yolov8n.pt")
    yolo_device: str = os.environ.get("SWARM_YOLO_DEVICE", "auto")  # auto/cpu/cuda:0
    yolo_conf: float = _env_float("SWARM_YOLO_CONF", 0.35)
    yolo_imgsz: int = _env_int("SWARM_YOLO_IMGSZ", 640)
    # Names or class ids; empty list means any class.
    yolo_classes: tuple = ()

    # Target parameters sent to drones in MissionTargetPacket and used by
    # classic vision. HSV hue is OpenCV 0..179, S/V are 0..255.
    # SWARM_TARGET_TYPE=cnn_flag selects the on-board ESP32-CAM CNN detector;
    # its default HSV window is the achromatic white mask.
    target_type: int = _TARGET_TYPE
    h_min: int = _env_int("SWARM_TARGET_H_MIN", 0)
    h_max: int = _env_int("SWARM_TARGET_H_MAX", 179 if _CNN_FLAG_TARGET else 15)
    s_min: int = _env_int("SWARM_TARGET_S_MIN", 0 if _CNN_FLAG_TARGET else 120)
    s_max: int = _env_int("SWARM_TARGET_S_MAX", 35 if _CNN_FLAG_TARGET else 255)
    v_min: int = _env_int("SWARM_TARGET_V_MIN", 150 if _CNN_FLAG_TARGET else 80)
    v_max: int = _env_int("SWARM_TARGET_V_MAX", 255)
    target_min_area_px: int = _env_int("SWARM_TARGET_MIN_AREA", 80)
    target_max_area_px: int = _env_int("SWARM_TARGET_MAX_AREA", 30720)
    target_width_mm: int = _env_int("SWARM_TARGET_WIDTH_MM", 100)
    target_height_mm: int = _env_int("SWARM_TARGET_HEIGHT_MM", 100)
    target_min_confidence: int = _env_int("SWARM_TARGET_MIN_CONF", 35)
    # Low-battery policy: default return-to-charge, operator may select last pass.
    battery_policy: int = _env_int("SWARM_BATTERY_POLICY",
                                   SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)
    # Enable CQB tactic flag in MissionLeasePacket (FC CQB nav module).
    cqb_enabled: bool = os.environ.get("SWARM_CQB", "0") == "1"
    # Dock/charging pad guidance broadcast to CAM -> FC (DockNavPacket).
    dock_nav_enabled: bool = os.environ.get("SWARM_DOCK_NAV", "1") != "0"
    dock_id: int = _env_int("SWARM_DOCK_ID", 1)
    dock_x_cm: int = _env_int("SWARM_DOCK_X_CM", 0)
    dock_y_cm: int = _env_int("SWARM_DOCK_Y_CM", 0)
    dock_z_cm: int = _env_int("SWARM_DOCK_Z_CM", 0)
    dock_pad_radius_cm: int = _env_int("SWARM_DOCK_RADIUS_CM", 35)
    dock_nav_period_s: float = _env_float("SWARM_DOCK_NAV_PERIOD_S", 0.5)
    dock_beacon_enabled: bool = os.environ.get("SWARM_DOCK_BEACON", "0") == "1"
    dock_beacon_bearing_cdeg: int = _env_int("SWARM_DOCK_BEARING_CDEG", 0)
    dock_beacon_range_cm: int = _env_int("SWARM_DOCK_RANGE_CM", 0xFFFF)
    dock_charge_voltage_mv: int = _env_int("SWARM_DOCK_VOLTAGE_MV", 0)
    dock_charge_current_ma: int = _env_int("SWARM_DOCK_CURRENT_MA", 0)
    dock_full: bool = os.environ.get("SWARM_DOCK_FULL", "0") == "1"
    # Colour-invariant weapon-silhouette CNN (SWARM_TARGET_TYPE=weapon).
    weapon_model_path: str = os.environ.get(
        "SWARM_WEAPON_MODEL",
        str(_SHARED_DIR.parent / "sim" / "models" / "weapon_cnn.npz"))
    # Colour-invariant drone-with-charge CNN (SWARM_TARGET_TYPE=drone_charge).
    charge_model_path: str = os.environ.get(
        "SWARM_CHARGE_MODEL",
        str(_SHARED_DIR.parent / "sim" / "models" / "charge_cnn.npz"))
    weapon_feedback_dir: str = os.environ.get(
        "SWARM_WEAPON_FEEDBACK_DIR",
        str(_SHARED_DIR.parent / "sim" / "models" / "weapon_feedback"))

    # Approximate camera focal length in pixels for distance estimate.
    camera_focal_px: float = _env_float("SWARM_CAMERA_FOCAL_PX", 500.0)

    # ArUco settings for classic_mode="aruco"
    aruco_dictionary: str = os.environ.get("SWARM_ARUCO_DICT", "DICT_4X4_50")
    aruco_marker_id: int = _env_int("SWARM_ARUCO_MARKER_ID", -1)  # -1 = any

    # ----------------------------------------------------------- coordinator
    control_hz: float = _env_float("SWARM_CONTROL_HZ", 30.0)
    arm_packet_cycles: int = _env_int("SWARM_ARM_CYCLES", 18)
    arm_release_cycles: int = _env_int("SWARM_ARM_RELEASE_CYCLES", 12)
    arm_throttle_limit: int = 0

    hover_throttle: int = _env_int("SWARM_HOVER_THROTTLE", 500)
    altitude_target_mm: int = _env_int("SWARM_ALTITUDE_TARGET_MM", 450)
    altitude_layer_base_mm: int = _env_int("SWARM_ALT_LAYER_BASE_MM", 350)
    altitude_layer_step_mm: int = _env_int("SWARM_ALT_LAYER_STEP_MM", 150)
    altitude_min_mm: int = 100
    altitude_max_mm: int = 1500
    throttle_min: int = 0
    throttle_max: int = 1000

    # Cascaded PID: outer image error -> desired attitude/rate, inner attitude
    # error -> rate command sent to FC in RATE mode.
    control_angle_mode: bool = os.environ.get("SWARM_CONTROL_ANGLE_MODE", "0") == "1"
    outer_roll_kp: float = _env_float("SWARM_OUTER_ROLL_KP", 22.0)
    outer_roll_ki: float = 0.0
    outer_roll_kd: float = 0.0
    outer_pitch_kp: float = _env_float("SWARM_OUTER_PITCH_KP", 22.0)
    outer_pitch_ki: float = 0.0
    outer_pitch_kd: float = 0.0
    outer_yaw_kp: float = _env_float("SWARM_OUTER_YAW_KP", 140.0)
    outer_yaw_ki: float = 0.0
    outer_yaw_kd: float = _env_float("SWARM_OUTER_YAW_KD", 15.0)
    inner_roll_kp: float = _env_float("SWARM_INNER_ROLL_KP", 4.0)
    inner_roll_ki: float = 0.15
    inner_roll_kd: float = 0.0
    inner_pitch_kp: float = _env_float("SWARM_INNER_PITCH_KP", 4.0)
    inner_pitch_ki: float = 0.15
    inner_pitch_kd: float = 0.0
    max_roll_deg: float = _env_float("SWARM_MAX_ROLL_DEG", 20.0)
    max_pitch_deg: float = _env_float("SWARM_MAX_PITCH_DEG", 20.0)
    max_rate_dps: float = _env_float("SWARM_MAX_RATE_DPS", 180.0)
    max_yaw_rate_dps: float = _env_float("SWARM_MAX_YAW_RATE_DPS", 120.0)

    distance_target_mm: int = _env_int("SWARM_DISTANCE_TARGET_MM", 600)
    distance_approach_kp: float = _env_float("SWARM_DISTANCE_KP", 8.0)
    max_yaw_correction_dps: float = 30.0

    # Altitude hold PID on the lower VL53L1X channel
    alt_kp: float = _env_float("SWARM_ALT_KP", 0.25)
    alt_ki: float = _env_float("SWARM_ALT_KI", 0.02)
    alt_kd: float = _env_float("SWARM_ALT_KD", 0.0)

    # ToF safety limits (mm)
    tof_side_warn_mm: int = _env_int("SWARM_TOF_WARN_MM", 450)
    tof_side_hard_mm: int = _env_int("SWARM_TOF_HARD_MM", 250)
    tof_floor_min_mm: int = _env_int("SWARM_TOF_FLOOR_MIN_MM", 100)
    tof_front_stop_mm: int = _env_int("SWARM_TOF_FRONT_STOP_MM", 300)
    tof_rear_stop_mm: int = _env_int("SWARM_TOF_REAR_STOP_MM", 300)

    # Dynamic CamConfig values
    search_fps: int = _env_int("SWARM_SEARCH_FPS", 7)
    search_quality: int = _env_int("SWARM_SEARCH_QUALITY", 18)
    search_frame_size: int = _env_int("SWARM_SEARCH_FRAME_SIZE", CAM_FRAME_SIZE_VGA)
    track_fps: int = _env_int("SWARM_TRACK_FPS", 28)
    track_quality: int = _env_int("SWARM_TRACK_QUALITY", 12)
    track_frame_size: int = _env_int("SWARM_TRACK_FRAME_SIZE", CAM_FRAME_SIZE_VGA)
    # Demo/bench convenience: automatically arm connected drones after a delay.
    auto_arm: bool = os.environ.get("SWARM_AUTO_ARM", "0") == "1"
    auto_arm_delay_s: float = _env_float("SWARM_AUTO_ARM_DELAY", 2.0)

    cam_config_period_s: float = _env_float("SWARM_CAM_CONFIG_PERIOD", 2.0)
    mission_sync_period_s: float = _env_float("SWARM_MISSION_PERIOD", 2.0)
    drone_offline_timeout_s: float = _env_float("SWARM_OFFLINE_TIMEOUT", 5.0)

    # ------------------------------------------------------------ mapping map
    # Global occupancy map fused from telemetry ToF + dead reckoning.  A map
    # built once during optional pre-deployment setup is saved to disk and
    # reused by later sorties.
    map_enabled: bool = os.environ.get("SWARM_MAP", "1") != "0"
    map_cell_m: float = _env_float("SWARM_MAP_CELL_M", 0.5)
    map_range_m: float = _env_float("SWARM_MAP_RANGE_M", 4.0)
    map_file: str = os.environ.get(
        "SWARM_MAP_FILE",
        str(_SHARED_DIR.parent / "server" / "maps" / "swarm_map.json"))
    # Optional setup mode: drones are told to run the mapping sweep
    # (TARGET_CFG_FLAG_MAPPING in MissionTargetPacket). Separate from response.
    mapping_mode: bool = os.environ.get("SWARM_MAPPING", "0") == "1"
    # Shared visibility TTL for cells observed by any drone.
    map_visibility_ttl_s: float = _env_float("SWARM_MAP_VISIBILITY_TTL_S", 2.0)
    # Frontier/sweep waypoints generated for a MAPPING-assigned drone.
    map_mapping_waypoints: int = _env_int("SWARM_MAP_WAYPOINTS", 6)
    map_mapping_arrive_m: float = _env_float("SWARM_MAP_ARRIVE_M", 0.3)

    # --------------------------------------------------- lost-drone recon
    # When a link is lost a recon request is raised for witness/contact-loss
    # (or any loss with SWARM_RECON_REQUEST=1).  A free drone is dispatched to
    # the last known position; tasks expire after recon_timeout_s and complete
    # on source reconnection or arrival.
    recon_dispatch_enabled: bool = os.environ.get("SWARM_RECON_DISPATCH", "1") != "0"
    recon_request: bool = os.environ.get("SWARM_RECON_REQUEST", "0") == "1"
    recon_timeout_s: float = _env_float("SWARM_RECON_TIMEOUT_S", 15.0)
    recon_arrive_m: float = _env_float("SWARM_RECON_ARRIVE_M", 0.6)

    # ------------------------------------------------------- Wi-Fi CSI sensing
    # Distributed 2.4 GHz CSI capture from the CAM nodes: detects motion and
    # presence behind doors/walls on the links between nodes.
    csi_enabled: bool = os.environ.get("SWARM_CSI", "1") != "0"
    csi_window_s: float = _env_float("SWARM_CSI_WINDOW_S", 1.5)
    csi_motion_threshold: float = _env_float("SWARM_CSI_MOTION_THRESHOLD", 0.03)
    csi_presence_timeout_s: float = _env_float("SWARM_CSI_PRESENCE_TIMEOUT_S", 3.0)
    csi_link_timeout_s: float = _env_float("SWARM_CSI_LINK_TIMEOUT_S", 5.0)
    csi_min_frames: int = _env_int("SWARM_CSI_MIN_FRAMES", 8)
    csi_score_interval_s: float = _env_float("SWARM_CSI_SCORE_INTERVAL_S", 0.05)
    # Motion classifier: human presence/walking/breathing sits in a low,
    # concentrated band; broadband/high-frequency non-periodic energy is
    # treated as interference (fans, microwave, other 2.4 GHz traffic).
    csi_human_min_hz: float = _env_float("SWARM_CSI_HUMAN_MIN_HZ", 0.2)
    csi_human_max_hz: float = _env_float("SWARM_CSI_HUMAN_MAX_HZ", 4.0)
    csi_human_band_ratio_min: float = _env_float(
        "SWARM_CSI_HUMAN_RATIO_MIN", 0.35)
    csi_periodicity_min: float = _env_float("SWARM_CSI_PERIODICITY_MIN", 0.25)
    csi_spectral_peak_min: float = _env_float("SWARM_CSI_SPECTRAL_PEAK_MIN", 0.15)
    csi_interference_high_ratio: float = _env_float(
        "SWARM_CSI_INTERF_HIGH_RATIO", 0.45)
    # Compact per-link spectrum (time bins x frequency bins, dB relative max).
    csi_spec_time_bins: int = _env_int("SWARM_CSI_SPEC_TIME_BINS", 12)
    csi_spec_freq_bins: int = _env_int("SWARM_CSI_SPEC_FREQ_BINS", 16)
    csi_spec_max_hz: float = _env_float("SWARM_CSI_SPEC_MAX_HZ", 20.0)
    # Coarse link path class from RSSI/SNR (direct vs attenuated/behind wall).
    csi_direct_rssi_dbm: float = _env_float("SWARM_CSI_DIRECT_RSSI_DBM", -60.0)
    csi_wall_rssi_dbm: float = _env_float("SWARM_CSI_WALL_RSSI_DBM", -72.0)
    csi_direct_snr_db: float = _env_float("SWARM_CSI_DIRECT_SNR_DB", 25.0)
    csi_wall_snr_db: float = _env_float("SWARM_CSI_WALL_SNR_DB", 15.0)

    # --------------------------------------------------------- radar dome
    # Radar gateway (RS-485 -> UDP): RadarTrackPacket / RadarStatusPacket.
    radar_enabled: bool = os.environ.get("SWARM_RADAR", "1") != "0"
    radar_track_ttl_s: float = _env_float("SWARM_RADAR_TRACK_TTL_S", 2.0)
    radar_node_timeout_s: float = _env_float("SWARM_RADAR_NODE_TIMEOUT_S", 5.0)
    radar_allowed_ips: tuple = _env_list("SWARM_RADAR_ALLOWED_IPS")
    # Multi-post "Периметр" triangulation: stationary radar post positions as
    # "node_id:x_m,y_m[,z_m[,yaw_deg]];..." (yaw CCW from global +X) or JSON.
    # Fusion activates when at least two posts are configured.
    radar_posts: str = os.environ.get("SWARM_RADAR_POSTS", "")
    radar_fusion_enabled: bool = os.environ.get("SWARM_RADAR_FUSION", "1") != "0"
    radar_fusion_gate_m: float = _env_float("SWARM_RADAR_FUSION_GATE_M", 4.0)
    # Turn assigned UAV radar tracks into RadarInterceptPacket orders sent to
    # the interceptor CAM/FC over the control port.
    radar_intercept_enabled: bool = os.environ.get("SWARM_RADAR_INTERCEPT", "1") != "0"
    radar_intercept_period_s: float = _env_float("SWARM_RADAR_INTERCEPT_PERIOD_S", 0.2)

    # Mission Lease contract (server -> CAM/FC): epoch/sector/altitude/TTL.
    mission_lease_enabled: bool = os.environ.get("SWARM_MISSION_LEASE", "1") != "0"
    mission_lease_period_s: float = _env_float("SWARM_MISSION_LEASE_PERIOD_S", 2.0)
    mission_lease_ttl_s: int = _env_int("SWARM_MISSION_LEASE_TTL_S", 0)
    mission_id: int = _env_int("SWARM_MISSION_ID", 1)

    # ----------------------------------------------------------- web console
    # Lightweight HTTP operator console for the LAN (http://<host>:<port>).
    # No authentication: expose only inside a trusted local network.
    web_enabled: bool = os.environ.get("SWARM_WEB", "1") != "0"
    web_host: str = os.environ.get("SWARM_WEB_HOST", "0.0.0.0")
    web_port: int = _env_int("SWARM_WEB_PORT", 8080)

    # ------------------------------------------------------------------- HUD
    hud_enabled: bool = os.environ.get("SWARM_HUD", "1") != "0"
    hud_show_map: bool = os.environ.get("SWARM_HUD_MAP", "1") != "0"
    hud_fps: float = _env_float("SWARM_HUD_FPS", 20.0)
    hud_tile_width: int = _env_int("SWARM_HUD_TILE_W", 480)
    hud_tile_height: int = _env_int("SWARM_HUD_TILE_H", 360)
    hud_max_drones: int = _env_int("SWARM_HUD_MAX_DRONES", 5)

    def build_mission_target(self, drone_id: int = SWARM_DRONE_ID_BROADCAST) -> MissionTargetPacket:
        flags = TARGET_CFG_FLAG_ENABLED
        if self.mapping_mode:
            flags |= TARGET_CFG_FLAG_MAPPING
        return MissionTargetPacket(
            drone_id=drone_id,
            target_type=self.target_type,
            flags=flags,
            h_min=self.h_min,
            h_max=self.h_max,
            s_min=self.s_min,
            s_max=self.s_max,
            v_min=self.v_min,
            v_max=self.v_max,
            min_area_px=self.target_min_area_px,
            max_area_px=self.target_max_area_px,
            target_width_mm=self.target_width_mm,
            target_height_mm=self.target_height_mm,
            min_confidence=self.target_min_confidence,
            reserved=(int(getattr(self, "battery_policy",
                                  SWARM_BATTERY_POLICY_RETURN_TO_CHARGE)) &
                      SWARM_BATTERY_POLICY_MASK),
        )

    def build_cam_config(self, drone_id: int, tracking: bool) -> CamConfigPacket:
        if tracking:
            return CamConfigPacket(
                drone_id=drone_id,
                target_fps=self.track_fps,
                jpeg_quality=self.track_quality,
                frame_size=self.track_frame_size,
                drop_ratio=0,
            )
        return CamConfigPacket(
            drone_id=drone_id,
            target_fps=self.search_fps,
            jpeg_quality=self.search_quality,
            frame_size=self.search_frame_size,
            drop_ratio=0,
        )
