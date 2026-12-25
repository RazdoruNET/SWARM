#ifndef SWARM_PROTOCOL_H
#define SWARM_PROTOCOL_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- */
/*  Common constants (must match shared/protocol.py and README.md)            */
/* -------------------------------------------------------------------------- */

#define SWARM_VERSION                 1u

#define SWARM_MAGIC_CTRL              0x53574301UL  /* "SWC\1" */
#define SWARM_MAGIC_TELEM             0x53575401UL  /* "SWT\1" */
#define SWARM_MAGIC_VIDEO             0x53575601UL  /* "SWV\1" */
#define SWARM_MAGIC_CAM_CFG           0x53574343UL  /* "SWCC"  */
#define SWARM_MAGIC_CAM_STATUS        0x53574353UL  /* "SWCS"  */
#define SWARM_MAGIC_BEACON            0x5357424EUL  /* "SWBN"  */
#define SWARM_MAGIC_RELAY             0x5357524CUL  /* "SWRL"  */
#define SWARM_MAGIC_MISSION_TARGET    0x53574D54UL  /* "SWMT"  */
#define SWARM_MAGIC_SWARM_MISSION     0x53574D53UL  /* "SWMS"  */
#define SWARM_MAGIC_IR_FRAME          0x53574946UL  /* "SWIF"  */
#define SWARM_MAGIC_SIM_OPPONENTS     0x53574F50UL  /* "SWOP" SITL scenario feed */
#define SWARM_SIM_OPPONENTS_MAX       32u
#define SWARM_MAGIC_CSI               0x53574349UL  /* "SWCI" CSI sensing frame */
#define SWARM_MAGIC_CSI_PROBE         0x53575052UL  /* "SWPR" ESP-NOW CSI probe */
#define SWARM_MAGIC_MAG_DETECT        0x53574D44UL  /* "SWMD" legacy single-channel detector */
#define SWARM_MAGIC_MAG_UNIFIED       0x53574D55UL  /* "SWMU" unified perimeter/onboard detector */
#define SWARM_MAGIC_RPM_TELEMETRY     0x53575250UL  /* "SWRP" FC -> onboard detector RPM packet */
#define SWARM_MAGIC_RADAR_TRACK       0x53575244UL  /* "SWRD" radar target track */
#define SWARM_MAGIC_RADAR_STATUS      0x53575253UL  /* "SWRS" radar node status / vitals */
#define SWARM_MAGIC_RADAR_INTERCEPT   0x53575249UL  /* "SWRI" server -> interceptor radar target */
#define SWARM_MAGIC_MISSION_LEASE     0x53574D4CUL  /* "SWML" server -> drone mission lease */
#define SWARM_MAGIC_ASSESS            0x53574153UL  /* "SWAS" CAM -> server target assessment */
#define SWARM_MAGIC_DOCK_NAV          0x5357444EUL  /* "SWDN" dock nav/beacon/charge status */
#define SWARM_MAGIC_FIBER_PAIR        0x53574650UL  /* "SWFP" fiber payload pairing */
#define SWARM_MAGIC_FIBER_TRACK       0x53574654UL  /* "SWFT" fiber payload vision/tension track */
#define SWARM_MAGIC_ACOUSTIC_STATUS   0x53574143UL  /* "SWAC" motor acoustic status */
#define SWARM_MAGIC_ACOUSTIC_ECHO     0x53574145UL  /* "SWAE" acoustic echo-range result */

#define SWARM_UDP_PORT_VIDEO          5600u
#define SWARM_UDP_PORT_TELEM          5601u
#define SWARM_UDP_PORT_CTRL           5602u
#define SWARM_UDP_PORT_CSI            5603u
#define SWARM_UDP_PORT_RADAR          5604u  /* radar gateway: RadarTrack/Status */
/* CAM target assessment rides the telemetry uplink (magic-dispatched). */
#define SWARM_UDP_PORT_ASSESS         SWARM_UDP_PORT_TELEM

/* Wi-Fi CSI sensing (2.4 GHz, HT20). Each subcarrier is an (imag, real)
 * int8 pair as reported by esp_wifi CSI; 64 subcarriers = 128 bytes max. */
#define SWARM_CSI_MAX_SUBCARRIERS     64u
#define SWARM_CSI_MAX_BYTES           (SWARM_CSI_MAX_SUBCARRIERS * 2u)
#define SWARM_CSI_FLAG_FIRST_WORD_INVALID 0x01u
#define SWARM_CSI_FLAG_HT             0x02u

/* HMAC-SHA256 authentication tag (truncated) appended to authenticated
 * server->drone and ESP-NOW frames. */
#define SWARM_AUTH_TAG_LEN            16u

#define SWARM_VIDEO_CHUNK_MAX         1400u
#define SWARM_TOF_COUNT               5u
#define SWARM_TOF_NONE                0xFFFFu
#define SWARM_TARGET_NONE             0xFFFFu
#define SWARM_DRONE_ID_BROADCAST      0xFFu

/* ToF channel order: 0 down, 1 front, 2 left, 3 right, 4 rear */
#define SWARM_TOF_DOWN                0u
#define SWARM_TOF_FRONT               1u
#define SWARM_TOF_LEFT                2u
#define SWARM_TOF_RIGHT               3u
#define SWARM_TOF_REAR                4u

/* Flight / telemetry states */
#define SWARM_STATE_DISARMED          0u
#define SWARM_STATE_ARMED             1u
#define SWARM_STATE_FS_DESCEND        2u
#define SWARM_STATE_FS_DISARM         3u
#define SWARM_STATE_ERROR             4u
#define SWARM_STATE_CALIBRATING       5u
#define SWARM_STATE_AUTONOMOUS_SWARM  6u
#define SWARM_STATE_EMERGENCY_LAND    7u
#define SWARM_STATE_RETURN_TO_CHARGE  8u  /* default low-battery policy: return to charge pad */
#define SWARM_STATE_CHARGING          9u  /* landed on dock, disarmed, battery charging */
/* Server guided flight is the armed state under server ControlPacket control */
#define SWARM_STATE_SERVER_GUIDED     SWARM_STATE_ARMED

/* Low-battery policy carried in the low bits of ControlPacket.reserved and
 * MissionTargetPacket.reserved. 0 = default return to charge, 1 = operator
 * override: last pass / keep attacking. */
#define SWARM_BATTERY_POLICY_RETURN_TO_CHARGE 0u
#define SWARM_BATTERY_POLICY_LAST_PASS        1u
#define SWARM_BATTERY_POLICY_MASK             0x03u

/* ControlPacket flags */
#define CTRL_FLAG_ARM                 0x01u
#define CTRL_FLAG_ANGLE_MODE          0x02u
#define CTRL_FLAG_ALT_HOLD            0x04u
#define CTRL_FLAG_ESTOP               0x08u
/* Higher bits are used by the ESP32-CAM local CV fallback over UART */
#define CTRL_FLAG_LOCAL_GUIDE         0x10u
#define CTRL_FLAG_TARGET_FOUND        0x20u
#define CTRL_FLAG_RADAR_INTERCEPT     0x40u  /* FC: steer toward fresh RadarInterceptPacket */
#define CTRL_FLAG_OPTICAL_BLIND       0x80u  /* CAM optics blinded: use EM+swarm fallback */

/* TelemetryPacket flags */
#define TELEM_FLAG_IMU_OK             0x01u
#define TELEM_FLAG_TOF_OK             0x02u
#define TELEM_FLAG_FLOW_OK            0x04u
#define TELEM_FLAG_LINK_OK            0x08u
#define TELEM_FLAG_FAILSAFE           0x10u
#define TELEM_FLAG_AUTONOMOUS         0x20u
#define TELEM_FLAG_EMERGENCY          0x40u
#define TELEM_FLAG_TARGET_FOUND       0x80u

/* Swarm role / beacon status */
#define SWARM_ROLE_SEARCH             0u
#define SWARM_ROLE_TRACK              1u
#define SWARM_ROLE_RETURN             2u
#define SWARM_ROLE_FAILSAFE           3u
#define SWARM_ROLE_AUTONOMOUS_SEARCH  4u
#define SWARM_ROLE_AUTONOMOUS_TRACK   5u
#define SWARM_ROLE_EMERGENCY_LAND     6u
#define SWARM_ROLE_AUTONOMOUS_PATROL  7u
#define SWARM_ROLE_AUTONOMOUS_RTB     8u
#define SWARM_ROLE_AUTONOMOUS_MAPPING 9u
#define SWARM_ROLE_AUTONOMOUS_RECON   10u

/* SwarmBeaconPacket autonomous flags */
#define BEACON_FLAG_AUTONOMOUS        0x01u
#define BEACON_FLAG_TARGET_FOUND      0x02u
#define BEACON_FLAG_EMERGENCY_LAND    0x04u
#define BEACON_FLAG_SERVER_LINK_OK    0x08u
#define BEACON_FLAG_RELAY_CHAIN       0x10u
#define BEACON_FLAG_DEAD_HAND         0x20u
#define BEACON_FLAG_IR_LINK           0x40u  /* beacon/mission carried over IR fallback */
#define BEACON_FLAG_SHARED_VISION     0x80u  /* target vector fused from a neighbour's FOV */

/* SwarmMissionPacket extra flag (mode_flags bit 7) */
#define MISSION_FLAG_IR_LINK          0x80u

/* SwarmMissionPacket flags and mode_flags layout */
#define MISSION_FLAG_TARGET_FOUND     0x10u
#define MISSION_FLAG_SERVER_LINK_OK   0x20u
#define MISSION_FLAG_RELAY_CHAIN      0x40u
#define MISSION_MODE_MASK             0x0Fu

#define SWARM_MISSION_MODE_IDLE       0u
#define SWARM_MISSION_MODE_AUTONOMOUS 1u
#define SWARM_MISSION_MODE_EMERGENCY  2u
#define SWARM_MISSION_MODE_MAPPING    3u
#define SWARM_MISSION_MODE_RECON      4u

/* SwarmRelayPacket kinds */
#define SWARM_RELAY_KIND_TELEMETRY    1u
#define SWARM_RELAY_KIND_CONTROL      2u
#define SWARM_RELAY_KIND_CAM_STATUS   3u
#define SWARM_RELAY_DEFAULT_TTL       16u
#define SWARM_RELAY_PAYLOAD_MAX       86u

/* IR fallback link (IrDA transceiver on ESP32-CAM, UART-framed) */
#define SWARM_IR_TYPE_BEACON          1u
#define SWARM_IR_TYPE_MISSION         2u
#define SWARM_IR_PAYLOAD_MAX          48u  /* 32 B packet + 16 B HMAC tag */
#define SWARM_IR_CARRIER_HZ           38000u
#define SWARM_IR_UART_BAUD            57600u
#define SWARM_IR_BEACON_PERIOD_MS     350u
#define SWARM_IR_MISSION_PERIOD_MS    700u
#define SWARM_RF_SUPPRESS_TIMEOUT_MS  1200u
#define SWARM_RF_RESTORE_TIMEOUT_MS   1500u

/* VideoChunkPacket flags */
#define VIDEO_FLAG_KEYFRAME           0x01u

/* CamConfig / CamStatus frame-size codes */
#define CAM_FRAME_SIZE_QVGA           0u
#define CAM_FRAME_SIZE_VGA            1u
#define CAM_FRAME_SIZE_QQVGA          2u

/* MissionTargetPacket target types and flags */
#define TARGET_TYPE_HSV_COLOR         0u
#define TARGET_TYPE_CONTRAST_BLOB     1u
#define TARGET_TYPE_ARUCO             2u
#define TARGET_TYPE_THERMAL_LIGHT     3u
#define TARGET_TYPE_CNN_FLAG          4u  /* achromatic blob + on-board CNN verify */
#define TARGET_TYPE_WEAPON_SHAPE      5u  /* colour-invariant grayscale silhouette CNN */
#define TARGET_TYPE_DRONE_CHARGE      6u  /* colour-invariant drone + payload/charge CNN */

#define TARGET_CFG_FLAG_ENABLED       0x01u
#define TARGET_CFG_FLAG_GRID_SEARCH   0x02u
#define TARGET_CFG_FLAG_MAPPING       0x04u  /* pre-deployment mapping sweep */
#define TARGET_CFG_FLAG_RECON         0x08u  /* recon-request phase */
/* Server currently sees a target: the CAM blinks its LED as a weapon alarm. */
#define TARGET_CFG_FLAG_TARGET_ALERT  0x10u

/* UART framing: 0xAA 0x55 | type(1) | len(2 LE) | payload | crc16(2 LE) */
#define SWARM_UART_SYNC0              0xAAu
#define SWARM_UART_SYNC1              0x55u
#define SWARM_UART_TYPE_CONTROL       0x01u
#define SWARM_UART_TYPE_TELEMETRY     0x02u
#define SWARM_UART_TYPE_CAM_CONFIG    0x03u
#define SWARM_UART_TYPE_CAM_STATUS    0x04u
#define SWARM_UART_TYPE_MISSION_TARGET 0x05u
#define SWARM_UART_TYPE_SWARM_BEACON  0x06u  /* CAM -> FC: neighbour beacon */
#define SWARM_UART_TYPE_SWARM_MISSION 0x07u  /* CAM -> FC: shared target vector */
#define SWARM_UART_TYPE_MAG_DETECT    0x08u  /* legacy inductive detector -> main controller */
#define SWARM_UART_TYPE_MAG_UNIFIED   0x09u  /* perimeter/onboard detector -> main controller */
#define SWARM_UART_TYPE_THREAT_ALERT  SWARM_UART_TYPE_MAG_UNIFIED
#define SWARM_UART_TYPE_RPM_TELEMETRY 0x0Au  /* FC -> onboard detector: TelemetryRpmPacket */
#define SWARM_UART_TYPE_RADAR_TRACK   0x0Bu  /* radar node -> main post: RadarTrackPacket */
#define SWARM_UART_TYPE_RADAR_STATUS  0x0Cu  /* radar node -> main post: RadarStatusPacket */
#define SWARM_UART_TYPE_RADAR_INTERCEPT 0x0Du /* CAM -> FC: RadarInterceptPacket */
#define SWARM_UART_TYPE_MISSION_LEASE 0x0Eu  /* CAM -> FC: MissionLeasePacket */
#define SWARM_UART_TYPE_DOCK_NAV      0x0Fu  /* CAM/dock link -> FC: DockNavPacket */
#define SWARM_UART_TYPE_FIBER_PAIR    0x10u /* FC/payload fiber-payload pairing */
#define SWARM_UART_TYPE_FIBER_TRACK   0x11u /* fiber-payload vision/tension track */
#define SWARM_UART_TYPE_ACOUSTIC_STATUS 0x12u
#define SWARM_UART_TYPE_ACOUSTIC_ECHO   0x13u
#define SWARM_UART_MAX_PAYLOAD        128u
#define SWARM_UART_FRAME_MAX          (5u + SWARM_UART_MAX_PAYLOAD + 2u)

#if defined(__cplusplus)
#define SWARM_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define SWARM_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#define SWARM_PACKED __attribute__((packed))

/* -------------------------------------------------------------------------- */
/*  Packet structures                                                         */
/* -------------------------------------------------------------------------- */

typedef struct SWARM_PACKED {                    /* 28 bytes */
    uint32_t magic;          /* SWARM_MAGIC_CTRL */
    uint8_t  version;
    uint8_t  drone_id;       /* 0xFF = broadcast */
    uint8_t  flags;
    uint8_t  reserved;       /* low 2 bits: SWARM_BATTERY_POLICY_* */
    uint16_t seq;
    uint32_t timestamp_ms;
    int16_t  roll;           /* centideg (ANGLE) / 0.1 deg/s (RATE) */
    int16_t  pitch;          /* centideg (ANGLE) / 0.1 deg/s (RATE) */
    int16_t  yaw_rate;       /* 0.1 deg/s, + = right */
    uint16_t throttle;       /* 0..1000 */
    uint16_t crc16;          /* over bytes [0..21] */
} ControlPacket;

typedef struct SWARM_PACKED {                    /* 86 bytes */
    uint32_t magic;          /* SWARM_MAGIC_TELEM */
    uint8_t  version;
    uint8_t  drone_id;
    uint8_t  state;
    uint8_t  flags;          /* TELEM_FLAG_* */
    uint16_t seq;
    uint16_t link_age_ms;    /* ms since last valid ControlPacket, sat. 65535 */
    uint32_t timestamp_us;
    float    roll_deg;
    float    pitch_deg;
    float    yaw_deg;
    float    gyro_dps[3];
    float    accel_g[3];
    float    altitude_m;     /* VL53L1X down or -1 */
    float    flow_vx_mps;
    float    flow_vy_mps;
    uint16_t motor[4];       /* 0..1000 */
    uint16_t dist_mm[5];     /* down, front, left, right, rear; 0xFFFF = n/a */
    uint16_t battery_mv;
    uint16_t crc16;          /* over bytes [0..83] */
} TelemetryPacket;

typedef struct SWARM_PACKED {                    /* 22 bytes */
    uint32_t magic;          /* SWARM_MAGIC_VIDEO */
    uint8_t  version;
    uint8_t  drone_id;
    uint8_t  flags;          /* VIDEO_FLAG_KEYFRAME */
    uint8_t  reserved;
    uint16_t frame_id;
    uint16_t chunk_idx;
    uint16_t chunk_count;
    uint16_t payload_len;    /* <= SWARM_VIDEO_CHUNK_MAX */
    uint32_t frame_len;
    uint16_t crc16;          /* over header bytes [0..19] + payload */
} VideoChunkHeader;

typedef struct SWARM_PACKED {
    VideoChunkHeader header;
    uint8_t payload[SWARM_VIDEO_CHUNK_MAX];
} VideoChunkPacket;

typedef struct SWARM_PACKED {                    /* 32 bytes, ESP-NOW broadcast */
    uint32_t magic;          /* SWARM_MAGIC_BEACON */
    uint8_t  version;
    uint8_t  drone_id;
    uint8_t  status;         /* SWARM_ROLE_* */
    uint8_t  flags;          /* BEACON_FLAG_* (autonomous status) */
    uint16_t seq;
    uint32_t timestamp_ms;
    int16_t  vel_cms[3];     /* cm/s in field frame */
    int16_t  yaw_cdeg;
    uint16_t altitude_mm;
    uint16_t battery_mv;
    uint16_t dist_to_target_mm; /* SWARM_TARGET_NONE = no target */
    uint8_t  ttl;            /* relay hops left */
    uint8_t  relay_id;
    uint16_t crc16;          /* over bytes [0..29] */
} SwarmBeaconPacket;

typedef struct SWARM_PACKED {                    /* variable payload, max 106 bytes */
    uint32_t magic;          /* SWARM_MAGIC_RELAY */
    uint8_t  version;
    uint8_t  kind;           /* SWARM_RELAY_KIND_* */
    uint8_t  origin_id;
    uint8_t  relay_id;
    uint16_t msg_id;         /* anti-duplicate key: (origin_id, msg_id) */
    uint8_t  ttl;            /* default SWARM_RELAY_DEFAULT_TTL, decrement per hop */
    uint8_t  hops;
    uint16_t payload_len;
    uint32_t timestamp_ms;
    uint8_t  payload[SWARM_RELAY_PAYLOAD_MAX];
    uint16_t crc16;          /* over header prefix + payload[0..payload_len-1] */
} SwarmRelayPacket;

typedef struct SWARM_PACKED {                    /* 20 bytes */
    uint32_t magic;          /* SWARM_MAGIC_CAM_CFG */
    uint8_t  version;
    uint8_t  drone_id;
    uint8_t  target_fps;
    uint8_t  jpeg_quality;
    uint8_t  frame_size;     /* CAM_FRAME_SIZE_* */
    uint8_t  drop_ratio;     /* 0..100 % frames to drop */
    uint16_t seq;
    uint32_t timestamp_ms;
    uint16_t reserved;
    uint16_t crc16;          /* over bytes [0..17] */
} CamConfigPacket;

typedef struct SWARM_PACKED {                    /* 30 bytes */
    uint32_t magic;          /* SWARM_MAGIC_CAM_STATUS */
    uint8_t  version;
    uint8_t  drone_id;
    uint8_t  cam_ok;
    uint8_t  active_fps;
    uint8_t  jpeg_quality;
    uint8_t  frame_size;
    uint8_t  drop_ratio;
    uint8_t  reserved;
    uint16_t seq;
    uint16_t width;
    uint16_t height;
    uint32_t timestamp_ms;
    uint16_t crc16;          /* over bytes [0..21] */
} CamStatusPacket;

typedef struct SWARM_PACKED {                    /* 32 bytes, server -> CAM/FC */
    uint32_t magic;          /* SWARM_MAGIC_MISSION_TARGET */
    uint8_t  version;
    uint8_t  drone_id;       /* 0xFF = broadcast */
    uint8_t  target_type;    /* TARGET_TYPE_* */
    uint8_t  flags;          /* TARGET_CFG_FLAG_* */
    uint16_t seq;
    uint32_t timestamp_ms;
    uint8_t  h_min;          /* HSV / brightness thresholds loaded before flight */
    uint8_t  h_max;
    uint8_t  s_min;
    uint8_t  s_max;
    uint8_t  v_min;
    uint8_t  v_max;
    uint16_t min_area_px;
    uint16_t max_area_px;
    uint16_t target_width_mm;
    uint16_t target_height_mm;
    uint8_t  min_confidence; /* 0..100 */
    uint8_t  reserved;       /* low 2 bits: SWARM_BATTERY_POLICY_* */
    uint16_t crc16;          /* over bytes [0..29] */
} MissionTargetPacket;

typedef struct SWARM_PACKED {                    /* 60 bytes, IR fallback framing */
    uint32_t magic;          /* SWARM_MAGIC_IR_FRAME */
    uint8_t  version;
    uint8_t  type;           /* SWARM_IR_TYPE_BEACON / SWARM_IR_TYPE_MISSION */
    uint8_t  src_id;
    uint8_t  seq;
    uint16_t payload_len;    /* <= SWARM_IR_PAYLOAD_MAX */
    uint8_t  payload[SWARM_IR_PAYLOAD_MAX];
    uint16_t crc16;          /* over bytes [0..57] */
} SwarmIrFrame;

typedef struct SWARM_PACKED {                    /* 32 bytes, ESP-NOW autonomous swarming */
    uint32_t magic;          /* SWARM_MAGIC_SWARM_MISSION */
    uint8_t  version;
    uint8_t  drone_id;
    uint8_t  mode_flags;     /* low 4 bits SWARM_MISSION_MODE_*, high bits MISSION_FLAG_* */
    uint8_t  ttl;
    uint16_t seq;
    uint32_t timestamp_ms;
    int16_t  target_rel_cm[3]; /* coarse target vector from sender, cm (x,y,z) */
    int16_t  vel_cms[2];     /* sender horizontal velocity, cm/s (x,y) */
    uint16_t altitude_layer_mm;
    uint16_t target_dist_mm; /* SWARM_TARGET_NONE = none */
    uint8_t  confidence;     /* 0..100 */
    int8_t   rssi_dbm;
    uint16_t crc16;          /* over bytes [0..29] */
} SwarmMissionPacket;

typedef struct SWARM_PACKED {                    /* 154 bytes, CSI uplink */
    uint32_t magic;          /* SWARM_MAGIC_CSI */
    uint8_t  version;
    uint8_t  drone_id;       /* receiving node that exported the frame */
    uint8_t  n_subcarriers;  /* <= SWARM_CSI_MAX_SUBCARRIERS */
    uint8_t  flags;          /* SWARM_CSI_FLAG_* */
    uint8_t  tx_mac[6];      /* probe/beacon transmitter */
    uint16_t seq;
    uint32_t timestamp_us;   /* receiver clock at frame RX */
    int8_t   rssi_dbm;
    int8_t   noise_floor_dbm;
    uint8_t  channel;
    uint8_t  reserved;
    int8_t   csi[SWARM_CSI_MAX_BYTES]; /* [2k] = imag, [2k+1] = real */
    uint16_t crc16;          /* over bytes [0..151] */
} WifiCsiPacket;

typedef struct SWARM_PACKED {                    /* 10 bytes, ESP-NOW probe */
    uint32_t magic;          /* SWARM_MAGIC_CSI_PROBE */
    uint8_t  version;
    uint8_t  drone_id;
    uint16_t seq;
    uint16_t crc16;          /* over bytes [0..7] */
} WifiCsiProbePacket;

/* Inductive magnetic detector telemetry packet (400-4000 Hz signature).
 * Sent as SWARM_UART_TYPE_MAG_DETECT over the dedicated UART link. */
#define SWARM_MAG_DETECT_FLAG_ALERT       0x01u
#define SWARM_MAG_DETECT_FLAG_TRACK_VALID 0x02u
#define SWARM_MAG_DETECT_FLAG_HARMONIC    0x04u
#define SWARM_MAG_DETECT_FLAG_SATURATED   0x08u

#define SWARM_MAG_DETECT_TREND_UNKNOWN     0u
#define SWARM_MAG_DETECT_TREND_STABLE      1u
#define SWARM_MAG_DETECT_TREND_APPROACHING 2u
#define SWARM_MAG_DETECT_TREND_RECEDING    3u

/* Unified packet for Project A (stationary perimeter) and Project B
 * (onboard interceptor/scout). 36 bytes, little-endian packed. */
#define SWARM_MAG_SOURCE_PERIMETER    0u
#define SWARM_MAG_SOURCE_ONBOARD      1u

#define SWARM_MAG_FLAG_ALERT          0x01u
#define SWARM_MAG_FLAG_TRACK_VALID    0x02u
#define SWARM_MAG_FLAG_HARMONIC       0x04u
#define SWARM_MAG_FLAG_SATURATED      0x08u
#define SWARM_MAG_FLAG_RPM_CANCELLED  0x10u
#define SWARM_MAG_FLAG_DIFF_MODE      0x20u
#define SWARM_MAG_FLAG_PPS_SYNC       0x40u
#define SWARM_MAG_FLAG_TARGET_LOCK    0x80u

typedef struct SWARM_PACKED {                    /* 36 bytes */
    uint32_t magic;            /* SWARM_MAGIC_MAG_UNIFIED */
    uint8_t  version;
    uint8_t  source;           /* SWARM_MAG_SOURCE_* */
    uint8_t  node_id;          /* perimeter node / onboard axis group */
    uint8_t  flags;            /* SWARM_MAG_FLAG_* */
    uint8_t  trend;            /* SWARM_MAG_DETECT_TREND_* */
    uint8_t  confidence;       /* 0..100 % */
    uint8_t  axis_mask;        /* bit0 loop/X, bit1 Y, bit2 Z */
    uint8_t  reserved0;
    uint16_t seq;
    uint32_t timestamp_ms;
    uint16_t peak_freq_hz;
    int16_t  snr_db_x10;
    int16_t  amplitude_db_x10;
    int16_t  noise_floor_db_x10;
    int16_t  bearing_deg_x10;  /* -1 = unknown */
    uint16_t peak_raw;
    uint16_t rpm_hz_x10;       /* own motor electrical freq x10, 0 if n/a */
    uint16_t clock_pps;        /* 1PPS counter / sync marker */
    uint16_t crc16;            /* over bytes [0..33] */
} MagUnifiedPacket;

/* FC -> onboard detector: motor RPM (or normalized throttle fallback). */
#define SWARM_RPM_FLAG_VALID             0x01u
#define SWARM_RPM_FLAG_VALUE_IS_THROTTLE 0x02u

typedef struct SWARM_PACKED {                    /* 24 bytes */
    uint32_t magic;            /* SWARM_MAGIC_RPM_TELEMETRY */
    uint8_t  version;
    uint8_t  flags;            /* SWARM_RPM_FLAG_* */
    uint8_t  pole_pairs;       /* 0 = use detector default */
    uint8_t  motor_count;      /* 1..4 */
    uint16_t seq;
    uint32_t timestamp_ms;
    uint16_t motor[4];         /* RPM (or throttle 0..2000 if flag set) */
    uint16_t crc16;            /* over bytes [0..21] */
} TelemetryRpmPacket;

/* The onboard detector -> FC alert is the same unified packet as Project A. */
typedef MagUnifiedPacket ThreatAlertPacket;

/* -------------------------------------------------------------------------- */
/*  Radar channel (60 GHz FMCW: lensed LD6002 / IWR6843ISK)                   */
/* -------------------------------------------------------------------------- */

#define SWARM_RADAR_SOURCE_LD6002_LENS 0u  /* Variant 1: HLK-LD6002 + lens + pan/tilt */
#define SWARM_RADAR_SOURCE_MR60BHA1    1u  /* Variant 1: Seeed MR60BHA1 + lens */
#define SWARM_RADAR_SOURCE_IWR6843     2u  /* Variant 2: TI IWR6843ISK / AWR1843 */

#define SWARM_RADAR_TRACK_FLAG_VALID        0x01u
#define SWARM_RADAR_TRACK_FLAG_HUMAN        0x02u
#define SWARM_RADAR_TRACK_FLAG_UAV          0x04u
#define SWARM_RADAR_TRACK_FLAG_VITAL        0x08u
#define SWARM_RADAR_TRACK_FLAG_MICRO_DOPPLER 0x10u
#define SWARM_RADAR_TRACK_FLAG_SCANNER      0x20u  /* bearing from pan/tilt scanner */
#define SWARM_RADAR_TRACK_FLAG_LOCKED       0x40u
#define SWARM_RADAR_TRACK_FLAG_ALERT        0x80u

#define SWARM_RADAR_CLASS_UNKNOWN       0u
#define SWARM_RADAR_CLASS_HUMAN         1u
#define SWARM_RADAR_CLASS_UAV           2u
#define SWARM_RADAR_CLASS_CLUTTER       3u

#define SWARM_RADAR_STATE_IDLE          0u
#define SWARM_RADAR_STATE_SCAN          1u
#define SWARM_RADAR_STATE_TRACK         2u
#define SWARM_RADAR_STATE_VITAL         3u
#define SWARM_RADAR_STATE_LOCK          4u
#define SWARM_RADAR_STATE_ERROR         5u

#define SWARM_RADAR_STATUS_FLAG_SCANNER_READY 0x01u
#define SWARM_RADAR_STATUS_FLAG_RADAR_OK      0x02u
#define SWARM_RADAR_STATUS_FLAG_VITAL_VALID   0x04u
#define SWARM_RADAR_STATUS_FLAG_UAV_ALERT     0x08u
#define SWARM_RADAR_STATUS_FLAG_OVERFLOW      0x10u
#define SWARM_RADAR_STATUS_FLAG_WIND_REJECT   0x20u

/* One detected/tracked target. Coordinates are relative to the radar node.
 * azimuth/elevation in millidegrees, range in mm, radial velocity in mm/s
 * (+ receding). extra_x10 / extra_y_x10 carry source-specific features:
 * Variant 1 human: breathing / heart rate (bpm x10);
 * Variant 2 UAV: Doppler spread (mm/s) / reserved;
 * Variant 2 human: breathing / heart rate (bpm x10).
 * reserved0 carries the high byte of the 16-bit target_id for Variant 2. */
typedef struct SWARM_PACKED {                    /* 50 bytes */
    uint32_t magic;            /* SWARM_MAGIC_RADAR_TRACK */
    uint8_t  version;
    uint8_t  source;           /* SWARM_RADAR_SOURCE_* */
    uint8_t  node_id;
    uint8_t  flags;            /* SWARM_RADAR_TRACK_FLAG_* */
    uint8_t  target_class;     /* SWARM_RADAR_CLASS_* */
    uint8_t  target_id;
    uint8_t  confidence;       /* 0..100 % */
    uint8_t  reserved0;
    uint16_t seq;
    uint32_t timestamp_ms;
    uint32_t range_mm;         /* slant range */
    int32_t  azimuth_mdeg;     /* -180000..180000 */
    int32_t  elevation_mdeg;   /* -90000..90000 */
    int32_t  velocity_mm_s;    /* radial, + = receding */
    int16_t  snr_db_x10;
    int16_t  rcs_dbsm_x10;     /* INT16_MIN = unknown */
    int32_t  extra_x10;
    int32_t  extra_y_x10;
    uint16_t zone_mask;
    uint16_t crc16;            /* over bytes [0..47] */
} RadarTrackPacket;

/* Node heartbeat, scanner position and vital-sign summary. */
typedef struct SWARM_PACKED {                    /* 42 bytes */
    uint32_t magic;            /* SWARM_MAGIC_RADAR_STATUS */
    uint8_t  version;
    uint8_t  source;           /* SWARM_RADAR_SOURCE_* */
    uint8_t  node_id;
    uint8_t  state;            /* SWARM_RADAR_STATE_* */
    uint8_t  flags;            /* SWARM_RADAR_STATUS_FLAG_* */
    uint8_t  target_count;
    uint8_t  reserved0;
    uint8_t  reserved1;
    uint16_t seq;
    uint32_t timestamp_ms;
    int32_t  pan_mdeg;         /* scanner pan, -180000..180000 */
    int32_t  tilt_mdeg;        /* scanner tilt, -90000..90000 */
    uint16_t breath_bpm_x10;
    uint16_t heart_bpm_x10;
    uint8_t  vital_confidence; /* 0..100 % */
    uint8_t  reserved2;
    int16_t  noise_floor_db_x10;
    int16_t  temperature_c_x10;
    uint32_t uptime_ms;
    uint16_t crc16;            /* over bytes [0..39] */
} RadarStatusPacket;

/* Server -> drone: resilient mission contract (versioned epoch wins).
 * Mirrors sim/resilient_tasking.py MissionLease; HMAC-authenticated on UDP
 * and forwarded by the CAM to the FC over UART. */
#define SWARM_LEASE_TASK_ATTACK        0u
#define SWARM_LEASE_TASK_PATROL        1u
#define SWARM_LEASE_TASK_RECON         2u
#define SWARM_LEASE_TASK_RETURN        3u
#define SWARM_LEASE_FLAG_ATTACK_ONLY   0x01u
#define SWARM_LEASE_FLAG_ACTIVE        0x02u
#define SWARM_LEASE_FLAG_CQB           0x04u  /* CQB waypoint/role navigation (SWARM_CQB=1) */
#define SWARM_CTRL_RESERVED_CAM_ESTOP_RESET 0x80u  /* ControlPacket.reserved: CAM red-button E-STOP reset pulse */

/* Dock navigation / beacon / charge status.  Coordinates are relative to the
 * launch (home) origin in cm: +x = initial forward, +y = left, +z = up.
 * beacon_bearing_cdeg is the field heading from the drone to the dock in
 * centidegrees, same sign convention as TelemetryPacket.yaw_deg (clockwise
 * positive).  charge_current_ma is positive while charging and 0 otherwise.
 * All multi-byte fields are little-endian; flags gate optional fields. */
#define SWARM_DOCK_NAV_FLAG_VALID        0x01u  /* packet fields valid */
#define SWARM_DOCK_NAV_FLAG_COORDS_VALID 0x02u  /* x_cm/y_cm/z_cm usable */
#define SWARM_DOCK_NAV_FLAG_BEACON_VALID 0x04u  /* bearing/range usable */
#define SWARM_DOCK_NAV_FLAG_LANDED       0x08u  /* drone landed on pad */
#define SWARM_DOCK_NAV_FLAG_CHARGING     0x10u  /* charge current detected */
#define SWARM_DOCK_NAV_FLAG_FULL         0x20u  /* charge complete / pack full */
#define SWARM_DOCK_RANGE_UNKNOWN         0xFFFFu

typedef struct SWARM_PACKED {                    /* 34 bytes */
    uint32_t magic;                /* SWARM_MAGIC_DOCK_NAV */
    uint8_t  version;              /* SWARM_VERSION */
    uint8_t  drone_id;             /* assigned drone, 0xFF = broadcast */
    uint8_t  flags;                /* SWARM_DOCK_NAV_FLAG_* */
    uint8_t  dock_id;              /* pad / beacon identifier */
    uint16_t seq;
    uint32_t timestamp_ms;
    int16_t  x_cm;                 /* dock centre relative to launch origin */
    int16_t  y_cm;                 /* + left */
    int16_t  z_cm;                 /* + up (pad surface usually 0) */
    int16_t  beacon_bearing_cdeg;  /* heading drone -> dock, centideg */
    uint16_t beacon_range_cm;      /* horizontal range, SWARM_DOCK_RANGE_UNKNOWN */
    int16_t  beacon_rssi_dbm;      /* beacon receiver signal strength */
    uint16_t pad_radius_cm;        /* valid landing zone radius, 0 = default */
    uint16_t charge_voltage_mv;    /* pack voltage at dock / charger */
    int16_t  charge_current_ma;    /* + = charging current */
    uint16_t crc16;                /* over bytes [0..31] */
} DockNavPacket;

/* Fiber-payload pairing and tracking channel.
 * Payload -> FC: HELLO/RESPONSE/TRACK; FC -> payload: CHALLENGE/PAIR_CONFIRM.
 * The PAIR response is a 16-byte truncated HMAC-SHA256 over the 8-byte
 * challenge plus payload_id/drone_id/firmware identity. */
#define SWARM_FIBER_PAIR_STATE_HELLO       1u
#define SWARM_FIBER_PAIR_STATE_CHALLENGE   2u
#define SWARM_FIBER_PAIR_STATE_RESPONSE    3u
#define SWARM_FIBER_PAIR_STATE_PAIRED      4u
#define SWARM_FIBER_PAIR_STATE_LOST        5u

#define SWARM_FIBER_PAIR_FLAG_HMAC_PROVEN  0x01u
#define SWARM_FIBER_PAIR_FLAG_CAPTURE_READY 0x02u
#define SWARM_FIBER_PAIR_FLAG_SHARED_VISION 0x04u
#define SWARM_FIBER_PAIR_FLAG_OVERCURRENT  0x80u

typedef struct SWARM_PACKED {                    /* 48 bytes */
    uint32_t magic;            /* SWARM_MAGIC_FIBER_PAIR */
    uint8_t  version;
    uint8_t  payload_id;
    uint8_t  drone_id;
    uint8_t  state;            /* SWARM_FIBER_PAIR_STATE_* */
    uint8_t  flags;
    uint16_t seq;
    uint32_t timestamp_ms;
    uint8_t  challenge[8];
    uint8_t  response[16];     /* truncated HMAC-SHA256 */
    uint16_t firmware_version;
    uint16_t battery_mv;
    uint8_t  reserved0;
    uint8_t  reserved1;
    uint8_t  pad;
    uint16_t crc16;
} FiberPairPacket;

#define SWARM_FIBER_TRACK_STATE_SEARCH  1u
#define SWARM_FIBER_TRACK_STATE_LOCKED  2u
#define SWARM_FIBER_TRACK_STATE_LOST    3u

#define SWARM_FIBER_TRACK_FLAG_VALID       0x01u
#define SWARM_FIBER_TRACK_FLAG_LINE_VALID  0x02u
#define SWARM_FIBER_TRACK_FLAG_IR_VALID    0x04u
#define SWARM_FIBER_TRACK_FLAG_TENSION_OK  0x08u
#define SWARM_FIBER_TRACK_FLAG_ALERT       0x80u

#define SWARM_FIBER_KIND_UNKNOWN 0u
#define SWARM_FIBER_KIND_GLASS   1u
#define SWARM_FIBER_KIND_PLASTIC 2u
#define SWARM_FIBER_KIND_COATED  3u

typedef struct SWARM_PACKED {                    /* 34 bytes */
    uint32_t magic;            /* SWARM_MAGIC_FIBER_TRACK */
    uint8_t  version;
    uint8_t  payload_id;
    uint8_t  drone_id;
    uint8_t  state;
    uint8_t  flags;
    uint16_t seq;
    uint32_t timestamp_ms;
    uint8_t  confidence;       /* 0..100 */
    uint8_t  fiber_kind;
    int16_t  line_x_cm;
    int16_t  line_y_cm;
    int16_t  angle_mdeg;
    int16_t  tension_milli;
    int16_t  ir_power_db_x10;
    uint16_t range_mm;
    int16_t  bearing_mdeg;
    uint8_t  reserved;
    uint16_t crc16;
} FiberTrackPacket;

#define SWARM_ACOUSTIC_PATTERN_ACK                 0u
#define SWARM_ACOUSTIC_PATTERN_TARGET_FOUND        1u
#define SWARM_ACOUSTIC_PATTERN_LINK_LOST           2u
#define SWARM_ACOUSTIC_PATTERN_MOTHERSHIP_OFFLINE  3u
#define SWARM_ACOUSTIC_PATTERN_LOW_BATTERY         4u
#define SWARM_ACOUSTIC_PATTERN_ESTOP               5u
#define SWARM_ACOUSTIC_PATTERN_ECHO_PING           6u

#define SWARM_ACOUSTIC_STATUS_FLAG_VALID           0x01u
#define SWARM_ACOUSTIC_STATUS_FLAG_ACK             0x02u

typedef struct SWARM_PACKED {                    /* 24 bytes */
    uint32_t magic;            /* SWARM_MAGIC_ACOUSTIC_STATUS */
    uint8_t  version;
    uint8_t  drone_id;
    uint8_t  pattern;
    uint8_t  flags;
    uint16_t seq;
    uint32_t timestamp_ms;
    uint16_t duration_ms;
    uint16_t tone_hz;
    uint16_t confidence;
    uint32_t reserved0;
    uint32_t reserved1;
    uint16_t crc16;
} AcousticStatusPacket;

#define SWARM_ACOUSTIC_ECHO_FLAG_VALID       0x01u
#define SWARM_ACOUSTIC_ECHO_FLAG_RANGE_VALID 0x02u
#define SWARM_ACOUSTIC_ECHO_FLAG_ACK         0x04u

typedef struct SWARM_PACKED {                    /* 24 bytes */
    uint32_t magic;            /* SWARM_MAGIC_ACOUSTIC_ECHO */
    uint8_t  version;
    uint8_t  drone_id;
    uint8_t  receiver_id;
    uint8_t  flags;
    uint16_t seq;
    uint32_t timestamp_ms;
    uint32_t ping_timestamp_ms;
    uint32_t delay_us;
    uint16_t range_mm;
    uint8_t  confidence;
    uint8_t  snr_db;
    uint16_t crc16;
} AcousticEchoPacket;

typedef struct SWARM_PACKED {                    /* 32 bytes */
    uint32_t magic;            /* SWARM_MAGIC_MISSION_LEASE */
    uint8_t  version;
    uint8_t  drone_id;         /* 0xFF = broadcast */
    uint8_t  task_type;        /* SWARM_LEASE_TASK_* */
    uint8_t  sector_id;
    uint8_t  backup_sector_id;
    uint8_t  flags;            /* SWARM_LEASE_FLAG_* */
    uint16_t epoch;            /* higher wins; stale leases ignored */
    uint16_t seq;
    uint16_t altitude_layer_mm;
    uint16_t lease_ttl_s;      /* 0 = whole sortie */
    uint16_t time_slot_period_s;
    uint32_t issued_at_ms;
    uint32_t mission_id;
    uint8_t  time_slot;
    uint8_t  battery_policy;   /* SWARM_BATTERY_POLICY_* */
    uint16_t crc16;            /* over bytes [0..29] */
} MissionLeasePacket;

/* CAM -> server: target selectivity / ASSESS observation.  Sits on the
 * telemetry uplink with CRC16 and monotonic seq (replay/dup protection).
 * Non-threat states (white flag / dropped weapon / civilian) release shared
 * claims and stop attack/local-guide targeting; ARMED keeps/restores threat. */
#define SWARM_ASSESS_STATE_UNKNOWN        0u
#define SWARM_ASSESS_STATE_ARMED          1u  /* weapon / hostile silhouette */
#define SWARM_ASSESS_STATE_WHITE_FLAG     2u  /* surrender flag recognised */
#define SWARM_ASSESS_STATE_DROPPED_WEAPON 3u  /* weapon dropped, no flag */
#define SWARM_ASSESS_STATE_CIVILIAN       4u  /* unarmed non-combatant */

#define SWARM_ASSESS_FLAG_VALID           0x01u
#define SWARM_ASSESS_FLAG_TARGET_FOUND    0x02u
#define SWARM_ASSESS_FLAG_SURRENDER       0x04u  /* non-threat: release claims */
#define SWARM_ASSESS_FLAG_RE_ARM          0x08u  /* threat after surrender */

typedef struct SWARM_PACKED {                    /* 34 bytes */
    uint32_t magic;            /* SWARM_MAGIC_ASSESS */
    uint8_t  version;
    uint8_t  drone_id;
    uint8_t  state;            /* SWARM_ASSESS_STATE_* */
    uint8_t  target_type;      /* TARGET_TYPE_* used by CAM */
    uint8_t  flags;            /* SWARM_ASSESS_FLAG_* */
    uint8_t  confidence;       /* 0..100 % */
    uint16_t seq;              /* replay / duplicate protection */
    uint32_t timestamp_ms;     /* CAM uptime */
    int16_t  err_x_milli;      /* normalized -1000..+1000, + = right */
    int16_t  err_y_milli;      /* normalized -1000..+1000, + = down */
    uint16_t dist_mm;
    uint16_t bbox_x;
    uint16_t bbox_y;
    uint16_t bbox_w;
    uint16_t bbox_h;
    uint8_t  reserved0;
    uint8_t  reserved1;
    uint16_t crc16;            /* over bytes [0..31] */
} AssessmentPacket;

/* Server -> interceptor: radar-derived intercept order.  Coordinates are
 * relative to the radar node (x forward, y left, z up); cm resolution keeps
 * the packet compact and covers >300 m.  The server sends it to the CAM on
 * the control UDP port (with HMAC); the CAM forwards it to the FC over UART. */
#define SWARM_RADAR_INTERCEPT_FLAG_VALID   0x01u
#define SWARM_RADAR_INTERCEPT_FLAG_ENGAGE  0x02u
#define SWARM_RADAR_INTERCEPT_FLAG_UAV     0x04u
#define SWARM_RADAR_INTERCEPT_FLAG_HUMAN   0x08u

typedef struct SWARM_PACKED {                    /* 32 bytes */
    uint32_t magic;            /* SWARM_MAGIC_RADAR_INTERCEPT */
    uint8_t  version;
    uint8_t  drone_id;         /* assigned interceptor, 0xFF = broadcast */
    uint8_t  node_id;          /* radar node */
    uint8_t  target_id;        /* low 8 bits of radar target id */
    uint8_t  flags;            /* SWARM_RADAR_INTERCEPT_FLAG_* */
    uint8_t  target_class;     /* SWARM_RADAR_CLASS_* */
    uint16_t seq;
    uint32_t timestamp_ms;
    int16_t  x_cm;             /* target position relative to radar node */
    int16_t  y_cm;             /* + left */
    int16_t  z_cm;             /* + up */
    int16_t  vx_cms;           /* target velocity, forward */
    int16_t  vy_cms;           /* target velocity, left */
    uint16_t range_cm;         /* slant range */
    uint8_t  confidence;       /* 0..100 % */
    uint8_t  reserved;
    uint16_t crc16;            /* over bytes [0..29] */
} RadarInterceptPacket;

typedef struct SWARM_PACKED {                    /* 26 bytes */
    uint32_t magic;            /* SWARM_MAGIC_MAG_DETECT */
    uint8_t  version;
    uint8_t  flags;            /* SWARM_MAG_DETECT_FLAG_* */
    uint8_t  trend;            /* SWARM_MAG_DETECT_TREND_* */
    uint8_t  confidence;       /* 0..100 % */
    uint16_t seq;
    uint32_t timestamp_ms;     /* detector uptime */
    uint16_t peak_freq_hz;     /* dominant peak, 400..4000 Hz */
    int16_t  snr_db_x10;       /* peak / median noise floor, 0.1 dB */
    int16_t  amplitude_db_x10; /* peak amplitude, dBFS x10 */
    int16_t  noise_floor_db_x10;
    uint16_t peak_raw;         /* normalized amplitude in ADC counts */
    uint16_t crc16;            /* over bytes [0..23] */
} MagDetectPacket;

/* -------------------------------------------------------------------------- */
/*  Compile-time contract checks                                              */
/* -------------------------------------------------------------------------- */

SWARM_STATIC_ASSERT(sizeof(ControlPacket) == 24, "ControlPacket must be 24 bytes");
SWARM_STATIC_ASSERT(sizeof(TelemetryPacket) == 86, "TelemetryPacket must be 86 bytes");
SWARM_STATIC_ASSERT(sizeof(SwarmBeaconPacket) == 32, "SwarmBeaconPacket must be 32 bytes");
SWARM_STATIC_ASSERT(sizeof(VideoChunkHeader) == 22, "VideoChunkHeader must be 22 bytes");
SWARM_STATIC_ASSERT(sizeof(VideoChunkPacket) == 22 + SWARM_VIDEO_CHUNK_MAX,
                    "VideoChunkPacket size mismatch");
SWARM_STATIC_ASSERT(sizeof(CamConfigPacket) == 20, "CamConfigPacket must be 20 bytes");
SWARM_STATIC_ASSERT(sizeof(CamStatusPacket) == 24, "CamStatusPacket must be 24 bytes");
SWARM_STATIC_ASSERT(sizeof(MissionTargetPacket) == 32, "MissionTargetPacket must be 32 bytes");
SWARM_STATIC_ASSERT(sizeof(SwarmMissionPacket) == 32, "SwarmMissionPacket must be 32 bytes");
SWARM_STATIC_ASSERT(sizeof(SwarmIrFrame) == 60, "SwarmIrFrame must be 60 bytes");
SWARM_STATIC_ASSERT(sizeof(SwarmRelayPacket) == 106, "SwarmRelayPacket layout changed");
SWARM_STATIC_ASSERT(offsetof(ControlPacket, crc16) == 22, "ControlPacket CRC offset");
SWARM_STATIC_ASSERT(offsetof(TelemetryPacket, crc16) == 84, "TelemetryPacket CRC offset");
SWARM_STATIC_ASSERT(offsetof(VideoChunkHeader, crc16) == 20, "VideoChunkHeader CRC offset");
SWARM_STATIC_ASSERT(offsetof(SwarmBeaconPacket, crc16) == 30, "SwarmBeaconPacket CRC offset");
SWARM_STATIC_ASSERT(offsetof(SwarmIrFrame, crc16) == 58, "SwarmIrFrame CRC offset");
SWARM_STATIC_ASSERT(sizeof(WifiCsiPacket) == 154, "WifiCsiPacket must be 154 bytes");
SWARM_STATIC_ASSERT(offsetof(WifiCsiPacket, crc16) == 152, "WifiCsiPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(WifiCsiProbePacket) == 10, "WifiCsiProbePacket must be 10 bytes");
SWARM_STATIC_ASSERT(sizeof(MagDetectPacket) == 26, "MagDetectPacket must be 26 bytes");
SWARM_STATIC_ASSERT(offsetof(MagDetectPacket, crc16) == 24, "MagDetectPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(MagUnifiedPacket) == 36, "MagUnifiedPacket must be 36 bytes");
SWARM_STATIC_ASSERT(offsetof(MagUnifiedPacket, crc16) == 34, "MagUnifiedPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(TelemetryRpmPacket) == 24, "TelemetryRpmPacket must be 24 bytes");
SWARM_STATIC_ASSERT(offsetof(TelemetryRpmPacket, crc16) == 22, "TelemetryRpmPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(RadarTrackPacket) == 50, "RadarTrackPacket must be 50 bytes");
SWARM_STATIC_ASSERT(offsetof(RadarTrackPacket, crc16) == 48, "RadarTrackPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(RadarStatusPacket) == 42, "RadarStatusPacket must be 42 bytes");
SWARM_STATIC_ASSERT(offsetof(RadarStatusPacket, crc16) == 40, "RadarStatusPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(RadarInterceptPacket) == 32, "RadarInterceptPacket must be 32 bytes");
SWARM_STATIC_ASSERT(offsetof(RadarInterceptPacket, crc16) == 30, "RadarInterceptPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(MissionLeasePacket) == 32, "MissionLeasePacket must be 32 bytes");
SWARM_STATIC_ASSERT(offsetof(MissionLeasePacket, crc16) == 30, "MissionLeasePacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(AssessmentPacket) == 34, "AssessmentPacket must be 34 bytes");
SWARM_STATIC_ASSERT(offsetof(AssessmentPacket, crc16) == 32, "AssessmentPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(DockNavPacket) == 34, "DockNavPacket must be 34 bytes");
SWARM_STATIC_ASSERT(offsetof(DockNavPacket, crc16) == 32, "DockNavPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(AcousticStatusPacket) == 30, "AcousticStatusPacket must be 30 bytes");
SWARM_STATIC_ASSERT(offsetof(AcousticStatusPacket, crc16) == 28, "AcousticStatusPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(AcousticEchoPacket) == 28, "AcousticEchoPacket must be 28 bytes");
SWARM_STATIC_ASSERT(offsetof(AcousticEchoPacket, crc16) == 26, "AcousticEchoPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(FiberPairPacket) == 48, "FiberPairPacket must be 48 bytes");
SWARM_STATIC_ASSERT(offsetof(FiberPairPacket, crc16) == 46, "FiberPairPacket CRC offset");
SWARM_STATIC_ASSERT(sizeof(FiberTrackPacket) == 34, "FiberTrackPacket must be 34 bytes");
SWARM_STATIC_ASSERT(offsetof(FiberTrackPacket, crc16) == 32, "FiberTrackPacket CRC offset");

/* -------------------------------------------------------------------------- */
/*  CRC16-CCITT (poly 0x1021, init 0xFFFF, no final xor)                      */
/* -------------------------------------------------------------------------- */

static const uint16_t kSwarmCrc16Table[256] = {
    0x0000, 0x1021, 0x2042, 0x3063, 0x4084, 0x50A5, 0x60C6, 0x70E7,
    0x8108, 0x9129, 0xA14A, 0xB16B, 0xC18C, 0xD1AD, 0xE1CE, 0xF1EF,
    0x1231, 0x0210, 0x3273, 0x2252, 0x52B5, 0x4294, 0x72F7, 0x62D6,
    0x9339, 0x8318, 0xB37B, 0xA35A, 0xD3BD, 0xC39C, 0xF3FF, 0xE3DE,
    0x2462, 0x3443, 0x0420, 0x1401, 0x64E6, 0x74C7, 0x44A4, 0x5485,
    0xA56A, 0xB54B, 0x8528, 0x9509, 0xE5EE, 0xF5CF, 0xC5AC, 0xD58D,
    0x3653, 0x2672, 0x1611, 0x0630, 0x76D7, 0x66F6, 0x5695, 0x46B4,
    0xB75B, 0xA77A, 0x9719, 0x8738, 0xF7DF, 0xE7FE, 0xD79D, 0xC7BC,
    0x48C4, 0x58E5, 0x6886, 0x78A7, 0x0840, 0x1861, 0x2802, 0x3823,
    0xC9CC, 0xD9ED, 0xE98E, 0xF9AF, 0x8948, 0x9969, 0xA90A, 0xB92B,
    0x5AF5, 0x4AD4, 0x7AB7, 0x6A96, 0x1A71, 0x0A50, 0x3A33, 0x2A12,
    0xDBFD, 0xCBDC, 0xFBBF, 0xEB9E, 0x9B79, 0x8B58, 0xBB3B, 0xAB1A,
    0x6CA6, 0x7C87, 0x4CE4, 0x5CC5, 0x2C22, 0x3C03, 0x0C60, 0x1C41,
    0xEDAE, 0xFD8F, 0xCDEC, 0xDDCD, 0xAD2A, 0xBD0B, 0x8D68, 0x9D49,
    0x7E97, 0x6EB6, 0x5ED5, 0x4EF4, 0x3E13, 0x2E32, 0x1E51, 0x0E70,
    0xFF9F, 0xEFBE, 0xDFDD, 0xCFFC, 0xBF1B, 0xAF3A, 0x9F59, 0x8F78,
    0x9188, 0x81A9, 0xB1CA, 0xA1EB, 0xD10C, 0xC12D, 0xF14E, 0xE16F,
    0x1080, 0x00A1, 0x30C2, 0x20E3, 0x5004, 0x4025, 0x7046, 0x6067,
    0x83B9, 0x9398, 0xA3FB, 0xB3DA, 0xC33D, 0xD31C, 0xE37F, 0xF35E,
    0x02B1, 0x1290, 0x22F3, 0x32D2, 0x4235, 0x5214, 0x6277, 0x7256,
    0xB5EA, 0xA5CB, 0x95A8, 0x8589, 0xF56E, 0xE54F, 0xD52C, 0xC50D,
    0x34E2, 0x24C3, 0x14A0, 0x0481, 0x7466, 0x6447, 0x5424, 0x4405,
    0xA7DB, 0xB7FA, 0x8799, 0x97B8, 0xE75F, 0xF77E, 0xC71D, 0xD73C,
    0x26D3, 0x36F2, 0x0691, 0x16B0, 0x6657, 0x7676, 0x4615, 0x5634,
    0xD94C, 0xC96D, 0xF90E, 0xE92F, 0x99C8, 0x89E9, 0xB98A, 0xA9AB,
    0x5844, 0x4865, 0x7806, 0x6827, 0x18C0, 0x08E1, 0x3882, 0x28A3,
    0xCB7D, 0xDB5C, 0xEB3F, 0xFB1E, 0x8BF9, 0x9BD8, 0xABBB, 0xBB9A,
    0x4A75, 0x5A54, 0x6A37, 0x7A16, 0x0AF1, 0x1AD0, 0x2AB3, 0x3A92,
    0xFD2E, 0xED0F, 0xDD6C, 0xCD4D, 0xBDAA, 0xAD8B, 0x9DE8, 0x8DC9,
    0x7C26, 0x6C07, 0x5C64, 0x4C45, 0x3CA2, 0x2C83, 0x1CE0, 0x0CC1,
    0xEF1F, 0xFF3E, 0xCF5D, 0xDF7C, 0xAF9B, 0xBFBA, 0x8FD9, 0x9FF8,
    0x6E17, 0x7E36, 0x4E55, 0x5E74, 0x2E93, 0x3EB2, 0x0ED1, 0x1EF0,
};

static inline uint16_t swarm_crc16_update(uint16_t crc, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i) {
        crc = (uint16_t)((crc << 8) ^ kSwarmCrc16Table[((crc >> 8) ^ p[i]) & 0xFFu]);
    }
    return crc;
}

static inline uint16_t swarm_crc16(const void *data, size_t len) {
    return swarm_crc16_update(0xFFFFu, data, len);
}

static inline uint16_t swarm_crc16_prefix(const void *packet, size_t crc_offset) {
    return swarm_crc16(packet, crc_offset);
}

static inline uint16_t swarm_video_crc16(const VideoChunkHeader *hdr, const uint8_t *payload) {
    uint16_t crc = swarm_crc16_prefix(hdr, offsetof(VideoChunkHeader, crc16));
    if (hdr->payload_len > 0u) {
        crc = swarm_crc16_update(crc, payload, hdr->payload_len);
    }
    return crc;
}

static inline uint16_t swarm_relay_crc16(const SwarmRelayPacket *pkt) {
    uint16_t crc = swarm_crc16_prefix(pkt, offsetof(SwarmRelayPacket, payload));
    size_t len = pkt->payload_len;
    if (len > SWARM_RELAY_PAYLOAD_MAX) {
        len = SWARM_RELAY_PAYLOAD_MAX;
    }
    if (len > 0u) {
        crc = swarm_crc16_update(crc, pkt->payload, len);
    }
    return crc;
}

static inline uint16_t swarm_uart_frame_crc16(uint8_t type, const uint8_t *payload, uint16_t len) {
    uint8_t len_le[2] = {(uint8_t)(len & 0xFFu), (uint8_t)((len >> 8) & 0xFFu)};
    uint16_t crc = swarm_crc16_update(0xFFFFu, &type, 1u);
    crc = swarm_crc16_update(crc, len_le, 2u);
    if (len > 0u) {
        crc = swarm_crc16_update(crc, payload, len);
    }
    return crc;
}

/* -------------------------------------------------------------------------- */
/*  Packet validation helpers                                                 */
/* -------------------------------------------------------------------------- */


static inline uint8_t swarm_battery_policy_from_control(const ControlPacket *p) {
    return (uint8_t)(p->reserved & SWARM_BATTERY_POLICY_MASK);
}

static inline uint8_t swarm_battery_policy_from_mission(const MissionTargetPacket *p) {
    return (uint8_t)(p->reserved & SWARM_BATTERY_POLICY_MASK);
}

static inline int swarm_validate_control(const ControlPacket *p) {
    return p->magic == SWARM_MAGIC_CTRL && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(ControlPacket, crc16));
}

static inline int swarm_validate_telemetry(const TelemetryPacket *p) {
    return p->magic == SWARM_MAGIC_TELEM && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(TelemetryPacket, crc16));
}

static inline int swarm_validate_beacon(const SwarmBeaconPacket *p) {
    return p->magic == SWARM_MAGIC_BEACON && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(SwarmBeaconPacket, crc16));
}

static inline int swarm_validate_video(const VideoChunkHeader *h, const uint8_t *payload) {
    return h->magic == SWARM_MAGIC_VIDEO && h->version == SWARM_VERSION &&
           h->payload_len <= SWARM_VIDEO_CHUNK_MAX &&
           h->crc16 == swarm_video_crc16(h, payload);
}

static inline int swarm_validate_cam_config(const CamConfigPacket *p) {
    return p->magic == SWARM_MAGIC_CAM_CFG && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(CamConfigPacket, crc16));
}

static inline int swarm_validate_cam_status(const CamStatusPacket *p) {
    return p->magic == SWARM_MAGIC_CAM_STATUS && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(CamStatusPacket, crc16));
}

static inline int swarm_validate_mission_target(const MissionTargetPacket *p) {
    return p->magic == SWARM_MAGIC_MISSION_TARGET && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(MissionTargetPacket, crc16));
}

static inline int swarm_validate_swarm_mission(const SwarmMissionPacket *p) {
    return p->magic == SWARM_MAGIC_SWARM_MISSION && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(SwarmMissionPacket, crc16));
}

static inline int swarm_validate_ir_frame(const SwarmIrFrame *p) {
    return p->magic == SWARM_MAGIC_IR_FRAME && p->version == SWARM_VERSION &&
           p->payload_len <= SWARM_IR_PAYLOAD_MAX &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(SwarmIrFrame, crc16));
}

static inline int swarm_validate_relay(const SwarmRelayPacket *p) {
    if (p->magic != SWARM_MAGIC_RELAY || p->version != SWARM_VERSION ||
        p->payload_len > SWARM_RELAY_PAYLOAD_MAX) {
        return 0;
    }
    return p->crc16 == swarm_relay_crc16(p);
}

static inline int swarm_validate_csi(const WifiCsiPacket *p) {
    return p->magic == SWARM_MAGIC_CSI && p->version == SWARM_VERSION &&
           p->n_subcarriers <= SWARM_CSI_MAX_SUBCARRIERS &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(WifiCsiPacket, crc16));
}

static inline int swarm_validate_csi_probe(const WifiCsiProbePacket *p) {
    return p->magic == SWARM_MAGIC_CSI_PROBE && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(WifiCsiProbePacket, crc16));
}

static inline int swarm_validate_mag_detect(const MagDetectPacket *p) {
    return p->magic == SWARM_MAGIC_MAG_DETECT && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(MagDetectPacket, crc16));
}

static inline int swarm_validate_mag_unified(const MagUnifiedPacket *p) {
    return p->magic == SWARM_MAGIC_MAG_UNIFIED && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(MagUnifiedPacket, crc16));
}

static inline int swarm_validate_rpm_telemetry(const TelemetryRpmPacket *p) {
    return p->magic == SWARM_MAGIC_RPM_TELEMETRY && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(TelemetryRpmPacket, crc16));
}

static inline int swarm_validate_radar_track(const RadarTrackPacket *p) {
    return p->magic == SWARM_MAGIC_RADAR_TRACK && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(RadarTrackPacket, crc16)) &&
           p->source <= 2u &&
           p->target_class <= 3u &&
           p->confidence <= 100u &&
           p->range_mm <= 100000u &&
           p->azimuth_mdeg >= -180000 && p->azimuth_mdeg <= 180000 &&
           p->elevation_mdeg >= -90000 && p->elevation_mdeg <= 90000 &&
           p->velocity_mm_s >= -30000 && p->velocity_mm_s <= 30000 &&
           p->snr_db_x10 >= -1000 && p->snr_db_x10 <= 1000 &&
           (p->rcs_dbsm_x10 == (int16_t)0x8000 ||
            (p->rcs_dbsm_x10 >= -1000 && p->rcs_dbsm_x10 <= 1000));
}

static inline int swarm_validate_radar_status(const RadarStatusPacket *p) {
    return p->magic == SWARM_MAGIC_RADAR_STATUS && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(RadarStatusPacket, crc16));
}

static inline int swarm_validate_radar_intercept(const RadarInterceptPacket *p) {
    return p->magic == SWARM_MAGIC_RADAR_INTERCEPT && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(RadarInterceptPacket, crc16));
}

static inline int swarm_validate_mission_lease(const MissionLeasePacket *p) {
    return p->magic == SWARM_MAGIC_MISSION_LEASE && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(MissionLeasePacket, crc16));
}

static inline int swarm_validate_assess(const AssessmentPacket *p) {
    return p->magic == SWARM_MAGIC_ASSESS && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(AssessmentPacket, crc16));
}

static inline int swarm_validate_dock_nav(const DockNavPacket *p) {
    return p->magic == SWARM_MAGIC_DOCK_NAV && p->version == SWARM_VERSION &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(DockNavPacket, crc16));
}

static inline int swarm_validate_fiber_pair(const FiberPairPacket *p) {
    return p->magic == SWARM_MAGIC_FIBER_PAIR && p->version == SWARM_VERSION &&
           p->state >= SWARM_FIBER_PAIR_STATE_HELLO &&
           p->state <= SWARM_FIBER_PAIR_STATE_LOST &&
           p->payload_id != 0 &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(FiberPairPacket, crc16));
}

static inline int swarm_validate_fiber_track(const FiberTrackPacket *p) {
    return p->magic == SWARM_MAGIC_FIBER_TRACK && p->version == SWARM_VERSION &&
           p->state >= SWARM_FIBER_TRACK_STATE_SEARCH &&
           p->state <= SWARM_FIBER_TRACK_STATE_LOST &&
           p->confidence <= 100u &&
           p->fiber_kind <= SWARM_FIBER_KIND_COATED &&
           p->range_mm <= 10000u &&
           p->bearing_mdeg >= -180000 && p->bearing_mdeg <= 180000 &&
           p->tension_milli >= -1000 && p->tension_milli <= 10000 &&
           p->crc16 == swarm_crc16_prefix(p, offsetof(FiberTrackPacket, crc16));
}

static inline int swarm_assess_is_non_threat(uint8_t state) {
    return state == SWARM_ASSESS_STATE_WHITE_FLAG ||
           state == SWARM_ASSESS_STATE_DROPPED_WEAPON ||
           state == SWARM_ASSESS_STATE_CIVILIAN;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SWARM_PROTOCOL_H */
