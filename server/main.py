"""SWARM server entry point: UDP engine, frame assembler, vision, coordinator, HUD."""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import signal
import time
from collections import deque
from typing import Dict, Optional, Tuple

try:
    from . import config as _config_module
except ImportError:
    import config as _config_module

from protocol import (
    DEFAULT_AUTH_KEY,
    MISSION_FLAG_TARGET_FOUND,
    SwarmBeaconPacket,
    SwarmMissionPacket,
    unpack_sim_opponents,
)

try:
    from .frame_assembler import AssembledFrame, FrameAssembler
    from .hud_dashboard import HudDashboard
    from .net_udp import NetworkEngine
    from .radar_tracking import RadarTracker
    from .swarm_coordinator import SwarmCoordinator
    from .vision_engine import VisionEngine
    from .web_console import WebConsole
    from .wifi_sensing import WifiSensingEngine
except ImportError:
    from frame_assembler import AssembledFrame, FrameAssembler
    from hud_dashboard import HudDashboard
    from net_udp import NetworkEngine
    from radar_tracking import RadarTracker
    from swarm_coordinator import SwarmCoordinator
    from vision_engine import VisionEngine
    from web_console import WebConsole
    from wifi_sensing import WifiSensingEngine

log = logging.getLogger("server")


class FrameProcessor:
    """Offloads vision inference to a thread and keeps only latest frame/drone."""

    def __init__(self, cfg: _config_module.Config, vision: VisionEngine,
                 coordinator: SwarmCoordinator) -> None:
        self.cfg = cfg
        self.vision = vision
        self.coordinator = coordinator
        self.pending: Dict[int, AssembledFrame] = {}
        self.frames: Dict[int, object] = {}
        self._wake = asyncio.Event()
        self._stop = False
        max_workers = 1 if cfg.vision_mode == "yolo" else 2
        self._executor = ThreadPoolExecutor(max_workers=max_workers,
                                            thread_name_prefix="vision")
        self.dropped_frames = 0
        self.last_latency_s: Optional[float] = None
        self._cam_clock: Dict[int, dict] = {}

    def submit(self, frame: AssembledFrame) -> None:
        if frame.image is None and not frame.jpeg:
            return
        if frame.drone_id in self.pending:
            self.dropped_frames += 1
        self.pending[frame.drone_id] = frame
        self._wake.set()

    def _decode_and_detect(self, frame: AssembledFrame):
        image = frame.image
        if image is None:
            image = FrameAssembler.decode_jpeg(frame.jpeg)
        if image is None:
            return None, None
        return image, self.vision.detect(image)

    def stop(self) -> None:
        self._stop = True
        self._wake.set()

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._stop:
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            self._wake.clear()
            while self.pending and not self._stop:
                drone_id = next(iter(self.pending))
                frame = self.pending.pop(drone_id)
                try:
                    image, det = await loop.run_in_executor(
                        self._executor, self._decode_and_detect, frame)
                except Exception:
                    log.exception("Vision inference failed for drone %s", drone_id)
                    continue
                if image is None or det is None:
                    continue
                self.coordinator.update_detection(drone_id, det, time.monotonic())
                self.frames[drone_id] = image
                self._track_latency(drone_id, frame)
                # Bound HUD cache.
                if len(self.frames) > 16:
                    oldest = next(iter(self.frames))
                    self.frames.pop(oldest, None)

    def _track_latency(self, drone_id: int, frame) -> None:
        """Estimate capture->display latency from the CAM millis stamp.

        The CAM puts the low 16 bits of its uptime in VideoChunkHeader.reserved;
        unwrap consecutive samples and anchor the clock on the first frame.
        """
        now = time.monotonic()
        raw = int(getattr(frame, "cam_ms", 0)) & 0x1FFFF
        state = self._cam_clock.get(drone_id)
        if state is None:
            state = {"last_raw": raw, "unwrapped": raw,
                     "samples": deque(maxlen=60)}
            self._cam_clock[drone_id] = state
        else:
            state["unwrapped"] += (raw - state["last_raw"]) & 0x1FFFF
            state["last_raw"] = raw
        # Arrival time minus CAM stamp; the minimum over the last ~25 s removes
        # the constant clock offset and slow drift, leaving queue/transport
        # delay as the positive residual.
        sample = now - state["unwrapped"] / 1000.0
        state["samples"].append(sample)
        latency = sample - min(state["samples"])
        self.last_latency_s = max(0.0, min(60.0, latency))

    def close(self) -> None:
        self.stop()
        try:
            self._executor.shutdown(wait=False)
        except Exception:
            pass


class SwarmServerApp:
    def __init__(self, cfg: _config_module.Config) -> None:
        self.cfg = cfg
        self.assembler = FrameAssembler(
            timeout_s=cfg.frame_timeout_s,
            max_pending_frames=cfg.max_pending_frames,
            max_frame_bytes=cfg.max_frame_bytes,
        )
        self.vision = VisionEngine(cfg)
        self.coordinator = SwarmCoordinator(cfg)
        self.wifi_sensing = WifiSensingEngine(cfg)
        self.radar = RadarTracker(cfg)
        self.hud = HudDashboard(cfg, self.coordinator, self.vision,
                                wifi_sensing=self.wifi_sensing)
        self.network = NetworkEngine(
            cfg,
            on_video=self._on_video,
            on_telemetry=self._on_telemetry,
            on_cam_status=self._on_cam_status,
            on_relay=self._on_relay,
            on_swarm_packet=self._on_swarm_packet,
            on_csi=self._on_csi,
            on_radar=self._on_radar,
            on_assess=self._on_assess,
        )
        self.coordinator.send_datagram = lambda ip, data: self.network.send_to(
            ip, data, cfg.control_port)

        self.frame_processor: Optional[FrameProcessor] = None
        self.web = WebConsole(
            cfg, self.coordinator, self.wifi_sensing,
            radar=self.radar,
            frames_getter=lambda: (self.frame_processor.frames
                                   if self.frame_processor is not None else {}),
            latency_getter=lambda: (self.frame_processor.last_latency_s
                                    if self.frame_processor is not None else None))
        self.stop_event: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._auto_arm_since: Optional[float] = None
        self._auto_armed = False
        self._video_fps = max(1, int(cfg.search_fps))
        self._video_next_eval = 0.0

    # ------------------------------------------------------------- callbacks
    def _on_video(self, data: bytes, addr: Tuple[str, int]) -> None:
        # Decode JPEG on the vision worker thread, not in the UDP callback.
        frame = self.assembler.feed(data, addr, decode=False)
        if frame is None:
            return
        self.coordinator.register_video(frame.drone_id, addr[0], time.monotonic())
        if self.frame_processor is not None:
            self.frame_processor.submit(frame)

    def _on_telemetry(self, pkt, addr: Tuple[str, int], relayed: bool) -> None:
        self.coordinator.on_telemetry(pkt, addr[0], time.monotonic())

    def _on_cam_status(self, pkt, addr: Tuple[str, int], relayed: bool) -> None:
        self.coordinator.on_cam_status(pkt, addr[0], time.monotonic())

    def _on_assess(self, pkt, addr: Tuple[str, int]) -> None:
        now = time.monotonic()
        info = self.coordinator.ingest_assessment(pkt, addr[0], now)
        if info is None:
            return
        if not (info.get("changed") or info.get("released") or
                info.get("rearmed")):
            return
        did = int(info["drone_id"])
        label = str(info["label"])
        conf = int(info["confidence"])
        if info.get("rearmed"):
            text = f"ASSESS d{did}: {label} — повторная агрессия, контакт восстановлен"
        elif info.get("non_threat"):
            text = f"ASSESS d{did}: {label} — контакт снят (non-threat)"
        else:
            text = f"ASSESS d{did}: {label} conf={conf}%"
        log.info("[ASSESS] drone=%d state=%s prev=%s conf=%d%% target_type=%d "
                 "non_threat=%s released=%s rearmed=%s contact=%s",
                 did, label, str(info.get("previous_state")), conf,
                 int(info.get("target_type", 0)), bool(info.get("non_threat")),
                 bool(info.get("released")), bool(info.get("rearmed")),
                 bool(info.get("contact_active")))
        self.web.add_event("assess", text)

    def _on_csi(self, pkt, addr: Tuple[str, int]) -> None:
        now = time.monotonic()
        self.wifi_sensing.ingest(pkt, addr, now)
        for event in self.wifi_sensing.pop_transitions():
            st = self.wifi_sensing.summary(now)
            log.info("[CSI] %s links=%d active=%d max_score=%.3f",
                     event, st["links"], st["active_links"], st["max_score"])
            self.web.add_event(
                "csi", f"{event}: линков {st['links']}, активных "
                       f"{st['active_links']}, score {st['max_score']:.3f}")

    def _on_radar(self, pkt, addr: Tuple[str, int]) -> None:
        now = time.monotonic()
        had_uav = bool(self.radar.uav_tracks(now))
        result = self.radar.ingest_packet(pkt, now)
        if result is None:
            return
        has_uav = bool(self.radar.uav_tracks(now))
        if has_uav and not had_uav:
            uavs = self.radar.uav_tracks(now)
            self.web.add_event(
                "radar",
                f"Радар: БПЛА {len(uavs)} (ближайший {uavs[0].range_m:.1f} м)")
            log.warning("[RADAR] UAV tracks=%d nearest=%.1fm", len(uavs),
                        uavs[0].range_m)
        assign = self.radar.assign_interceptors(self.coordinator.drone_ids(), now)
        self.coordinator.apply_radar_assignments(assign, now)

    def _on_relay(self, info: dict, addr: Tuple[str, int]) -> None:
        # Reassembled telemetry/cam-status relay payloads are already routed by
        # NetworkEngine; keep this hook for diagnostics / future control relays.
        log.debug("Relay packet from %s kind=%s origin=%s ttl=%s",
                  addr[0], info.get("kind"), info.get("origin_id"), info.get("ttl"))

    def _on_swarm_packet(self, kind: str, data: bytes, addr: Tuple[str, int]) -> None:
        now = time.monotonic()
        try:
            if kind == "mission" and len(data) == 32:
                pkt = SwarmMissionPacket.unpack(data)
                if not pkt.valid():
                    return
                d = self.coordinator.get_drone(pkt.drone_id)
                if d is not None and d.ip and d.ip != addr[0]:
                    log.warning("Dropping swarm mission from %s for drone %d "
                                "(pinned to %s)", addr[0], pkt.drone_id, d.ip)
                    return
                if pkt.mode_flags & MISSION_FLAG_TARGET_FOUND:
                    self.coordinator.mark_target_found_from_swarm(
                        pkt.drone_id, pkt.target_dist_mm, pkt.confidence, now)
            elif kind == "beacon" and len(data) == 32:
                pkt = SwarmBeaconPacket.unpack(data)
                if pkt.valid():
                    # Beacon has no IP; only refresh a known drone entry.
                    d = self.coordinator.get_drone(pkt.drone_id)
                    if d is not None:
                        if d.ip and d.ip != addr[0]:
                            return
                        d.last_packet_time = now
            elif kind == "opponents":
                self.coordinator.update_opponents(
                    unpack_sim_opponents(data), now)
        except ValueError:
            return

    def _update_adaptive_video(self, now: float) -> None:
        """Bound video latency by adjusting the CAM capture rate (1..base fps).

        With a congested 2.4 GHz uplink, sending faster than the link drains
        builds a multi-second queue in the radio; lowering target_fps keeps
        the queue empty at the cost of a lower frame rate.
        """
        lat = self.frame_processor.last_latency_s if self.frame_processor else None
        if lat is None or now < self._video_next_eval:
            self.coordinator.video_fps_override = self._video_fps
            return
        self._video_next_eval = now + 3.0
        base = max(1, int(self.cfg.search_fps))
        if lat > 1.2 and self._video_fps > 1:
            self._video_fps -= 1
        elif lat < 0.5 and self._video_fps < base:
            self._video_fps += 1
        self.coordinator.video_fps_override = self._video_fps

    # ---------------------------------------------------------------- loops
    async def _control_loop(self) -> None:
        period = 1.0 / max(1.0, self.cfg.control_hz)
        next_t = time.monotonic()
        while self.stop_event is not None and not self.stop_event.is_set():
            now = time.monotonic()
            try:
                self._update_adaptive_video(now)
                self.coordinator.tick(now)
            except Exception:
                log.exception("coordinator tick failed")
            next_t += period
            sleep_s = next_t - time.monotonic()
            if sleep_s < 0.0:
                next_t = time.monotonic()
                sleep_s = 0.0
            await self._sleep_or_stop(sleep_s)

    async def _monitor_loop(self) -> None:
        next_log = time.monotonic()
        while self.stop_event is not None and not self.stop_event.is_set():
            now = time.monotonic()
            self.assembler.expire(now)
            self.coordinator.expire_detections(now)
            self.coordinator.expire_links(now)
            self.coordinator.update_recon(now)
            self.coordinator.update_mapping(now)
            self.coordinator.expire_opponents(now)
            self.wifi_sensing.expire(now)
            self.radar.expire(now)
            self._drain_coordinator_events()
            assign = self.radar.assign_interceptors(self.coordinator.drone_ids(), now)
            self.coordinator.apply_radar_assignments(assign, now)
            if self.cfg.auto_arm and not self._auto_armed:
                active = self.coordinator.active_drones(now)
                if active:
                    if self._auto_arm_since is None:
                        self._auto_arm_since = now
                    elif now - self._auto_arm_since >= self.cfg.auto_arm_delay_s:
                        self.coordinator.arm_all()
                        self._auto_armed = True
                        log.info("Auto-arm: %d drone(s) armed", len(active))
                else:
                    self._auto_arm_since = None
            if now >= next_log:
                next_log = now + 5.0
                self.coordinator.maybe_save_map()
                st = self.assembler.stats()
                mp = self.coordinator.map_summary(now)
                csi = self.wifi_sensing.summary(now)
                radar = self.radar.summary(now)
                recon_stats = self.coordinator.recon_stats()
                log.info(
                    "drones=%d active=%s frames=%d drop_to=%d drop_ovl=%d chunks_bad=%d "
                    "pending=%d fps=%.1f map_cells=%d map_m2=%.1f map_vis=%d%% "
                    "lost=%d recon=%d recon_ok=%d recon_exp=%d "
                    "csi_links=%d csi_motion=%d csi_presence=%d csi_score=%.3f "
                    "radar_nodes=%d radar_tracks=%d radar_uav=%d radar_global=%d",
                    len(self.coordinator.drones),
                    self.coordinator.active_tracker_id,
                    st["frames_completed"],
                    st["frames_dropped_timeout"],
                    st["frames_dropped_overlap"],
                    st["chunks_bad"],
                    st["pending"],
                    self.coordinator.drones[self.coordinator.active_tracker_id].video_fps
                    if self.coordinator.active_tracker_id in self.coordinator.drones else 0.0,
                    mp.get("known_cells", 0),
                    mp.get("known_area_m2", 0.0),
                    mp.get("visible_percent", 0.0),
                    len(self.coordinator.lost_drones),
                    len(self.coordinator.recon_requests),
                    recon_stats.get("completed", 0),
                    recon_stats.get("expired", 0),
                    csi["links"],
                    int(csi["motion"]),
                    int(csi["presence"]),
                    csi["max_score"],
                    radar["nodes"],
                    radar["tracks"],
                    radar["uav_tracks"],
                    radar.get("global_tracks", 0),
                )
            await self._sleep_or_stop(0.1)

    async def _hud_loop(self) -> None:
        period = 1.0 / max(1.0, self.cfg.hud_fps)
        while self.stop_event is not None and not self.stop_event.is_set():
            now = time.monotonic()
            frames = self.frame_processor.frames if self.frame_processor else {}
            try:
                self.hud.render(frames, now)
                self.hud.poll_keys()
                if self.hud.quit_requested:
                    self._request_stop()
            except Exception:
                log.exception("HUD update failed")
            await self._sleep_or_stop(period)

    def _request_stop(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
        if self.frame_processor is not None:
            self.frame_processor.stop()

    def _drain_coordinator_events(self) -> None:
        try:
            events = self.coordinator.pop_events()
        except Exception:
            return
        for kind, text in events:
            self.web.add_event(kind, text)
            log.info("[%s] %s", str(kind).upper(), text)

    async def _sleep_or_stop(self, seconds: float) -> None:
        if self.stop_event is None:
            return
        if seconds <= 0.0:
            await asyncio.sleep(0)
            return
        try:
            await asyncio.wait_for(self.stop_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    # ----------------------------------------------------------------- run
    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        self._loop = loop
        self.stop_event = asyncio.Event()
        self.frame_processor = FrameProcessor(self.cfg, self.vision, self.coordinator)

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._request_stop)
            except (NotImplementedError, RuntimeError):
                pass

        await self.network.start()
        web_ok = await self.web.start()
        if self.cfg.auth_key == DEFAULT_AUTH_KEY:
            log.warning("SWARM_AUTH_KEY is using the insecure default value; "
                        "set a unique shared key on server and drones")
        log.info("SWARM server started: vision=%s classic=%s hud=%s web=%s",
                 self.vision.mode, self.cfg.classic_mode,
                 "on" if (self.cfg.hud_enabled and not self.hud.headless) else "off",
                 f"{self.cfg.web_host}:{self.web.bound_port}" if web_ok else "off")

        tasks = [
            asyncio.create_task(self.frame_processor.run(), name="vision"),
            asyncio.create_task(self._control_loop(), name="control"),
            asyncio.create_task(self._monitor_loop(), name="monitor"),
            asyncio.create_task(self._hud_loop(), name="hud"),
        ]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            pass
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self.frame_processor is not None:
                self.frame_processor.close()
            self.network.stop()
            await self.web.stop()
            self.hud.close()
            self.coordinator.save_map()
            log.info("SWARM server stopped")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="SWARM autonomous micro-UAV server")
    parser.add_argument("--mode", choices=["classic", "yolo"], default=None,
                        help="override config.vision_mode")
    parser.add_argument("--classic-mode", choices=["hsv", "aruco"], default=None,
                        help="override config.classic_mode")
    parser.add_argument("--no-hud", action="store_true", help="disable OpenCV HUD")
    parser.add_argument("--no-web", action="store_true",
                        help="disable the LAN web operator console")
    parser.add_argument("--web-host", default=None,
                        help="web console bind host (default SWARM_WEB_HOST)")
    parser.add_argument("--web-port", type=int, default=None,
                        help="web console port (default SWARM_WEB_PORT)")
    parser.add_argument("--map-file", default=None,
                        help="override SWARM_MAP_FILE (prebuilt map JSON)")
    parser.add_argument("--auto-arm", action="store_true",
                        help="arm all connected drones automatically after a delay")
    parser.add_argument("--auto-arm-delay", type=float, default=None,
                        help="seconds to wait after drones connect before auto-arm")
    parser.add_argument("--log-level", default="INFO", help="logging level")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = _config_module.Config()
    if args.mode:
        cfg.vision_mode = args.mode
    if args.classic_mode:
        cfg.classic_mode = args.classic_mode
    if args.no_hud:
        cfg.hud_enabled = False
    if args.no_web:
        cfg.web_enabled = False
    if args.web_host:
        cfg.web_host = args.web_host
    if args.web_port is not None:
        cfg.web_port = args.web_port
    if args.map_file:
        cfg.map_file = args.map_file
    if args.auto_arm:
        cfg.auto_arm = True
    if args.auto_arm_delay is not None:
        cfg.auto_arm_delay_s = args.auto_arm_delay

    app = SwarmServerApp(cfg)
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
