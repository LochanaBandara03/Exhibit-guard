"""Zero-dependency local Web UI server for Exhibit Guard (Setup + Static & Dynamic Monitoring)."""

import csv
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time
from urllib.parse import parse_qs, unquote, urlparse
import webbrowser

import cv2
import numpy as np

from exhibit_guard import app, artifact, config, geometry, synthetic
from exhibit_guard.alarm import AlarmReason, AlarmState
from exhibit_guard.detection import (
    BackgroundModel,
    DynamicGuard,
    Guard,
    GuardResult,
    clean_depth,
)
from exhibit_guard.logger import EventLogger
from exhibit_guard.sources import CameraError, EndOfSource, PlaybackSource, RealSenseSource, mm_to_m

WEB_DIR = Path(__file__).resolve().parent / "web"
EVENT_FILE_RE = re.compile(r"^\d{4}_(color\.jpg|depth\.png)$")
JPEG_QUALITY = 82
MIN_FRAME_INTERVAL_S = 1.0 / 35.0
DEPTH_ACTIVE_WINDOW_S = 2.0


def _encode_jpeg(image: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("failed to encode JPEG frame")
    return buf.tobytes()


def _make_placeholder_jpeg(label: str, size: tuple[int, int] = (640, 480)) -> bytes:
    w, h = size
    img = np.full((h, w, 3), (24, 28, 36), dtype=np.uint8)
    # Subtle grid
    for gx in range(0, w, 40):
        cv2.line(img, (gx, 0), (gx, h), (32, 37, 48), 1)
    for gy in range(0, h, 40):
        cv2.line(img, (0, gy), (w, gy), (32, 37, 48), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.72
    thickness = 2
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    tx = max(16, (w - tw) // 2)
    ty = max(th + 16, (h + th) // 2)
    cv2.putText(img, label, (tx, ty), font, scale, (170, 182, 200), thickness, cv2.LINE_AA)
    return _encode_jpeg(img, quality=80)


def _clamp_float(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _build_margins(margins_cm: dict[str, float]) -> config.Margins:
    return config.Margins(
        left_right_m=margins_cm["left_right"] / 100.0,
        top_m=margins_cm["top"] / 100.0,
        bottom_m=margins_cm["bottom"] / 100.0,
        front_back_m=margins_cm["front_back"] / 100.0,
    )


class WebGuardSession:
    """Thread-safe controller owning the camera/playback worker loop, setup wizard, and live guard."""

    def __init__(
        self,
        cfg_path: Path,
        bg_path: Path,
        events_dir: Path,
        learn_frames: int = 30,
        default_margin_cm: float = 10.0,
        initial_dynamic: bool = False,
        initial_beep: bool = True,
    ):
        self.cfg_path = Path(cfg_path)
        self.bg_path = Path(bg_path)
        self.events_dir = Path(events_dir)
        self.learn_frames = max(1, int(learn_frames))
        self.default_margin_cm = _clamp_float(default_margin_cm, 0.0, 100.0)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._source = None
        self._source_config: dict | None = None

        self.cfg: config.Config = config.load(self.cfg_path)
        self.mode: str = "IDLE"
        self.source_kind: str | None = None
        self.source_label: str = "No source"
        self.scenario: str = "empty"
        self.recording_path: str = ""
        self.realtime: bool = False
        self.loop_playback: bool = True
        self.running: bool = False
        self.fps: float = 0.0
        self.frame_wh: tuple[int, int] = (int(self.cfg.intrinsics.width), int(self.cfg.intrinsics.height))

        # Setup state
        self.roi_px: tuple[int, int, int, int] | None = None
        self.bg_model = BackgroundModel(target_frames=self.learn_frames)
        self.extracted: artifact.ArtifactExtraction | None = None
        self.last_setup_color: np.ndarray | None = None
        self.obj_depth_cm: float = max(3.0, round(self.cfg.artifact.size[2] * 100.0, 1))
        self.margins_cm: dict[str, float] = {
            "left_right": self.default_margin_cm,
            "top": self.default_margin_cm,
            "bottom": 0.0,
            "front_back": self.default_margin_cm,
        }

        # Monitor state
        self.dynamic_mode: bool = bool(initial_dynamic or self.cfg.tracking.enabled)
        self.beep_enabled: bool = bool(initial_beep)
        self.guard: Guard | DynamicGuard | None = None
        self.logger: EventLogger | None = None
        self.last_result: GuardResult | None = None
        self.last_ts: float | None = None

        # Frame buffers
        self._latest_color_jpg: bytes | None = None
        self._latest_depth_jpg: bytes | None = None
        self._frame_seq: int = 0
        self._depth_requested_at: float = 0.0
        self._idle_color_jpg = _make_placeholder_jpeg("Select a source and click Start")
        self._idle_depth_jpg = _make_placeholder_jpeg("Depth stream idle")

        # Status & errors
        self.status_msg: str = "Ready — select a video source to begin."
        self.error_msg: str | None = None

    @property
    def ref_path(self) -> Path:
        return app._ref_path_for(self.cfg_path)

    def _open_source(self, source: str, scenario: str, recording_path: str, realtime: bool):
        if source == "realsense":
            return RealSenseSource(), "RealSense D435"
        if source == "synthetic":
            if scenario not in synthetic.SCENARIOS:
                raise ValueError(f"unknown synthetic scenario: {scenario!r}")
            return synthetic.SyntheticSource(synthetic.SCENARIOS[scenario], seed=0), f"Synthetic ({scenario})"
        if source == "recording":
            rec = Path(recording_path).expanduser()
            if not recording_path.strip():
                raise ValueError("recording path cannot be empty")
            if not rec.exists():
                raise FileNotFoundError(f"recording folder not found: {rec}")
            return PlaybackSource(rec, realtime=realtime), f"Recording ({rec.name})"
        raise ValueError(f"unsupported source: {source!r}")

    def _init_monitor_locked(self) -> None:
        if self.logger is not None:
            self.logger.close(self.last_ts)
        self.logger = EventLogger(events_dir=self.events_dir)
        self.last_result = None
        if self.dynamic_mode:
            if not self.ref_path.exists():
                raise FileNotFoundError(
                    f"no artifact reference found at {self.ref_path.name}; complete Setup once to save it"
                )
            ref = artifact.load_artifact_reference(self.ref_path)
            self.guard = DynamicGuard(self.cfg, ref)
            self.status_msg = "Dynamic tracking guard active."
        else:
            bg_model = BackgroundModel.load(self.bg_path) if self.bg_path.exists() else None
            self.guard = Guard(self.cfg, bg_model=bg_model, learn_frames=self.learn_frames)
            self.status_msg = "Static 3-D guard active."

    def start_source(
        self,
        source: str,
        scenario: str = "empty",
        recording_path: str = "",
        realtime: bool = False,
        loop: bool = True,
        dynamic: bool | None = None,
    ) -> dict:
        self.stop_source()

        src_obj, label = self._open_source(source, scenario, recording_path, realtime)
        try:
            with self._lock:
                self.cfg = app._sync_intrinsics(config.load(self.cfg_path), src_obj)
                if dynamic is not None:
                    self.dynamic_mode = bool(dynamic)
                self.source_kind = source
                self.source_label = label
                self.scenario = scenario
                self.recording_path = recording_path
                self.realtime = bool(realtime)
                self.loop_playback = bool(loop)
                self.frame_wh = (int(self.cfg.intrinsics.width), int(self.cfg.intrinsics.height))
                self.error_msg = None
                self.last_ts = None
                self.fps = 0.0
                self._source = src_obj
                self._source_config = {
                    "source": source,
                    "scenario": scenario,
                    "recording_path": recording_path,
                    "realtime": bool(realtime),
                }
                self._stop_event = threading.Event()
                self.running = True

                can_monitor = config.has_saved_artifact(self.cfg, self.bg_path)
                if can_monitor and self.dynamic_mode and not self.ref_path.exists():
                    # Fall back to static guard if artifact_ref.npz is missing so monitoring still starts.
                    self.dynamic_mode = False
                    self.error_msg = "artifact_ref.npz not found — switched to Static mode."

                if can_monitor:
                    self.mode = "MONITOR"
                    self._init_monitor_locked()
                else:
                    self.mode = "SETUP_ROI"
                    self.roi_px = None
                    self.extracted = None
                    self.last_setup_color = None
                    self.bg_model = BackgroundModel(target_frames=self.learn_frames)
                    self.guard = None
                    self.logger = None
                    self.last_result = None
                    self.status_msg = "No saved artifact found — drag a box around the artifact on the RGB feed."

                stop_evt = self._stop_event
                worker = threading.Thread(target=self._run_loop, args=(stop_evt,), daemon=True)
                self._worker = worker
                worker.start()
        except Exception:
            try:
                src_obj.close()
            except Exception:
                pass
            with self._lock:
                self._source = None
                self.running = False
                self.mode = "IDLE"
            raise

        return self.get_state()

    def stop_source(self) -> dict:
        with self._lock:
            worker = self._worker
            stop_evt = self._stop_event
            stop_evt.set()
            self._worker = None

        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=3.0)

        with self._lock:
            src = self._source
            self._source = None
            logger = self.logger
            self.logger = None
            last_ts = self.last_ts
            self.running = False
            self.fps = 0.0
            self.mode = "IDLE"
            self.guard = None
            self.last_result = None
            self._latest_color_jpg = None
            self._latest_depth_jpg = None
            self._frame_seq += 1
            if self.source_kind is not None:
                self.status_msg = "Stopped."

        if logger is not None:
            try:
                logger.close(last_ts)
            except Exception:
                pass
        if src is not None:
            try:
                src.close()
            except Exception:
                pass

        return self.get_state()

    def begin_setup(self) -> dict:
        with self._lock:
            if not self.running:
                raise ValueError("start a video source before running setup")
            if self.logger is not None:
                self.logger.close(self.last_ts)
                self.logger = None
            self.guard = None
            self.last_result = None
            self.roi_px = None
            self.extracted = None
            self.last_setup_color = None
            self.bg_model = BackgroundModel(target_frames=self.learn_frames)
            self.mode = "SETUP_ROI"
            self.error_msg = None
            self.status_msg = "Step 1/3: Drag a box around the artifact on the RGB feed, then click Confirm ROI."
            return self.get_state()

    def submit_roi(self, x: int, y: int, w: int, h: int) -> dict:
        with self._lock:
            if not self.running:
                raise ValueError("no active video source")
            fw, fh = self.frame_wh
            x0 = max(0, min(int(round(x)), fw - 1))
            y0 = max(0, min(int(round(y)), fh - 1))
            x1 = max(x0, min(int(round(x + w)), fw))
            y1 = max(y0, min(int(round(y + h)), fh))
            rw = x1 - x0
            rh = y1 - y0
            if rw < 8 or rh < 8:
                raise ValueError(f"ROI must be at least 8x8 px (got {rw}x{rh})")
            self.roi_px = (x0, y0, rw, rh)
            self.extracted = None
            self.last_setup_color = None
            self.bg_model = BackgroundModel(target_frames=self.learn_frames)
            self.mode = "SETUP_EXTRACT"
            self.error_msg = None
            self.status_msg = "Step 2/3: Stabilizing 3-D depth (0%)..."
            return self.get_state()

    def update_margins(
        self,
        obj_depth_cm: float | None = None,
        left_right_cm: float | None = None,
        top_cm: float | None = None,
        bottom_cm: float | None = None,
        front_back_cm: float | None = None,
    ) -> dict:
        with self._lock:
            if obj_depth_cm is not None:
                self.obj_depth_cm = _clamp_float(obj_depth_cm, 3.0, 150.0)
            if left_right_cm is not None:
                self.margins_cm["left_right"] = _clamp_float(left_right_cm, 0.0, 100.0)
            if top_cm is not None:
                self.margins_cm["top"] = _clamp_float(top_cm, 0.0, 100.0)
            if bottom_cm is not None:
                self.margins_cm["bottom"] = _clamp_float(bottom_cm, 0.0, 100.0)
            if front_back_cm is not None:
                self.margins_cm["front_back"] = _clamp_float(front_back_cm, 0.0, 100.0)
            return self.get_state()

    def save_setup(self) -> dict:
        with self._lock:
            if self.mode != "SETUP_MARGINS" or self.extracted is None:
                raise ValueError("complete ROI selection and extraction before saving")
            margins = _build_margins(self.margins_cm)
            grown_artifact = artifact.with_object_depth(self.extracted.artifact, self.obj_depth_cm / 100.0)
            safety_box = artifact.compute_safety_box(grown_artifact, margins=margins)
            updated_artifact = replace(grown_artifact, margins=margins)
            self.cfg = replace(self.cfg, world=self.extracted.world, artifact=updated_artifact, box=safety_box)

            self.cfg_path.parent.mkdir(parents=True, exist_ok=True)
            self.bg_path.parent.mkdir(parents=True, exist_ok=True)
            config.save(self.cfg, self.cfg_path)
            self.bg_model.save(self.bg_path)
            if self.last_setup_color is not None:
                ref = artifact.build_artifact_reference(
                    self.last_setup_color, self.extracted, artifact_override=updated_artifact
                )
                artifact.save_artifact_reference(ref, self.ref_path)

            self.error_msg = None
            self.mode = "MONITOR"
            self._init_monitor_locked()
            return self.get_state()

    def set_monitor_mode(self, dynamic: bool) -> dict:
        with self._lock:
            want_dynamic = bool(dynamic)
            if want_dynamic and not self.ref_path.exists():
                raise FileNotFoundError(
                    f"no artifact reference found at {self.ref_path.name}; complete Setup first"
                )
            self.dynamic_mode = want_dynamic
            self.error_msg = None
            if self.mode == "MONITOR" and self.running:
                self._init_monitor_locked()
            else:
                self.status_msg = f"Monitor mode set to {'Dynamic' if want_dynamic else 'Static'}."
            return self.get_state()

    def relearn_background(self) -> dict:
        with self._lock:
            if self.mode != "MONITOR" or self.guard is None:
                raise ValueError("not currently in monitor mode")
            if isinstance(self.guard, Guard):
                self.guard.reset_background()
                self.status_msg = "Re-learning static background..."
                self.error_msg = None
            else:
                raise ValueError("re-learn background is only available in Static mode")
            return self.get_state()

    def update_settings(
        self,
        beep: bool | None = None,
        depth_floor_mm: float | None = None,
        min_area_cm2: float | None = None,
    ) -> dict:
        with self._lock:
            if beep is not None:
                self.beep_enabled = bool(beep)
            det = self.cfg.detection
            new_floor_m = det.depth_floor_m if depth_floor_mm is None else _clamp_float(depth_floor_mm, 5.0, 50.0) / 1000.0
            new_area = det.min_blob_area_cm2 if min_area_cm2 is None else _clamp_float(min_area_cm2, 5.0, 200.0)
            if new_floor_m != det.depth_floor_m or new_area != det.min_blob_area_cm2:
                new_det = replace(det, depth_floor_m=new_floor_m, min_blob_area_cm2=new_area)
                self.cfg = replace(self.cfg, detection=new_det)
                if self.guard is not None:
                    self.guard.cfg = self.cfg
            return self.get_state()

    def get_frame_jpeg(self, kind: str) -> tuple[bytes, int]:
        with self._lock:
            if kind == "depth":
                self._depth_requested_at = time.monotonic()
                data = self._latest_depth_jpg if self._latest_depth_jpg is not None else self._idle_depth_jpg
            else:
                data = self._latest_color_jpg if self._latest_color_jpg is not None else self._idle_color_jpg
            return data, self._frame_seq

    def list_events(self, limit: int = 50) -> list[dict]:
        csv_path = self.events_dir / "events.csv"
        if not csv_path.exists():
            return []
        rows: list[dict] = []
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    ev_id = int(row.get("id", "0"))
                except ValueError:
                    continue
                color_name = f"{ev_id:04d}_color.jpg"
                depth_name = f"{ev_id:04d}_depth.png"
                color_exists = (self.events_dir / color_name).exists()
                depth_exists = (self.events_dir / depth_name).exists()
                rows.append(
                    {
                        "id": ev_id,
                        "start_s": float(row.get("start_s", 0.0) or 0.0),
                        "end_s": float(row.get("end_s", 0.0) or 0.0),
                        "duration_s": float(row.get("duration_s", 0.0) or 0.0),
                        "area_cm2": float(row.get("area_cm2", 0.0) or 0.0),
                        "reason": row.get("reason") or "intrusion",
                        "color_url": f"/api/events/{color_name}" if color_exists else None,
                        "depth_url": f"/api/events/{depth_name}?colorize=1" if depth_exists else None,
                    }
                )
        rows.reverse()
        return rows[: max(1, int(limit))]

    def get_state(self) -> dict:
        with self._lock:
            res = self.last_result
            art_size_cm: list[float] | None = None
            safety_size_cm: list[float] | None = None
            if self.mode == "SETUP_MARGINS" and self.extracted is not None:
                margins = _build_margins(self.margins_cm)
                grown = artifact.with_object_depth(self.extracted.artifact, self.obj_depth_cm / 100.0)
                sbox = artifact.compute_safety_box(grown, margins=margins)
                art_size_cm = [round(v * 100.0, 1) for v in grown.size]
                safety_size_cm = [round(v * 100.0, 1) for v in sbox.size]
            elif self.cfg.artifact.configured:
                art_size_cm = [round(v * 100.0, 1) for v in self.cfg.artifact.size]
                safety_size_cm = [round(v * 100.0, 1) for v in self.cfg.box.size]

            monitor = {
                "state": res.state.value if res is not None else AlarmState.IDLE.value,
                "reason": res.alarm_reason.value if res is not None else AlarmReason.NONE.value,
                "bg_ready": res.bg_ready if res is not None else False,
                "bg_progress": round(res.bg_progress, 3) if res is not None else 0.0,
                "view_blocked": bool(res.view_blocked) if res is not None else False,
                "blob_count": len(res.blobs) if res is not None else 0,
                "track_status": res.track_status if res is not None else None,
                "track_confidence": round(res.track_confidence, 3) if res is not None else 0.0,
                "in_home_zone": bool(res.in_home_zone) if res is not None else True,
            }

            return {
                "mode": self.mode,
                "running": self.running,
                "source_kind": self.source_kind,
                "source_label": self.source_label,
                "scenario": self.scenario,
                "recording_path": self.recording_path,
                "realtime": self.realtime,
                "fps": round(self.fps, 1),
                "frame_wh": list(self.frame_wh),
                "roi_px": list(self.roi_px) if self.roi_px is not None else None,
                "setup_progress": round(self.bg_model.progress, 3) if self.mode == "SETUP_EXTRACT" else (1.0 if self.extracted is not None else 0.0),
                "obj_depth_cm": round(self.obj_depth_cm, 1),
                "margins_cm": {k: round(v, 1) for k, v in self.margins_cm.items()},
                "artifact_size_cm": art_size_cm,
                "safety_size_cm": safety_size_cm,
                "dynamic_mode": self.dynamic_mode,
                "beep_enabled": self.beep_enabled,
                "depth_floor_mm": round(self.cfg.detection.depth_floor_m * 1000.0, 1),
                "min_area_cm2": round(self.cfg.detection.min_blob_area_cm2, 1),
                "has_saved_artifact": config.has_saved_artifact(self.cfg, self.bg_path),
                "has_artifact_ref": self.ref_path.exists(),
                "available_scenarios": sorted(synthetic.SCENARIOS),
                "monitor": monitor,
                "status_msg": self.status_msg,
                "error_msg": self.error_msg,
            }

    def _run_loop(self, stop_evt: threading.Event) -> None:
        last_tick = time.monotonic()
        fps_ema = 0.0
        while not stop_evt.is_set():
            t0 = time.monotonic()
            with self._lock:
                src = self._source
                src_cfg = dict(self._source_config) if self._source_config else None
                loop_pb = self.loop_playback
            if src is None:
                break

            try:
                frame = src.read()
            except EndOfSource:
                if loop_pb and src_cfg is not None and src_cfg["source"] in ("synthetic", "recording"):
                    try:
                        new_src, _ = self._open_source(
                            src_cfg["source"],
                            src_cfg["scenario"],
                            src_cfg["recording_path"],
                            src_cfg["realtime"],
                        )
                    except Exception as err:
                        with self._lock:
                            self.error_msg = f"Failed to loop source: {err}"
                            self.status_msg = "Source stopped."
                            self.running = False
                            self.mode = "IDLE"
                        break
                    try:
                        src.close()
                    except Exception:
                        pass
                    with self._lock:
                        self._source = new_src
                    continue
                with self._lock:
                    self.status_msg = "Source finished."
                    self.running = False
                    self.mode = "IDLE"
                    self._source = None
                try:
                    src.close()
                except Exception:
                    pass
                break
            except Exception as err:
                with self._lock:
                    self.error_msg = f"Camera/source error: {err}"
                    self.status_msg = "Source stopped due to error."
                    self.running = False
                    self.mode = "IDLE"
                    self._source = None
                try:
                    src.close()
                except Exception:
                    pass
                break

            h, w = frame.color.shape[:2]
            vis = frame.color
            triggered = False

            with self._lock:
                self.frame_wh = (w, h)
                self.last_ts = frame.timestamp
                mode = self.mode
                cfg = self.cfg
                guard = self.guard
                logger = self.logger
                beep_enabled = self.beep_enabled
                want_depth = (time.monotonic() - self._depth_requested_at) < DEPTH_ACTIVE_WINDOW_S

                if mode == "SETUP_ROI":
                    vis = frame.color.copy()
                elif mode == "SETUP_EXTRACT":
                    vis = frame.color.copy()
                    roi = self.roi_px
                    bg_model = self.bg_model
                    if roi is not None and not bg_model.is_ready:
                        bg_model.add_frame(clean_depth(frame.depth_m))
                        self.status_msg = f"Step 2/3: Stabilizing 3-D depth ({int(bg_model.progress * 100)}%)..."
                        if bg_model.is_ready:
                            try:
                                init_margins = _build_margins(self.margins_cm)
                                extracted = artifact.extract_artifact_from_roi(
                                    bg_model.median,
                                    roi,
                                    cfg.intrinsics.matrix(),
                                    color_bgr=frame.color,
                                    margins=init_margins,
                                )
                                self.extracted = extracted
                                self.last_setup_color = frame.color.copy()
                                self.obj_depth_cm = _clamp_float(extracted.artifact.size[2] * 100.0, 3.0, 150.0)
                                self.mode = "SETUP_MARGINS"
                                ax, ay, az = extracted.artifact.size
                                self.status_msg = (
                                    f"Step 3/3: Extracted {ax * 100:.1f}x{ay * 100:.1f}x{az * 100:.1f} cm — "
                                    "adjust depth/margins and save."
                                )
                            except artifact.ArtifactExtractionError as err:
                                self.bg_model.reset()
                                self.roi_px = None
                                self.extracted = None
                                self.mode = "SETUP_ROI"
                                self.error_msg = f"Extraction failed: {err}. Drag a tighter ROI around the artifact."
                                self.status_msg = "Step 1/3: Drag a box around the artifact on the RGB feed."
                elif mode == "SETUP_MARGINS":
                    extracted = self.extracted
                    obj_depth_m = self.obj_depth_cm / 100.0
                    margins = _build_margins(self.margins_cm)
                    if extracted is not None:
                        vis = app._tint_mask(frame.color, extracted.fg_mask, color_bgr=app.CYAN_BGR, alpha=0.22)
                        grown = artifact.with_object_depth(extracted.artifact, obj_depth_m)
                        safety_box = artifact.compute_safety_box(grown, margins=margins)
                        T = extracted.world.matrix()
                        K = cfg.intrinsics.matrix()
                        art_box = geometry.Box(centre=grown.centre, size=grown.size, yaw=0.0)
                        outer_box = geometry.Box(centre=safety_box.centre, size=safety_box.size, yaw=0.0)
                        geometry.draw_box_wireframe(
                            vis, art_box, T, K, color=app.CYAN_BGR, thickness=2, depth_m=frame.depth_m
                        )
                        geometry.draw_box_wireframe(
                            vis, outer_box, T, K, color=app.GREEN_BGR, thickness=2, depth_m=frame.depth_m
                        )
                elif mode == "MONITOR" and guard is not None:
                    res = guard.process(frame)
                    self.last_result = res
                    if logger is not None:
                        logger.handle(frame, res, cfg)
                    triggered = bool(res.triggered and beep_enabled)
                    vis = app._draw_guard_rgb(frame.color, frame.depth_m, cfg, res, show_hint=False)
                else:
                    vis = frame.color.copy()

            if triggered:
                app._beep()

            color_jpg = _encode_jpeg(vis, quality=JPEG_QUALITY)
            depth_jpg = _encode_jpeg(app._colorize_depth(frame.depth_m), quality=75) if want_depth else None

            now = time.monotonic()
            dt = max(1e-4, now - last_tick)
            last_tick = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

            with self._lock:
                self._latest_color_jpg = color_jpg
                if depth_jpg is not None:
                    self._latest_depth_jpg = depth_jpg
                self._frame_seq += 1
                self.fps = fps_ema

            elapsed = time.monotonic() - t0
            sleep_s = MIN_FRAME_INTERVAL_S - elapsed
            if sleep_s > 0 and src_cfg is not None and src_cfg["source"] != "realsense":
                stop_evt.wait(sleep_s)

        with self._lock:
            if self.logger is not None:
                try:
                    self.logger.close(self.last_ts)
                except Exception:
                    pass
                self.logger = None


class WebGuardServer:
    """ThreadingHTTPServer serving the single-page Web UI, MJPEG streams, and JSON control API."""

    def __init__(self, session: WebGuardSession, host: str = "127.0.0.1", port: int = 8765):
        self.session = session
        self.host = host
        self.port = int(port)
        self._shutdown_event = threading.Event()
        self._server = self._build_server()

    @property
    def server_port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.server_port}"

    def _build_server(self) -> ThreadingHTTPServer:
        session = self.session
        shutdown_event = self._shutdown_event
        index_path = WEB_DIR / "index.html"

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, status: int, payload) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self._send_bytes(status, "application/json; charset=utf-8", raw)

            def _read_json(self) -> dict:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as err:
                    raise ValueError(f"invalid JSON body: {err}") from err
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
                return data

            def _stream_mjpeg(self, kind: str) -> None:
                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                last_seq = -1
                try:
                    while not shutdown_event.is_set():
                        jpg, seq = session.get_frame_jpeg(kind)
                        if seq != last_seq or last_seq == -1:
                            last_seq = seq
                            header = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header)
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        else:
                            time.sleep(0.015)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = unquote(parsed.path)
                query = parse_qs(parsed.query)

                if path == "/":
                    if not index_path.exists():
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html not found"})
                        return
                    self._send_bytes(
                        HTTPStatus.OK,
                        "text/html; charset=utf-8",
                        index_path.read_bytes(),
                    )
                    return

                if path == "/stream/color":
                    self._stream_mjpeg("color")
                    return

                if path == "/stream/depth":
                    self._stream_mjpeg("depth")
                    return

                if path == "/api/state":
                    self._send_json(HTTPStatus.OK, session.get_state())
                    return

                if path == "/api/events":
                    self._send_json(HTTPStatus.OK, {"events": session.list_events()})
                    return

                if path.startswith("/api/events/"):
                    filename = path[len("/api/events/") :]
                    if not EVENT_FILE_RE.match(filename):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid event filename"})
                        return
                    file_path = session.events_dir / filename
                    if not file_path.exists():
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "event file not found"})
                        return
                    if filename.endswith("_depth.png") and query.get("colorize", ["0"])[0] == "1":
                        raw_depth = cv2.imdecode(np.fromfile(str(file_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                        if raw_depth is None:
                            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "failed to read depth image"})
                            return
                        colored = app._colorize_depth(mm_to_m(raw_depth))
                        self._send_bytes(HTTPStatus.OK, "image/jpeg", _encode_jpeg(colored, quality=85))
                        return
                    ctype = "image/jpeg" if filename.endswith(".jpg") else "image/png"
                    self._send_bytes(HTTPStatus.OK, ctype, file_path.read_bytes())
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                path = unquote(urlparse(self.path).path)
                try:
                    data = self._read_json()
                    if path == "/api/source/start":
                        state = session.start_source(
                            source=str(data.get("source", "synthetic")),
                            scenario=str(data.get("scenario", "empty")),
                            recording_path=str(data.get("recording_path", "")),
                            realtime=bool(data.get("realtime", False)),
                            loop=bool(data.get("loop", True)),
                            dynamic=None if "dynamic" not in data else bool(data["dynamic"]),
                        )
                    elif path == "/api/source/stop":
                        state = session.stop_source()
                    elif path == "/api/setup/start":
                        state = session.begin_setup()
                    elif path == "/api/setup/roi":
                        state = session.submit_roi(
                            x=int(round(float(data["x"]))),
                            y=int(round(float(data["y"]))),
                            w=int(round(float(data["w"]))),
                            h=int(round(float(data["h"]))),
                        )
                    elif path == "/api/setup/margins":
                        state = session.update_margins(
                            obj_depth_cm=data.get("obj_depth_cm"),
                            left_right_cm=data.get("left_right_cm"),
                            top_cm=data.get("top_cm"),
                            bottom_cm=data.get("bottom_cm"),
                            front_back_cm=data.get("front_back_cm"),
                        )
                    elif path == "/api/setup/save":
                        state = session.save_setup()
                    elif path == "/api/monitor/mode":
                        state = session.set_monitor_mode(bool(data.get("dynamic", False)))
                    elif path == "/api/monitor/relearn_bg":
                        state = session.relearn_background()
                    elif path == "/api/monitor/settings":
                        state = session.update_settings(
                            beep=data.get("beep"),
                            depth_floor_mm=data.get("depth_floor_mm"),
                            min_area_cm2=data.get("min_area_cm2"),
                        )
                    else:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                        return
                    self._send_json(HTTPStatus.OK, state)
                except (
                    KeyError,
                    TypeError,
                    ValueError,
                    CameraError,
                    FileNotFoundError,
                    artifact.ArtifactExtractionError,
                ) as err:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(err)})

        class ReusableThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        return ReusableThreadingHTTPServer((self.host, self.port), Handler)

    def serve_forever(self) -> None:
        self._server.serve_forever(poll_interval=0.25)

    def shutdown(self) -> None:
        self._shutdown_event.set()
        self.session.stop_source()
        self._server.shutdown()
        self._server.server_close()


def run_web_ui(
    cfg_path: Path,
    bg_path: Path,
    events_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    no_browser: bool = False,
    learn_frames: int = 30,
    default_margin_cm: float = 10.0,
    initial_dynamic: bool = False,
    initial_beep: bool = True,
    auto_source: str | None = None,
    scenario: str = "empty",
    realtime: bool = False,
) -> int:
    session = WebGuardSession(
        cfg_path=cfg_path,
        bg_path=bg_path,
        events_dir=events_dir,
        learn_frames=learn_frames,
        default_margin_cm=default_margin_cm,
        initial_dynamic=initial_dynamic,
        initial_beep=initial_beep,
    )
    server = WebGuardServer(session, host=host, port=port)

    if auto_source is not None:
        try:
            if auto_source in ("realsense", "synthetic"):
                session.start_source(source=auto_source, scenario=scenario, realtime=realtime)
            else:
                session.start_source(source="recording", recording_path=auto_source, realtime=realtime)
        except Exception as err:
            print(f"WARNING: could not auto-start source {auto_source!r}: {err}")

    print(f"Exhibit Guard Web UI running at {server.url} (Ctrl+C to stop)")
    if not no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(server.url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Exhibit Guard Web UI...")
    finally:
        server.shutdown()
    return 0
