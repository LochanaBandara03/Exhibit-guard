"""Zero-dependency live web backend connecting docs/ui/index.html to Guard, DepthSource, and logs."""

import argparse
import csv
import json
import sys
import threading
import time
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from exhibit_guard import config, setup_auth, synthetic
from exhibit_guard.alarm import AlarmController, AlarmState, AudibleOutput, VisualAlertOutput
from exhibit_guard.app import _colorize_depth, _draw_guard_hud, _sync_intrinsics
from exhibit_guard.detection import BackgroundModel, Guard, GuardResult, monitored_box
from exhibit_guard.logger import DEFAULT_EVENTS_DIR, EventLogger
from exhibit_guard.sources import CameraError, EndOfSource, Frame, PlaybackSource, RealSenseSource
from exhibit_guard.state import SystemState

UI_HTML_PATH = Path(__file__).resolve().parents[2] / "docs" / "ui" / "index.html"
DEFAULT_DEMO_PIN = "2468"


class GuardWebRuntime:
    """Runs Guard on a background thread and exposes thread-safe snapshots/actions for HTTP handlers."""

    def __init__(
        self,
        source,
        cfg: config.Config,
        *,
        bg_path: Path,
        events_dir: Path = DEFAULT_EVENTS_DIR,
        learn_frames: int = 30,
        beep: bool = False,
        allow_placeholder: bool = False,
        pin: str = DEFAULT_DEMO_PIN,
    ) -> None:
        self.cfg = _sync_intrinsics(cfg, source)
        self.source = source
        self.bg_path = bg_path
        self.events_dir = Path(events_dir)
        self.allow_placeholder = allow_placeholder
        self.logger = EventLogger(events_dir=self.events_dir)
        outputs = [VisualAlertOutput()]
        if beep:
            outputs.append(AudibleOutput())
        self.alarm_controller = AlarmController(outputs)
        bg_model = BackgroundModel.load(bg_path) if bg_path.exists() else None
        self.guard = Guard(self.cfg, bg_model=bg_model, learn_frames=learn_frames)
        salt, digest = setup_auth.hash_pin(pin)
        self.authorizer = setup_auth.SetupAuthorizer(salt, digest, audit_logger=self.logger.audit)
        self.auth_unlocked = False

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_frame: Frame | None = None
        self._last_result: GuardResult | None = None
        self._last_error: str | None = None
        self._last_system_state: SystemState = SystemState.STARTING
        self._alarms = 0

    def start(self) -> None:
        if config.is_placeholder(self.cfg) and not self.allow_placeholder:
            with self._lock:
                self._last_system_state = SystemState.CALIBRATION_REQUIRED
                self._last_error = "Placeholder intrinsics/world; restart with --allow-placeholder for dev runs."
            self.logger.audit.log("state_transition", "CALIBRATION_REQUIRED (placeholder config blocked)")
            return
        self.logger.audit.log("startup", "web guard backend started", allow_placeholder=self.allow_placeholder)
        self._thread = threading.Thread(target=self._loop, name="exhibit-guard-web", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.alarm_controller.close()
        try:
            ts = self._last_frame.timestamp if self._last_frame is not None else None
            self.logger.close(ts)
        except Exception as err:
            print(f"ERROR: failed to close event logger: {err}", file=sys.stderr)
        try:
            self.source.close()
        except Exception:
            pass
        self.logger.audit.log("shutdown", "web guard backend stopped", alarms=self._alarms)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self.source.read()
            except EndOfSource:
                # Loop synthetic/playback streams seamlessly while viewing the UI.
                if isinstance(self.source, synthetic.SyntheticSource):
                    self.source = synthetic.SyntheticSource(self.source.scenario, seed=0)
                    continue
                break
            except CameraError as err:
                with self._lock:
                    self._last_system_state = SystemState.FAULT
                    self._last_error = str(err)
                self.guard.alarm.set_fault()
                self.logger.audit.log("sensor_fault", f"camera error: {err}")
                time.sleep(0.2)
                continue

            res = self.guard.process(frame)
            if res.triggered:
                self._alarms += 1
                self.alarm_controller.trigger(event_id=self._alarms)
            elif res.ended:
                self.alarm_controller.clear()
            try:
                self.logger.handle(frame, res, self.cfg, alarm_requested=self.alarm_controller.command_active)
            except Exception as err:
                print(f"ERROR: event logging failed: {err}", file=sys.stderr)

            with self._lock:
                self._last_frame = frame
                self._last_result = res
                self._last_system_state = res.system_state
                self._last_error = None
            time.sleep(0.01)

    def status_snapshot(self) -> dict:
        with self._lock:
            frame = self._last_frame
            res = self._last_result
            sys_state = self._last_system_state
            err = self._last_error
        i = self.cfg.intrinsics
        skew_ms = None
        valid_pct = None
        if frame is not None:
            if frame.color_timestamp is not None and frame.depth_timestamp is not None:
                skew_ms = round((frame.color_timestamp - frame.depth_timestamp) * 1000.0, 2)
            valid_pct = round(100.0 * float(np.mean(np.isfinite(frame.depth_m) & (frame.depth_m > 0))), 1)
        return {
            "live": True,
            "system_state": sys_state.value,
            "alarm_state": res.state.value if res is not None else AlarmState.IDLE.value,
            "view_blocked": bool(res.view_blocked) if res is not None else False,
            "bg_ready": bool(res.bg_ready) if res is not None else False,
            "bg_progress": round(float(res.bg_progress), 2) if res is not None else 0.0,
            "error": err,
            "device_serial": (frame.device_serial if frame and frame.device_serial else i.device_serial) or "offline/synthetic",
            "intrinsics": {
                "fx": round(i.fx, 2),
                "fy": round(i.fy, 2),
                "cx": round(i.cx, 2),
                "cy": round(i.cy, 2),
                "width": i.width,
                "height": i.height,
                "source": i.source,
            },
            "skew_ms": skew_ms,
            "valid_depth_pct": valid_pct,
            "box": {"size": list(self.cfg.box.size), "box_margin_m": self.cfg.detection.box_margin_m},
            "depth_floor_m": self.cfg.detection.depth_floor_m,
            "alarm": {
                "requested": self.alarm_controller.command_active,
                "acknowledged": self.alarm_controller.any_acknowledged,
                "fault": self.alarm_controller.has_fault,
                "count": self._alarms,
            },
            "auth": {
                "unlocked": self.auth_unlocked,
                "locked": self.authorizer.locked,
                "failed_attempts": self.authorizer.failed_attempts,
                "max_attempts": self.authorizer.max_attempts,
            },
            "events": self._read_events(limit=20),
            "audit": self._read_audit(limit=40),
        }

    def _read_events(self, limit: int = 20) -> list[dict]:
        if not self.logger.csv_path.exists():
            return []
        try:
            with self.logger.csv_path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        except OSError:
            return []
        return list(reversed(rows[-limit:]))

    def _read_audit(self, limit: int = 40) -> list[dict]:
        if not self.logger.audit.path.exists():
            return []
        try:
            lines = self.logger.audit.path.read_text(encoding="utf-8").strip().splitlines()
        except OSError:
            return []
        out = []
        for line in reversed(lines[-limit:]):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def encode_frame_jpeg(self, mode: str = "split") -> bytes | None:
        with self._lock:
            frame = self._last_frame
            res = self._last_result
            err = self._last_error
        if frame is None or res is None:
            canvas = np.zeros((360, 640, 3), dtype=np.uint8)
            msg = err or "Waiting for first camera frame..."
            cv2.putText(canvas, msg[:60], (24, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
            ok, buf = cv2.imencode(".jpg", canvas)
            return buf.tobytes() if ok else None

        if mode == "depth":
            img = _colorize_depth(frame.depth_m)
        elif mode == "rgb":
            img = frame.color.copy()
            from exhibit_guard import geometry

            box = monitored_box(self.cfg)
            color = (0, 0, 255) if res.state == AlarmState.ALARM else (166, 87, 36)
            geometry.draw_box_wireframe(img, box, self.cfg.world.matrix(), self.cfg.intrinsics.matrix(), color=color, thickness=2)
        else:
            img = _draw_guard_hud(frame.color, frame.depth_m, self.cfg, res)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return buf.tobytes() if ok else None

    def pick(self, rx: float, ry: float) -> dict:
        with self._lock:
            frame = self._last_frame
        if frame is None:
            return {"valid": False, "ambiguous": False, "reason": "no frame available yet"}
        h, w = frame.depth_m.shape
        px = (float(rx) * w, float(ry) * h)
        res = setup_auth.pick_3d_point(px, frame.depth_m, self.cfg.intrinsics.matrix(), self.cfg.world.matrix())
        return {
            "valid": res.valid,
            "ambiguous": res.ambiguous,
            "point_world": [round(float(v), 3) for v in res.point_world] if res.point_world is not None else None,
            "reason": res.reason,
        }

    def authorize(self, pin: str) -> dict:
        ok = self.authorizer.authorize(pin)
        if ok:
            self.auth_unlocked = True
        return {
            "ok": ok,
            "unlocked": self.auth_unlocked,
            "locked": self.authorizer.locked,
            "failed_attempts": self.authorizer.failed_attempts,
            "max_attempts": self.authorizer.max_attempts,
        }

    def lock(self) -> dict:
        self.auth_unlocked = False
        self.logger.audit.log("auth_locked", "maintenance session locked via web UI")
        return {"unlocked": False}

    def reset_background(self) -> dict:
        if not self.auth_unlocked:
            return {"ok": False, "reason": "maintenance session is locked"}
        self.guard.reset_background()
        self.alarm_controller.clear()
        self.logger.audit.log("background_reset", "operator confirmed background reset via web UI")
        return {"ok": True}


def make_server(runtime: GuardWebRuntime, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass  # keep console clean during polling

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = UI_HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/status":
                self._send_json(runtime.status_snapshot())
                return
            if parsed.path == "/api/frame":
                qs = parse_qs(parsed.query)
                mode = qs.get("mode", ["split"])[0]
                jpeg = runtime.encode_frame_jpeg(mode=mode)
                if jpeg is None:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "frame encode failed")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpeg)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode())
            except json.JSONDecodeError:
                self._send_json({"error": "invalid JSON"}, status=HTTPStatus.BAD_REQUEST)
                return
            if self.path == "/api/pick":
                self._send_json(runtime.pick(data.get("rx", 0.5), data.get("ry", 0.5)))
                return
            if self.path == "/api/auth":
                self._send_json(runtime.authorize(str(data.get("pin", ""))))
                return
            if self.path == "/api/lock":
                self._send_json(runtime.lock())
                return
            if self.path == "/api/reset-bg":
                res = runtime.reset_background()
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.FORBIDDEN)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exhibit Guard live web console backend")
    parser.add_argument("--source", default="synthetic", help="'realsense', 'synthetic', or a recording folder")
    parser.add_argument("--scenario", choices=sorted(synthetic.SCENARIOS), default="poke_side")
    parser.add_argument("--config", type=Path, default=config.DEFAULT_PATH)
    parser.add_argument("--background", type=Path, default=None)
    parser.add_argument("--events-dir", type=Path, default=DEFAULT_EVENTS_DIR)
    parser.add_argument("--learn-frames", type=int, default=30)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--beep", action="store_true")
    parser.add_argument("--allow-placeholder", action="store_true")
    parser.add_argument("--pin", default=DEFAULT_DEMO_PIN)
    args = parser.parse_args(argv)

    cfg = config.load(args.config)
    bg_path = args.background if args.background is not None else args.config.with_name("background.npz")
    try:
        if args.source == "realsense":
            source = RealSenseSource()
        elif args.source == "synthetic":
            source = synthetic.SyntheticSource(synthetic.SCENARIOS[args.scenario], seed=0)
            T = tuple(tuple(float(v) for v in r) for r in synthetic.SYNTHETIC_T_WORLD_CAM)
            cfg = replace(cfg, world=config.World(T_world_cam=T, source="marker"))
        else:
            source = PlaybackSource(Path(args.source), realtime=True)
    except CameraError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    runtime = GuardWebRuntime(
        source,
        cfg,
        bg_path=bg_path,
        events_dir=args.events_dir,
        learn_frames=args.learn_frames,
        beep=args.beep,
        allow_placeholder=args.allow_placeholder,
        pin=args.pin,
    )
    server = make_server(runtime, host=args.host, port=args.port)
    runtime.start()
    print(f"Exhibit Guard web console running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        runtime.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
