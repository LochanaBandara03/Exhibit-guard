"""Automated security regression suite for P2.3 (REQ-DET-04, REQ-LOG-03, REQ-CAL-03)."""

import csv
import itertools
import json
import sys
import types

import numpy as np
import pytest

from exhibit_guard import app, config, synthetic
from exhibit_guard.alarm import AlarmState
from exhibit_guard.detection import BackgroundModel, GuardResult, monitored_box
from exhibit_guard.logger import EventLogger
from exhibit_guard.sources import CameraError, EndOfSource, Frame, RealSenseSource


def _make_box_cfg():
    cfg = config.load(config.DEFAULT_PATH)
    return config.Config(
        intrinsics=cfg.intrinsics,
        world=cfg.world,
        box=config.Box(centre=(0.0, 0.0, 0.5), size=(0.4, 0.4, 0.4), yaw=0.0),
        detection=cfg.detection,
    )


def test_box_contains_all_6_faces_12_edges_and_8_corners():
    """REQ-DET-04: verify containment across all 6 faces, 12 edges, and 8 corners."""
    box = monitored_box(_make_box_cfg())
    cx, cy, cz = box.centre
    hx, hy, hz = (s / 2.0 for s in box.size)
    eps = 0.005  # 5 mm inside/outside boundary

    directions = [
        (sx, sy, sz)
        for sx, sy, sz in itertools.product((-1, 0, 1), repeat=3)
        if not (sx == 0 and sy == 0 and sz == 0)
    ]
    # 6 faces + 12 edges + 8 corners = 26 boundary directions.
    assert len(directions) == 26

    inside_pts = np.array([[cx + sx * (hx - eps), cy + sy * (hy - eps), cz + sz * (hz - eps)] for sx, sy, sz in directions])
    outside_pts = np.array([[cx + sx * (hx + eps), cy + sy * (hy + eps), cz + sz * (hz + eps)] for sx, sy, sz in directions])

    assert np.all(box.contains(inside_pts)), "expected all 26 inside boundary points to be contained"
    assert not np.any(box.contains(outside_pts)), "expected all 26 outside boundary points to be excluded"


def test_event_logger_records_capture_failure_without_crashing(tmp_path, monkeypatch):
    """REQ-LOG-03: encode/imwrite failure records alarm_requested=True and capture_ok=False."""
    from exhibit_guard import logger as logger_mod

    monkeypatch.setattr(logger_mod.cv2, "imencode", lambda ext, img: (False, None))
    cfg = config.load(config.DEFAULT_PATH)
    ev = EventLogger(events_dir=tmp_path, min_free_bytes=1)
    frame = Frame(np.zeros((48, 64, 3), dtype=np.uint8), np.full((48, 64), 1.5, dtype=np.float64), 1.0)
    res = GuardResult(
        state=AlarmState.ALARM,
        triggered=True,
        ended=False,
        blobs=[],
        tracks=[],
        view_blocked=False,
        bg_ready=True,
        bg_progress=1.0,
        fg_mask=np.zeros((48, 64), dtype=bool),
        event_start_s=1.0,
        event_end_s=None,
    )
    ev.handle(frame, res, cfg, alarm_requested=True)
    ev.close(1.5)

    with (tmp_path / "events.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    open_row = dict(zip(header, rows[1], strict=True))
    assert open_row["status"] == "OPEN"
    assert open_row["alarm_requested"] == "True"
    assert open_row["capture_ok"] == "False"

    audit_types = [json.loads(line)["event_type"] for line in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "capture_fault" in audit_types
    assert "alarm_open" in audit_types


def test_config_and_background_sha256_sidecars_match(tmp_path):
    """REQ-CAL-03 / REQ-VOL-03: saved config.yaml and background.npz have valid SHA-256 sidecars."""
    cfg = config.load(config.DEFAULT_PATH)
    cfg_path = tmp_path / "config.yaml"
    config.save(cfg, cfg_path)
    cfg_sidecar = tmp_path / "config.yaml.sha256"
    assert cfg_sidecar.exists()
    assert cfg_sidecar.read_text(encoding="utf-8").split()[0] == config.sha256_file(cfg_path)

    bg = BackgroundModel(target_frames=1)
    bg.add_frame(np.full((48, 64), 2.0, dtype=np.float64))
    bg_path = tmp_path / "background.npz"
    bg.save(bg_path)
    bg_sidecar = tmp_path / "background.npz.sha256"
    assert bg_sidecar.exists()
    assert bg_sidecar.read_text(encoding="utf-8").split()[0] == config.sha256_file(bg_path)


def test_run_guard_writes_startup_state_and_shutdown_audit_entries(tmp_path):
    """SO-10 / REQ-SEN-04: run_guard writes startup, state_transition, and shutdown entries."""

    class OneFrameSource:
        intrinsics = synthetic.SYNTHETIC_INTRINSICS

        def __init__(self):
            self._done = False

        def read(self):
            if self._done:
                raise EndOfSource()
            self._done = True
            return Frame(np.zeros((48, 64, 3), dtype=np.uint8), np.full((48, 64), 2.0, dtype=np.float64), 0.1)

        def close(self):
            pass

    cfg = config.load(config.DEFAULT_PATH)
    app.run_guard(
        OneFrameSource(),
        cfg,
        bg_path=tmp_path / "missing_bg.npz",
        events_dir=tmp_path / "events",
        learn_frames=2,
        display=False,
        beep=False,
        allow_placeholder=True,
    )
    entries = [
        json.loads(line)["event_type"]
        for line in (tmp_path / "events" / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "startup" in entries
    assert "state_transition" in entries
    assert "shutdown" in entries


def test_realsense_rejects_repeated_frame_number(monkeypatch):
    """REQ-D435-04: repeated frame numbers raise CameraError."""
    rs = types.SimpleNamespace(
        stream=types.SimpleNamespace(depth="depth", color="color"),
        format=types.SimpleNamespace(z16="z16", bgr8="bgr8"),
        camera_info=types.SimpleNamespace(serial_number="serial"),
        option=types.SimpleNamespace(),
    )

    class Intr:
        fx, fy, ppx, ppy, width, height = 610.0, 610.0, 32.0, 24.0, 64, 48
        coeffs = []

    class Sensor:
        def get_depth_scale(self):
            return 0.001

        def supports(self, opt):
            return False

    class Device:
        def first_depth_sensor(self):
            return Sensor()

        def get_info(self, key):
            return "SN1"

    class Profile:
        def get_device(self):
            return Device()

        def get_stream(self, kind):
            return types.SimpleNamespace(as_video_stream_profile=lambda: types.SimpleNamespace(get_intrinsics=lambda: Intr()))

    class Aligned:
        def get_depth_frame(self):
            return types.SimpleNamespace(
                get_data=lambda: np.full((48, 64), 2000, dtype=np.uint16),
                get_timestamp=lambda: 1000.0,
                get_frame_number=lambda: 5,
            )

        def get_color_frame(self):
            return types.SimpleNamespace(
                get_data=lambda: np.full((48, 64, 3), 10, dtype=np.uint8),
                get_timestamp=lambda: 1000.0,
                get_frame_number=lambda: 5,
            )

        def get_timestamp(self):
            return 1000.0

    class Pipeline:
        def start(self, cfg):
            return Profile()

        def wait_for_frames(self, timeout_ms=2000):
            return "fs"

        def stop(self):
            pass

    rs.context = lambda: types.SimpleNamespace(query_devices=lambda: [0])
    rs.config = lambda: types.SimpleNamespace(enable_stream=lambda *a: None)
    rs.pipeline = Pipeline
    rs.align = lambda kind: types.SimpleNamespace(process=lambda fs: Aligned())
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)

    src = RealSenseSource(width=64, height=48, warmup_frames=0)
    src.read()
    with pytest.raises(CameraError, match="non-monotonic/repeated frame number"):
        src.read()
    src.close()
