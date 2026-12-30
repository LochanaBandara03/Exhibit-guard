
import numpy as np

from exhibit_guard import app, config
from exhibit_guard.detection import BackgroundModel
from exhibit_guard.sources import Frame, RecordingWriter


def test_main_warns_while_intrinsics_are_placeholder(capsys):
    rc = app.main(
        [
            "--mode",
            "guard",
            "--source",
            "synthetic",
            "--scenario",
            "empty",
            "--no-display",
            "--no-beep",
            "--max-frames",
            "5",
            "--allow-placeholder",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "intrinsics are a placeholder" in out


def test_headless_guard_mode_on_playback_folder_with_saved_background(tmp_path):
    rec = tmp_path / "rec"
    intr = config.Intrinsics(fx=610.0, fy=610.0, cx=320.0, cy=240.0, width=64, height=48, source="factory")
    writer = RecordingWriter(rec, intr, fps=10.0, origin="test", T_world_cam=np.eye(4))
    for i in range(4):
        writer.write(
            Frame(
                color=np.zeros((48, 64, 3), dtype=np.uint8),
                depth_m=np.full((48, 64), 2.0, dtype=np.float64),
                timestamp=i * 0.1,
            )
        )
    writer.close()

    bg = BackgroundModel(target_frames=2)
    bg.add_frame(np.full((48, 64), 2.0, dtype=np.float64))
    bg.add_frame(np.full((48, 64), 2.0, dtype=np.float64))
    bg_path = tmp_path / "background.npz"
    bg.save(bg_path)

    cfg_path = tmp_path / "config.yaml"
    config.save(config.load(config.DEFAULT_PATH), cfg_path)
    events_dir = tmp_path / "events"

    rc = app.main(
        [
            "--mode",
            "guard",
            "--source",
            str(rec),
            "--config",
            str(cfg_path),
            "--background",
            str(bg_path),
            "--events-dir",
            str(events_dir),
            "--no-display",
            "--no-beep",
            "--allow-placeholder",
        ]
    )
    assert rc == 0


def test_run_guard_triggers_alarm_before_failing_logger(tmp_path, monkeypatch):
    from exhibit_guard import synthetic
    from exhibit_guard.alarm import AlarmController, AlarmOutput, AlarmState, OutputStatus
    from exhibit_guard.detection import GuardResult
    from exhibit_guard.sources import EndOfSource

    order: list[str] = []

    class RecordingOutput(AlarmOutput):
        name = "recorder"

        def trigger(self, event_id: int | None = None) -> OutputStatus:
            order.append("alarm")
            return OutputStatus(name=self.name, requested=True, acknowledged=True)

    class FailingLogger:
        def handle(self, frame, res, cfg):
            if res.triggered:
                order.append("logger")
            raise OSError("disk full")

        def close(self, last_ts=None):
            raise OSError("disk full on close")

    class OneFrameSource:
        intrinsics = synthetic.SYNTHETIC_INTRINSICS

        def __init__(self):
            self._done = False

        def read(self):
            if self._done:
                raise EndOfSource()
            self._done = True
            return Frame(
                color=np.zeros((48, 64, 3), dtype=np.uint8),
                depth_m=np.full((48, 64), 2.0, dtype=np.float64),
                timestamp=1.0,
            )

        def close(self):
            pass

    monkeypatch.setattr(
        app.Guard,
        "process",
        lambda self, frame: GuardResult(
            state=AlarmState.ALARM,
            triggered=True,
            ended=False,
            event_start_s=1.0,
            event_end_s=None,
            bg_ready=True,
            bg_progress=1.0,
            view_blocked=False,
            blobs=[],
            tracks=[],
            fg_mask=np.zeros((48, 64), dtype=bool),
        ),
    )

    cfg = config.load(config.DEFAULT_PATH)
    ctrl = AlarmController([RecordingOutput()])
    alarms = app.run_guard(
        OneFrameSource(),
        cfg,
        bg_path=tmp_path / "missing_bg.npz",
        events_dir=tmp_path / "events",
        learn_frames=1,
        display=False,
        beep=False,
        alarm_controller=ctrl,
        event_logger=FailingLogger(),
        allow_placeholder=True,
    )

    assert alarms == 1
    assert ctrl.trigger_count == 1
    assert order == ["alarm", "logger"]


def test_run_guard_handles_camera_error_fault_and_recovery(tmp_path, capsys):
    from exhibit_guard import synthetic
    from exhibit_guard.alarm import AlarmController, AlarmOutput, OutputStatus
    from exhibit_guard.sources import CameraError, EndOfSource

    class RecordingOutput(AlarmOutput):
        name = "fault_recorder"

        def __init__(self):
            self.triggers = 0
            self.clears = 0

        def trigger(self, event_id: int | None = None) -> OutputStatus:
            self.triggers += 1
            return OutputStatus(name=self.name, requested=True, acknowledged=True)

        def clear(self) -> OutputStatus:
            self.clears += 1
            return OutputStatus(name=self.name, requested=False, acknowledged=True)

    class FlakySource:
        intrinsics = synthetic.SYNTHETIC_INTRINSICS

        def __init__(self):
            self._calls = 0

        def read(self):
            self._calls += 1
            if self._calls == 1:
                raise CameraError("USB disconnected")
            if self._calls == 2:
                return Frame(
                    color=np.zeros((48, 64, 3), dtype=np.uint8),
                    depth_m=np.full((48, 64), 2.0, dtype=np.float64),
                    timestamp=0.1,
                )
            raise EndOfSource()

        def close(self):
            pass

    rec_out = RecordingOutput()
    ctrl = AlarmController([rec_out])
    cfg = config.load(config.DEFAULT_PATH)
    app.run_guard(
        FlakySource(),
        cfg,
        bg_path=tmp_path / "missing_bg.npz",
        events_dir=tmp_path / "events",
        learn_frames=1,
        display=False,
        beep=False,
        alarm_controller=ctrl,
        max_camera_retries=3,
        camera_retry_delay_s=0.0,
        allow_placeholder=True,
    )
    err = capsys.readouterr().err
    assert "SYSTEM STATE -> FAULT" in err
    assert "CAMERA FAULT (1/3): USB disconnected" in err
    assert rec_out.triggers == 1
    assert rec_out.clears == 1


class _NeverReadSource:
    def __init__(self, intrinsics):
        self.intrinsics = intrinsics

    def read(self):
        raise AssertionError("should not read frames when startup gate blocks monitoring")

    def close(self):
        pass


def test_run_guard_refuses_placeholder_without_flag(tmp_path, capsys):
    from exhibit_guard import synthetic

    cfg = config.load(config.DEFAULT_PATH)
    alarms = app.run_guard(
        _NeverReadSource(synthetic.SYNTHETIC_INTRINSICS),
        cfg,
        bg_path=tmp_path / "missing_bg.npz",
        events_dir=tmp_path / "events",
        display=False,
        beep=False,
    )
    assert alarms == 0
    assert "CALIBRATION_REQUIRED" in capsys.readouterr().err


def test_run_guard_rejects_mismatched_background_shape(tmp_path, capsys):
    from exhibit_guard import synthetic

    bg = BackgroundModel(target_frames=1)
    bg.add_frame(np.full((48, 64), 2.0, dtype=np.float64))
    bg_path = tmp_path / "background.npz"
    bg.save(bg_path)

    cfg = config.load(config.DEFAULT_PATH)
    alarms = app.run_guard(
        _NeverReadSource(synthetic.SYNTHETIC_INTRINSICS),
        cfg,
        bg_path=bg_path,
        events_dir=tmp_path / "events",
        display=False,
        beep=False,
        allow_placeholder=True,
    )
    assert alarms == 0
    assert "background shape" in capsys.readouterr().err


class _SkewThenEndSource:
    """Raises CameraError `failures` times, then ends."""

    def __init__(self, intrinsics, failures):
        self.intrinsics = intrinsics
        self._failures = failures
        self.reads = 0

    def read(self):
        from exhibit_guard.sources import CameraError, EndOfSource

        self.reads += 1
        if self.reads <= self._failures:
            raise CameraError("RealSense RGB/depth sync skew exceeded 33.0 ms")
        raise EndOfSource()

    def close(self):
        pass


def test_setup_skips_transient_camera_errors(tmp_path, capsys):
    cfg = config.load(config.DEFAULT_PATH)
    src = _SkewThenEndSource(cfg.intrinsics, failures=2)
    app.run_setup(src, cfg, tmp_path / "config.yaml", tmp_path / "background.npz", max_camera_failures=5)
    assert src.reads == 3
    assert "CAMERA WARNING (1/5)" in capsys.readouterr().err


def test_setup_raises_after_persistent_camera_errors(tmp_path):
    import pytest

    from exhibit_guard.sources import CameraError

    cfg = config.load(config.DEFAULT_PATH)
    src = _SkewThenEndSource(cfg.intrinsics, failures=100)
    with pytest.raises(CameraError):
        app.run_setup(src, cfg, tmp_path / "config.yaml", tmp_path / "background.npz", max_camera_failures=3)
    assert src.reads == 3


def _top_down_cfg():
    """Camera 1 m above the plinth looking straight down; world Z up, origin under the camera."""
    from dataclasses import replace

    cfg = config.load(config.DEFAULT_PATH)
    T = ((1.0, 0.0, 0.0, 0.0), (0.0, -1.0, 0.0, 0.0), (0.0, 0.0, -1.0, 1.0), (0.0, 0.0, 0.0, 1.0))
    return replace(cfg, world=config.World(T_world_cam=T, source="marker"))


def test_fit_exhibit_box_drops_plinth_and_sits_on_plinth():
    cfg = _top_down_cfg()
    h, w = cfg.intrinsics.height, cfg.intrinsics.width
    cx, cy, fx = int(cfg.intrinsics.cx), int(cfg.intrinsics.cy), cfg.intrinsics.fx
    depth = np.full((h, w), 1.0)  # plinth surface (world Z = 0)
    half_px = int(round(0.05 * fx / 0.8))  # 10 x 10 cm exhibit top face, 20 cm tall
    depth[cy - half_px : cy + half_px, cx - half_px : cx + half_px] = 0.8
    mask = np.zeros((h, w), dtype=bool)
    mask[cy - 60 : cy + 60, cx - 60 : cx + 60] = True  # sloppy selection includes plinth around it

    profile, box = app.fit_exhibit_box(np.zeros((h, w, 3), np.uint8), depth, mask, cfg, padding_m=0.03)

    bottom = box.centre[2] - box.size[2] / 2.0
    top = box.centre[2] + box.size[2] / 2.0
    assert abs(bottom) < 1e-9  # starts on the plinth, not below it
    assert abs(top - 0.23) < 0.005  # 20 cm exhibit + 3 cm padding
    assert abs(box.size[0] - 0.16) < 0.01 and abs(box.size[1] - 0.16) < 0.01  # plinth pixels ignored
    assert abs(box.centre[0]) < 0.01 and abs(box.centre[1]) < 0.01
    assert profile.box_size == box.size


def test_ui_compose_layout_and_click_mapping():
    from exhibit_guard import ui

    left = np.zeros((480, 640, 3), np.uint8)
    screen = ui.compose(
        left,
        left,
        title="t",
        headline="h",
        detail="d",
        checklist=[("Marker", True), ("Saved", False)],
        progress=0.5,
        keys=[[("Q", "quit")], [("B", "background")]],
    )
    assert screen.shape == (ui.HEADER_H + 480 + ui.FOOTER_H, 1280, 3)
    assert ui.to_view_coords(10, ui.HEADER_H + 5, 640, 480) == (10, 5)
    assert ui.to_view_coords(700, ui.HEADER_H + 5, 640, 480) is None  # depth view
    assert ui.to_view_coords(10, 5, 640, 480) is None  # header
