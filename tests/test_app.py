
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
