
import numpy as np

from exhibit_guard import app, config
from exhibit_guard.detection import BackgroundModel
from exhibit_guard.sources import Frame, RecordingWriter


def test_main_warns_while_intrinsics_are_placeholder(capsys):
    rc = app.main(["--mode", "guard", "--source", "synthetic", "--scenario", "empty", "--no-display", "--no-beep", "--max-frames", "5"])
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
    )

    assert alarms == 1
    assert ctrl.trigger_count == 1
    assert order == ["alarm", "logger"]
