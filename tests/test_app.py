from pathlib import Path

import numpy as np

from exhibit_guard import app, config, geometry, synthetic
from exhibit_guard.detection import BackgroundModel
from exhibit_guard.sources import Frame, RecordingWriter


def test_main_warns_while_intrinsics_are_placeholder(capsys):
    rc = app.main()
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


def test_auto_mode_without_saved_artifact_fails_cleanly_when_headless(tmp_path, capsys):
    cfg_path = tmp_path / "config.yaml"
    config.save(config.load(config.DEFAULT_PATH), cfg_path)
    bg_path = tmp_path / "background.npz"

    rc = app.main(
        [
            "--mode",
            "auto",
            "--source",
            "synthetic",
            "--scenario",
            "empty",
            "--config",
            str(cfg_path),
            "--background",
            str(bg_path),
            "--no-display",
            "--no-beep",
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "no saved artifact found" in captured.err.lower()


def test_setup_with_roi_then_auto_mode_monitors_3d_box(tmp_path, capsys):
    cfg_path = tmp_path / "config.yaml"
    base_cfg = config.load(config.DEFAULT_PATH)
    base_det = config.Detection(
        background_k=base_cfg.detection.background_k,
        depth_floor_m=0.015,
        min_blob_area_cm2=base_cfg.detection.min_blob_area_cm2,
        dwell_ms=base_cfg.detection.dwell_ms,
        cooldown_s=base_cfg.detection.cooldown_s,
        box_margin_m=base_cfg.detection.box_margin_m,
    )
    config.save(
        config.Config(
            intrinsics=base_cfg.intrinsics,
            world=base_cfg.world,
            box=base_cfg.box,
            detection=base_det,
            artifact=base_cfg.artifact,
        ),
        cfg_path,
    )
    bg_path = tmp_path / "background.npz"
    events_dir = tmp_path / "events"

    intr = config.Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480, source="factory")
    base_depth = np.full((480, 640), 2.4, dtype=np.float64)
    base_depth[172:308, 265:375] = 1.10
    color = np.zeros((480, 640, 3), dtype=np.uint8)

    def _write_rec(folder, frames):
        writer = RecordingWriter(folder, intr, fps=10.0, origin="test", T_world_cam=np.eye(4))
        for i, d in enumerate(frames):
            writer.write(Frame(color=color, depth_m=d, timestamp=i * 0.1))
        writer.close()

    setup_rec = tmp_path / "setup_rec"
    _write_rec(setup_rec, [base_depth for _ in range(5)])

    behind_frames = []
    for i in range(12):
        d = base_depth.copy()
        c0 = 100 + i * 35
        c1 = min(640, c0 + 90)
        mask = np.zeros_like(d, dtype=bool)
        mask[80:400, c0:c1] = True
        d[mask & (d > 1.85)] = 1.85
        behind_frames.append(d)
    behind_rec = tmp_path / "behind_rec"
    _write_rec(behind_rec, behind_frames)

    intrude_frames = []
    for i in range(12):
        d = base_depth.copy()
        if 2 <= i <= 8:
            d[200:260, 340:410] = 1.05
        intrude_frames.append(d)
    intrude_rec = tmp_path / "intrude_rec"
    _write_rec(intrude_rec, intrude_frames)

    rc_setup = app.main(
        [
            "--mode",
            "setup",
            "--source",
            str(setup_rec),
            "--roi",
            "240,150,160,180",
            "--margin-cm",
            "10",
            "--learn-frames",
            "4",
            "--config",
            str(cfg_path),
            "--background",
            str(bg_path),
            "--no-display",
        ]
    )
    assert rc_setup == 0
    saved_cfg = config.load(cfg_path)
    assert saved_cfg.artifact.configured is True
    assert saved_cfg.world.source == "camera"
    assert bg_path.exists()
    capsys.readouterr()

    rc_behind = app.main(
        [
            "--mode",
            "auto",
            "--source",
            str(behind_rec),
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
    assert rc_behind == 0
    out_behind = capsys.readouterr().out
    assert "Artifact verified" in out_behind
    assert "0 alarm(s)" in out_behind

    rc_intrude = app.main(
        [
            "--mode",
            "auto",
            "--source",
            str(intrude_rec),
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
    assert rc_intrude == 0
    assert (events_dir / "events.csv").exists()
