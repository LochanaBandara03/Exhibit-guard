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
    # Use a 15 mm floor to match synthetic stereo depth noise at 1.5 m (see test_detection.py).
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

    exhibit = geometry.Box(centre=(0.0, 0.0, 0.10), size=(0.20, 0.20, 0.20), yaw=0.0)
    pix = geometry.project_points(
        exhibit.corners(),
        synthetic.SYNTHETIC_T_WORLD_CAM,
        synthetic.SYNTHETIC_INTRINSICS.matrix(),
    )
    pad = 25
    x0 = max(0, int(np.floor(pix[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(pix[:, 1].min())) - pad)
    x1 = min(synthetic.WIDTH, int(np.ceil(pix[:, 0].max())) + pad)
    y1 = min(synthetic.HEIGHT, int(np.ceil(pix[:, 1].max())) + pad)
    roi_str = f"{x0},{y0},{x1 - x0},{y1 - y0}"

    rc_setup = app.main(
        [
            "--mode",
            "setup",
            "--source",
            "synthetic",
            "--scenario",
            "empty",
            "--roi",
            roi_str,
            "--margin-cm",
            "15",
            "--learn-frames",
            "5",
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
    assert bg_path.exists()
    capsys.readouterr()

    rc_behind = app.main(
        [
            "--mode",
            "auto",
            "--source",
            "synthetic",
            "--scenario",
            "walk_behind",
            "--max-frames",
            "60",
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
    assert "0 alarm(s)" in out_behind

    rc_poke = app.main(
        [
            "--mode",
            "auto",
            "--source",
            "synthetic",
            "--scenario",
            "poke_side",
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
    assert rc_poke == 0
    assert (events_dir / "events.csv").exists()
