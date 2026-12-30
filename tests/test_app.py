from pathlib import Path

import numpy as np

from exhibit_guard import app, artifact, config, geometry, synthetic
from exhibit_guard.sources import Frame, RecordingWriter


def test_main_warns_while_intrinsics_are_placeholder(capsys):
    rc = app.main(
        ["--mode", "guard", "--source", "synthetic", "--scenario", "empty", "--no-display", "--max-frames", "5"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "intrinsics are a placeholder" in out


def test_headless_guard_mode_on_playback_folder_with_saved_ref(tmp_path):
    rec = tmp_path / "rec"
    intr = config.Intrinsics(fx=610.0, fy=610.0, cx=320.0, cy=240.0, width=64, height=48, source="factory")
    writer = RecordingWriter(rec, intr, fps=10.0, origin="test", T_world_cam=np.eye(4))
    bgr = np.full((48, 64, 3), 220, dtype=np.uint8)
    bgr[10:38, 18:46] = (40, 60, 160)
    depth = np.full((48, 64), 2.0, dtype=np.float64)
    depth[10:38, 18:46] = 1.0
    for i in range(4):
        writer.write(Frame(color=bgr, depth_m=depth, timestamp=i * 0.1))
    writer.close()

    extracted = artifact.extract_artifact_from_roi(depth, (12, 6, 40, 36), intr.matrix(), color_bgr=bgr)
    ref = artifact.build_artifact_reference(bgr, extracted, artifact_override=extracted.artifact)
    artifact.save_artifact_reference(ref, tmp_path / "artifact_ref.npz")

    base_cfg = config.load(config.DEFAULT_PATH)
    cfg_path = tmp_path / "config.yaml"
    config.save(
        config.Config(
            intrinsics=intr,
            world=extracted.world,
            box=extracted.safety_box,
            detection=base_cfg.detection,
            artifact=extracted.artifact,
        ),
        cfg_path,
    )
    events_dir = tmp_path / "events"

    rc = app.main(
        [
            "--mode",
            "guard",
            "--source",
            str(rec),
            "--config",
            str(cfg_path),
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
    color = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
    color[172:308, 265:375] = (35, 45, 160)
    for ri, r in enumerate(range(180, 300, 16)):
        for ci, c in enumerate(range(273, 367, 16)):
            if (ri + ci) % 2 == 0:
                color[r : r + 10, c : c + 10] = (230, 210, 50)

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
    assert "Dynamic tracking active" in out_behind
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


def test_setup_then_dynamic_auto_tracks_moving_artifact_and_catches_intrusion(tmp_path, capsys):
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
    ref_path = tmp_path / "artifact_ref.npz"
    events_dir = tmp_path / "events"
    intr = config.Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480, source="factory")

    def _scene(obj_x0, obj_y0=180, obj_w=100, obj_h=120, obj_z=1.10):
        bgr = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
        d = np.full((480, 640), 2.4, dtype=np.float64)
        x1, y1 = obj_x0 + obj_w, obj_y0 + obj_h
        bgr[obj_y0:y1, obj_x0:x1] = (35, 45, 160)
        for ri, r in enumerate(range(obj_y0 + 8, y1 - 8, 16)):
            for ci, c in enumerate(range(obj_x0 + 8, x1 - 8, 16)):
                if (ri + ci) % 2 == 0:
                    bgr[r : r + 10, c : c + 10] = (230, 210, 50)
        d[obj_y0:y1, obj_x0:x1] = obj_z
        return bgr, d

    def _write_rec(folder, pairs):
        writer = RecordingWriter(folder, intr, fps=10.0, origin="test", T_world_cam=np.eye(4))
        for i, (bgr, d) in enumerate(pairs):
            writer.write(Frame(color=bgr, depth_m=d, timestamp=i * 0.1))
        writer.close()

    setup_rec = tmp_path / "dyn_setup"
    _write_rec(setup_rec, [_scene(270) for _ in range(5)])
    rc_setup = app.main(
        [
            "--mode",
            "setup",
            "--source",
            str(setup_rec),
            "--roi",
            "240,150,160,180",
            "--margin-cm",
            "14",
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
    assert ref_path.exists()
    capsys.readouterr()

    # Artifact slides 25 px right (~4.6 cm) inside home zone while passerby walks behind at Z=1.85 m.
    move_pairs = []
    for i in range(10):
        bgr, d = _scene(270 + min(25, i * 5))
        c0 = 100 + i * 35
        c1 = min(640, c0 + 90)
        behind = np.zeros_like(d, dtype=bool)
        behind[80:400, c0:c1] = True
        d[behind & (d > 1.85)] = 1.85
        move_pairs.append((bgr, d))
    move_rec = tmp_path / "dyn_move"
    _write_rec(move_rec, move_pairs)

    rc_move = app.main(
        [
            "--mode",
            "auto",
            "--source",
            str(move_rec),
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
    assert rc_move == 0
    assert "0 alarm(s)" in capsys.readouterr().out

    # Artifact moved 25 px right AND hand enters its moving 3-D safety shell at Z=1.05 m.
    intrude_pairs = []
    for i in range(10):
        bgr, d = _scene(295)
        if i >= 1:
            bgr[190:270, 405:455] = (140, 170, 210)
            d[190:270, 405:455] = 1.05
        intrude_pairs.append((bgr, d))
    intrude_rec = tmp_path / "dyn_intrude"
    _write_rec(intrude_rec, intrude_pairs)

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
    csv_text = (events_dir / "events.csv").read_text(encoding="utf-8")
    assert "intrusion" in csv_text
