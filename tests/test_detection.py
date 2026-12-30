from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import pytest

from exhibit_guard import artifact, config, geometry, synthetic
from exhibit_guard.alarm import AlarmReason, AlarmState
from exhibit_guard.detection import (
    BackgroundModel,
    Blob,
    CentroidTracker,
    DynamicGuard,
    Guard,
    clean_depth,
    extract_blobs,
    foreground_mask,
    is_view_blocked,
)
from exhibit_guard.sources import EndOfSource, Frame, PlaybackSource

ROOT = Path(__file__).resolve().parents[1]


def _cfg_for_synthetic():
    base = config.load(config.DEFAULT_PATH)
    T = tuple(tuple(float(v) for v in row) for row in synthetic.SYNTHETIC_T_WORLD_CAM)
    return config.Config(
        intrinsics=synthetic.SYNTHETIC_INTRINSICS,
        world=config.World(T_world_cam=T, source="marker"),
        box=config.Box(
            centre=synthetic.PROTECTED_BOX.centre,
            size=synthetic.PROTECTED_BOX.size,
            yaw=synthetic.PROTECTED_BOX.yaw,
        ),
        detection=config.Detection(
            background_k=3.0,
            depth_floor_m=0.015,
            min_blob_area_cm2=10.0,
            dwell_ms=200.0,
            cooldown_s=2.0,
            box_margin_m=0.02,
        ),
    )


def _planar_bg(depth_m=2.0, h=120, w=160):
    bg = BackgroundModel(target_frames=5)
    for _ in range(5):
        bg.add_frame(np.full((h, w), depth_m, dtype=np.float64))
    assert bg.is_ready
    return bg


def test_clean_depth_holes_never_produce_foreground():
    bg = _planar_bg(2.0, h=60, w=80)
    K = np.array([[600.0, 0.0, 40.0], [0.0, 600.0, 30.0], [0.0, 0.0, 1.0]])
    depth = np.full((60, 80), 2.0, dtype=np.float64)
    depth[10:25, 10:25] = 0.0  # hole
    cleaned = clean_depth(depth, median_ksize=3)
    assert np.all(np.isnan(cleaned[10:25, 10:25]))
    pts = geometry.depth_to_points(cleaned, K)
    box = geometry.Box(centre=(0.0, 0.0, 2.0), size=(1.0, 1.0, 1.0), yaw=0.0)
    fg = foreground_mask(pts, cleaned, bg, box, k=3.0, floor_m=0.005)
    assert not np.any(fg)


def test_background_model_save_and_load_roundtrip(tmp_path):
    bg = _planar_bg(1.5, h=40, w=50)
    path = tmp_path / "bg.npz"
    bg.save(path)
    loaded = BackgroundModel.load(path)
    assert loaded.is_ready
    np.testing.assert_allclose(loaded.median, bg.median)
    np.testing.assert_allclose(loaded.std, bg.std)


def test_foreground_mask_inside_vs_outside_box():
    K = np.array([[600.0, 0.0, 80.0], [0.0, 600.0, 60.0], [0.0, 0.0, 1.0]])
    bg = _planar_bg(2.0, h=120, w=160)
    box = geometry.Box(centre=(0.0, 0.0, 1.2), size=(0.4, 0.4, 0.4), yaw=0.0)

    # Object inside box (z=1.2)
    d_in = np.full((120, 160), 2.0, dtype=np.float64)
    d_in[55:65, 75:85] = 1.2
    pts_in = geometry.depth_to_points(d_in, K)
    fg_in = foreground_mask(pts_in, d_in, bg, box, k=3.0, floor_m=0.005)
    assert np.sum(fg_in) > 0

    # Same object just outside box (z=0.95 < 1.0)
    d_out = np.full((120, 160), 2.0, dtype=np.float64)
    d_out[55:65, 75:85] = 0.95
    pts_out = geometry.depth_to_points(d_out, K)
    fg_out = foreground_mask(pts_out, d_out, bg, box, k=3.0, floor_m=0.005)
    assert np.sum(fg_out) == 0


def test_metric_blob_area_is_distance_invariant_within_15_percent():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    # 10 cm^2 square = sqrt(10) cm side = 0.03162 m
    side_m = np.sqrt(10.0) / 100.0
    areas = []
    for dist in (0.8, 1.5):
        side_px = int(round(side_m * 600.0 / dist))
        fg = np.zeros((480, 640), dtype=bool)
        r0, c0 = 240 - side_px // 2, 320 - side_px // 2
        fg[r0 : r0 + side_px, c0 : c0 + side_px] = True
        depth = np.full((480, 640), dist, dtype=np.float64)
        pts = geometry.depth_to_points(depth, K)
        blobs, _ = extract_blobs(fg, depth, pts, K, min_area_cm2=1.0, open_ksize=0)
        assert len(blobs) == 1
        areas.append(blobs[0].area_cm2)
    assert areas[0] == pytest.approx(10.0, rel=0.15)
    assert areas[1] == pytest.approx(10.0, rel=0.15)


def test_centroid_tracker_keeps_ids_for_crossing_blobs():
    tracker = CentroidTracker(max_distance_px=50.0)

    def _blob(x, y):
        return Blob(centroid_px=(x, y), area_cm2=20.0, nearest_world=(0.0, 0.0, 0.2), min_depth_m=1.0, bbox_px=(0, 0, 5, 5))

    t0 = tracker.update([_blob(100.0, 100.0), _blob(200.0, 100.0)])
    id_left = next(t.track_id for t in t0 if t.centroid_px[0] == 100.0)
    id_right = next(t.track_id for t in t0 if t.centroid_px[0] == 200.0)

    # Move toward each other and cross
    for step in range(1, 7):
        x_a = 100.0 + step * 25.0
        x_b = 200.0 - step * 25.0
        tracks = tracker.update([_blob(x_a, 100.0), _blob(x_b, 100.0)])
        by_id = {t.track_id: t.centroid_px[0] for t in tracks}
        assert by_id[id_left] == pytest.approx(x_a)
        assert by_id[id_right] == pytest.approx(x_b)


def test_view_blocked_warning_on_occluding_wall():
    K = np.array([[600.0, 0.0, 80.0], [0.0, 600.0, 60.0], [0.0, 0.0, 1.0]])
    T_world_cam = np.eye(4)
    bg = _planar_bg(2.0, h=120, w=160)
    box = geometry.Box(centre=(0.0, 0.0, 1.5), size=(0.3, 0.3, 0.3), yaw=0.0)
    wall = np.full((120, 160), 0.5, dtype=np.float64)
    assert is_view_blocked(wall, bg, box, T_world_cam, K, k=3.0, floor_m=0.01)


@pytest.mark.parametrize(
    ("scenario_name", "expect_alarm"),
    [
        ("empty", False),
        ("walk_behind", False),
        ("wave_beside", False),
        ("poke_side", True),
        ("two_people", True),
    ],
)
def test_guard_core_claim_on_synthetic_scenarios(scenario_name, expect_alarm):
    cfg = _cfg_for_synthetic()
    rec_dir = ROOT / "recordings" / "synthetic" / scenario_name
    if (rec_dir / "meta.yaml").exists():
        src = PlaybackSource(rec_dir)
        guard = Guard(cfg, learn_frames=5)
        step = 6  # process every 6th frame (~5 Hz) so unit tests stay fast
    else:
        src = synthetic.SyntheticSource(replace(synthetic.SCENARIOS[scenario_name], fps=5), seed=1)
        guard = Guard(cfg, learn_frames=3)
        step = 1
    triggered = 0
    idx = 0
    while True:
        try:
            frame = src.read()
        except EndOfSource:
            break
        if idx % step == 0:
            res = guard.process(frame)
            if res.triggered:
                triggered += 1
        idx += 1
    src.close()
    if expect_alarm:
        assert triggered >= 1
    else:
        assert triggered == 0


def test_guard_pipeline_performance_640x480():
    cfg = _cfg_for_synthetic()
    bg = _planar_bg(2.0, h=480, w=640)
    guard = Guard(cfg, bg_model=bg)
    frame = Frame(
        color=np.zeros((480, 640, 3), dtype=np.uint8),
        depth_m=np.full((480, 640), 2.0, dtype=np.float64),
        timestamp=0.0,
    )
    guard.process(frame)  # warm up lru_cache
    t0 = time.perf_counter()
    for i in range(30):
        guard.process(Frame(color=frame.color, depth_m=frame.depth_m, timestamp=(i + 1) / 30.0))
    elapsed = time.perf_counter() - t0
    ms_per_frame = (elapsed / 30.0) * 1000.0
    assert ms_per_frame < 33.3, f"pipeline took {ms_per_frame:.1f} ms/frame (> 33.3 ms)"


def _make_dynamic_scene(obj_x0, obj_y0, obj_w=100, obj_h=120, obj_z=1.10):
    bgr = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
    depth = np.full((480, 640), 2.4, dtype=np.float64)
    x1, y1 = obj_x0 + obj_w, obj_y0 + obj_h
    bgr[obj_y0:y1, obj_x0:x1] = (35, 45, 160)
    for ri, r in enumerate(range(obj_y0 + 8, y1 - 8, 16)):
        for ci, c in enumerate(range(obj_x0 + 8, x1 - 8, 16)):
            if (ri + ci) % 2 == 0:
                bgr[r : r + 10, c : c + 10] = (230, 210, 50)
    depth[obj_y0:y1, obj_x0:x1] = obj_z
    return bgr, depth


def _build_dynamic_guard():
    intr = config.Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480, source="factory")
    bgr0, depth0 = _make_dynamic_scene(270, 180)
    margins = config.Margins(left_right_m=0.14, top_m=0.12, bottom_m=0.0, front_back_m=0.15)
    ext = artifact.extract_artifact_from_roi(depth0, (240, 150, 160, 180), intr.matrix(), color_bgr=bgr0, margins=margins)
    ref = artifact.build_artifact_reference(bgr0, ext)
    cfg = config.Config(
        intrinsics=intr,
        world=ext.world,
        box=ext.safety_box,
        detection=config.Detection(
            background_k=3.0,
            depth_floor_m=0.015,
            min_blob_area_cm2=10.0,
            dwell_ms=200.0,
            cooldown_s=2.0,
            box_margin_m=0.015,
        ),
        artifact=ext.artifact,
        tracking=config.Tracking(enabled=True, artifact_pad_m=0.02, lost_timeout_s=1.0),
    )
    return DynamicGuard(cfg, ref)


def test_dynamic_guard_moving_artifact_inside_home_has_zero_false_alarms():
    dg = _build_dynamic_guard()
    for i, x0 in enumerate((270, 280, 290, 295, 295, 290, 280, 270)):
        bgr, depth = _make_dynamic_scene(x0, 180)
        res = dg.process(Frame(color=bgr, depth_m=depth, timestamp=i * 0.1))
        assert not res.triggered
        assert res.in_home_zone is True


def test_dynamic_guard_detects_hand_in_moving_shell_and_out_of_zone():
    dg = _build_dynamic_guard()
    # Slide artifact 25 px right (~4.6 cm) and introduce a hand in its moving safety shell.
    triggered_reason = AlarmReason.NONE
    for i in range(10):
        bgr, depth = _make_dynamic_scene(295, 180)
        if i >= 1:
            bgr[190:270, 405:455] = (140, 170, 210)
            depth[190:270, 405:455] = 1.05
        res = dg.process(Frame(color=bgr, depth_m=depth, timestamp=i * 0.1))
        if res.triggered:
            triggered_reason = res.alarm_reason
    assert triggered_reason == AlarmReason.INTRUSION

    # Slide artifact far outside home_box.
    dg2 = _build_dynamic_guard()
    oz_reason = AlarmReason.NONE
    for i, x0 in enumerate((310, 355, 400, 445, 460, 460, 460, 460)):
        bgr, depth = _make_dynamic_scene(x0, 180)
        res = dg2.process(Frame(color=bgr, depth_m=depth, timestamp=i * 0.1))
        if res.triggered:
            oz_reason = res.alarm_reason
    assert oz_reason == AlarmReason.OUT_OF_ZONE


def test_dynamic_guard_performance_640x480():
    dg = _build_dynamic_guard()
    bgr, depth = _make_dynamic_scene(270, 180)
    frame = Frame(color=bgr, depth_m=depth, timestamp=0.0)
    dg.process(frame)
    t0 = time.perf_counter()
    for i in range(20):
        dg.process(Frame(color=bgr, depth_m=depth, timestamp=(i + 1) / 30.0))
    ms_per_frame = ((time.perf_counter() - t0) / 20.0) * 1000.0
    assert ms_per_frame < 40.0, f"DynamicGuard took {ms_per_frame:.1f} ms/frame (> 40.0 ms)"


def test_dynamic_guard_ignores_curved_concave_artifact_forehead():
    intr = config.Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480, source="factory")
    bgr = np.full((480, 640, 3), (220, 220, 220), dtype=np.uint8)
    depth = np.full((480, 640), 2.4, dtype=np.float64)
    # Helmet-like concave object: outer shell/forehead at Z=1.00 m, deep hollow visor cavity at Z=1.18 m.
    bgr[180:300, 270:370] = (30, 30, 35)
    bgr[210:285, 290:350] = (70, 55, 35)
    depth[180:300, 270:370] = 1.00
    depth[210:285, 290:350] = 1.18

    margins = config.Margins(left_right_m=0.12, top_m=0.12, bottom_m=0.0, front_back_m=0.18)
    ext = artifact.extract_artifact_from_roi(depth, (240, 150, 160, 180), intr.matrix(), color_bgr=bgr, margins=margins)
    ref = artifact.build_artifact_reference(bgr, ext)
    cfg = config.Config(
        intrinsics=intr,
        world=ext.world,
        box=ext.safety_box,
        detection=config.Detection(
            background_k=3.0,
            depth_floor_m=0.015,
            min_blob_area_cm2=10.0,
            dwell_ms=200.0,
            cooldown_s=2.0,
            box_margin_m=0.015,
        ),
        artifact=ext.artifact,
        tracking=config.Tracking(enabled=True, artifact_pad_m=0.02, lost_timeout_s=1.0),
    )
    dg = DynamicGuard(cfg, ref)
    for i in range(6):
        res = dg.process(Frame(color=bgr, depth_m=depth, timestamp=i * 0.1))
        assert not res.triggered
        assert len(res.blobs) == 0

    # Hand reaching in front of the helmet at Z=0.90 m must still trigger INTRUSION.
    triggered_reason = AlarmReason.NONE
    for i in range(6, 14):
        hbgr = bgr.copy()
        hdepth = depth.copy()
        hbgr[200:260, 285:355] = (140, 170, 210)
        hdepth[200:260, 285:355] = 0.90
        res = dg.process(Frame(color=hbgr, depth_m=hdepth, timestamp=i * 0.1))
        if res.triggered:
            triggered_reason = res.alarm_reason
    assert triggered_reason == AlarmReason.INTRUSION
