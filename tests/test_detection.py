import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from exhibit_guard import config, geometry, synthetic
from exhibit_guard.detection import (
    BackgroundModel,
    Blob,
    CentroidTracker,
    Guard,
    clean_depth,
    extract_blobs,
    foreground_mask,
    is_view_blocked,
)
from exhibit_guard.sources import EndOfSource, Frame, PlaybackSource

ROOT = Path(__file__).resolve().parents[1]


def _cfg_for_synthetic():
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


def test_is_view_blocked_fails_closed_behind_camera_and_offscreen():
    cfg = _cfg_for_synthetic()
    bg = _planar_bg(2.0, h=48, w=64)
    depth = np.full((48, 64), 2.0, dtype=np.float64)
    K = cfg.intrinsics.matrix()
    T = cfg.world.matrix()

    # Behind camera: z <= 0 in camera frame
    behind = geometry.Box(centre=(0.0, 0.0, -5.0), size=(0.4, 0.4, 0.4), yaw=0.0)
    T_identity = np.eye(4, dtype=np.float64)
    assert is_view_blocked(depth, bg, behind, T_identity, K, k=3.0, floor_m=0.01) is True

    # Far outside field of view: total ROI pixels == 0
    offscreen = geometry.Box(centre=(100.0, 100.0, 2.0), size=(0.4, 0.4, 0.4), yaw=0.0)
    assert is_view_blocked(depth, bg, offscreen, T, K, k=3.0, floor_m=0.01) is True


def test_guard_reports_starting_system_state_while_learning_background():
    from exhibit_guard.state import SystemState

    cfg = _cfg_for_synthetic()
    guard = Guard(cfg, learn_frames=3)
    frame = Frame(
        color=np.zeros((48, 64, 3), dtype=np.uint8),
        depth_m=np.full((48, 64), 2.0, dtype=np.float64),
        timestamp=0.0,
    )
    res = guard.process(frame)
    assert not res.bg_ready
    assert res.system_state == SystemState.STARTING


def test_guard_degraded_and_recovery_gate_on_blocked_view():
    from exhibit_guard.state import SystemState

    cfg = _cfg_for_synthetic()
    bg = _planar_bg(2.0, h=480, w=640)
    guard = Guard(cfg, bg_model=bg, recovery_frames=2)

    clear = Frame(
        color=np.zeros((480, 640, 3), dtype=np.uint8),
        depth_m=np.full((480, 640), 2.0, dtype=np.float64),
        timestamp=0.0,
    )
    blocked = Frame(
        color=np.zeros((480, 640, 3), dtype=np.uint8),
        depth_m=np.full((480, 640), np.nan, dtype=np.float64),
        timestamp=0.1,
    )

    assert guard.process(clear).system_state == SystemState.MONITORING
    assert guard.process(blocked).system_state == SystemState.DEGRADED
    assert guard.process(Frame(clear.color, clear.depth_m, 0.2)).system_state == SystemState.RECOVERY_CHECK
    assert guard.process(Frame(clear.color, clear.depth_m, 0.3)).system_state == SystemState.MONITORING


def test_clean_depth_range_bounds_and_unbiased_hole_median():
    depth = np.full((5, 5), 2.0, dtype=np.float64)
    depth[0, 0] = 0.1  # below min_range_m
    depth[0, 1] = 6.0  # above max_range_m
    depth[2, 2] = 0.0  # hole
    cleaned = clean_depth(depth, median_ksize=3, min_range_m=0.3, max_range_m=5.0)
    assert np.isnan(cleaned[0, 0])
    assert np.isnan(cleaned[0, 1])
    assert np.isnan(cleaned[2, 2])
    # Neighbor of hole must remain unbiased at 2.0 (zero-fill previously pulled it downward).
    assert cleaned[2, 1] == pytest.approx(2.0)
    assert cleaned[1, 2] == pytest.approx(2.0)


def test_is_view_blocked_when_bg_coverage_insufficient():
    from exhibit_guard.detection import monitored_box

    cfg = _cfg_for_synthetic()
    bg = _planar_bg(np.nan, h=480, w=640)
    depth = np.full((480, 640), 2.0, dtype=np.float64)
    assert is_view_blocked(depth, bg, monitored_box(cfg), cfg.world.matrix(), cfg.intrinsics.matrix(), k=3.0, floor_m=0.01) is True


def test_guard_timestamp_monotonicity_and_stale_gap():
    from exhibit_guard.alarm import AlarmState
    from exhibit_guard.state import SystemState

    cfg = _cfg_for_synthetic()
    bg = _planar_bg(2.0, h=480, w=640)
    guard = Guard(cfg, bg_model=bg, max_frame_gap_s=1.0)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    d = np.full((480, 640), 2.0, dtype=np.float64)

    assert guard.process(Frame(img, d, 1.0)).system_state == SystemState.MONITORING
    assert guard.process(Frame(img, d, 5.0)).system_state == SystemState.DEGRADED
    fault_res = guard.process(Frame(img, d, 4.0))
    assert fault_res.system_state == SystemState.FAULT
    assert fault_res.state == AlarmState.FAULT
