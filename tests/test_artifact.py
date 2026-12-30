import numpy as np
import pytest

from exhibit_guard import artifact, config, geometry, synthetic
from exhibit_guard.detection import BackgroundModel, Guard, clean_depth
from exhibit_guard.sources import EndOfSource, PlaybackSource


def _synthetic_bg_and_roi(n_frames=12, pad_px=25):
    src = synthetic.SyntheticSource(synthetic.SCENARIOS["empty"], seed=0)
    bg = BackgroundModel(target_frames=n_frames)
    for _ in range(n_frames):
        bg.add_frame(clean_depth(src.read().depth_m))
    src.close()

    exhibit = geometry.Box(centre=(0.0, 0.0, 0.10), size=(0.20, 0.20, 0.20), yaw=0.0)
    pix = geometry.project_points(exhibit.corners(), synthetic.SYNTHETIC_T_WORLD_CAM, synthetic.SYNTHETIC_INTRINSICS.matrix())
    x0 = max(0, int(np.floor(pix[:, 0].min())) - pad_px)
    y0 = max(0, int(np.floor(pix[:, 1].min())) - pad_px)
    x1 = min(synthetic.WIDTH, int(np.ceil(pix[:, 0].max())) + pad_px)
    y1 = min(synthetic.HEIGHT, int(np.ceil(pix[:, 1].max())) + pad_px)
    return bg, (x0, y0, x1 - x0, y1 - y0)


def test_extract_artifact_on_synthetic_plinth_recovers_3d_bounds():
    bg, roi_px = _synthetic_bg_and_roi()
    res = artifact.extract_artifact_from_roi(
        bg.median,
        roi_px,
        synthetic.SYNTHETIC_INTRINSICS.matrix(),
    )
    assert res.world.source == "auto_plane"
    assert res.artifact.configured is True
    assert res.point_count > 100
    assert res.artifact.size[0] == pytest.approx(0.20, abs=0.03)
    assert res.artifact.size[1] == pytest.approx(0.20, abs=0.03)
    assert res.artifact.size[2] == pytest.approx(0.20, abs=0.03)
    assert res.artifact.centre[2] == pytest.approx(0.10, abs=0.025)


def test_extract_artifact_camera_fallback_without_plane():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    # Vertical background wall at Z=2.2 m with a floating 0.16 x 0.16 m patch at Z=1.0 m.
    depth = np.full((480, 640), 2.2, dtype=np.float64)
    # 0.16 m at 1.0 m is 96 px wide.
    depth[192:288, 272:368] = 1.0
    roi_px = (240, 160, 160, 160)

    res = artifact.extract_artifact_from_roi(depth, roi_px, K)
    assert res.world.source == "camera"
    assert res.fg_mask[240, 320]
    assert not res.fg_mask[170, 250]
    assert res.artifact.size[0] == pytest.approx(0.16, abs=0.02)
    assert res.artifact.size[1] == pytest.approx(0.16, abs=0.02)


def test_compute_safety_box_clamps_to_table_clearance():
    art = config.Artifact(
        configured=True,
        centre=(0.0, 0.0, 0.10),
        size=(0.20, 0.20, 0.20),
        roi_px=(100, 100, 120, 120),
        margins=config.Margins(side_x_m=0.10, depth_y_m=0.08, top_z_m=0.15, bottom_z_m=0.05),
    )
    box = artifact.compute_safety_box(art, world_source="auto_plane", table_clearance_m=0.015)
    # X: -0.10-0.10 to 0.10+0.10 => 0.40 m
    # Y: -0.10-0.08 to 0.10+0.08 => 0.36 m
    # Z: max(0.0-0.05, 0.015)=0.015 to 0.20+0.15=0.35 => 0.335 m
    assert box.size[0] == pytest.approx(0.40)
    assert box.size[1] == pytest.approx(0.36)
    assert box.size[2] == pytest.approx(0.335)
    assert box.centre[2] == pytest.approx((0.015 + 0.35) / 2.0)


def test_verify_artifact_present_detects_missing_or_moved_artifact():
    bg, roi_px = _synthetic_bg_and_roi()
    res = artifact.extract_artifact_from_roi(bg.median, roi_px, synthetic.SYNTHETIC_INTRINSICS.matrix())
    cfg = config.Config(
        intrinsics=synthetic.SYNTHETIC_INTRINSICS,
        world=res.world,
        box=res.safety_box,
        detection=config.load(config.DEFAULT_PATH).detection,
        artifact=res.artifact,
    )
    ok, ratio = artifact.verify_artifact_present(bg.median, cfg, bg)
    assert ok and ratio >= 0.8

    moved = bg.median.copy()
    moved[res.fg_mask] = moved[res.fg_mask] + 0.40
    ok_moved, ratio_moved = artifact.verify_artifact_present(moved, cfg, bg)
    assert not ok_moved and ratio_moved < 0.3


def test_extracted_safety_box_catches_intrusion_and_ignores_passerby():
    bg, roi_px = _synthetic_bg_and_roi()
    margins = config.Margins(side_x_m=0.10, depth_y_m=0.10, top_z_m=0.21, bottom_z_m=0.0)
    res = artifact.extract_artifact_from_roi(
        bg.median,
        roi_px,
        synthetic.SYNTHETIC_INTRINSICS.matrix(),
        margins=margins,
    )
    base_det = config.load(config.DEFAULT_PATH).detection
    cfg = config.Config(
        intrinsics=synthetic.SYNTHETIC_INTRINSICS,
        world=res.world,
        box=res.safety_box,
        detection=config.Detection(
            background_k=base_det.background_k,
            depth_floor_m=0.015,
            min_blob_area_cm2=base_det.min_blob_area_cm2,
            dwell_ms=base_det.dwell_ms,
            cooldown_s=base_det.cooldown_s,
            box_margin_m=base_det.box_margin_m,
        ),
        artifact=res.artifact,
    )

    def _run_scenario(name):
        guard = Guard(cfg, bg_model=bg)
        src = synthetic.SyntheticSource(
            synthetic.SCENARIOS[name].__class__(
                name=synthetic.SCENARIOS[name].name,
                description=synthetic.SCENARIOS[name].description,
                duration_s=synthetic.SCENARIOS[name].duration_s,
                persons=synthetic.SCENARIOS[name].persons,
                arms=synthetic.SCENARIOS[name].arms,
                fps=5,
            ),
            seed=1,
        )
        alarms = 0
        try:
            while True:
                try:
                    frame = src.read()
                except EndOfSource:
                    break
                if guard.process(frame).triggered:
                    alarms += 1
        finally:
            src.close()
        return alarms

    assert _run_scenario("walk_behind") == 0
    assert _run_scenario("poke_side") >= 1
