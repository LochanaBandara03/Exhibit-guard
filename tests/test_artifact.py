import numpy as np
import pytest

from exhibit_guard import artifact, config, geometry
from exhibit_guard.detection import BackgroundModel, Guard, clean_depth
from exhibit_guard.sources import Frame


def _tripod_bg_and_roi(n_frames=5):
    """Front-facing tripod RGB-D scene: wall at Z=2.4 m, 0.20x0.25 m artifact front face at Z=1.10 m."""
    intr = config.Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480, source="factory")
    base = np.full((480, 640), 2.4, dtype=np.float64)
    # 0.20 m wide -> ~109 px (265:375), 0.25 m tall -> ~136 px (172:308) at Z=1.10 m.
    base[172:308, 265:375] = 1.10
    bg = BackgroundModel(target_frames=n_frames)
    for _ in range(n_frames):
        bg.add_frame(clean_depth(base))
    roi_px = (240, 150, 160, 180)
    return intr, base, bg, roi_px


def test_extract_artifact_grows_into_depth_from_front_face():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    # Vertical background wall at Z=2.4 m with a flat 0.20 x 0.25 m front face at Z=1.0 m.
    depth = np.full((480, 640), 2.4, dtype=np.float64)
    # 0.20 m wide -> 120 px, 0.25 m tall -> 150 px at Z=1.0 m.
    depth[165:315, 260:380] = 1.0
    roi_px = (220, 140, 200, 200)

    res = artifact.extract_artifact_from_roi(depth, roi_px, K)
    assert res.world.source == "camera"
    np.testing.assert_array_equal(res.world.matrix(), np.eye(4))
    assert res.fg_mask[240, 320]
    assert not res.fg_mask[150, 230]
    assert res.front_depth_m == pytest.approx(1.0, abs=0.01)
    assert res.artifact.size[0] == pytest.approx(0.20, abs=0.02)
    assert res.artifact.size[1] == pytest.approx(0.25, abs=0.02)
    # Default depth grows backward from z_front by max(visible_depth_m, width_x) = ~0.20 m.
    assert res.artifact.size[2] == pytest.approx(0.20, abs=0.02)
    assert res.artifact.centre[2] == pytest.approx(1.10, abs=0.02)


def test_with_object_depth_anchors_front_face_and_grows_backward():
    art = config.Artifact(
        configured=True,
        centre=(0.05, -0.02, 1.10),
        size=(0.20, 0.24, 0.20),
        roi_px=(200, 150, 120, 150),
    )
    z_front = art.centre[2] - art.size[2] / 2.0
    grown = artifact.with_object_depth(art, 0.35)
    assert grown.centre[2] - grown.size[2] / 2.0 == pytest.approx(z_front)
    assert grown.centre[2] + grown.size[2] / 2.0 == pytest.approx(z_front + 0.35)
    assert grown.size[:2] == art.size[:2]


def test_compute_safety_box_expands_camera_axes_and_clamps_near_z():
    art = config.Artifact(
        configured=True,
        centre=(0.0, 0.0, 0.20),
        size=(0.20, 0.24, 0.24),
        roi_px=(100, 100, 120, 120),
        margins=config.Margins(left_right_m=0.10, top_m=0.08, bottom_m=0.0, front_back_m=0.12),
    )
    box = artifact.compute_safety_box(art, min_z_m=0.05)
    # X: -0.10-0.10 to 0.10+0.10 => 0.40 m
    # Y: -0.12-0.08 (up) to 0.12+0.0 (bottom flush) => 0.32 m
    # Z: max(0.05, 0.08-0.12)=0.05 to 0.32+0.12=0.44 => 0.39 m
    assert box.size[0] == pytest.approx(0.40)
    assert box.size[1] == pytest.approx(0.32)
    assert box.centre[1] == pytest.approx((-0.20 + 0.12) / 2.0)
    assert box.size[2] == pytest.approx(0.39)
    assert box.centre[2] == pytest.approx((0.05 + 0.44) / 2.0)


def test_front_face_reprojects_to_exact_2d_projection_with_zero_shift():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    depth = np.full((480, 640), 2.4, dtype=np.float64)
    # Sloping/mixed depths (1.00 m to 1.18 m) inside rows 165:315, cols 260:380.
    vv, uu = np.indices((150, 120), dtype=np.float64)
    depth[165:315, 260:380] = 1.00 + 0.18 * (0.5 * (uu / 119.0) + 0.5 * (vv / 149.0))
    roi_px = (220, 140, 200, 200)

    res = artifact.extract_artifact_from_roi(depth, roi_px, K)
    box = geometry.Box(centre=res.artifact.centre, size=res.artifact.size, yaw=0.0)
    corners = box.corners()
    z_front = res.artifact.centre[2] - res.artifact.size[2] / 2.0
    front_corners = corners[np.isclose(corners[:, 2], z_front)]
    assert len(front_corners) == 4
    proj = geometry.project_points(front_corners, res.world.matrix(), K)
    assert proj[:, 0].min() == pytest.approx(260.0, abs=1.0)
    assert proj[:, 0].max() == pytest.approx(379.0, abs=1.0)
    assert proj[:, 1].min() == pytest.approx(165.0, abs=1.0)
    assert proj[:, 1].max() == pytest.approx(314.0, abs=1.0)


def test_rgb_grabcut_separates_dark_object_from_same_depth_desk_and_preserves_holes():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    bgr = np.full((480, 640, 3), (220, 220, 220), dtype=np.uint8)
    depth = np.full((480, 640), 2.4, dtype=np.float64)
    # Desk across lower half at the exact same depth (Z=0.70 m) as the dark box.
    depth[280:, :] = 0.70
    # Dark box at rows 180:300, cols 270:370, also at Z=0.70 m, with a 20x20 depth hole on top-left corner.
    bgr[180:300, 270:370] = (25, 25, 30)
    depth[180:300, 270:370] = 0.70
    depth[180:200, 270:290] = 0.0

    roi_px = (230, 150, 180, 190)
    res = artifact.extract_artifact_from_roi(depth, roi_px, K, color_bgr=bgr)

    assert not res.fg_mask[320, 320], "desk pixels below the box should be excluded"
    assert res.fg_mask[240, 320], "dark box interior should be preserved"
    assert res.fg_mask[188, 278], "dark-surface depth hole corner should be preserved"

    box = geometry.Box(centre=res.artifact.centre, size=res.artifact.size, yaw=0.0)
    corners = box.corners()
    z_front = res.artifact.centre[2] - res.artifact.size[2] / 2.0
    proj = geometry.project_points(corners[np.isclose(corners[:, 2], z_front)], res.world.matrix(), K)
    assert proj[:, 0].min() == pytest.approx(270.0, abs=4.0)
    assert proj[:, 0].max() == pytest.approx(369.0, abs=4.0)
    assert proj[:, 1].min() == pytest.approx(180.0, abs=4.0)
    assert proj[:, 1].max() == pytest.approx(299.0, abs=4.0)


def test_verify_artifact_present_detects_missing_or_moved_artifact():
    intr, base, bg, roi_px = _tripod_bg_and_roi()
    res = artifact.extract_artifact_from_roi(bg.median, roi_px, intr.matrix())
    cfg = config.Config(
        intrinsics=intr,
        world=res.world,
        box=res.safety_box,
        detection=config.load(config.DEFAULT_PATH).detection,
        artifact=res.artifact,
    )
    ok, ratio = artifact.verify_artifact_present(base, cfg, bg)
    assert ok and ratio >= 0.8

    moved = base.copy()
    moved[res.fg_mask] = 2.4
    ok_moved, ratio_moved = artifact.verify_artifact_present(moved, cfg, bg)
    assert not ok_moved and ratio_moved < 0.3


def test_camera_frame_safety_box_catches_intrusion_and_ignores_passerby():
    intr, base, bg, roi_px = _tripod_bg_and_roi()
    margins = config.Margins(left_right_m=0.10, top_m=0.10, bottom_m=0.0, front_back_m=0.10)
    res = artifact.extract_artifact_from_roi(bg.median, roi_px, intr.matrix(), margins=margins)
    assert res.world.source == "camera"

    base_det = config.load(config.DEFAULT_PATH).detection
    cfg = config.Config(
        intrinsics=intr,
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
    color = np.zeros((480, 640, 3), dtype=np.uint8)

    # Person walking directly behind artifact at Z=1.85 m (outside safety box back ~1.40 m).
    guard_behind = Guard(cfg, bg_model=bg)
    alarms_behind = 0
    for i in range(12):
        depth = base.copy()
        c0 = 100 + i * 35
        c1 = min(640, c0 + 90)
        behind_mask = np.zeros_like(depth, dtype=bool)
        behind_mask[80:400, c0:c1] = True
        # Person only occludes background pixels behind the artifact.
        depth[behind_mask & (depth > 1.85)] = 1.85
        if guard_behind.process(Frame(color=color, depth_m=depth, timestamp=i * 0.1)).triggered:
            alarms_behind += 1
    assert alarms_behind == 0

    # Hand reaching inside the 3-D safety margin at Z=1.05 m from t=0.2 s to t=0.8 s.
    guard_intrude = Guard(cfg, bg_model=bg)
    alarms_intrude = 0
    for i in range(12):
        depth = base.copy()
        if 2 <= i <= 8:
            depth[200:260, 340:410] = 1.05
        if guard_intrude.process(Frame(color=color, depth_m=depth, timestamp=i * 0.1)).triggered:
            alarms_intrude += 1
    assert alarms_intrude >= 1


def test_artifact_reference_build_save_load_round_trip(tmp_path):
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    bgr = np.full((480, 640, 3), (220, 220, 220), dtype=np.uint8)
    depth = np.full((480, 640), 2.4, dtype=np.float64)
    # Draw a textured dark box with high-contrast stripes so ORB features are extracted.
    bgr[180:300, 270:370] = (30, 30, 40)
    for r in range(190, 290, 16):
        for c in range(280, 360, 16):
            if ((r // 16) + (c // 16)) % 2 == 0:
                bgr[r : r + 10, c : c + 10] = (230, 180, 60)
    depth[180:300, 270:370] = 0.90

    res = artifact.extract_artifact_from_roi(depth, (240, 150, 160, 180), K, color_bgr=bgr)
    ref = artifact.build_artifact_reference(bgr, res)
    assert ref.template_bgr.ndim == 3 and ref.fg_mask_crop.shape == ref.template_bgr.shape[:2]
    assert ref.hist_hsv.shape == (16, 16)
    assert float(ref.hist_hsv.sum()) == pytest.approx(1.0, abs=1e-4)
    assert len(ref.orb_des) > 0
    assert ref.orb_kp_xy.shape == (len(ref.orb_des), 2)

    out = tmp_path / "artifact_ref.npz"
    artifact.save_artifact_reference(ref, out)
    loaded = artifact.load_artifact_reference(out)
    np.testing.assert_array_equal(loaded.template_bgr, ref.template_bgr)
    np.testing.assert_array_equal(loaded.fg_mask_crop, ref.fg_mask_crop)
    np.testing.assert_allclose(loaded.hist_hsv, ref.hist_hsv)
    np.testing.assert_allclose(loaded.orb_kp_xy, ref.orb_kp_xy)
    np.testing.assert_array_equal(loaded.orb_des, ref.orb_des)
    assert loaded.artifact_size_m == pytest.approx(ref.artifact_size_m)
    assert loaded.init_front_depth_m == pytest.approx(ref.init_front_depth_m)
    assert loaded.init_bbox_px == ref.init_bbox_px
