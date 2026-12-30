import numpy as np
import pytest

from exhibit_guard import artifact, config
from exhibit_guard.tracker import ArtifactTracker, TrackStatus


def _make_scene(obj_x0, obj_y0, obj_w, obj_h, obj_z, textured=True):
    bgr = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
    depth = np.full((480, 640), 2.4, dtype=np.float64)
    x1, y1 = obj_x0 + obj_w, obj_y0 + obj_h
    bgr[obj_y0:y1, obj_x0:x1] = (40, 50, 180)
    if textured:
        for ri, r in enumerate(range(obj_y0 + 8, y1 - 8, 16)):
            for ci, c in enumerate(range(obj_x0 + 8, x1 - 8, 16)):
                if (ri + ci) % 2 == 0:
                    bgr[r : r + 10, c : c + 10] = (230, 210, 50)
    depth[obj_y0:y1, obj_x0:x1] = obj_z
    return bgr, depth


def _init_tracker(textured=True, margins=None, tracking=None):
    intr = config.Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480, source="factory")
    bgr0, depth0 = _make_scene(270, 180, 100, 120, 1.10, textured=textured)
    chosen_margins = margins or config.Margins(left_right_m=0.12, top_m=0.12, bottom_m=0.05, front_back_m=0.15)
    ext = artifact.extract_artifact_from_roi(depth0, (240, 150, 160, 180), intr.matrix(), color_bgr=bgr0, margins=chosen_margins)
    ref = artifact.build_artifact_reference(bgr0, ext)
    cfg = config.Config(
        intrinsics=intr,
        world=ext.world,
        box=ext.safety_box,
        detection=config.load(config.DEFAULT_PATH).detection,
        artifact=ext.artifact,
        tracking=tracking or config.Tracking(enabled=True, lost_timeout_s=0.5),
    )
    return ArtifactTracker(ref, cfg), cfg


def test_tracker_follows_moving_textured_object_inside_home_zone():
    tracker, _ = _init_tracker(textured=True)
    # Shift box right by 25 px (~4.6 cm at Z=1.10 m) — still inside home_box.
    bgr, depth = _make_scene(295, 180, 100, 120, 1.10, textured=True)
    st = tracker.update(bgr, depth, timestamp_s=0.1)
    assert st.status == TrackStatus.TRACKING
    assert st.in_home_zone is True
    expected_cx = ((295 + 394) / 2.0 - 320.0) * 1.10 / 600.0
    assert st.artifact.centre[0] == pytest.approx(expected_cx, abs=0.025)


def test_tracker_follows_smooth_solid_colour_object_via_template_hsv():
    tracker, _ = _init_tracker(textured=False)
    bgr, depth = _make_scene(290, 185, 100, 120, 1.10, textured=False)
    st = tracker.update(bgr, depth, timestamp_s=0.1)
    assert st.status == TrackStatus.TRACKING
    assert st.in_home_zone is True
    expected_cx = ((290 + 389) / 2.0 - 320.0) * 1.10 / 600.0
    assert st.artifact.centre[0] == pytest.approx(expected_cx, abs=0.025)


def test_tracker_holds_box_when_occluded_by_closer_hand():
    tracker, cfg = _init_tracker(textured=True)
    orig_centre = cfg.artifact.centre
    bgr, depth = _make_scene(270, 180, 100, 120, 1.10, textured=True)
    # Hand at Z=0.65 m covers the front of the artifact.
    bgr[170:310, 260:380] = (140, 170, 210)
    depth[170:310, 260:380] = 0.65

    st = tracker.update(bgr, depth, timestamp_s=0.1)
    assert st.status == TrackStatus.OCCLUDED
    assert st.artifact.centre == pytest.approx(orig_centre)


def test_tracker_flags_out_of_home_zone_when_artifact_moves_too_far():
    tracker, _ = _init_tracker(textured=True)
    # Step smoothly right until outside home_box (~12 cm margin = ~65 px at Z=1.10 m).
    st = None
    for step, x0 in enumerate((310, 355, 400, 445)):
        bgr, depth = _make_scene(x0, 180, 100, 120, 1.10, textured=True)
        st = tracker.update(bgr, depth, timestamp_s=(step + 1) * 0.1)
    assert st.status == TrackStatus.TRACKING
    assert st.in_home_zone is False


def test_tracker_reports_lost_after_timeout_and_recovers():
    tracker, _ = _init_tracker(textured=True, tracking=config.Tracking(enabled=True, lost_timeout_s=0.3))
    empty_bgr = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
    empty_depth = np.full((480, 640), 2.4, dtype=np.float64)

    # Brief occlusion that recovers before timeout must NOT flag unconfirmed_after_loss.
    st_brief = tracker.update(empty_bgr, empty_depth, timestamp_s=0.05)
    assert st_brief.status == TrackStatus.OCCLUDED
    assert st_brief.unconfirmed_after_loss is False
    bgr_ret, depth_ret = _make_scene(270, 180, 100, 120, 1.10, textured=True)
    st_ok = tracker.update(bgr_ret, depth_ret, timestamp_s=0.10)
    assert st_ok.status == TrackStatus.TRACKING
    assert st_ok.unconfirmed_after_loss is False

    # Missing longer than lost_timeout_s -> LOST -> returned artifact flagged until confirmed.
    st1 = tracker.update(empty_bgr, empty_depth, timestamp_s=0.2)
    assert st1.status == TrackStatus.OCCLUDED
    assert st1.unconfirmed_after_loss is False
    st2 = tracker.update(empty_bgr, empty_depth, timestamp_s=0.6)
    assert st2.status == TrackStatus.LOST

    st3 = tracker.update(bgr_ret, depth_ret, timestamp_s=0.7)
    assert st3.status == TrackStatus.TRACKING
    assert st3.unconfirmed_after_loss is True

    tracker.confirm_artifact()
    st4 = tracker.update(bgr_ret, depth_ret, timestamp_s=0.8)
    assert st4.status == TrackStatus.TRACKING
    assert st4.unconfirmed_after_loss is False
