import numpy as np
import pytest

from exhibit_guard import config, enrollment, geometry

K_TEST = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])


def _synthetic_exhibit_scene():
    color = np.full((480, 640, 3), 120, dtype=np.uint8)
    depth = np.full((480, 640), 2.0, dtype=np.float64)  # back wall at 2.0 m
    # Exhibit object placed in front of the wall at 1.0 m.
    depth[180:300, 260:380] = 1.0
    color[180:300, 260:380] = (30, 140, 210)
    return color, depth


def test_segment_by_point_and_rect_isolate_exhibit():
    _, depth = _synthetic_exhibit_scene()
    m_pt = enrollment.segment_by_point(depth, (320, 240), depth_band_m=0.15)
    assert m_pt[240, 320]
    assert not m_pt[10, 10]
    assert 10000 < int(np.sum(m_pt)) <= 120 * 120

    m_rect = enrollment.segment_by_rect(depth, (240, 160, 160, 160), depth_band_m=0.15)
    assert m_rect[240, 320]
    assert not m_rect[165, 245]
    assert 10000 < int(np.sum(m_rect)) <= 120 * 120


def test_fit_padded_box_and_profile_round_trip(tmp_path):
    color, depth = _synthetic_exhibit_scene()
    mask = enrollment.segment_by_rect(depth, (240, 160, 160, 160), depth_band_m=0.15)
    profile = enrollment.build_exhibit_profile(color, depth, mask, K_TEST, np.eye(4), padding_m=0.05)

    assert all(config.MIN_BOX_SIZE_M <= s <= config.MAX_BOX_SIZE_M for s in profile.box_size)
    # Depth is ~1.0 m with 0.05 m padding on each side -> Z size >= 0.10 m.
    assert profile.box_size[2] >= 0.099
    assert np.isclose(profile.box_centre[2], 1.0, atol=0.02)

    out = tmp_path / "exhibit_profile.npz"
    profile.save(out)
    sidecar = tmp_path / "exhibit_profile.npz.sha256"
    assert sidecar.exists()
    assert sidecar.read_text(encoding="utf-8").split()[0] == config.sha256_file(out)

    loaded = enrollment.ExhibitProfile.load(out)
    np.testing.assert_array_equal(loaded.mask, profile.mask)
    assert loaded.box_centre == profile.box_centre
    assert loaded.box_size == profile.box_size


def test_check_exhibit_present_detects_removed_object():
    color, depth = _synthetic_exhibit_scene()
    mask = enrollment.segment_by_point(depth, (320, 240))
    profile = enrollment.build_exhibit_profile(color, depth, mask, K_TEST, np.eye(4))

    present, score_ok = enrollment.check_exhibit_present(color, depth, profile)
    assert present is True and score_ok > 0.9

    removed_depth = np.full_like(depth, 2.0)
    missing, score_gone = enrollment.check_exhibit_present(color, removed_depth, profile)
    assert missing is False and score_gone < 0.05


def test_fit_padded_box_rejects_too_few_points():
    depth = np.full((48, 64), 1.0, dtype=np.float64)
    mask = np.zeros((48, 64), dtype=bool)
    mask[0, 0] = True
    with pytest.raises(ValueError, match="at least"):
        enrollment.fit_padded_box(depth, mask, geometry.make_transform(np.eye(3), [0, 0, 0])[:3, :3], np.eye(4))


def test_guard_triggers_alarm_when_enrolled_exhibit_is_removed():
    from exhibit_guard.alarm import AlarmState
    from exhibit_guard.detection import BackgroundModel, Guard
    from exhibit_guard.sources import Frame
    from exhibit_guard.state import SystemState

    color, depth = _synthetic_exhibit_scene()
    mask = enrollment.segment_by_rect(depth, (240, 160, 160, 160), depth_band_m=0.15)
    profile = enrollment.build_exhibit_profile(color, depth, mask, K_TEST, np.eye(4))

    cfg = config.Config(
        intrinsics=config.Intrinsics(610.0, 610.0, 320.0, 240.0, 640, 480, "factory"),
        world=config.World(tuple(tuple(float(v) for v in r) for r in np.eye(4)), "marker"),
        box=config.Box(profile.box_centre, profile.box_size, 0.0),
        detection=config.Detection(3.0, 0.01, 10.0, dwell_ms=0.0, cooldown_s=1.0, box_margin_m=0.015),
    )
    bg = BackgroundModel(target_frames=1)
    bg.add_frame(depth)
    guard = Guard(cfg, bg_model=bg, exhibit_profile=profile, missing_frames_threshold=2)

    # While exhibit sits in place -> MONITORING, not missing.
    r_ok = guard.process(Frame(color, depth, 0.1))
    assert r_ok.system_state == SystemState.MONITORING
    assert r_ok.exhibit_missing is False

    # Exhibit removed -> first missing frame waits, second triggers ALARM!
    removed = np.full_like(depth, 2.0)
    r_m1 = guard.process(Frame(color, removed, 0.2))
    assert r_m1.exhibit_missing is False
    r_m2 = guard.process(Frame(color, removed, 0.3))
    assert r_m2.exhibit_missing is True
    assert r_m2.state == AlarmState.ALARM
    assert r_m2.triggered is True
