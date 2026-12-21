from pathlib import Path

import numpy as np
import pytest
import yaml

from exhibit_guard import config, geometry
from exhibit_guard import synthetic as sy
from exhibit_guard.sources import EndOfSource, PlaybackSource, RecordingWriter

ROOT = Path(__file__).resolve().parents[1]
NO_NOISE = sy.NoiseModel(disparity_noise_px=0.0, hole_probability=0.0, edge_jump_m=1e9, colour_sigma=0.0)


def _segment_distance(points, a, b):
    u = b - a
    s = np.clip(((points - a) @ u) / (u @ u), 0.0, 1.0)
    return np.linalg.norm(points - (a + s[:, None] * u), axis=1)


def test_look_at_gives_a_proper_rotation_that_faces_the_target():
    T = sy.SYNTHETIC_T_WORLD_CAM
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)
    pixel = geometry.project_points(np.array([sy.CAMERA_TARGET]), T, sy.SYNTHETIC_INTRINSICS.matrix())[0]
    assert np.hypot(pixel[0] - 320, pixel[1] - 240) < 2.0


def test_synthetic_box_and_intrinsics_match_config_yaml():
    cfg = config.load(ROOT / "config.yaml")
    assert cfg.box.centre == sy.PROTECTED_BOX.centre
    assert cfg.box.size == sy.PROTECTED_BOX.size
    assert cfg.box.yaw == sy.PROTECTED_BOX.yaw
    assert cfg.intrinsics.fx == sy.SYNTHETIC_INTRINSICS.fx
    assert cfg.intrinsics.cy == sy.SYNTHETIC_INTRINSICS.cy


def test_capsule_hits_lie_on_the_surface_and_misses_never_penetrate():
    rng = np.random.default_rng(3)
    a, b, r = np.array([0.0, 0.0, 0.5]), np.array([0.3, 0.1, 0.2]), 0.05
    cap = sy.CapsuleSolid(tuple(a), tuple(b), r, (0, 0, 0))
    origin = np.array([1.0, -1.0, 1.5])
    directions = (a + b) / 2 - origin + rng.normal(scale=0.25, size=(4000, 3))
    t, _ = cap.hit(origin, directions)
    hits = np.isfinite(t)
    assert hits.sum() > 50
    surface = origin + t[hits, None] * directions[hits]
    np.testing.assert_allclose(_segment_distance(surface, a, b), r, atol=1e-9)
    for i in np.flatnonzero(~hits)[:300]:
        samples = origin + np.linspace(0.0, 4.0, 400)[:, None] * directions[i]
        assert _segment_distance(samples, a, b).min() > r - 1e-9


def test_box_hit_normal_faces_the_camera():
    box = sy.BoxSolid(lo=(-0.2, -0.2, 0.0), hi=(0.2, 0.2, 0.4), colour=(0, 0, 0))
    origin = np.array([0.0, -1.0, 0.2])
    directions = np.array([[0.0, 1.0, 0.0], [0.3, 1.0, 0.1], [0.0, 1.0, 1.0]])
    t, normal = box.hit(origin, directions)
    np.testing.assert_allclose(t[0], 0.8)
    np.testing.assert_allclose(normal[0], [0, -1, 0])
    assert np.all(np.einsum("ij,ij->i", normal, directions) < 0)


def test_rendered_depth_matches_analytic_distance_without_noise():
    src = sy.SyntheticSource(sy.SCENARIOS["empty"], seed=0, noise=NO_NOISE)
    frame = src.read()
    K = sy.SYNTHETIC_INTRINSICS
    top_centre = np.array([0.0, 0.0, 0.2])
    cam = geometry.apply_transform(geometry.invert_transform(sy.SYNTHETIC_T_WORLD_CAM), top_centre)
    pixel = geometry.project_points(np.array([top_centre]), sy.SYNTHETIC_T_WORLD_CAM, K.matrix())[0]
    u, v = int(round(pixel[0])), int(round(pixel[1]))
    assert frame.depth_m[v, u] == pytest.approx(cam[2], abs=0.002)


def test_noise_sigma_grows_with_the_square_of_distance():
    rng = np.random.default_rng(0)
    noise = sy.NoiseModel(hole_probability=0.0, edge_jump_m=1e9)
    near = sy.add_depth_noise(np.full((300, 300), 0.8), 610.0, noise, rng)
    far = sy.add_depth_noise(np.full((300, 300), 1.6), 610.0, noise, rng)
    ratio = far.std() / near.std()
    assert ratio == pytest.approx(4.0, rel=0.15)


def test_holes_appear_at_the_configured_rate():
    rng = np.random.default_rng(1)
    noise = sy.NoiseModel(disparity_noise_px=0.0, hole_probability=0.05, edge_jump_m=1e9)
    out = sy.add_depth_noise(np.full((400, 400), 1.0), 610.0, noise, rng)
    assert (out == 0).mean() == pytest.approx(0.05, abs=0.01)


def test_mixed_pixels_appear_only_along_a_depth_edge():
    rng = np.random.default_rng(2)
    clean = np.full((20, 40), 1.0)
    clean[:, 20:] = 1.5
    noise = sy.NoiseModel(disparity_noise_px=0.0, hole_probability=0.0, edge_jump_m=0.03)
    out = sy.add_depth_noise(clean, 610.0, noise, rng)
    mixed = (out > 1.0 + 1e-9) & (out < 1.5 - 1e-9)
    assert mixed.any()
    cols = np.flatnonzero(mixed.any(axis=0))
    assert cols.min() >= 18 and cols.max() <= 21
    np.testing.assert_array_equal(out[:, :10], 1.0)
    np.testing.assert_array_equal(out[:, 30:], 1.5)


def test_scripted_intrusions_are_exactly_the_expected_ones():
    expected = {
        "empty": 0,
        "walk_behind": 0,
        "wave_beside": 0,
        "reach_front": 1,
        "poke_side": 1,
        "reach_above": 1,
        "two_people": 1,
    }
    assert set(sy.SCENARIOS) == set(expected)
    for name, count in expected.items():
        assert len(sy.intrusion_intervals(sy.SCENARIOS[name])) == count, name


def test_non_intrusion_scenarios_keep_every_part_outside_the_box():
    box = sy.PROTECTED_BOX
    for name, scenario in sy.SCENARIOS.items():
        if sy.intrusion_intervals(scenario):
            continue
        for arm in scenario.arms:
            expanded = geometry.Box(box.centre, tuple(np.asarray(box.size) + 2 * arm.radius), box.yaw)
            for t in np.linspace(0, scenario.duration_s, 200):
                a, b = sy._at(arm.shoulder, t), sy._at(arm.fingertip, t)
                samples = a + np.linspace(0, 1, 30)[:, None] * (b - a)
                assert not expanded.contains(samples).any(), name


def test_persons_never_overlap_the_protected_box():
    half_box = np.asarray(sy.PROTECTED_BOX.size) / 2
    centre_box = np.asarray(sy.PROTECTED_BOX.centre)
    half_person = np.asarray(sy.PERSON_SIZE) / 2
    for name, scenario in sy.SCENARIOS.items():
        for track in scenario.persons:
            for t in np.linspace(0, scenario.duration_s, 200):
                c = sy._at(track, t)
                overlap = np.all(np.abs(c - centre_box) < half_box + half_person)
                assert not overlap, name


def test_source_yields_frames_then_ends_and_is_deterministic():
    tiny = sy.Scenario("tiny", "test", duration_s=0.2)
    a = sy.SyntheticSource(tiny, seed=5)
    frames = []
    while True:
        try:
            frames.append(a.read())
        except EndOfSource:
            break
    assert len(frames) == 6
    assert frames[1].timestamp == pytest.approx(1 / 30)
    assert frames[0].color.shape == (480, 640, 3) and frames[0].color.dtype == np.uint8
    mm = frames[0].depth_m * 1000
    np.testing.assert_allclose(mm, np.rint(mm), atol=1e-9)
    b = sy.SyntheticSource(tiny, seed=5)
    np.testing.assert_array_equal(b.read().depth_m, frames[0].depth_m)


def test_synthetic_recording_plays_back_identically(tmp_path):
    tiny = sy.Scenario("tiny", "test", duration_s=0.3)
    src = sy.SyntheticSource(tiny, seed=7)
    written = []
    writer = RecordingWriter(tmp_path / "rec", src.intrinsics, src.fps, origin="synthetic", T_world_cam=src.T_world_cam)
    while True:
        try:
            frame = src.read()
        except EndOfSource:
            break
        writer.write(frame)
        written.append(frame)
    writer.close()
    play = PlaybackSource(tmp_path / "rec")
    diffs = []
    for original in written:
        got = play.read()
        np.testing.assert_array_equal(got.depth_m, original.depth_m)
        diffs.append(np.abs(got.color.astype(int) - original.color.astype(int)).ravel())
    diffs = np.concatenate(diffs)
    assert diffs.mean() <= 3.0 and np.percentile(diffs, 99) <= 32
    assert play.origin == "synthetic"


@pytest.mark.parametrize("name", sorted(sy.SCENARIOS))
def test_committed_ground_truth_matches_the_generator(name):
    path = ROOT / "scenarios" / name / "ground_truth.yaml"
    assert path.exists(), "run uv run python tools/make_synthetic.py"
    committed = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert committed == yaml.safe_load(yaml.safe_dump(sy.ground_truth(sy.SCENARIOS[name])))
