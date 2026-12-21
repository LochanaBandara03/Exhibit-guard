import numpy as np

from exhibit_guard import geometry


def test_module_states_frame_convention():
    doc = geometry.__doc__ or ""
    for phrase in ("metres", "X right", "Y down", "Z forward", "Z up", "plinth"):
        assert phrase in doc, f"frame convention missing: {phrase!r}"


def _sample_transform():
    angle = 0.7
    c, s = np.cos(angle), np.sin(angle)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return geometry.make_transform(rot_z, np.array([0.3, -1.2, 2.5]))


def test_inverse_times_transform_is_identity():
    T = _sample_transform()
    np.testing.assert_allclose(geometry.compose_transforms(geometry.invert_transform(T), T), np.eye(4), atol=1e-12)


def test_ninety_degree_rotation_about_z_maps_x_to_y():
    rot_z_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T = geometry.make_transform(rot_z_90, np.zeros(3))
    result = geometry.apply_transform(T, np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(result, [0.0, 1.0, 0.0], atol=1e-12)


def test_apply_transform_handles_many_points():
    T = _sample_transform()
    points = np.random.default_rng(0).normal(size=(5, 4, 3))
    result = geometry.apply_transform(T, points)
    assert result.shape == (5, 4, 3)
    np.testing.assert_allclose(result[2, 1], geometry.apply_transform(T, points[2, 1]), atol=1e-12)


def test_compose_applies_right_operand_first():
    A = _sample_transform()
    B = geometry.make_transform(np.eye(3), np.array([1.0, 0.0, 0.0]))
    p = np.array([0.5, 0.5, 0.5])
    composed = geometry.apply_transform(geometry.compose_transforms(A, B), p)
    np.testing.assert_allclose(composed, geometry.apply_transform(A, geometry.apply_transform(B, p)), atol=1e-12)


def test_make_transform_puts_translation_in_last_column():
    T = geometry.make_transform(np.eye(3), np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(T[:3, 3], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(T[3], [0.0, 0.0, 0.0, 1.0])


K_TEST = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])


def test_depth_to_points_matches_hand_computed_pixel():
    depth = np.zeros((480, 640))
    depth[300, 440] = 1.5
    pts = geometry.depth_to_points(depth, K_TEST)
    np.testing.assert_allclose(pts[300, 440], [0.3, 0.15, 1.5], atol=1e-12)


def test_zero_depth_gives_nan_points():
    depth = np.zeros((480, 640))
    depth[10, 10] = 2.0
    pts = geometry.depth_to_points(depth, K_TEST)
    assert pts.shape == (480, 640, 3)
    assert np.isnan(pts[0, 0]).all()
    assert np.isfinite(pts[10, 10]).all()


def test_depth_to_points_640x480_under_10ms():
    import time

    depth = np.full((480, 640), 1.0)
    geometry.depth_to_points(depth, K_TEST)
    timings = []
    for _ in range(5):
        start = time.perf_counter()
        geometry.depth_to_points(depth, K_TEST)
        timings.append(time.perf_counter() - start)
    assert min(timings) < 0.010, f"best of 5 took {min(timings) * 1000:.2f} ms"


def test_box_contains_inside_outside_and_on_face():
    box = geometry.Box(centre=(0.0, 0.0, 0.0), size=(0.4, 0.4, 0.4), yaw=0.0)
    pts = np.array([[0.1, 0.1, 0.1], [0.3, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, -0.2, 0.2], [0.0, 0.0, 0.21]])
    np.testing.assert_array_equal(box.contains(pts), [True, False, True, True, False])


def test_box_contains_rotated_by_45_degrees():
    box = geometry.Box(centre=(0.0, 0.0, 0.0), size=(0.4, 0.4, 0.4), yaw=np.pi / 4)
    pts = np.array([[0.25, 0.0, 0.0], [0.28, 0.28, 0.0]])
    np.testing.assert_array_equal(box.contains(pts), [True, False])


def test_box_corners_are_eight_and_on_the_boundary():
    box = geometry.Box(centre=(0.1, 0.2, 0.3), size=(0.4, 0.2, 0.6), yaw=0.3)
    corners = box.corners()
    assert corners.shape == (8, 3)
    assert len({tuple(np.round(c, 9)) for c in corners}) == 8
    assert box.contains(corners).all()
    np.testing.assert_allclose(corners.mean(axis=0), [0.1, 0.2, 0.3], atol=1e-12)


def test_nan_points_are_never_inside():
    box = geometry.Box(centre=(0.0, 0.0, 0.0), size=(0.4, 0.4, 0.4), yaw=0.0)
    assert not box.contains(np.array([[np.nan, 0.0, 0.0]]))[0]


def look_at(eye, target):
    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    y = -(np.array([0.0, 0.0, 1.0]) - np.dot([0.0, 0.0, 1.0], z) * z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return geometry.make_transform(np.column_stack([x, y, z]), np.asarray(eye, float))


def test_box_projection_round_trip_within_1mm():
    T = look_at(eye=(0.35, -0.9, 0.9), target=(0.0, 0.0, 0.2))
    K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
    box = geometry.Box(centre=(0.0, 0.0, 0.21), size=(0.4, 0.4, 0.4), yaw=0.2)
    corners = box.corners()
    pixels = geometry.project_points(corners, T, K)
    depth = geometry.apply_transform(geometry.invert_transform(T), corners)[:, 2]
    assert (depth > 0).all()
    back = geometry.apply_transform(T, geometry.deproject_points(pixels, depth, K))
    assert np.abs(back - corners).max() < 0.001


def test_draw_box_wireframe_marks_pixels_on_edges():
    T = look_at(eye=(0.0, -0.9, 0.9), target=(0.0, 0.0, 0.2))
    K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
    box = geometry.Box(centre=(0.0, 0.0, 0.21), size=(0.4, 0.4, 0.4), yaw=0.0)
    image = np.zeros((480, 640, 3), np.uint8)
    geometry.draw_box_wireframe(image, box, T, K, color=(0, 255, 0), thickness=1)
    assert image.any()
    corner = geometry.project_points(box.corners()[:1], T, K)[0]
    u, v = int(round(corner[0])), int(round(corner[1]))
    assert (image[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3, 1] == 255).any()


def test_coordinate_frames_transform_round_trip_and_movement_invariance():
    # Rotate exhibit frame by 90 deg about Z and translate to (1.0, 2.0, 0.0).
    R_ex = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T_world_exhibit = geometry.make_transform(R_ex, [1.0, 2.0, 0.0])
    T_world_cam = look_at(eye=(0.5, -1.0, 1.0), target=(1.0, 2.0, 0.2))
    frames = geometry.CoordinateFrames(T_world_cam=T_world_cam, T_world_exhibit=T_world_exhibit)

    box_exhibit = geometry.Box(centre=(0.0, 0.0, 0.2), size=(0.4, 0.4, 0.4), yaw=0.0)
    pt_exhibit = np.array([[0.0, 0.0, 0.2]])
    pt_world = frames.exhibit_to_world(pt_exhibit)
    np.testing.assert_allclose(frames.world_to_exhibit(pt_world), pt_exhibit, atol=1e-12)

    # Moving the camera must not change containment of the same world point in the exhibit frame.
    pt_cam_1 = geometry.apply_transform(geometry.invert_transform(T_world_cam), pt_world)
    assert bool(frames.contains_cam_points(box_exhibit, pt_cam_1)[0]) is True

    T_world_cam_2 = look_at(eye=(-0.8, 1.5, 1.2), target=(1.0, 2.0, 0.2))
    frames_2 = geometry.CoordinateFrames(T_world_cam=T_world_cam_2, T_world_exhibit=T_world_exhibit)
    pt_cam_2 = geometry.apply_transform(geometry.invert_transform(T_world_cam_2), pt_world)
    assert bool(frames_2.contains_cam_points(box_exhibit, pt_cam_2)[0]) is True

    K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
    px = frames.project_exhibit_box(box_exhibit, K)
    assert px.shape == (8, 2) and np.all(np.isfinite(px))
