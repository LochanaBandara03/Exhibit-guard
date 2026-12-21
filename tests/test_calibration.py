import cv2
import numpy as np
import pytest

from exhibit_guard import calibration, geometry

K_TRUE = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
W, H = 640, 480
MARKER_ID = 7
MARKER_SIZE = 0.10
SS = 4


def _rotation(rvec):
    return cv2.Rodrigues(np.asarray(rvec, dtype=float))[0]


def _render_marker(T_cam_marker):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side = 200
    border = 40
    marker = cv2.aruco.generateImageMarker(dictionary, MARKER_ID, side)
    padded = np.full((side + 2 * border,) * 2, 255, np.uint8)
    padded[border:border + side, border:border + side] = marker
    half = MARKER_SIZE / 2
    src = np.array(
        [[border, border], [border + side, border], [border + side, border + side], [border, border + side]],
        dtype=np.float32,
    )
    obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    dst = geometry.project_points(obj, geometry.invert_transform(T_cam_marker), K_TRUE).astype(np.float32)
    homography = cv2.getPerspectiveTransform(src, dst)
    scale = np.diag([SS, SS, 1.0])
    big = cv2.warpPerspective(padded, scale @ homography, (W * SS, H * SS), borderValue=128)
    return cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)


def _angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def test_marker_pose_recovers_known_pose_within_5mm_and_1deg():
    R = _rotation([np.pi, 0.0, 0.0]) @ _rotation([0.35, 0.0, 0.0])
    T_cam_marker = geometry.make_transform(R, np.array([0.03, -0.02, 0.6]))
    image = cv2.cvtColor(_render_marker(T_cam_marker), cv2.COLOR_GRAY2BGR)

    T_world_cam = calibration.marker_pose(image, K_TRUE, MARKER_SIZE, marker_id=MARKER_ID)

    assert T_world_cam is not None
    truth = geometry.invert_transform(T_cam_marker)
    assert np.linalg.norm(T_world_cam[:3, 3] - truth[:3, 3]) < 0.005
    assert _angle_deg(T_world_cam[:3, :3].T @ truth[:3, :3]) < 1.0


def test_marker_pose_returns_none_when_no_marker_is_visible():
    blank = np.full((H, W, 3), 128, np.uint8)
    assert calibration.marker_pose(blank, K_TRUE, MARKER_SIZE, marker_id=MARKER_ID) is None


def _render_chessboard(R, t, cols, rows, square_m, px=40):
    tex = np.full(((rows + 3) * px, (cols + 3) * px), 255, np.uint8)
    for i in range(cols + 1):
        for j in range(rows + 1):
            if (i + j) % 2 == 0:
                tex[(j + 1) * px:(j + 2) * px, (i + 1) * px:(i + 2) * px] = 0
    S = np.array([[square_m / px, 0.0, -square_m], [0.0, square_m / px, -square_m], [0.0, 0.0, 1.0]])
    Rt = np.column_stack([R[:, 0], R[:, 1], t])
    homography = K_TRUE @ Rt @ S
    return cv2.warpPerspective(tex, homography, (W, H), borderValue=200)


def _chessboard_poses(cols, rows, square_m, count, seed=0):
    rng = np.random.default_rng(seed)
    centre = np.array([cols * square_m / 2, rows * square_m / 2, 0.0])
    poses = []
    for _ in range(count):
        R = _rotation(rng.uniform(-0.45, 0.45, 3))
        offset = np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), rng.uniform(0.55, 0.75)])
        t = offset - R @ centre
        poses.append((R, t))
    return poses


def test_chessboard_calibration_recovers_known_intrinsics():
    cols, rows, square_m = 9, 6, 0.025
    images = [
        cv2.cvtColor(_render_chessboard(R, t, cols, rows, square_m), cv2.COLOR_GRAY2BGR)
        for R, t in _chessboard_poses(cols, rows, square_m, count=10)
    ]

    result = calibration.calibrate_chessboard(images, cols, rows, square_m)

    assert result.used == 10
    assert (result.width, result.height) == (W, H)
    assert abs(result.K[0, 0] - K_TRUE[0, 0]) / K_TRUE[0, 0] < 0.01
    assert abs(result.K[1, 1] - K_TRUE[1, 1]) / K_TRUE[1, 1] < 0.01
    assert abs(result.K[0, 2] - K_TRUE[0, 2]) < 2.0
    assert abs(result.K[1, 2] - K_TRUE[1, 2]) < 2.0
    assert result.rms < 1.0


def test_chessboard_calibration_needs_several_detectable_views():
    blank = np.full((H, W, 3), 128, np.uint8)
    with pytest.raises(ValueError, match="at least 3"):
        calibration.calibrate_chessboard([blank, blank], 9, 6, 0.025)


def test_marker_pose_rejects_ambiguous_multiple_markers_when_id_is_none():
    R = _rotation([np.pi, 0.0, 0.0]) @ _rotation([0.2, 0.0, 0.0])
    img1 = _render_marker(geometry.make_transform(R, np.array([-0.14, 0.0, 0.7])))
    img2 = _render_marker(geometry.make_transform(R, np.array([0.14, 0.0, 0.7])))
    combined = np.full((H, W, 3), 128, np.uint8)
    combined[:, : W // 2] = cv2.cvtColor(img1[:, : W // 2], cv2.COLOR_GRAY2BGR)
    combined[:, W // 2 :] = cv2.cvtColor(img2[:, W // 2 :], cv2.COLOR_GRAY2BGR)
    assert calibration.marker_pose(combined, K_TRUE, MARKER_SIZE, marker_id=None) is None
