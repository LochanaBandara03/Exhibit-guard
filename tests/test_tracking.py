import cv2
import numpy as np

from exhibit_guard import geometry
from exhibit_guard.geometry import CoordinateFrames
from exhibit_guard.tracking import (
    CameraPoseEstimator,
    DualFiducialTracker,
    ExhibitPoseTracker,
    MotionStatus,
    PoseEstimate,
    is_delta_plausible,
    rigid_delta,
)

K_TEST = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])


def _rot_z(rad: float) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_rigid_delta_and_plausibility():
    T0 = np.eye(4)
    T_small = geometry.make_transform(_rot_z(np.radians(10.0)), [0.05, 0.0, 0.0])
    trans_m, rot_deg = rigid_delta(T0, T_small)
    assert np.isclose(trans_m, 0.05)
    assert np.isclose(rot_deg, 10.0)
    assert is_delta_plausible(T0, T_small, max_translation_m=0.5, max_rotation_deg=45.0) is True

    T_jump = geometry.make_transform(np.eye(3), [2.0, 0.0, 0.0])
    assert is_delta_plausible(T0, T_jump, max_translation_m=0.5, max_rotation_deg=45.0) is False


def _stub_tracker(T_cam_seq, T_ex_seq):
    class StubCam(CameraPoseEstimator):
        def __init__(self):
            super().__init__(marker_id=1, marker_size_m=0.10)
            self._i = 0

        def estimate(self, image_bgr, K, dist=()):
            T = T_cam_seq[self._i]
            self._i += 1
            return PoseEstimate(transform=T, valid=T is not None, reason=None if T is not None else "cam lost")

    class StubEx(ExhibitPoseTracker):
        def __init__(self):
            super().__init__(marker_id=2, marker_size_m=0.10)
            self._i = 0

        def estimate(self, image_bgr, K, T_world_cam, dist=()):
            T = T_ex_seq[self._i]
            self._i += 1
            return PoseEstimate(transform=T, valid=T is not None, reason=None if T is not None else "exhibit lost")

    return DualFiducialTracker(StubCam(), StubEx(), initial_frames=CoordinateFrames(np.eye(4), np.eye(4)))


def test_dual_fiducial_separates_camera_and_exhibit_motion():
    blank = np.zeros((48, 64, 3), dtype=np.uint8)
    T_cam_moved = geometry.make_transform(_rot_z(np.radians(5.0)), [0.05, 0.0, 0.0])
    T_ex_moved = geometry.make_transform(np.eye(3), [0.0, 0.06, 0.0])

    tracker = _stub_tracker(
        [np.eye(4), T_cam_moved, T_cam_moved, None],
        [np.eye(4), np.eye(4), T_ex_moved],
    )
    assert tracker.update(blank, K_TEST).motion == MotionStatus.STATIC
    assert tracker.update(blank, K_TEST).motion == MotionStatus.CAMERA_MOVED
    res_ex = tracker.update(blank, K_TEST)
    assert res_ex.motion == MotionStatus.EXHIBIT_MOVED
    assert not res_ex.requires_relocalization

    # When camera anchor is lost, exhibit frame MUST NOT be overwritten.
    saved_ex = tracker.frames.T_world_exhibit.copy()
    res_lost = tracker.update(blank, K_TEST)
    assert res_lost.motion == MotionStatus.UNCERTAIN
    assert res_lost.requires_relocalization is True
    np.testing.assert_allclose(tracker.frames.T_world_exhibit, saved_ex)


def test_dual_fiducial_rejects_implausible_jump_without_overwriting():
    blank = np.zeros((48, 64, 3), dtype=np.uint8)
    T_jump = geometry.make_transform(np.eye(3), [5.0, 0.0, 0.0])
    tracker = _stub_tracker([np.eye(4)], [T_jump])
    res = tracker.update(blank, K_TEST)
    assert res.motion == MotionStatus.UNCERTAIN
    assert res.requires_relocalization is True
    assert res.camera_valid is True
    assert res.exhibit_valid is False
    np.testing.assert_allclose(tracker.frames.T_world_exhibit, np.eye(4))


def test_exhibit_pose_tracker_recovers_transform_with_real_aruco():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 2, 200)
    padded = np.full((280, 280), 255, np.uint8)
    padded[40:240, 40:240] = marker
    # Render head-on marker onto 640x480 canvas at z=0.6 m.
    half = 0.05
    R = cv2.Rodrigues(np.array([np.pi, 0.0, 0.0]))[0]
    T_cam_marker = geometry.make_transform(R, np.array([0.0, 0.0, 0.6]))
    obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    dst = geometry.project_points(obj, geometry.invert_transform(T_cam_marker), K_TEST).astype(np.float32)
    src = np.array([[40, 40], [240, 40], [240, 240], [40, 240]], dtype=np.float32)
    img = cv2.warpPerspective(padded, cv2.getPerspectiveTransform(src, dst), (640, 480), borderValue=128)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    tracker = ExhibitPoseTracker(marker_id=2, marker_size_m=0.10)
    est = tracker.estimate(img_bgr, K_TEST, np.eye(4))
    assert est.valid and est.transform is not None
    assert np.linalg.norm(est.transform[:3, 3] - T_cam_marker[:3, 3]) < 0.01
