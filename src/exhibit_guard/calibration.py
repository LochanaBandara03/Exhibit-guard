"""World frame from the ArUco marker, and chessboard intrinsics calibration."""

from dataclasses import dataclass

import cv2
import numpy as np

from exhibit_guard import geometry

DEFAULT_DICTIONARY = cv2.aruco.DICT_4X4_50


@dataclass(frozen=True)
class Calibration:
    K: np.ndarray
    dist: np.ndarray
    rms: float
    width: int
    height: int
    used: int


def _gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def marker_pose(image_bgr, K, marker_size_m, marker_id=None, dictionary=DEFAULT_DICTIONARY):
    """Return T_world_cam with the world origin at the marker centre and Z up, or None if not found."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary), params)
    corners, ids, _ = detector.detectMarkers(_gray(image_bgr))
    if ids is None:
        return None
    matches = [c for c, i in zip(corners, ids.ravel(), strict=True) if marker_id is None or i == marker_id]
    if not matches:
        return None
    half = marker_size_m / 2.0
    obj = np.array([[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]])
    ok, rvec, tvec = cv2.solvePnP(obj, matches[0].reshape(4, 2), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    R = cv2.Rodrigues(rvec)[0]
    return geometry.invert_transform(geometry.make_transform(R, tvec.ravel()))


def calibrate_chessboard(images_bgr, cols, rows, square_m):
    """Intrinsics from chessboard views; cols and rows count inner corners, square_m is measured in metres."""
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    obj_points, img_points, size = [], [], None
    for image in images_bgr:
        gray = _gray(image)
        found, corners = cv2.findChessboardCorners(gray, (cols, rows))
        if not found:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(corners)
        size = gray.shape[::-1]
    if len(obj_points) < 3:
        raise ValueError(f"need at least 3 views with the full chessboard visible, found {len(obj_points)}")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, size, None, None)
    return Calibration(K=K, dist=dist.ravel(), rms=float(rms), width=size[0], height=size[1], used=len(obj_points))
