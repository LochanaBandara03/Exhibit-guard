"""Dual-fiducial pose tracking and camera vs. exhibit movement separation (Option A, P3.2)."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from exhibit_guard import calibration, geometry
from exhibit_guard.geometry import CoordinateFrames

# Starting plausibility thresholds; tune against physical motion tests (MOV-T01..T07).
DEFAULT_MAX_TRANSLATION_M = 0.5
DEFAULT_MAX_ROTATION_DEG = 45.0
DEFAULT_MOVE_TRANS_EPS_M = 0.01
DEFAULT_MOVE_ROT_EPS_DEG = 1.0


class MotionStatus(StrEnum):
    STATIC = "STATIC"
    CAMERA_MOVED = "CAMERA_MOVED"
    EXHIBIT_MOVED = "EXHIBIT_MOVED"
    BOTH_MOVED = "BOTH_MOVED"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class PoseEstimate:
    transform: np.ndarray | None
    valid: bool
    reason: str | None = None


@dataclass(frozen=True)
class PoseValidationResult:
    frames: CoordinateFrames
    motion: MotionStatus
    requires_relocalization: bool
    camera_valid: bool
    exhibit_valid: bool
    reason: str | None = None


def rigid_delta(T_prev: np.ndarray, T_curr: np.ndarray) -> tuple[float, float]:
    """Return (translation_m, rotation_deg) between two 4x4 rigid transforms."""
    T_prev = np.asarray(T_prev, dtype=float)
    T_curr = np.asarray(T_curr, dtype=float)
    trans_m = float(np.linalg.norm(T_curr[:3, 3] - T_prev[:3, 3]))
    R_rel = T_prev[:3, :3].T @ T_curr[:3, :3]
    cos_angle = float(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))
    rot_deg = float(np.degrees(np.arccos(cos_angle)))
    return trans_m, rot_deg


def is_delta_plausible(
    T_prev: np.ndarray,
    T_curr: np.ndarray,
    *,
    max_translation_m: float = DEFAULT_MAX_TRANSLATION_M,
    max_rotation_deg: float = DEFAULT_MAX_ROTATION_DEG,
) -> bool:
    """True when T_curr is a valid rigid transform whose delta from T_prev is within physical bounds."""
    T_curr = np.asarray(T_curr, dtype=float)
    if T_curr.shape != (4, 4) or not np.all(np.isfinite(T_curr)):
        return False
    rot = T_curr[:3, :3]
    if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-4):
        return False
    trans_m, rot_deg = rigid_delta(T_prev, T_curr)
    return trans_m <= max_translation_m and rot_deg <= max_rotation_deg


class CameraPoseEstimator:
    """Estimates T_world_cam from a persistent room/stand ArUco anchor."""

    def __init__(
        self,
        marker_id: int,
        marker_size_m: float,
        *,
        dictionary: int = calibration.DEFAULT_DICTIONARY,
        max_reproj_error_px: float = 3.0,
    ) -> None:
        self.marker_id = int(marker_id)
        self.marker_size_m = float(marker_size_m)
        self.dictionary = dictionary
        self.max_reproj_error_px = float(max_reproj_error_px)

    def estimate(self, image_bgr: np.ndarray, K: np.ndarray, dist: tuple[float, ...] = ()) -> PoseEstimate:
        T_world_cam = calibration.marker_pose(
            image_bgr,
            K,
            self.marker_size_m,
            marker_id=self.marker_id,
            dictionary=self.dictionary,
            dist=dist,
            max_reproj_error_px=self.max_reproj_error_px,
        )
        if T_world_cam is None:
            return PoseEstimate(transform=None, valid=False, reason=f"world anchor marker {self.marker_id} lost")
        return PoseEstimate(transform=T_world_cam, valid=True, reason=None)


class ExhibitPoseTracker:
    """Estimates T_world_exhibit independently from an exhibit/plinth ArUco anchor."""

    def __init__(
        self,
        marker_id: int,
        marker_size_m: float,
        *,
        dictionary: int = calibration.DEFAULT_DICTIONARY,
        max_reproj_error_px: float = 3.0,
    ) -> None:
        self.marker_id = int(marker_id)
        self.marker_size_m = float(marker_size_m)
        self.dictionary = dictionary
        self.max_reproj_error_px = float(max_reproj_error_px)

    def estimate(
        self,
        image_bgr: np.ndarray,
        K: np.ndarray,
        T_world_cam: np.ndarray,
        dist: tuple[float, ...] = (),
    ) -> PoseEstimate:
        T_exhibit_cam = calibration.marker_pose(
            image_bgr,
            K,
            self.marker_size_m,
            marker_id=self.marker_id,
            dictionary=self.dictionary,
            dist=dist,
            max_reproj_error_px=self.max_reproj_error_px,
        )
        if T_exhibit_cam is None:
            return PoseEstimate(transform=None, valid=False, reason=f"exhibit anchor marker {self.marker_id} lost")
        T_cam_exhibit = geometry.invert_transform(T_exhibit_cam)
        T_world_exhibit = geometry.compose_transforms(T_world_cam, T_cam_exhibit)
        return PoseEstimate(transform=T_world_exhibit, valid=True, reason=None)


class DualFiducialTracker:
    """Separates camera motion from exhibit motion without overwriting exhibit frame on uncertainty."""

    def __init__(
        self,
        camera_estimator: CameraPoseEstimator,
        exhibit_tracker: ExhibitPoseTracker,
        *,
        initial_frames: CoordinateFrames | None = None,
        max_translation_m: float = DEFAULT_MAX_TRANSLATION_M,
        max_rotation_deg: float = DEFAULT_MAX_ROTATION_DEG,
        move_trans_eps_m: float = DEFAULT_MOVE_TRANS_EPS_M,
        move_rot_eps_deg: float = DEFAULT_MOVE_ROT_EPS_DEG,
    ) -> None:
        self.camera_estimator = camera_estimator
        self.exhibit_tracker = exhibit_tracker
        self._initialized = initial_frames is not None
        self.frames = (
            initial_frames
            if initial_frames is not None
            else CoordinateFrames(T_world_cam=np.eye(4), T_world_exhibit=np.eye(4))
        )
        self.max_translation_m = float(max_translation_m)
        self.max_rotation_deg = float(max_rotation_deg)
        self.move_trans_eps_m = float(move_trans_eps_m)
        self.move_rot_eps_deg = float(move_rot_eps_deg)

    def _uncertain(self, *, camera_valid: bool, exhibit_valid: bool, reason: str | None) -> PoseValidationResult:
        return PoseValidationResult(
            frames=self.frames,
            motion=MotionStatus.UNCERTAIN,
            requires_relocalization=True,
            camera_valid=camera_valid,
            exhibit_valid=exhibit_valid,
            reason=reason,
        )

    def _moved(self, T_prev: np.ndarray, T_curr: np.ndarray) -> bool:
        t_m, r_deg = rigid_delta(T_prev, T_curr)
        return t_m > self.move_trans_eps_m or r_deg > self.move_rot_eps_deg

    def update(self, image_bgr: np.ndarray, K: np.ndarray, dist: tuple[float, ...] = ()) -> PoseValidationResult:
        cam_est = self.camera_estimator.estimate(image_bgr, K, dist=dist)
        if not cam_est.valid or cam_est.transform is None:
            return self._uncertain(camera_valid=False, exhibit_valid=False, reason=cam_est.reason)

        if self._initialized and not is_delta_plausible(
            self.frames.T_world_cam,
            cam_est.transform,
            max_translation_m=self.max_translation_m,
            max_rotation_deg=self.max_rotation_deg,
        ):
            return self._uncertain(camera_valid=False, exhibit_valid=False, reason="implausible camera pose jump")

        ex_est = self.exhibit_tracker.estimate(image_bgr, K, cam_est.transform, dist=dist)
        if not ex_est.valid or ex_est.transform is None:
            return self._uncertain(camera_valid=True, exhibit_valid=False, reason=ex_est.reason)

        if self._initialized and not is_delta_plausible(
            self.frames.T_world_exhibit,
            ex_est.transform,
            max_translation_m=self.max_translation_m,
            max_rotation_deg=self.max_rotation_deg,
        ):
            return self._uncertain(camera_valid=True, exhibit_valid=False, reason="implausible exhibit pose jump")

        if not self._initialized:
            self._initialized = True
            motion = MotionStatus.STATIC
        else:
            cam_moved = self._moved(self.frames.T_world_cam, cam_est.transform)
            ex_moved = self._moved(self.frames.T_world_exhibit, ex_est.transform)
            if cam_moved and ex_moved:
                motion = MotionStatus.BOTH_MOVED
            elif cam_moved:
                motion = MotionStatus.CAMERA_MOVED
            elif ex_moved:
                motion = MotionStatus.EXHIBIT_MOVED
            else:
                motion = MotionStatus.STATIC

        self.frames = CoordinateFrames(T_world_cam=cam_est.transform, T_world_exhibit=ex_est.transform)
        return PoseValidationResult(
            frames=self.frames,
            motion=motion,
            requires_relocalization=False,
            camera_valid=True,
            exhibit_valid=True,
            reason=None,
        )
