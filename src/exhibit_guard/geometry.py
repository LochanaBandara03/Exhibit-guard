"""Deprojection, coordinate transforms, the box test and box projection.

Frame convention (the only place it is stated; functions refer to it here):
- Units: metres.
- Camera frame: X right, Y down, Z forward (the RealSense convention).
  Depth is the Z value in this frame.
- World frame: origin at the ArUco marker on the plinth, X and Y lie in the
  plinth plane, Z up (away from the plinth).
- Exhibit frame: attached to the protected exhibit/plinth anchor; the protected
  volume is defined in this frame when dynamic tracking is enabled (P3.1).
- T_world_cam maps camera-frame points into the world frame.
- T_world_exhibit maps exhibit-frame points into the world frame.
"""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

_BOX_EPS = 1e-9
_BOX_CORNER_SIGNS = np.array([[(i >> k & 1) * 2 - 1 for k in range(3)] for i in range(8)], dtype=float)
_BOX_EDGES = [(i, i ^ (1 << k)) for i in range(8) for k in range(3) if i < i ^ (1 << k)]


def make_transform(rotation, translation):
    """Build a 4x4 rigid transform in metres, per the frame convention above."""
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = translation
    return T


def invert_transform(T):
    """Invert a rigid transform in metres, per the frame convention above."""
    R = T[:3, :3]
    inv = np.eye(4)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ T[:3, 3]
    return inv


def apply_transform(T, points):
    """Map (..., 3) points in metres through T, per the frame convention above."""
    p = np.asarray(points, dtype=float)
    return p @ T[:3, :3].T + T[:3, 3]


def compose_transforms(a, b):
    """Return a @ b: apply b first, then a, per the frame convention above."""
    return a @ b


def deproject_points(pixels, depth_m, K):
    """Lift (N, 2) pixels with depth in metres to (N, 3) camera-frame points, per the frame convention above."""
    pixels = np.asarray(pixels, dtype=float)
    depth = np.asarray(depth_m, dtype=float)
    x = (pixels[:, 0] - K[0, 2]) / K[0, 0] * depth
    y = (pixels[:, 1] - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], axis=-1)


@lru_cache(maxsize=4)
def _pixel_grid(h, w):
    v, u = np.indices((h, w), dtype=float)
    u.setflags(write=False)
    v.setflags(write=False)
    return u, v


def depth_to_points(depth_m, K):
    """Deproject an (H, W) depth image in metres to (H, W, 3) camera-frame points; zero depth gives NaN."""
    depth = np.asarray(depth_m, dtype=float)
    h, w = depth.shape
    u, v = _pixel_grid(h, w)
    out = np.empty((h, w, 3))
    z = out[..., 2]
    np.copyto(z, depth)
    z[depth <= 0] = np.nan
    np.subtract(u, K[0, 2], out=out[..., 0])
    out[..., 0] *= z
    out[..., 0] /= K[0, 0]
    np.subtract(v, K[1, 2], out=out[..., 1])
    out[..., 1] *= z
    out[..., 1] /= K[1, 1]
    return out


def project_points(points_world, T_world_cam, K):
    """Project (N, 3) world points to (N, 2) float pixels, per the frame convention above."""
    cam = apply_transform(invert_transform(T_world_cam), points_world)
    uvw = cam @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


@dataclass(frozen=True)
class Box:
    """Box in the world frame: centre and size in metres, yaw in radians about world Z."""

    centre: tuple
    size: tuple
    yaw: float

    def rotation(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def corners(self):
        half = np.asarray(self.size, dtype=float) / 2.0
        local = _BOX_CORNER_SIGNS * half
        return np.asarray(self.centre, dtype=float) + local @ self.rotation().T

    def contains(self, points_world):
        """True for points on or inside the faces; NaN points are never inside."""
        local = (np.asarray(points_world, dtype=float) - np.asarray(self.centre, dtype=float)) @ self.rotation()
        half = np.asarray(self.size, dtype=float) / 2.0
        return np.all(np.abs(local) <= half + _BOX_EPS, axis=-1)


@dataclass(frozen=True)
class CoordinateFrames:
    """Explicit three-frame model separating Camera, Scene/World, and Exhibit frames (REQ-MOV-03)."""

    T_world_cam: np.ndarray
    T_world_exhibit: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "T_world_cam", np.asarray(self.T_world_cam, dtype=float))
        object.__setattr__(self, "T_world_exhibit", np.asarray(self.T_world_exhibit, dtype=float))

    @classmethod
    def static(cls, T_world_cam: np.ndarray) -> "CoordinateFrames":
        """Create frames for a static exhibit anchored at the world origin."""
        return cls(T_world_cam=np.asarray(T_world_cam, dtype=float), T_world_exhibit=np.eye(4, dtype=float))

    @property
    def T_exhibit_world(self) -> np.ndarray:
        return invert_transform(self.T_world_exhibit)

    @property
    def T_exhibit_cam(self) -> np.ndarray:
        return compose_transforms(self.T_exhibit_world, self.T_world_cam)

    def cam_to_exhibit(self, points_cam) -> np.ndarray:
        return apply_transform(self.T_exhibit_cam, points_cam)

    def world_to_exhibit(self, points_world) -> np.ndarray:
        return apply_transform(self.T_exhibit_world, points_world)

    def exhibit_to_world(self, points_exhibit) -> np.ndarray:
        return apply_transform(self.T_world_exhibit, points_exhibit)

    def contains_cam_points(self, box_exhibit: Box, points_cam) -> np.ndarray:
        """Transform camera-frame observations into the exhibit frame before containment testing."""
        return box_exhibit.contains(self.cam_to_exhibit(points_cam))

    def project_exhibit_box(self, box_exhibit: Box, K: np.ndarray) -> np.ndarray:
        """Project exhibit-frame box corners through world frame into camera pixels."""
        corners_world = self.exhibit_to_world(box_exhibit.corners())
        return project_points(corners_world, self.T_world_cam, K)


def draw_box_wireframe(image, box, T_world_cam, K, color=(0, 255, 0), thickness=2):
    """Draw the 12 box edges on a BGR image, skipping edges with a corner behind the camera."""
    corners = box.corners()
    cam_z = apply_transform(invert_transform(T_world_cam), corners)[:, 2]
    pixels = project_points(corners, T_world_cam, K)
    for a, b in _BOX_EDGES:
        if cam_z[a] <= 0 or cam_z[b] <= 0:
            continue
        p = tuple(int(round(v)) for v in pixels[a])
        q = tuple(int(round(v)) for v in pixels[b])
        cv2.line(image, p, q, color, thickness)
    return image
