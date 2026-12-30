"""Deprojection, coordinate transforms, the box test and box projection.

Frame convention (the only place it is stated; functions refer to it here):
- Units: metres.
- Camera frame: X right, Y down, Z forward (the RealSense convention).
  Depth is the Z value in this frame.
- World frame: origin at the ArUco marker on the plinth, X and Y lie in the
  plinth plane, Z up (away from the plinth).
- T_world_cam maps camera-frame points into the world frame.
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


def draw_box_wireframe(
    image,
    box,
    T_world_cam,
    K,
    color=(0, 255, 0),
    thickness=2,
    depth_m=None,
    z_tol_m=0.025,
):
    """Draw the 12 box edges on a BGR image, skipping edges with a corner behind the camera.

    When depth_m is provided, edge segments lying physically behind scene geometry
    (z_edge > depth_m + z_tol_m) are occluded so boxes wrap properly behind the artifact.
    """
    corners = box.corners()
    cam_corners = apply_transform(invert_transform(T_world_cam), corners)
    pixels = project_points(corners, T_world_cam, K)
    if depth_m is None:
        for a, b in _BOX_EDGES:
            if cam_corners[a, 2] <= 0 or cam_corners[b, 2] <= 0:
                continue
            p = tuple(int(round(v)) for v in pixels[a])
            q = tuple(int(round(v)) for v in pixels[b])
            cv2.line(image, p, q, color, thickness)
        return image

    h, w = depth_m.shape[:2]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    tol = float(z_tol_m)

    for a, b in _BOX_EDGES:
        if cam_corners[a, 2] <= 0 or cam_corners[b, 2] <= 0:
            continue
        pa, pb = cam_corners[a], cam_corners[b]
        p, q = pixels[a], pixels[b]
        n_steps = max(2, int(np.ceil(np.hypot(q[0] - p[0], q[1] - p[1]))))
        t = np.linspace(0.0, 1.0, n_steps)[:, None]
        pts = pa * (1.0 - t) + pb * t
        z_edge = pts[:, 2]
        u = np.rint(pts[:, 0] * fx / z_edge + cx).astype(int)
        v = np.rint(pts[:, 1] * fy / z_edge + cy).astype(int)
        in_b = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        visible = np.zeros(n_steps, dtype=bool)
        if np.any(in_b):
            d_scene = depth_m[v[in_b], u[in_b]]
            valid = np.isfinite(d_scene) & (d_scene > 0.0)
            visible[in_b] = (~valid) | (z_edge[in_b] <= d_scene + tol)

        if not np.any(visible):
            continue
        padded = np.concatenate(([0], visible.astype(np.int8), [0]))
        changes = np.diff(padded)
        starts = np.nonzero(changes == 1)[0]
        ends = np.nonzero(changes == -1)[0]
        for s_idx, e_idx in zip(starts, ends):
            cv2.line(
                image,
                (int(u[s_idx]), int(v[s_idx])),
                (int(u[e_idx - 1]), int(v[e_idx - 1])),
                color,
                thickness,
            )
    return image
