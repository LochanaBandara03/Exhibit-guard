"""Markerless 3-D foreground artifact extraction, plane leveling, and safety-box margins.

Uses the frame convention in geometry.py:
- Units: metres.
- Camera frame: X right, Y down, Z forward (RealSense convention).
- World frame: origin on supporting plane beneath the artifact, Z up (auto_plane),
  or camera-aligned centred on the artifact (camera fallback).
"""

from dataclasses import dataclass

import cv2
import numpy as np

from exhibit_guard import config, geometry


class ArtifactExtractionError(ValueError):
    """Raised when a valid foreground 3-D artifact cannot be extracted from the ROI."""


@dataclass(frozen=True)
class ArtifactExtraction:
    artifact: config.Artifact
    world: config.World
    safety_box: config.Box
    fg_mask: np.ndarray
    median_depth_m: float
    point_count: int


def _clamp_roi(roi_px: tuple[int, int, int, int], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = shape
    x, y, rw, rh = (int(v) for v in roi_px)
    x0 = max(0, min(x, w - 1))
    y0 = max(0, min(y, h - 1))
    x1 = max(x0, min(x + rw, w))
    y1 = max(y0, min(y + rh, h))
    rw_clamped = x1 - x0
    rh_clamped = y1 - y0
    if rw_clamped < 8 or rh_clamped < 8:
        raise ArtifactExtractionError(f"ROI too small after clamping: {rw_clamped}x{rh_clamped} px")
    return x0, y0, rw_clamped, rh_clamped


def _fit_supporting_plane_ransac(
    depth_m: np.ndarray,
    roi_px: tuple[int, int, int, int],
    K: np.ndarray,
    z_front_m: float,
    inlier_thresh_m: float = 0.012,
    num_iters: int = 200,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit an upward-facing horizontal supporting plane around the ROI using deterministic RANSAC."""
    h, w = depth_m.shape
    x0, y0, rw, rh = roi_px
    pad = max(25, int(0.35 * max(rw, rh)))

    cx0 = max(0, x0 - pad)
    cx1 = min(w, x0 + rw + pad)
    cy0 = max(0, y0)
    cy1 = min(h, y0 + rh + pad)

    collar = np.zeros((h, w), dtype=bool)
    collar[cy0:cy1, cx0:cx1] = True

    # Exclude the inner artifact core so the object itself doesn't dominate the plane sample.
    ix0 = int(round(x0 + rw * 0.15))
    ix1 = int(round(x0 + rw * 0.85))
    iy0 = int(round(y0))
    iy1 = int(round(y0 + rh * 0.80))
    collar[iy0:iy1, ix0:ix1] = False

    finite = np.isfinite(depth_m) & (depth_m > 0.0)
    near_support = (depth_m >= z_front_m - 0.25) & (depth_m <= z_front_m + 0.55)
    ys, xs = np.nonzero(collar & finite & near_support)
    if ys.size < 80:
        return None

    # Downsample deterministically for fast, reproducible RANSAC if many collar pixels exist.
    if ys.size > 4000:
        stride = max(1, ys.size // 4000)
        ys = ys[::stride]
        xs = xs[::stride]

    pixels = np.column_stack((xs, ys))
    points = geometry.deproject_points(pixels, depth_m[ys, xs], K)

    rng = np.random.default_rng(0)
    n_pts = len(points)
    best_inliers: np.ndarray | None = None
    best_count = 0

    for _ in range(num_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = points[idx[0]], points[idx[1]], points[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal = normal / norm
        # Orient normal toward the camera.
        if float(normal @ p0) > 0.0:
            normal = -normal
        # In RealSense camera coordinates Y is down, so an upward tabletop normal has negative Y.
        if normal[1] >= -0.35:
            continue
        dists = np.abs((points - p0) @ normal)
        inliers = dists <= inlier_thresh_m
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    min_inliers = max(80, int(0.08 * n_pts))
    if best_inliers is None or best_count < min_inliers:
        return None

    inlier_pts = points[best_inliers]
    centroid = np.mean(inlier_pts, axis=0)
    _, _, vh = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)
    if float(normal @ centroid) > 0.0:
        normal = -normal
    if normal[1] >= -0.35:
        return None
    return normal, centroid


def _world_from_plane(
    normal_cam: np.ndarray,
    point_on_plane_cam: np.ndarray,
    artifact_centroid_cam: np.ndarray,
) -> np.ndarray:
    """Build T_world_cam with origin on the supporting plane under the artifact and Z pointing up."""
    z_axis = normal_cam / np.linalg.norm(normal_cam)
    x_raw = np.array([1.0, 0.0, 0.0], dtype=float) - float(z_axis[0]) * z_axis
    x_norm = float(np.linalg.norm(x_raw))
    if x_norm < 1e-6:
        x_raw = np.array([0.0, 0.0, 1.0], dtype=float) - float(z_axis[2]) * z_axis
        x_norm = float(np.linalg.norm(x_raw))
    x_axis = x_raw / x_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    origin_cam = artifact_centroid_cam - float((artifact_centroid_cam - point_on_plane_cam) @ z_axis) * z_axis
    R_cam_world = np.column_stack((x_axis, y_axis, z_axis))
    T_cam_world = geometry.make_transform(R_cam_world, origin_cam)
    return geometry.invert_transform(T_cam_world)


def _find_depth_cutoff(depths: np.ndarray, z_ref: float, max_object_depth_m: float = 0.60) -> float:
    """Find the depth separating the foreground artifact cluster from any farther backdrop."""
    window = depths[(depths >= z_ref - 0.05) & (depths <= z_ref + max_object_depth_m + 0.50)]
    if window.size < 2:
        return z_ref + max_object_depth_m
    sorted_d = np.sort(window)
    above = sorted_d >= (z_ref + 0.02)
    if np.any(above):
        diffs = np.diff(sorted_d)
        gap_mask = (diffs > 0.08) & (sorted_d[:-1] >= z_ref + 0.02)
        gap_indices = np.nonzero(gap_mask)[0]
        if gap_indices.size > 0:
            return float(sorted_d[gap_indices[0]] + 0.01)
    return z_ref + max_object_depth_m


def extract_artifact_from_roi(
    depth_median_m: np.ndarray,
    roi_px: tuple[int, int, int, int],
    K: np.ndarray,
    color_bgr: np.ndarray | None = None,
    margins: config.Margins | None = None,
    table_clearance_m: float = 0.015,
    max_object_depth_m: float = 0.60,
) -> ArtifactExtraction:
    """Extract the 3-D foreground artifact inside a 2-D ROI and compute its safety box."""
    del color_bgr  # Reserved for optional appearance refinement.
    depth = np.asarray(depth_median_m, dtype=np.float64)
    x0, y0, rw, rh = _clamp_roi(roi_px, depth.shape)
    x1, y1 = x0 + rw, y0 + rh

    roi_depth = depth[y0:y1, x0:x1]
    roi_valid = np.isfinite(roi_depth) & (roi_depth > 0.0)
    if int(np.count_nonzero(roi_valid)) < 25:
        raise ArtifactExtractionError("selected ROI does not contain enough valid depth pixels")

    # Initial foreground reference from the central 50% sub-window.
    cy0, cy1 = rh // 4, max(rh // 4 + 1, rh - rh // 4)
    cx0, cx1 = rw // 4, max(rw // 4 + 1, rw - rw // 4)
    centre_crop = roi_depth[cy0:cy1, cx0:cx1]
    centre_valid = centre_crop[np.isfinite(centre_crop) & (centre_crop > 0.0)]
    if centre_valid.size >= 10:
        z_ref = float(np.percentile(centre_valid, 25))
    else:
        z_ref = float(np.percentile(roi_depth[roi_valid], 25))

    plane = _fit_supporting_plane_ransac(depth, (x0, y0, rw, rh), K, z_ref)

    ry, rx = np.nonzero(roi_valid)
    roi_pixels = np.column_stack((rx + x0, ry + y0))
    pts_cam = geometry.deproject_points(roi_pixels, roi_depth[ry, rx], K)

    if plane is not None:
        n_up, p_plane = plane
        heights = (pts_cam - p_plane) @ n_up
        above_mask = heights > table_clearance_m
        if int(np.count_nonzero(above_mask)) < 20:
            raise ArtifactExtractionError("no foreground object found above supporting surface")
        z_above = pts_cam[above_mask, 2]
        z_ref_obj = float(np.percentile(z_above, 25))
        z_cut = _find_depth_cutoff(z_above, z_ref_obj, max_object_depth_m=max_object_depth_m)
        cand_mask = above_mask & (pts_cam[:, 2] <= z_cut)
        world_source = "auto_plane"
    else:
        z_cut = _find_depth_cutoff(pts_cam[:, 2], z_ref, max_object_depth_m=max_object_depth_m)
        cand_mask = pts_cam[:, 2] <= z_cut
        world_source = "camera"

    roi_fg_u8 = np.zeros((rh, rw), dtype=np.uint8)
    roi_fg_u8[ry[cand_mask], rx[cand_mask]] = 255

    if int(np.count_nonzero(roi_fg_u8)) >= 40:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        roi_fg_u8 = cv2.morphologyEx(roi_fg_u8, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(roi_fg_u8, connectivity=8)
    if num_labels <= 1:
        raise ArtifactExtractionError("no foreground component remained inside selected ROI")

    rcx, rcy = rw / 2.0, rh / 2.0
    norm_scale = float(max(rw, rh)) / 2.0
    best_label = -1
    best_score = -1.0
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 15:
            continue
        dx = (float(centroids[label, 0]) - rcx) / norm_scale
        dy = (float(centroids[label, 1]) - rcy) / norm_scale
        score = area / (1.0 + dx * dx + dy * dy)
        if score > best_score:
            best_score = score
            best_label = label

    if best_label < 0:
        raise ArtifactExtractionError("no foreground component met minimum pixel area inside ROI")

    comp_mask = labels == best_label
    fg_mask = np.zeros(depth.shape, dtype=bool)
    fg_mask[y0:y1, x0:x1] = comp_mask

    fy, fx = np.nonzero(fg_mask)
    fg_pixels = np.column_stack((fx, fy))
    fg_depths = depth[fy, fx]
    fg_pts_cam = geometry.deproject_points(fg_pixels, fg_depths, K)
    artifact_centroid_cam = np.median(fg_pts_cam, axis=0)

    if world_source == "auto_plane" and plane is not None:
        T_world_cam = _world_from_plane(plane[0], plane[1], artifact_centroid_cam)
    else:
        T_cam_world = geometry.make_transform(np.eye(3), artifact_centroid_cam)
        T_world_cam = geometry.invert_transform(T_cam_world)

    fg_pts_world = geometry.apply_transform(T_world_cam, fg_pts_cam)
    lo = np.percentile(fg_pts_world, 2.0, axis=0)
    hi = np.percentile(fg_pts_world, 98.0, axis=0)

    if world_source == "auto_plane" and lo[2] <= 0.05:
        lo[2] = 0.0

    min_size_m = 0.03
    for axis in range(3):
        span = float(hi[axis] - lo[axis])
        if span < min_size_m:
            mid = float(lo[axis] + hi[axis]) / 2.0
            lo[axis] = mid - min_size_m / 2.0
            hi[axis] = mid + min_size_m / 2.0
            if world_source == "auto_plane" and axis == 2 and lo[2] < 0.0:
                hi[2] -= lo[2]
                lo[2] = 0.0

    centre = tuple(float(v) for v in (lo + hi) / 2.0)
    size = tuple(float(v) for v in (hi - lo))
    chosen_margins = margins if margins is not None else config.Margins()

    artifact = config.Artifact(
        configured=True,
        centre=centre,
        size=size,
        roi_px=(x0, y0, rw, rh),
        margins=chosen_margins,
    )
    T_tuple = tuple(tuple(float(v) for v in row) for row in T_world_cam)
    world = config.World(T_world_cam=T_tuple, source=world_source)
    safety_box = compute_safety_box(artifact, chosen_margins, world_source, table_clearance_m=table_clearance_m)

    return ArtifactExtraction(
        artifact=artifact,
        world=world,
        safety_box=safety_box,
        fg_mask=fg_mask,
        median_depth_m=float(np.median(fg_depths)),
        point_count=int(fg_depths.size),
    )


def compute_safety_box(
    artifact: config.Artifact,
    margins: config.Margins | None = None,
    world_source: str = "auto_plane",
    table_clearance_m: float = 0.015,
) -> config.Box:
    """Expand an artifact 3-D box by user safety margins, clamping bottom clearance on a plane."""
    m = margins if margins is not None else artifact.margins
    centre = np.asarray(artifact.centre, dtype=float)
    half = np.asarray(artifact.size, dtype=float) / 2.0
    lo = centre - half
    hi = centre + half

    box_lo = np.array(
        [lo[0] - m.side_x_m, lo[1] - m.depth_y_m, lo[2] - m.bottom_z_m],
        dtype=float,
    )
    box_hi = np.array(
        [hi[0] + m.side_x_m, hi[1] + m.depth_y_m, hi[2] + m.top_z_m],
        dtype=float,
    )

    if world_source == "auto_plane":
        box_lo[2] = max(box_lo[2], float(table_clearance_m))
        if box_hi[2] < box_lo[2] + 0.02:
            box_hi[2] = box_lo[2] + 0.02

    return config.Box(
        centre=tuple(float(v) for v in (box_lo + box_hi) / 2.0),
        size=tuple(float(v) for v in (box_hi - box_lo)),
        yaw=0.0,
    )


def verify_artifact_present(
    depth_m: np.ndarray,
    cfg: config.Config,
    bg_model,
    tolerance_m: float = 0.03,
    min_match_ratio: float = 0.5,
) -> tuple[bool, float]:
    """Verify that depth inside the saved artifact region still agrees with the saved background model."""
    if not bg_model.is_ready:
        return False, 0.0

    h, w = depth_m.shape
    T_world_cam = cfg.world.matrix()
    K = cfg.intrinsics.matrix()

    if cfg.artifact.configured and cfg.artifact.roi_px[2] > 0 and cfg.artifact.roi_px[3] > 0:
        box = geometry.Box(centre=cfg.artifact.centre, size=cfg.artifact.size, yaw=0.0)
    else:
        box = geometry.Box(centre=cfg.box.centre, size=cfg.box.size, yaw=cfg.box.yaw)

    corners = box.corners()
    cam_corners = geometry.apply_transform(geometry.invert_transform(T_world_cam), corners)
    if np.any(cam_corners[:, 2] <= 0.0):
        return False, 0.0

    pixels = geometry.project_points(corners, T_world_cam, K)
    hull = cv2.convexHull(np.rint(pixels).astype(np.int32))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    region = mask > 0

    if cfg.artifact.configured and cfg.artifact.roi_px[2] > 0 and cfg.artifact.roi_px[3] > 0:
        x, y, rw, rh = cfg.artifact.roi_px
        roi_mask = np.zeros((h, w), dtype=bool)
        roi_mask[max(0, y) : min(h, y + rh), max(0, x) : min(w, x + rw)] = True
        intersect = region & roi_mask
        if np.any(intersect):
            region = intersect

    bg_med = bg_model.median
    bg_std = np.nan_to_num(bg_model.std, nan=0.0)
    check = region & np.isfinite(bg_med)
    total = int(np.count_nonzero(check))
    if total == 0:
        return False, 0.0

    d = depth_m[check]
    m = bg_med[check]
    tol = np.maximum(3.0 * bg_std[check], float(tolerance_m))
    matched = np.isfinite(d) & (d > 0.0) & (np.abs(d - m) <= tol)
    ratio = float(np.count_nonzero(matched)) / total
    return ratio >= min_match_ratio, ratio
