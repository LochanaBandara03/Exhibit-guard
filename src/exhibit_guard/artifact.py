"""Markerless camera-frame 3-D foreground artifact extraction and front-anchored depth growth.

Uses the camera frame convention in geometry.py:
- Units: metres.
- Camera frame (T_world_cam = I): X right, Y down, Z forward (depth away from the camera).
- Inside the user's 2-D RGB ROI, depth + RGB GrabCut isolate the visible front projection.
  The 3-D artifact front face is deprojected at z_front (zero pixel shift on RGB),
  and the volume grows strictly backward into depth (+Z).
"""

from dataclasses import dataclass, replace
from pathlib import Path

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
    front_depth_m: float
    visible_depth_m: float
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


def _refine_with_grabcut(
    color_bgr: np.ndarray | None,
    depth: np.ndarray,
    roi_px: tuple[int, int, int, int],
    z_ref: float,
    z_cut: float,
) -> np.ndarray | None:
    """Refine the foreground ROI mask using RGB cv2.grabCut seeded by depth."""
    if color_bgr is None or color_bgr.ndim != 3 or color_bgr.shape[:2] != depth.shape:
        return None
    h, w = depth.shape
    x0, y0, rw, rh = roi_px
    pad = max(8, int(0.10 * max(rw, rh)))
    cx0, cx1 = max(0, x0 - pad), min(w, x0 + rw + pad)
    cy0, cy1 = max(0, y0 - pad), min(h, y0 + rh + pad)

    crop_bgr = np.ascontiguousarray(color_bgr[cy0:cy1, cx0:cx1], dtype=np.uint8)
    if float(crop_bgr.std()) <= 5.0:
        return None

    gc_mask = np.full((cy1 - cy0, cx1 - cx0), cv2.GC_BGD, dtype=np.uint8)
    rx0, ry0 = x0 - cx0, y0 - cy0
    rx1, ry1 = rx0 + rw, ry0 + rh

    roi_gc_view = gc_mask[ry0:ry1, rx0:rx1]
    roi_gc_view[:] = cv2.GC_PR_FGD

    # Thin probable-background rim along the 4 edges of the user's drawn ROI.
    rim = max(2, min(4, min(rw, rh) // 12))
    roi_gc_view[:rim, :] = cv2.GC_PR_BGD
    roi_gc_view[-rim:, :] = cv2.GC_PR_BGD
    roi_gc_view[:, :rim] = cv2.GC_PR_BGD
    roi_gc_view[:, -rim:] = cv2.GC_PR_BGD

    roi_depth = depth[y0 : y0 + rh, x0 : x0 + rw]
    roi_valid = np.isfinite(roi_depth) & (roi_depth > 0.0)
    roi_gc_view[roi_valid & (roi_depth > z_cut)] = cv2.GC_BGD
    roi_gc_view[roi_valid & (roi_depth < z_ref - 0.15)] = cv2.GC_PR_BGD

    bg_count = int(np.count_nonzero((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)))
    fg_count = int(np.count_nonzero((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)))
    if bg_count < 10 or fg_count < 20:
        return None

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(crop_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None

    roi_gc = (roi_gc_view == cv2.GC_FGD) | (roi_gc_view == cv2.GC_PR_FGD)
    # Reject definite far-depth pixels while keeping dark-surface depth holes inside the object.
    roi_gc[roi_valid & (roi_depth > z_cut)] = False
    if int(np.count_nonzero(roi_gc & roi_valid)) < 20:
        return None
    return roi_gc.astype(np.uint8) * 255


def _dominant_component_mask(roi_fg_u8: np.ndarray, rw: int, rh: int) -> np.ndarray | None:
    """Apply small morphological opening and select the dominant centre-weighted connected component."""
    mask_u8 = roi_fg_u8
    if int(np.count_nonzero(mask_u8)) >= 40:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return None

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
        return None
    return labels == best_label


def extract_artifact_from_roi(
    depth_median_m: np.ndarray,
    roi_px: tuple[int, int, int, int],
    K: np.ndarray,
    color_bgr: np.ndarray | None = None,
    margins: config.Margins | None = None,
    object_depth_m: float | None = None,
    max_object_depth_m: float = 0.60,
) -> ArtifactExtraction:
    """Segment the visible front face inside a 2-D ROI and grow the 3-D artifact backward into depth."""
    depth = np.asarray(depth_median_m, dtype=np.float64)
    x0, y0, rw, rh = _clamp_roi(roi_px, depth.shape)
    x1, y1 = x0 + rw, y0 + rh

    roi_depth = depth[y0:y1, x0:x1]
    roi_valid = np.isfinite(roi_depth) & (roi_depth > 0.0)
    if int(np.count_nonzero(roi_valid)) < 25:
        raise ArtifactExtractionError("selected ROI does not contain enough valid depth pixels")

    # Front depth reference from the central 50% sub-window.
    cy0, cy1 = rh // 4, max(rh // 4 + 1, rh - rh // 4)
    cx0, cx1 = rw // 4, max(rw // 4 + 1, rw - rw // 4)
    centre_crop = roi_depth[cy0:cy1, cx0:cx1]
    centre_valid = centre_crop[np.isfinite(centre_crop) & (centre_crop > 0.0)]
    if centre_valid.size >= 10:
        z_ref = float(np.percentile(centre_valid, 25))
    else:
        z_ref = float(np.percentile(roi_depth[roi_valid], 25))

    ry, rx = np.nonzero(roi_valid)
    roi_pixels = np.column_stack((rx + x0, ry + y0))
    pts_cam = geometry.deproject_points(roi_pixels, roi_depth[ry, rx], K)

    z_cut = _find_depth_cutoff(pts_cam[:, 2], z_ref, max_object_depth_m=max_object_depth_m)
    cand_mask = (pts_cam[:, 2] >= z_ref - 0.05) & (pts_cam[:, 2] <= z_cut)

    depth_fg_u8 = np.zeros((rh, rw), dtype=np.uint8)
    depth_fg_u8[ry[cand_mask], rx[cand_mask]] = 255

    gc_u8 = _refine_with_grabcut(color_bgr, depth, (x0, y0, rw, rh), z_ref, z_cut)
    used_grabcut = gc_u8 is not None
    comp_mask = _dominant_component_mask(gc_u8 if used_grabcut else depth_fg_u8, rw, rh)

    if comp_mask is None and used_grabcut:
        used_grabcut = False
        comp_mask = _dominant_component_mask(depth_fg_u8, rw, rh)

    if comp_mask is None:
        raise ArtifactExtractionError("no foreground component met minimum pixel area inside ROI")

    fg_mask = np.zeros(depth.shape, dtype=bool)
    fg_mask[y0:y1, x0:x1] = comp_mask

    valid_fg_depths = depth[fg_mask & np.isfinite(depth) & (depth > 0.0)]
    if valid_fg_depths.size < 15 and used_grabcut:
        comp_mask = _dominant_component_mask(depth_fg_u8, rw, rh)
        if comp_mask is not None:
            fg_mask = np.zeros(depth.shape, dtype=bool)
            fg_mask[y0:y1, x0:x1] = comp_mask
            valid_fg_depths = depth[fg_mask & np.isfinite(depth) & (depth > 0.0)]
    if valid_fg_depths.size < 15:
        raise ArtifactExtractionError("foreground mask does not contain enough valid depth pixels")

    # Anchor the 3-D front face to the exact 2-D projection bounds deprojected at z_front (zero shift).
    fy, fx = np.nonzero(fg_mask)
    u_min, u_max = float(fx.min()), float(fx.max())
    v_min, v_max = float(fy.min()), float(fy.max())
    z_front = float(np.percentile(valid_fg_depths, 3.0))
    z_vis_back = float(np.percentile(valid_fg_depths, 95.0))

    fx_k, fy_k = float(K[0, 0]), float(K[1, 1])
    cx_k, cy_k = float(K[0, 2]), float(K[1, 2])
    x_lo = (u_min - cx_k) * z_front / fx_k
    x_hi = (u_max - cx_k) * z_front / fx_k
    y_lo = (v_min - cy_k) * z_front / fy_k
    y_hi = (v_max - cy_k) * z_front / fy_k

    min_size_m = 0.03
    if x_hi - x_lo < min_size_m:
        mid_x = (x_lo + x_hi) / 2.0
        x_lo, x_hi = mid_x - min_size_m / 2.0, mid_x + min_size_m / 2.0
    if y_hi - y_lo < min_size_m:
        mid_y = (y_lo + y_hi) / 2.0
        y_lo, y_hi = mid_y - min_size_m / 2.0, mid_y + min_size_m / 2.0

    width_x = x_hi - x_lo
    height_y = y_hi - y_lo
    visible_depth_m = max(min_size_m, z_vis_back - z_front)
    depth_z = max(min_size_m, float(object_depth_m)) if object_depth_m is not None else max(visible_depth_m, width_x)
    z_back = z_front + depth_z

    centre = ((x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0, (z_front + z_back) / 2.0)
    size = (width_x, height_y, depth_z)
    chosen_margins = margins if margins is not None else config.Margins()

    artifact = config.Artifact(
        configured=True,
        centre=centre,
        size=size,
        roi_px=(x0, y0, rw, rh),
        margins=chosen_margins,
    )
    T_tuple = tuple(tuple(float(v) for v in row) for row in np.eye(4))
    world = config.World(T_world_cam=T_tuple, source="camera")
    safety_box = compute_safety_box(artifact, chosen_margins)

    return ArtifactExtraction(
        artifact=artifact,
        world=world,
        safety_box=safety_box,
        fg_mask=fg_mask,
        front_depth_m=z_front,
        visible_depth_m=visible_depth_m,
        median_depth_m=float(np.median(valid_fg_depths)),
        point_count=int(valid_fg_depths.size),
    )


def with_object_depth(artifact: config.Artifact, object_depth_m: float) -> config.Artifact:
    """Keep the artifact's measured front face fixed at z_front and grow its depth backward (+Z)."""
    z_front = float(artifact.centre[2]) - float(artifact.size[2]) / 2.0
    depth_z = max(0.03, float(object_depth_m))
    new_centre = (float(artifact.centre[0]), float(artifact.centre[1]), z_front + depth_z / 2.0)
    new_size = (float(artifact.size[0]), float(artifact.size[1]), depth_z)
    return replace(artifact, centre=new_centre, size=new_size)


def compute_safety_box(
    artifact: config.Artifact,
    margins: config.Margins | None = None,
    min_z_m: float = 0.05,
) -> config.Box:
    """Expand an artifact 3-D camera-frame box by user margins (camera -Y is up, +Y is down)."""
    m = margins if margins is not None else artifact.margins
    centre = np.asarray(artifact.centre, dtype=float)
    half = np.asarray(artifact.size, dtype=float) / 2.0
    lo = centre - half
    hi = centre + half

    box_lo = np.array(
        [lo[0] - m.left_right_m, lo[1] - m.top_m, max(float(min_z_m), lo[2] - m.front_back_m)],
        dtype=float,
    )
    box_hi = np.array(
        [hi[0] + m.left_right_m, hi[1] + m.bottom_m, hi[2] + m.front_back_m],
        dtype=float,
    )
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


@dataclass(frozen=True)
class ArtifactReference:
    """Appearance and 3-D reference captured during Setup for dynamic RGB-D tracking."""

    template_bgr: np.ndarray
    fg_mask_crop: np.ndarray
    hist_hsv: np.ndarray
    orb_kp_xy: np.ndarray
    orb_des: np.ndarray
    artifact_size_m: tuple[float, float, float]
    init_front_depth_m: float
    init_bbox_px: tuple[int, int, int, int]


def build_artifact_reference(
    color_bgr: np.ndarray,
    extraction: ArtifactExtraction,
    artifact_override: config.Artifact | None = None,
) -> ArtifactReference:
    """Build an ArtifactReference (template, masked HSV histogram, ORB features, 3-D size) from extraction."""
    mask = np.asarray(extraction.fg_mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ArtifactExtractionError("cannot build ArtifactReference from an empty foreground mask")
    u0, u1 = int(xs.min()), int(xs.max()) + 1
    v0, v1 = int(ys.min()), int(ys.max()) + 1
    tw, th = u1 - u0, v1 - v0

    template_bgr = np.ascontiguousarray(color_bgr[v0:v1, u0:u1], dtype=np.uint8).copy()
    fg_mask_crop = np.ascontiguousarray(mask[v0:v1, u0:u1], dtype=bool).copy()
    mask_u8 = fg_mask_crop.astype(np.uint8) * 255

    hsv = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask_u8, [16, 16], [0, 180, 0, 256]).astype(np.float32)
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)

    gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=500, fastThreshold=10, edgeThreshold=10)
    kps, des = orb.detectAndCompute(gray, mask_u8)
    if kps and des is not None and len(des) > 0:
        cx, cy = tw / 2.0, th / 2.0
        orb_kp_xy = np.array([(kp.pt[0] - cx, kp.pt[1] - cy) for kp in kps], dtype=np.float32)
        orb_des = np.ascontiguousarray(des, dtype=np.uint8)
    else:
        orb_kp_xy = np.zeros((0, 2), dtype=np.float32)
        orb_des = np.zeros((0, 32), dtype=np.uint8)

    art = artifact_override if artifact_override is not None else extraction.artifact
    size_m = tuple(float(v) for v in art.size)
    return ArtifactReference(
        template_bgr=template_bgr,
        fg_mask_crop=fg_mask_crop,
        hist_hsv=hist,
        orb_kp_xy=orb_kp_xy,
        orb_des=orb_des,
        artifact_size_m=(size_m[0], size_m[1], size_m[2]),
        init_front_depth_m=float(extraction.front_depth_m),
        init_bbox_px=(u0, v0, tw, th),
    )


def save_artifact_reference(ref: ArtifactReference, path: str | Path) -> None:
    """Persist an ArtifactReference as a compressed NumPy archive."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        template_bgr=ref.template_bgr,
        fg_mask_crop=ref.fg_mask_crop.astype(np.uint8),
        hist_hsv=ref.hist_hsv,
        orb_kp_xy=ref.orb_kp_xy,
        orb_des=ref.orb_des,
        artifact_size_m=np.asarray(ref.artifact_size_m, dtype=np.float64),
        init_front_depth_m=np.float64(ref.init_front_depth_m),
        init_bbox_px=np.asarray(ref.init_bbox_px, dtype=np.int32),
    )


def load_artifact_reference(path: str | Path) -> ArtifactReference:
    """Load an ArtifactReference previously saved with save_artifact_reference."""
    with np.load(Path(path)) as data:
        size_arr = np.asarray(data["artifact_size_m"], dtype=np.float64)
        bbox_arr = np.asarray(data["init_bbox_px"], dtype=np.int32)
        return ArtifactReference(
            template_bgr=np.asarray(data["template_bgr"], dtype=np.uint8),
            fg_mask_crop=np.asarray(data["fg_mask_crop"], dtype=bool),
            hist_hsv=np.asarray(data["hist_hsv"], dtype=np.float32),
            orb_kp_xy=np.asarray(data["orb_kp_xy"], dtype=np.float32),
            orb_des=np.asarray(data["orb_des"], dtype=np.uint8),
            artifact_size_m=(float(size_arr[0]), float(size_arr[1]), float(size_arr[2])),
            init_front_depth_m=float(data["init_front_depth_m"]),
            init_bbox_px=(int(bbox_arr[0]), int(bbox_arr[1]), int(bbox_arr[2]), int(bbox_arr[3])),
        )
