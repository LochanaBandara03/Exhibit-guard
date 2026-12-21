"""Depth-based exhibit segmentation, padded 3-D box fitting, and ExhibitProfile fingerprint (E1)."""

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from exhibit_guard import config, geometry
from exhibit_guard.config import atomic_write_bytes, sha256_file

# Starting defaults; tune against real exhibit geometry on the D435 in lab testing.
DEFAULT_DEPTH_BAND_M = 0.20
DEFAULT_BOX_PADDING_M = 0.05
DEFAULT_MIN_POINTS = 20
DEFAULT_PRESENCE_DEPTH_TOL_M = 0.05
DEFAULT_MIN_PRESENCE_RATIO = 0.35


@dataclass(frozen=True)
class ExhibitProfile:
    """Saved depth + RGB appearance fingerprint for a specific enrolled exhibit."""

    mask: np.ndarray            # bool (H, W) enrolled object mask
    ref_depth_m: np.ndarray     # float64 (H, W), NaN outside mask
    color_hist: np.ndarray      # normalized 3-channel HSV histogram inside mask
    bbox_world_min: tuple[float, float, float]
    bbox_world_max: tuple[float, float, float]
    box_centre: tuple[float, float, float]
    box_size: tuple[float, float, float]

    def save(self, path: str | Path) -> None:
        target = Path(path)
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            mask=self.mask.astype(np.uint8),
            ref_depth_m=self.ref_depth_m.astype(np.float64),
            color_hist=self.color_hist.astype(np.float32),
            bbox_world_min=np.asarray(self.bbox_world_min, dtype=np.float64),
            bbox_world_max=np.asarray(self.bbox_world_max, dtype=np.float64),
            box_centre=np.asarray(self.box_centre, dtype=np.float64),
            box_size=np.asarray(self.box_size, dtype=np.float64),
        )
        atomic_write_bytes(target, buf.getvalue())
        digest = sha256_file(target)
        atomic_write_bytes(target.with_name(f"{target.name}.sha256"), f"{digest}  {target.name}\n".encode())

    @classmethod
    def load(cls, path: str | Path) -> "ExhibitProfile":
        data = np.load(Path(path))
        return cls(
            mask=np.asarray(data["mask"], dtype=bool),
            ref_depth_m=np.asarray(data["ref_depth_m"], dtype=np.float64),
            color_hist=np.asarray(data["color_hist"], dtype=np.float32),
            bbox_world_min=tuple(float(v) for v in data["bbox_world_min"]),
            bbox_world_max=tuple(float(v) for v in data["bbox_world_max"]),
            box_centre=tuple(float(v) for v in data["box_centre"]),
            box_size=tuple(float(v) for v in data["box_size"]),
        )


def _largest_component_containing(mask: np.ndarray, seed_xy: tuple[int, int] | None = None) -> np.ndarray:
    mask_u8 = mask.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num <= 1:
        return np.zeros(mask.shape, dtype=bool)
    if seed_xy is not None:
        x, y = seed_xy
        lbl = int(labels[y, x])
        if lbl > 0:
            return labels == lbl
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    return labels == best


def segment_by_point(
    depth_m: np.ndarray,
    point_xy: tuple[int, int],
    *,
    depth_band_m: float = DEFAULT_DEPTH_BAND_M,
) -> np.ndarray:
    """Segment the connected object around a clicked pixel using a depth band."""
    depth = np.asarray(depth_m, dtype=np.float64)
    h, w = depth.shape
    x, y = int(round(point_xy[0])), int(round(point_xy[1]))
    if not (0 <= x < w and 0 <= y < h):
        return np.zeros((h, w), dtype=bool)
    patch = depth[max(0, y - 2) : min(h, y + 3), max(0, x - 2) : min(w, x + 3)]
    valid_patch = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid_patch.size == 0:
        return np.zeros((h, w), dtype=bool)
    ref_z = float(np.median(valid_patch))
    in_band = np.isfinite(depth) & (depth > 0.0) & (np.abs(depth - ref_z) <= depth_band_m)
    return _largest_component_containing(in_band, seed_xy=(x, y))


def segment_by_rect(
    depth_m: np.ndarray,
    rect_xywh: tuple[int, int, int, int],
    *,
    depth_band_m: float = DEFAULT_DEPTH_BAND_M,
) -> np.ndarray:
    """Segment the foreground exhibit inside a dragged rectangle (x, y, w, h)."""
    depth = np.asarray(depth_m, dtype=np.float64)
    h, w = depth.shape
    x, y, rw, rh = (int(round(v)) for v in rect_xywh)
    if rw < 0:
        x, rw = x + rw, -rw
    if rh < 0:
        y, rh = y + rh, -rh
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + rw), min(h, y + rh)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((h, w), dtype=bool)

    roi = depth[y0:y1, x0:x1]
    valid = roi[np.isfinite(roi) & (roi > 0.0)]
    if valid.size == 0:
        return np.zeros((h, w), dtype=bool)
    # Near-foreground percentile separates the exhibit from the rear wall inside the rectangle.
    front_z = float(np.percentile(valid, 25))
    local_mask = np.isfinite(roi) & (roi > 0.0) & (roi <= front_z + depth_band_m)
    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[y0:y1, x0:x1] = local_mask
    return _largest_component_containing(full_mask)


def compute_color_histogram(color_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Normalized 2-D Hue-Saturation histogram for pixels inside mask."""
    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
    mask_u8 = mask.astype(np.uint8) * 255
    hist = cv2.calcHist([hsv], [0, 1], mask_u8, [18, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return hist.astype(np.float32)


def fit_padded_box(
    depth_m: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    *,
    padding_m: float = DEFAULT_BOX_PADDING_M,
    min_points: int = DEFAULT_MIN_POINTS,
) -> tuple[config.Box, tuple[float, float, float], tuple[float, float, float]]:
    """Fit a world-frame axis-aligned Box around valid masked 3-D points with padding."""
    valid = mask & np.isfinite(depth_m) & (depth_m > 0.0)
    ys, xs = np.nonzero(valid)
    if ys.size < min_points:
        raise ValueError(f"need at least {min_points} valid depth points inside selection, got {ys.size}")
    pixels = np.column_stack((xs, ys))
    pts_cam = geometry.deproject_points(pixels, depth_m[ys, xs], K)
    pts_world = geometry.apply_transform(T_world_cam, pts_cam)

    # Use robust 2nd-98th percentiles to ignore isolated silhouette edge outliers.
    p_min = np.percentile(pts_world, 2, axis=0)
    p_max = np.percentile(pts_world, 98, axis=0)
    raw_min = tuple(float(v) for v in p_min)
    raw_max = tuple(float(v) for v in p_max)

    pad = float(max(0.0, padding_m))
    centre = tuple(float(v) for v in (p_min + p_max) / 2.0)
    size = tuple(
        float(np.clip((p_max[i] - p_min[i]) + 2.0 * pad, config.MIN_BOX_SIZE_M, config.MAX_BOX_SIZE_M))
        for i in range(3)
    )
    return config.Box(centre=centre, size=size, yaw=0.0), raw_min, raw_max


def build_exhibit_profile(
    color_bgr: np.ndarray,
    depth_m: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    *,
    padding_m: float = DEFAULT_BOX_PADDING_M,
) -> ExhibitProfile:
    """Create a complete ExhibitProfile (mask, depth ref, HSV histogram, padded 3-D box)."""
    box, raw_min, raw_max = fit_padded_box(depth_m, mask, K, T_world_cam, padding_m=padding_m)
    ref_depth = np.where(mask & np.isfinite(depth_m) & (depth_m > 0.0), depth_m, np.nan).astype(np.float64)
    hist = compute_color_histogram(color_bgr, mask)
    return ExhibitProfile(
        mask=mask.astype(bool),
        ref_depth_m=ref_depth,
        color_hist=hist,
        bbox_world_min=raw_min,
        bbox_world_max=raw_max,
        box_centre=box.centre,
        box_size=box.size,
    )


def check_exhibit_present(
    color_bgr: np.ndarray,
    depth_m: np.ndarray,
    profile: ExhibitProfile,
    *,
    depth_tol_m: float = DEFAULT_PRESENCE_DEPTH_TOL_M,
    min_presence_ratio: float = DEFAULT_MIN_PRESENCE_RATIO,
) -> tuple[bool, float]:
    """Return (is_present, match_score) comparing current depth against the enrolled profile."""
    ref_valid = profile.mask & np.isfinite(profile.ref_depth_m)
    total = int(np.sum(ref_valid))
    if total == 0:
        return True, 1.0
    curr = np.asarray(depth_m, dtype=np.float64)
    depth_match = np.isfinite(curr) & (np.abs(curr - profile.ref_depth_m) <= depth_tol_m)
    score = float(np.sum(ref_valid & depth_match)) / total
    return score >= min_presence_ratio, score
