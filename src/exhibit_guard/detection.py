"""Foreground mask, blob detection, tracking and Guard pipeline."""

import io
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from exhibit_guard import enrollment, geometry
from exhibit_guard.alarm import AlarmMachine, AlarmState
from exhibit_guard.config import Config, atomic_write_bytes, sha256_file
from exhibit_guard.sources import Frame
from exhibit_guard.state import SystemState, SystemStateTracker


def clean_depth(
    depth_m: np.ndarray,
    median_ksize: int = 3,
    min_range_m: float = 0.0,
    max_range_m: float = math.inf,
) -> np.ndarray:
    """Convert invalid/out-of-range depth to NaN and apply an unbiased hole-preserving median filter."""
    depth = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.0) & (depth >= min_range_m) & (depth <= max_range_m)
    if median_ksize >= 3:
        filled = np.where(valid, depth, 0.0)
        blurred = cv2.medianBlur(filled, median_ksize).astype(np.float64)
        # Recompute true valid-only median for pixels touching holes so zero-fill cannot bias depth downward.
        invalid_u8 = (~valid).astype(np.uint8)
        kernel = np.ones((median_ksize, median_ksize), dtype=np.uint8)
        needs_fix = valid & (cv2.dilate(invalid_u8, kernel) > 0)
        if np.any(needs_fix):
            pad = median_ksize // 2
            depth_nan = np.where(valid, depth, np.nan)
            padded = np.pad(depth_nan, pad, mode="constant", constant_values=np.nan)
            ys, xs = np.nonzero(needs_fix)
            windows = np.stack(
                [
                    padded[ys + dy, xs + dx]
                    for dy in range(median_ksize)
                    for dx in range(median_ksize)
                ],
                axis=1,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                blurred[ys, xs] = np.nanmedian(windows, axis=1)
        out = np.where(valid & (blurred > 0.0), blurred, np.nan)
        return out.astype(np.float64)
    return np.where(valid, depth, np.nan).astype(np.float64)


class BackgroundModel:
    """Per-pixel median and standard deviation depth model over N static frames."""

    def __init__(self, target_frames: int = 30, min_valid: int = 3):
        if target_frames < 1:
            raise ValueError("target_frames must be at least 1")
        self.target_frames = int(target_frames)
        self.min_valid = int(min_valid)
        self._samples: list[np.ndarray] = []
        self.median: np.ndarray | None = None
        self.std: np.ndarray | None = None

    @property
    def is_ready(self) -> bool:
        return self.median is not None and self.std is not None

    @property
    def progress(self) -> float:
        if self.is_ready:
            return 1.0
        return min(1.0, len(self._samples) / self.target_frames)

    def reset(self) -> None:
        self._samples.clear()
        self.median = None
        self.std = None

    def add_frame(self, cleaned_depth_m: np.ndarray) -> bool:
        """Add one cleaned depth frame; returns True once the model becomes ready."""
        if self.is_ready:
            return True
        self._samples.append(np.asarray(cleaned_depth_m, dtype=np.float32))
        if len(self._samples) >= self.target_frames:
            self.finalize()
        return self.is_ready

    def finalize(self) -> None:
        if not self._samples:
            raise ValueError("cannot finalize BackgroundModel with zero frames")
        stack = np.stack(self._samples, axis=0)
        valid_counts = np.sum(np.isfinite(stack), axis=0)
        enough = valid_counts >= min(self.min_valid, len(self._samples))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(stack, axis=0)
            std = np.nanstd(stack, axis=0)
        self.median = np.where(enough, med, np.nan).astype(np.float64)
        self.std = np.where(enough, std, np.nan).astype(np.float64)
        self._samples.clear()

    def save(self, path: str | Path) -> None:
        if not self.is_ready:
            raise ValueError("cannot save an unready BackgroundModel")
        target = Path(path)
        buf = io.BytesIO()
        np.savez_compressed(buf, median=self.median, std=self.std, target_frames=self.target_frames)
        atomic_write_bytes(target, buf.getvalue())
        digest = sha256_file(target)
        atomic_write_bytes(target.with_name(f"{target.name}.sha256"), f"{digest}  {target.name}\n".encode())

    @classmethod
    def load(cls, path: str | Path) -> "BackgroundModel":
        data = np.load(Path(path))
        model = cls(target_frames=int(data["target_frames"]))
        model.median = np.asarray(data["median"], dtype=np.float64)
        model.std = np.asarray(data["std"], dtype=np.float64)
        return model


@dataclass(frozen=True)
class Blob:
    centroid_px: tuple[float, float]
    area_cm2: float
    nearest_world: tuple[float, float, float]
    min_depth_m: float
    bbox_px: tuple[int, int, int, int]


@dataclass(frozen=True)
class Track:
    track_id: int
    centroid_px: tuple[float, float]
    velocity_px: tuple[float, float]
    age: int
    blob: Blob


class CentroidTracker:
    """Nearest-centroid tracker with constant-velocity prediction for crossing blobs."""

    def __init__(self, max_distance_px: float = 80.0):
        self.max_distance_px = float(max_distance_px)
        self._next_id = 1
        self._tracks: list[Track] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(self, blobs: list[Blob]) -> list[Track]:
        if not blobs:
            self._tracks = []
            return []
        if not self._tracks:
            self._tracks = [
                Track(
                    track_id=self._alloc_id(),
                    centroid_px=b.centroid_px,
                    velocity_px=(0.0, 0.0),
                    age=1,
                    blob=b,
                )
                for b in blobs
            ]
            return list(self._tracks)

        preds = np.array(
            [[t.centroid_px[0] + t.velocity_px[0], t.centroid_px[1] + t.velocity_px[1]] for t in self._tracks],
            dtype=float,
        )
        dets = np.array([b.centroid_px for b in blobs], dtype=float)
        dists = np.linalg.norm(preds[:, None, :] - dets[None, :, :], axis=-1)

        pairs = sorted(
            ((dists[i, j], i, j) for i in range(len(self._tracks)) for j in range(len(blobs))),
            key=lambda item: item[0],
        )
        used_tracks: set[int] = set()
        used_blobs: set[int] = set()
        updated: list[Track] = []

        for dist, ti, bi in pairs:
            if dist > self.max_distance_px or ti in used_tracks or bi in used_blobs:
                continue
            used_tracks.add(ti)
            used_blobs.add(bi)
            prev = self._tracks[ti]
            blob = blobs[bi]
            vx = blob.centroid_px[0] - prev.centroid_px[0]
            vy = blob.centroid_px[1] - prev.centroid_px[1]
            updated.append(
                Track(
                    track_id=prev.track_id,
                    centroid_px=blob.centroid_px,
                    velocity_px=(vx, vy),
                    age=prev.age + 1,
                    blob=blob,
                )
            )

        for bi, blob in enumerate(blobs):
            if bi not in used_blobs:
                updated.append(
                    Track(
                        track_id=self._alloc_id(),
                        centroid_px=blob.centroid_px,
                        velocity_px=(0.0, 0.0),
                        age=1,
                        blob=blob,
                    )
                )

        self._tracks = updated
        return list(self._tracks)

    def _alloc_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid


def foreground_mask(
    points_world: np.ndarray,
    depth_m: np.ndarray,
    bg_model: BackgroundModel,
    box: geometry.Box,
    k: float,
    floor_m: float,
) -> np.ndarray:
    """True for pixels inside box and nearer than the background by max(k * std, floor_m)."""
    if not bg_model.is_ready:
        return np.zeros(depth_m.shape, dtype=bool)
    inside = box.contains(points_world)
    threshold = np.maximum(k * bg_model.std, floor_m)
    valid = np.isfinite(depth_m) & np.isfinite(bg_model.median) & np.isfinite(threshold)
    nearer = np.zeros(depth_m.shape, dtype=bool)
    nearer[valid] = depth_m[valid] < (bg_model.median[valid] - threshold[valid])
    return inside & nearer


def extract_blobs(
    fg_mask: np.ndarray,
    depth_m: np.ndarray,
    points_world: np.ndarray,
    K: np.ndarray,
    min_area_cm2: float,
    open_ksize: int = 3,
) -> tuple[list[Blob], np.ndarray]:
    """Apply morphological opening, find connected components, and filter by metric area (cm^2)."""
    mask_u8 = fg_mask.astype(np.uint8) * 255
    if open_ksize >= 3:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return [], mask_u8 > 0

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    pixel_area_cm2 = (depth_m * depth_m) * (1e4 / (fx * fy))
    blobs: list[Blob] = []

    for label in range(1, num_labels):
        x, y, w, h, _ = (int(v) for v in stats[label])
        roi_labels = labels[y : y + h, x : x + w]
        comp_mask = roi_labels == label
        roi_depth = depth_m[y : y + h, x : x + w]
        roi_area = pixel_area_cm2[y : y + h, x : x + w]
        valid = comp_mask & np.isfinite(roi_depth)
        if not np.any(valid):
            continue
        area_cm2 = float(np.sum(roi_area[valid]))
        if area_cm2 < min_area_cm2:
            continue
        valid_depths = roi_depth[valid]
        min_idx = int(np.argmin(valid_depths))
        min_depth = float(valid_depths[min_idx])
        nearest_world = tuple(float(v) for v in points_world[y : y + h, x : x + w][valid][min_idx])
        blobs.append(
            Blob(
                centroid_px=(float(centroids[label, 0]), float(centroids[label, 1])),
                area_cm2=area_cm2,
                nearest_world=nearest_world,
                min_depth_m=min_depth,
                bbox_px=(x, y, w, h),
            )
        )

    return blobs, mask_u8 > 0


def is_view_blocked(
    depth_m: np.ndarray,
    bg_model: BackgroundModel,
    box: geometry.Box,
    T_world_cam: np.ndarray,
    K: np.ndarray,
    k: float,
    floor_m: float,
    blocked_fraction: float = 0.5,
    min_bg_coverage: float = 0.5,
) -> bool:
    """True when the box is unobservable, BG coverage is insufficient, or too much of the ROI is occluded."""
    if not bg_model.is_ready:
        return False
    corners = box.corners()
    cam_corners = geometry.apply_transform(geometry.invert_transform(T_world_cam), corners)
    if np.any(cam_corners[:, 2] <= 0):
        # Fail closed when any box corner is behind the camera (unobservable).
        return True
    pixels = geometry.project_points(corners, T_world_cam, K)
    hull = cv2.convexHull(np.rint(pixels).astype(np.int32))
    h, w = depth_m.shape
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(roi_mask, hull, 1)
    in_roi = roi_mask > 0
    total = int(np.sum(in_roi))
    if total == 0:
        # Fail closed when the protected box lies outside the field of view.
        return True

    roi_depth = depth_m[in_roi]
    roi_bg = bg_model.median[in_roi]
    roi_std = bg_model.std[in_roi]
    bg_valid = np.isfinite(roi_bg) & np.isfinite(roi_std)
    if float(np.sum(bg_valid)) / total < min_bg_coverage:
        return True
    unknown = ~np.isfinite(roi_depth)
    min_box_cam_z = float(np.min(cam_corners[:, 2]))
    threshold = np.maximum(k * roi_std, floor_m)
    occluded = np.isfinite(roi_depth) & (roi_depth < min_box_cam_z - 0.05) & (
        ~np.isfinite(roi_bg) | (roi_depth < roi_bg - threshold)
    )
    return float(np.sum(unknown | occluded)) / total >= blocked_fraction


@dataclass(frozen=True)
class GuardResult:
    state: AlarmState
    triggered: bool
    ended: bool
    blobs: list[Blob]
    tracks: list[Track]
    view_blocked: bool
    bg_ready: bool
    bg_progress: float
    fg_mask: np.ndarray
    event_start_s: float | None
    event_end_s: float | None
    system_state: SystemState = SystemState.STARTING
    exhibit_missing: bool = False


def monitored_box(cfg: Config) -> geometry.Box:
    """Return the trimmed monitored volume (bottom face raised by box_margin_m)."""
    margin = cfg.detection.box_margin_m
    cx, cy, cz = cfg.box.centre
    sx, sy, sz = cfg.box.size
    trimmed_sz = max(0.01, sz - margin)
    return geometry.Box(centre=(cx, cy, cz + margin / 2.0), size=(sx, sy, trimmed_sz), yaw=cfg.box.yaw)


class Guard:
    """End-to-end 3-D depth guard pipeline (T2.1-T2.9), free of UI code."""

    def __init__(
        self,
        cfg: Config,
        bg_model: BackgroundModel | None = None,
        learn_frames: int = 30,
        median_ksize: int = 3,
        open_ksize: int = 3,
        blocked_fraction: float = 0.5,
        recovery_frames: int = 5,
        min_range_m: float = 0.3,
        max_range_m: float = 5.0,
        min_bg_coverage: float = 0.5,
        max_frame_gap_s: float | None = None,
        exhibit_profile: enrollment.ExhibitProfile | None = None,
        missing_frames_threshold: int = 5,
    ):
        self.cfg = cfg
        self.bg_model = bg_model if bg_model is not None else BackgroundModel(target_frames=learn_frames)
        self.median_ksize = median_ksize
        self.open_ksize = open_ksize
        self.blocked_fraction = blocked_fraction
        # Starting D435 bounds per next_phase_plan.md P1.4 (replace with measured values in P2.3).
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.min_bg_coverage = float(min_bg_coverage)
        self.max_frame_gap_s = max_frame_gap_s
        self.exhibit_profile = exhibit_profile
        self.missing_frames_threshold = max(1, int(missing_frames_threshold))
        self._missing_streak = 0
        self._last_timestamp_s: float | None = None
        self.tracker = CentroidTracker()
        self.alarm = AlarmMachine(cfg.detection.dwell_ms, cfg.detection.cooldown_s)
        self.system_state = SystemStateTracker(recovery_frames=recovery_frames)
        self._update_geometry(cfg)

    def _update_geometry(self, cfg: Config) -> None:
        self.K = cfg.intrinsics.matrix()
        self.T_world_cam = cfg.world.matrix()
        self.box = monitored_box(cfg)

    def update_config(self, cfg: Config) -> None:
        self.cfg = cfg
        self.alarm = AlarmMachine(cfg.detection.dwell_ms, cfg.detection.cooldown_s)
        self._update_geometry(cfg)

    def reset_background(self) -> None:
        self.bg_model.reset()
        self.tracker.reset()
        self.alarm.reset()
        self._missing_streak = 0
        self._last_timestamp_s = None
        self.system_state.reset(SystemState.STARTING, "background reset")

    def process(self, frame: Frame) -> GuardResult:
        ts = float(frame.timestamp)
        empty_mask = np.zeros(frame.depth_m.shape, dtype=bool)
        if not math.isfinite(ts) or (self._last_timestamp_s is not None and ts < self._last_timestamp_s):
            self.alarm.set_fault()
            sys_state = self.system_state.update(
                bg_ready=self.bg_model.is_ready,
                alarm_state=self.alarm.state,
                view_blocked=False,
                fault_active=True,
                reason="non-finite or non-monotonic timestamp",
            )
            return GuardResult(
                state=self.alarm.state,
                triggered=False,
                ended=False,
                blobs=[],
                tracks=[],
                view_blocked=True,
                bg_ready=self.bg_model.is_ready,
                bg_progress=self.bg_model.progress,
                fg_mask=empty_mask,
                event_start_s=None,
                event_end_s=None,
                system_state=sys_state,
            )
        stale_gap = (
            self.max_frame_gap_s is not None
            and self._last_timestamp_s is not None
            and (ts - self._last_timestamp_s) > self.max_frame_gap_s
        )
        self._last_timestamp_s = ts
        if stale_gap:
            sys_state = self.system_state.update(
                bg_ready=self.bg_model.is_ready,
                alarm_state=self.alarm.state,
                view_blocked=True,
                reason="stale frame gap",
            )
            return GuardResult(
                state=self.alarm.state,
                triggered=False,
                ended=False,
                blobs=[],
                tracks=[],
                view_blocked=True,
                bg_ready=self.bg_model.is_ready,
                bg_progress=self.bg_model.progress,
                fg_mask=empty_mask,
                event_start_s=None,
                event_end_s=None,
                system_state=sys_state,
            )

        cleaned = clean_depth(
            frame.depth_m,
            median_ksize=self.median_ksize,
            min_range_m=self.min_range_m,
            max_range_m=self.max_range_m,
        )
        if not self.bg_model.is_ready:
            self.bg_model.add_frame(cleaned)
            sys_state = self.system_state.update(
                bg_ready=False,
                alarm_state=self.alarm.state,
                view_blocked=False,
                reason="learning background",
            )
            return GuardResult(
                state=self.alarm.state,
                triggered=False,
                ended=False,
                blobs=[],
                tracks=[],
                view_blocked=False,
                bg_ready=self.bg_model.is_ready,
                bg_progress=self.bg_model.progress,
                fg_mask=empty_mask,
                event_start_s=None,
                event_end_s=None,
                system_state=sys_state,
            )

        # Check 2-D depth difference first so we only deproject and box-test nearer pixels.
        threshold = np.maximum(self.cfg.detection.background_k * self.bg_model.std, self.cfg.detection.depth_floor_m)
        bg_finite = np.isfinite(self.bg_model.median) & np.isfinite(threshold)
        valid = np.isfinite(cleaned) & bg_finite
        nearer = np.zeros(cleaned.shape, dtype=bool)
        nearer[valid] = cleaned[valid] < (self.bg_model.median[valid] - threshold[valid])
        # Conservative rule: valid depth over NaN BG pixels at/nearer than the back of the box is tested against the 3-D box.
        cam_corners = geometry.apply_transform(geometry.invert_transform(self.T_world_cam), self.box.corners())
        max_box_cam_z = float(np.max(cam_corners[:, 2]))
        nan_bg_near = np.isfinite(cleaned) & ~bg_finite & (cleaned <= max_box_cam_z)
        nearer |= nan_bg_near

        ys, xs = np.nonzero(nearer)
        if ys.size == 0:
            blobs: list[Blob] = []
            fg_clean = nearer
        else:
            pixels = np.column_stack((xs, ys))
            pts_cam = geometry.deproject_points(pixels, cleaned[ys, xs], self.K)
            pts_world = geometry.apply_transform(self.T_world_cam, pts_cam)
            inside = self.box.contains(pts_world)
            raw_fg = np.zeros(cleaned.shape, dtype=bool)
            in_ys, in_xs = ys[inside], xs[inside]
            raw_fg[in_ys, in_xs] = True
            if in_ys.size == 0:
                blobs, fg_clean = [], raw_fg
            else:
                points_world_full = np.full(cleaned.shape + (3,), np.nan, dtype=np.float64)
                points_world_full[in_ys, in_xs] = pts_world[inside]
                blobs, fg_clean = extract_blobs(
                    raw_fg,
                    cleaned,
                    points_world_full,
                    self.K,
                    self.cfg.detection.min_blob_area_cm2,
                    open_ksize=self.open_ksize,
                )

        tracks = self.tracker.update(blobs)
        blocked = is_view_blocked(
            cleaned,
            self.bg_model,
            self.box,
            self.T_world_cam,
            self.K,
            self.cfg.detection.background_k,
            self.cfg.detection.depth_floor_m,
            blocked_fraction=self.blocked_fraction,
            min_bg_coverage=self.min_bg_coverage,
        )
        exhibit_missing = False
        if self.exhibit_profile is not None and not blocked:
            present, _ = enrollment.check_exhibit_present(frame.color, cleaned, self.exhibit_profile)
            if present:
                self._missing_streak = 0
            else:
                self._missing_streak += 1
                exhibit_missing = self._missing_streak >= self.missing_frames_threshold

        step = self.alarm.update(has_intrusion=(len(blobs) > 0 or exhibit_missing), timestamp_s=ts)
        sys_state = self.system_state.update(
            bg_ready=True,
            alarm_state=step.state,
            view_blocked=blocked,
        )

        return GuardResult(
            state=step.state,
            triggered=step.triggered,
            ended=step.ended,
            blobs=blobs,
            tracks=tracks,
            view_blocked=blocked,
            bg_ready=True,
            bg_progress=1.0,
            fg_mask=fg_clean,
            event_start_s=step.event_start_s,
            event_end_s=step.event_end_s,
            system_state=sys_state,
            exhibit_missing=exhibit_missing,
        )
