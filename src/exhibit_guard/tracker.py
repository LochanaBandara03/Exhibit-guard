"""Hybrid RGB-D artifact tracker with occlusion hold and home-zone geofence check.

Uses the camera frame convention in geometry.py (X right, Y down, Z depth forward).
"""

from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from exhibit_guard import artifact, config, geometry


class TrackStatus(str, Enum):
    TRACKING = "TRACKING"
    OCCLUDED = "OCCLUDED"
    LOST = "LOST"


@dataclass(frozen=True)
class TrackedState:
    status: TrackStatus
    confidence: float
    artifact: config.Artifact
    safety_box: config.Box
    bbox_px: tuple[int, int, int, int]
    in_home_zone: bool
    lost_duration_s: float
    unconfirmed_after_loss: bool = False


class ArtifactTracker:
    """Tracks the registered artifact in 3-D using ORB + template/HSV fallback + depth lock."""

    def __init__(self, ref: artifact.ArtifactReference, cfg: config.Config):
        self.ref = ref
        self.cfg = cfg
        self.K = cfg.intrinsics.matrix()
        self.T_world_cam = cfg.world.matrix()

        hm = float(cfg.tracking.home_margin_m)
        bx, by, bz = cfg.box.size
        self.home_box = geometry.Box(
            centre=cfg.box.centre,
            size=(bx + 2.0 * hm, by + 2.0 * hm, bz + 2.0 * hm),
            yaw=cfg.box.yaw,
        )

        self._current_artifact = cfg.artifact
        self._current_bbox = tuple(int(v) for v in ref.init_bbox_px)
        self._last_z_front = float(ref.init_front_depth_m)
        self._lost_since: float | None = None
        self._last_status = TrackStatus.TRACKING
        self._was_lost = False
        self._unconfirmed_after_loss = False
        self._frame_idx = 0

        self._orb = cv2.ORB_create(nfeatures=500, fastThreshold=10, edgeThreshold=10)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def _match_orb(self, gray_crop: np.ndarray, ox: int, oy: int) -> tuple[float, float, float] | None:
        if len(self.ref.orb_des) < 8:
            return None
        kps, des = self._orb.detectAndCompute(gray_crop, None)
        if not kps or des is None or len(des) < 2:
            return None
        matches = self._bf.knnMatch(self.ref.orb_des, des, k=2)
        good = []
        for pair in matches:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])
        if len(good) < 6:
            return None

        centres = np.array(
            [
                (
                    kps[m.trainIdx].pt[0] - float(self.ref.orb_kp_xy[m.queryIdx, 0]),
                    kps[m.trainIdx].pt[1] - float(self.ref.orb_kp_xy[m.queryIdx, 1]),
                )
                for m in good
            ],
            dtype=np.float32,
        )
        med = np.median(centres, axis=0)
        dists = np.linalg.norm(centres - med, axis=1)
        inliers = centres[dists <= 12.0]
        if len(inliers) < 6:
            return None
        refined = np.median(inliers, axis=0)
        conf = min(1.0, len(inliers) / max(12.0, 0.35 * len(self.ref.orb_des)))
        return float(ox + refined[0]), float(oy + refined[1]), float(conf)

    def _template_match_at(self, bgr_crop: np.ndarray, templ: np.ndarray, mask_u8: np.ndarray, cx: float, cy: float) -> float:
        th, tw = templ.shape[:2]
        x0 = int(round(cx - tw / 2.0))
        y0 = int(round(cy - th / 2.0))
        ch, cw = bgr_crop.shape[:2]
        if x0 < 0 or y0 < 0 or x0 + tw > cw or y0 + th > ch:
            return 0.0
        patch = bgr_crop[y0 : y0 + th, x0 : x0 + tw]
        diff = np.abs(patch.astype(np.float32) - templ.astype(np.float32))
        fg = mask_u8 > 0
        if not np.any(fg):
            return 0.0
        mad = float(diff[fg].mean()) / 255.0
        return max(0.0, 1.0 - mad * 2.5)

    def _match_template_and_hist(self, bgr_crop: np.ndarray, ox: int, oy: int) -> tuple[float, float, float] | None:
        scale = float(np.clip(self.ref.init_front_depth_m / max(0.15, self._last_z_front), 0.5, 2.0))
        rh, rw = self.ref.template_bgr.shape[:2]
        tw = max(1, int(round(rw * scale)))
        th = max(1, int(round(rh * scale)))
        ch, cw = bgr_crop.shape[:2]
        if tw < 8 or th < 8 or tw > cw or th > ch:
            return None
        mask_src = self.ref.fg_mask_crop.astype(np.uint8) * 255
        if tw != rw or th != rh:
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            templ = cv2.resize(self.ref.template_bgr, (tw, th), interpolation=interp)
            mask_u8 = cv2.resize(mask_src, (tw, th), interpolation=cv2.INTER_NEAREST)
        else:
            templ = self.ref.template_bgr
            mask_u8 = mask_src

        fg_pixels = templ[mask_u8 > 0]
        if fg_pixels.size < 16:
            return None

        # Use 3-channel mask with SQDIFF_NORMED; handles both textured and solid-colour objects cleanly.
        mask_3ch = cv2.merge([mask_u8, mask_u8, mask_u8])
        res = cv2.matchTemplate(bgr_crop, templ, cv2.TM_SQDIFF_NORMED, mask=mask_3ch)
        res = np.where(np.isfinite(res), res, 1.0)
        min_val, _, min_loc, _ = cv2.minMaxLoc(res)
        match_score = float(np.clip(1.0 - min_val, 0.0, 1.0))
        loc = min_loc

        px, py = int(loc[0]), int(loc[1])
        cand = bgr_crop[py : py + th, px : px + tw]
        hsv = cv2.cvtColor(cand, cv2.COLOR_BGR2HSV)
        cand_hist = cv2.calcHist([hsv], [0, 1], mask_u8, [16, 16], [0, 180, 0, 256]).astype(np.float32)
        cv2.normalize(cand_hist, cand_hist, alpha=1.0, norm_type=cv2.NORM_L1)
        bhatt = float(cv2.compareHist(self.ref.hist_hsv, cand_hist, cv2.HISTCMP_BHATTACHARYYA))
        hist_sim = float(np.clip(1.0 - bhatt, 0.0, 1.0))

        score = 0.65 * match_score + 0.35 * hist_sim
        if score < 0.50:
            return None
        return float(ox + px + tw / 2.0), float(oy + py + th / 2.0), float(min(1.0, score))

    def _is_front_occluded(self, depth_m: np.ndarray) -> bool:
        h, w = depth_m.shape
        bx, by, bw, bh = self._current_bbox
        ix0 = max(0, int(round(bx + bw * 0.20)))
        ix1 = min(w, int(round(bx + bw * 0.80)))
        iy0 = max(0, int(round(by + bh * 0.20)))
        iy1 = min(h, int(round(by + bh * 0.80)))
        if ix1 <= ix0 or iy1 <= iy0:
            return False
        patch = depth_m[iy0:iy1, ix0:ix1]
        valid = np.isfinite(patch) & (patch > 0.0)
        total = int(np.count_nonzero(valid))
        if total < 15:
            return False
        closer = valid & (patch < self._last_z_front - 0.05)
        return (int(np.count_nonzero(closer)) / total) >= 0.45

    def _check_in_home(self, art: config.Artifact) -> bool:
        if self.cfg.tracking.home_rule == "full":
            corners = geometry.Box(centre=art.centre, size=art.size, yaw=0.0).corners()
            return bool(np.all(self.home_box.contains(corners)))
        return bool(self.home_box.contains(np.asarray(art.centre, dtype=float)))

    def _handle_unavailable(self, timestamp_s: float) -> tuple[TrackStatus, float]:
        if self._lost_since is None:
            self._lost_since = float(timestamp_s)
        lost_dur = max(0.0, float(timestamp_s) - self._lost_since)
        if lost_dur >= self.cfg.tracking.lost_timeout_s:
            return TrackStatus.LOST, lost_dur
        return TrackStatus.OCCLUDED, lost_dur

    def confirm_artifact(self) -> None:
        """Clear the unconfirmed-after-loss flag after operator verification."""
        self._unconfirmed_after_loss = False
        self._was_lost = False

    def update(self, color_bgr: np.ndarray, depth_m: np.ndarray, timestamp_s: float) -> TrackedState:
        """Update tracked 3-D artifact pose from aligned RGB-D frame."""
        self._frame_idx += 1
        h, w = depth_m.shape
        ts = float(timestamp_s)

        if self._is_front_occluded(depth_m):
            status, lost_dur = self._handle_unavailable(ts)
            if status == TrackStatus.LOST:
                self._was_lost = True
            self._last_status = status
            safety = artifact.compute_safety_box(self._current_artifact, self.cfg.artifact.margins)
            return TrackedState(
                status=status,
                confidence=0.0,
                artifact=self._current_artifact,
                safety_box=safety,
                bbox_px=self._current_bbox,
                in_home_zone=self._check_in_home(self._current_artifact),
                lost_duration_s=lost_dur,
                unconfirmed_after_loss=self._unconfirmed_after_loss,
            )

        bx, by, bw, bh = self._current_bbox
        if self._last_status != TrackStatus.TRACKING and (self._frame_idx % 5 == 0):
            sx0, sy0, sx1, sy1 = 0, 0, w, h
        else:
            pad = max(80, int(0.8 * max(bw, bh)))
            sx0, sy0 = max(0, bx - pad), max(0, by - pad)
            sx1, sy1 = min(w, bx + bw + pad), min(h, by + bh + pad)

        bgr_crop = color_bgr[sy0:sy1, sx0:sx1]
        gray_crop = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)

        match = self._match_orb(gray_crop, sx0, sy0)
        if match is not None:
            # Verify ORB proposal against full silhouette template to prevent periodic tile jumps.
            mask_u8 = self.ref.fg_mask_crop.astype(np.uint8) * 255
            sim = self._template_match_at(bgr_crop, self.ref.template_bgr, mask_u8, match[0] - sx0, match[1] - sy0)
            if sim < 0.55:
                match = None
        if match is None or match[2] < 0.45:
            tmpl_match = self._match_template_and_hist(bgr_crop, sx0, sy0)
            if tmpl_match is not None and (match is None or tmpl_match[2] > match[2]):
                match = tmpl_match

        confidence = 0.0
        tracked_ok = False
        fx_k, fy_k = float(self.K[0, 0]), float(self.K[1, 1])
        cx_k, cy_k = float(self.K[0, 2]), float(self.K[1, 2])
        art_w, art_h, art_d = self.ref.artifact_size_m

        if match is not None:
            uc, vc, confidence = match
            ew = max(12.0, art_w * fx_k / max(0.15, self._last_z_front))
            eh = max(12.0, art_h * fy_k / max(0.15, self._last_z_front))
            dx0 = max(0, int(round(uc - ew * 0.425)))
            dx1 = min(w, int(round(uc + ew * 0.425)))
            dy0 = max(0, int(round(vc - eh * 0.425)))
            dy1 = min(h, int(round(vc + eh * 0.425)))
            if dx1 > dx0 and dy1 > dy0:
                d_patch = depth_m[dy0:dy1, dx0:dx1]
                consistent = d_patch[
                    np.isfinite(d_patch)
                    & (d_patch > 0.0)
                    & (d_patch >= self._last_z_front - 0.25)
                    & (d_patch <= self._last_z_front + 0.25)
                ]
                if consistent.size >= 15:
                    new_z_front = float(np.percentile(consistent, 3.0))
                    new_cx = (uc - cx_k) * new_z_front / fx_k
                    new_cy = (vc - cy_k) * new_z_front / fy_k
                    prev_cx, prev_cy, prev_cz = self._current_artifact.centre
                    prev_zf = prev_cz - art_d / 2.0
                    step = float(np.linalg.norm([new_cx - prev_cx, new_cy - prev_cy, new_z_front - prev_zf]))
                    alpha = 0.35 if step < 0.006 else 0.85

                    sm_cx = (1.0 - alpha) * prev_cx + alpha * new_cx
                    sm_cy = (1.0 - alpha) * prev_cy + alpha * new_cy
                    sm_zf = (1.0 - alpha) * prev_zf + alpha * new_z_front

                    new_art = config.Artifact(
                        configured=True,
                        centre=(sm_cx, sm_cy, sm_zf + art_d / 2.0),
                        size=(art_w, art_h, art_d),
                        roi_px=self._current_artifact.roi_px,
                        margins=self.cfg.artifact.margins,
                    )
                    new_bw = max(8, int(round(art_w * fx_k / max(0.15, sm_zf))))
                    new_bh = max(8, int(round(art_h * fy_k / max(0.15, sm_zf))))
                    new_bx = max(0, min(w - new_bw, int(round((sm_cx * fx_k / max(0.15, sm_zf) + cx_k) - new_bw / 2.0))))
                    new_by = max(0, min(h - new_bh, int(round((sm_cy * fy_k / max(0.15, sm_zf) + cy_k) - new_bh / 2.0))))

                    self._current_artifact = new_art
                    self._last_z_front = sm_zf
                    self._current_bbox = (new_bx, new_by, new_bw, new_bh)
                    self._lost_since = None
                    tracked_ok = True

        if tracked_ok:
            status = TrackStatus.TRACKING
            lost_dur = 0.0
            if self._was_lost:
                self._unconfirmed_after_loss = True
                self._was_lost = False
        else:
            status, lost_dur = self._handle_unavailable(ts)
            if status == TrackStatus.LOST:
                self._was_lost = True

        self._last_status = status
        safety = artifact.compute_safety_box(self._current_artifact, self.cfg.artifact.margins)
        return TrackedState(
            status=status,
            confidence=confidence if tracked_ok else 0.0,
            artifact=self._current_artifact,
            safety_box=safety,
            bbox_px=self._current_bbox,
            in_home_zone=self._check_in_home(self._current_artifact),
            lost_duration_s=lost_dur,
            unconfirmed_after_loss=self._unconfirmed_after_loss,
        )
