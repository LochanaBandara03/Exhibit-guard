"""Naive 2-D comparison: MOG2 colour background subtraction inside the projected box."""

from dataclasses import dataclass

import cv2
import numpy as np

from exhibit_guard import geometry
from exhibit_guard.alarm import AlarmMachine, AlarmState
from exhibit_guard.config import Config
from exhibit_guard.sources import Frame


@dataclass(frozen=True)
class BaselineResult:
    state: AlarmState
    triggered: bool
    ended: bool
    fg_pixels: int
    event_start_s: float | None
    event_end_s: float | None


class Baseline2DGuard:
    """Projects the 3-D box to an image polygon and runs MOG2 colour subtraction inside it."""

    def __init__(
        self,
        cfg: Config,
        learn_frames: int = 10,
        var_threshold: float = 25.0,
        min_fg_pixels: int = 150,
    ):
        self.cfg = cfg
        self.learn_frames = int(learn_frames)
        self.min_fg_pixels = int(min_fg_pixels)
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=max(30, learn_frames * 3),
            varThreshold=var_threshold,
            detectShadows=False,
        )
        self.alarm = AlarmMachine(cfg.detection.dwell_ms, cfg.detection.cooldown_s)
        self._frames_seen = 0
        self._roi_mask: np.ndarray | None = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def _get_roi_mask(self, shape: tuple[int, int]) -> np.ndarray:
        if self._roi_mask is not None and self._roi_mask.shape == shape:
            return self._roi_mask
        box = geometry.Box(centre=self.cfg.box.centre, size=self.cfg.box.size, yaw=self.cfg.box.yaw)
        pixels = geometry.project_points(box.corners(), self.cfg.world.matrix(), self.cfg.intrinsics.matrix())
        hull = cv2.convexHull(np.rint(pixels).astype(np.int32))
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)
        self._roi_mask = mask
        return mask

    def process(self, frame: Frame) -> BaselineResult:
        self._frames_seen += 1
        roi = self._get_roi_mask(frame.color.shape[:2])
        lr = 0.5 if self._frames_seen <= self.learn_frames else 0.002
        fg = self.mog2.apply(frame.color, learningRate=lr)
        if self._frames_seen <= self.learn_frames:
            return BaselineResult(
                state=self.alarm.state,
                triggered=False,
                ended=False,
                fg_pixels=0,
                event_start_s=None,
                event_end_s=None,
            )

        masked = cv2.bitwise_and(fg, roi)
        opened = cv2.morphologyEx(masked, cv2.MORPH_OPEN, self._kernel)
        fg_pixels = int(np.count_nonzero(opened))
        step = self.alarm.update(has_intrusion=fg_pixels >= self.min_fg_pixels, timestamp_s=frame.timestamp)
        return BaselineResult(
            state=step.state,
            triggered=step.triggered,
            ended=step.ended,
            fg_pixels=fg_pixels,
            event_start_s=step.event_start_s,
            event_end_s=step.event_end_s,
        )
