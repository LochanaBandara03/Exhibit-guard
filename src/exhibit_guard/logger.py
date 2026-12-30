"""Event log: CSV rows and saved colour + depth frames per alarm event."""

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from exhibit_guard import geometry
from exhibit_guard.config import Config
from exhibit_guard.detection import GuardResult, effective_safety_box
from exhibit_guard.sources import Frame, m_to_mm

DEFAULT_EVENTS_DIR = Path(__file__).resolve().parents[2] / "events"
DATETIME_FMT = "%Y-%m-%d %H:%M:%S"
CSV_HEADER = [
    "id",
    "start_time",
    "end_time",
    "duration_s",
    "area_cm2",
    "nearest_x_m",
    "nearest_y_m",
    "nearest_z_m",
    "reason",
]


def _now_str() -> str:
    return datetime.now().strftime(DATETIME_FMT)


@dataclass
class _PendingEvent:
    event_id: int
    start_s: float
    start_time: str
    area_cm2: float
    nearest_world: tuple[float, float, float]
    reason: str = "intrusion"


class EventLogger:
    """Writes events/events.csv and <id>_color.jpg + <id>_depth.png on each alarm."""

    def __init__(self, events_dir: str | Path = DEFAULT_EVENTS_DIR):
        self.events_dir = Path(events_dir)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.events_dir / "events.csv"
        self._next_id = self._existing_next_id()
        self._pending: _PendingEvent | None = None

    def _existing_next_id(self) -> int:
        if not self.csv_path.exists():
            return 1
        with self.csv_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        return max(1, len(rows))  # header is row 0

    def _ensure_header(self) -> None:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_HEADER)

    def handle(self, frame: Frame, result: GuardResult, cfg: Config) -> None:
        """Process one GuardResult: save frames on trigger, write CSV row on end."""
        if result.triggered and self._pending is None:
            event_id = self._next_id
            self._next_id += 1
            if result.blobs:
                largest = max(result.blobs, key=lambda b: b.area_cm2)
                area_cm2 = largest.area_cm2
                nearest = largest.nearest_world
            else:
                area_cm2 = 0.0
                nearest = (0.0, 0.0, 0.0)

            start_s = result.event_start_s if result.event_start_s is not None else frame.timestamp
            start_time = _now_str()
            reason_val = result.alarm_reason.value if getattr(result, "alarm_reason", None) is not None else "intrusion"
            self._pending = _PendingEvent(
                event_id=event_id,
                start_s=float(start_s),
                start_time=start_time,
                area_cm2=float(area_cm2),
                nearest_world=nearest,
                reason=str(reason_val),
            )
            self._save_frames(event_id, frame, cfg, result=result, timestamp_str=start_time)

        if result.ended and self._pending is not None:
            end_s = float(result.event_end_s if result.event_end_s is not None else frame.timestamp)
            self._write_row(self._pending, end_s, _now_str())
            self._pending = None

    def close(self, last_timestamp_s: float | None = None) -> None:
        if self._pending is not None:
            end_s = float(last_timestamp_s) if last_timestamp_s is not None else self._pending.start_s
            self._write_row(self._pending, end_s, _now_str())
            self._pending = None

    def _save_frames(
        self,
        event_id: int,
        frame: Frame,
        cfg: Config,
        result: GuardResult | None = None,
        timestamp_str: str | None = None,
    ) -> None:
        overlay = frame.color.copy()
        T = cfg.world.matrix()
        K = cfg.intrinsics.matrix()
        if result is not None and result.active_safety_box is not None:
            if result.home_box is not None:
                geometry.draw_box_wireframe(
                    overlay, result.home_box, T, K, color=(180, 180, 180), thickness=1, depth_m=frame.depth_m
                )
            box = result.active_safety_box
            reason_txt = result.alarm_reason.value.upper() if result.alarm_reason else "INTRUSION"
            label = f"ALARM #{event_id} ({reason_txt})"
        else:
            box = effective_safety_box(cfg)
            label = f"ALARM #{event_id}"
        geometry.draw_box_wireframe(overlay, box, T, K, color=(0, 0, 255), thickness=2, depth_m=frame.depth_m)
        cv2.putText(overlay, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        if timestamp_str:
            cv2.putText(overlay, timestamp_str, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(self.events_dir / f"{event_id:04d}_color.jpg"), overlay)
        depth_mm = m_to_mm(np.nan_to_num(frame.depth_m, nan=0.0))
        cv2.imwrite(str(self.events_dir / f"{event_id:04d}_depth.png"), depth_mm)

    def _write_row(self, ev: _PendingEvent, end_s: float, end_time: str) -> None:
        self._ensure_header()
        duration = max(0.0, end_s - ev.start_s)
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    ev.event_id,
                    ev.start_time,
                    end_time,
                    f"{duration:.3f}",
                    f"{ev.area_cm2:.2f}",
                    f"{ev.nearest_world[0]:.4f}",
                    f"{ev.nearest_world[1]:.4f}",
                    f"{ev.nearest_world[2]:.4f}",
                    ev.reason,
                ]
            )
