"""Event log: integrity-protected CSV rows, raw/overlay/pre-dwell frames, manifests, and audit log."""

import csv
import json
import os
import re
import shutil
import sys
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from exhibit_guard import geometry
from exhibit_guard.config import Config, atomic_write_bytes, sha256_file
from exhibit_guard.detection import GuardResult, monitored_box
from exhibit_guard.sources import Frame, m_to_mm

DEFAULT_EVENTS_DIR = Path(__file__).resolve().parents[2] / "events"
# Starting 50 MB reserve; tune per deployment storage size (REQ-LOG-04).
DEFAULT_MIN_FREE_BYTES = 50 * 1024 * 1024
# Covers 200 ms dwell (~6 frames at 30 fps from plan.md §4) with headroom.
DEFAULT_PRE_DWELL_FRAMES = 10
_ARTIFACT_ID_RE = re.compile(r"^(\d+)_")

CSV_HEADER = [
    "id",
    "status",
    "start_s",
    "end_s",
    "duration_s",
    "area_cm2",
    "nearest_x_m",
    "nearest_y_m",
    "nearest_z_m",
    "wall_utc",
    "clock_valid",
    "alarm_requested",
    "capture_ok",
]


def _wall_clock_utc() -> tuple[str, bool]:
    now = datetime.now(UTC)
    return now.isoformat(), now.year >= 2024


def _encode_image(ext: str, image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise OSError(f"cv2.imencode failed for extension {ext}")
    return buf.tobytes()


class AuditLogger:
    """Append-only local JSONL audit log (events/audit.jsonl)."""

    def __init__(self, path: str | Path = DEFAULT_EVENTS_DIR / "audit.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event_type: str, message: str, **details: object) -> None:
        wall_utc, clock_valid = _wall_clock_utc()
        record = {
            "wall_utc": wall_utc,
            "clock_valid": clock_valid,
            "event_type": event_type,
            "message": message,
            "details": details,
        }
        line = json.dumps(record, sort_keys=True) + "\n"
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


@dataclass
class _PendingEvent:
    event_id: int
    start_s: float
    area_cm2: float
    nearest_world: tuple[float, float, float]
    alarm_requested: bool
    capture_ok: bool


class EventLogger:
    """Writes events/events.csv, raw/overlay/pre-dwell frames, SHA-256 manifests, and audit entries."""

    def __init__(
        self,
        events_dir: str | Path = DEFAULT_EVENTS_DIR,
        *,
        pre_dwell_frames: int = DEFAULT_PRE_DWELL_FRAMES,
        min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
        audit_logger: AuditLogger | None = None,
    ):
        self.events_dir = Path(events_dir)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.events_dir / "events.csv"
        self.min_free_bytes = int(min_free_bytes)
        self.audit = audit_logger if audit_logger is not None else AuditLogger(self.events_dir / "audit.jsonl")
        self._ring: deque[Frame] = deque(maxlen=max(1, int(pre_dwell_frames)))
        self._next_id = self._existing_next_id()
        self._pending: _PendingEvent | None = None

    def _existing_next_id(self) -> int:
        max_id = 0
        if self.csv_path.exists():
            with self.csv_path.open(newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                next(reader, None)  # skip header
                for row in reader:
                    if row:
                        try:
                            max_id = max(max_id, int(row[0]))
                        except ValueError:
                            continue
        for p in self.events_dir.iterdir():
            m = _ARTIFACT_ID_RE.match(p.name)
            if m:
                max_id = max(max_id, int(m.group(1)))
        return max_id + 1

    def _ensure_header(self) -> None:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            atomic_write_bytes(self.csv_path, (",".join(CSV_HEADER) + "\r\n").encode("utf-8"))

    def _check_disk_space(self) -> None:
        free = shutil.disk_usage(self.events_dir).free
        if free < self.min_free_bytes:
            try:
                self.audit.log(
                    "storage_fault",
                    "insufficient disk space for evidence write",
                    free_bytes=free,
                    min_free_bytes=self.min_free_bytes,
                )
            except OSError:
                pass
            raise OSError(f"low disk space: {free} bytes free (minimum {self.min_free_bytes})")

    def _close_pending(self, end_s: float, message: str) -> None:
        if self._pending is None:
            return
        self._write_row(self._pending, status="CLOSED", end_s=end_s)
        self.audit.log("alarm_closed", message, event_id=self._pending.event_id)
        self._pending = None

    def _write_artifact(self, name: str, ext: str, image: np.ndarray, artifacts: dict[str, str]) -> None:
        path = self.events_dir / name
        atomic_write_bytes(path, _encode_image(ext, image))
        artifacts[name] = sha256_file(path)

    def handle(self, frame: Frame, result: GuardResult, cfg: Config, *, alarm_requested: bool = True) -> None:
        """Process one GuardResult: buffer frames, write OPEN record + images on trigger, CLOSED on end."""
        pre_frame = self._ring[0] if self._ring else None
        self._ring.append(frame)

        if result.triggered and self._pending is None:
            self._check_disk_space()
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
            capture_ok = self._save_frames(event_id, frame, cfg, pre_frame=pre_frame)
            self._pending = _PendingEvent(
                event_id=event_id,
                start_s=float(start_s),
                area_cm2=float(area_cm2),
                nearest_world=nearest,
                alarm_requested=bool(alarm_requested),
                capture_ok=capture_ok,
            )
            self._write_row(self._pending, status="OPEN", end_s=None)
            self.audit.log(
                "alarm_open",
                f"alarm event {event_id} opened",
                event_id=event_id,
                alarm_requested=alarm_requested,
                capture_ok=capture_ok,
            )

        if result.ended and self._pending is not None:
            end_s = float(result.event_end_s if result.event_end_s is not None else frame.timestamp)
            self._close_pending(end_s, f"alarm event {self._pending.event_id} closed")

    def close(self, last_timestamp_s: float | None = None) -> None:
        if self._pending is not None:
            end_s = float(last_timestamp_s) if last_timestamp_s is not None else self._pending.start_s
            self._close_pending(end_s, f"alarm event {self._pending.event_id} closed on shutdown")

    def _save_frames(
        self,
        event_id: int,
        frame: Frame,
        cfg: Config,
        pre_frame: Frame | None = None,
    ) -> bool:
        artifacts: dict[str, str] = {}
        try:
            self._write_artifact(f"{event_id:04d}_color_raw.jpg", ".jpg", frame.color, artifacts)

            overlay = frame.color.copy()
            box = monitored_box(cfg)
            geometry.draw_box_wireframe(
                overlay,
                box,
                cfg.world.matrix(),
                cfg.intrinsics.matrix(),
                color=(0, 0, 255),
                thickness=2,
            )
            cv2.putText(
                overlay,
                f"ALARM #{event_id}",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )
            self._write_artifact(f"{event_id:04d}_color.jpg", ".jpg", overlay, artifacts)

            depth_mm = m_to_mm(np.nan_to_num(frame.depth_m, nan=0.0))
            self._write_artifact(f"{event_id:04d}_depth.png", ".png", depth_mm, artifacts)

            if pre_frame is not None:
                self._write_artifact(f"{event_id:04d}_pre_color.jpg", ".jpg", pre_frame.color, artifacts)

            wall_utc, clock_valid = _wall_clock_utc()
            manifest = {
                "event_id": event_id,
                "wall_utc": wall_utc,
                "clock_valid": clock_valid,
                "frame_timestamp_s": float(frame.timestamp),
                "sha256": artifacts,
            }
            manifest_path = self.events_dir / f"{event_id:04d}_manifest.json"
            atomic_write_bytes(manifest_path, json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
            return True
        except Exception as err:
            print(f"ERROR: failed to save evidence frames for event {event_id}: {err}", file=sys.stderr)
            self.audit.log("capture_fault", f"failed saving event {event_id} evidence", event_id=event_id, error=str(err))
            return False

    def _write_row(self, ev: _PendingEvent, *, status: str, end_s: float | None) -> None:
        self._ensure_header()
        wall_utc, clock_valid = _wall_clock_utc()
        end_str = "" if end_s is None else f"{end_s:.3f}"
        dur_str = "" if end_s is None else f"{max(0.0, end_s - ev.start_s):.3f}"
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    ev.event_id,
                    status,
                    f"{ev.start_s:.3f}",
                    end_str,
                    dur_str,
                    f"{ev.area_cm2:.2f}",
                    f"{ev.nearest_world[0]:.4f}",
                    f"{ev.nearest_world[1]:.4f}",
                    f"{ev.nearest_world[2]:.4f}",
                    wall_utc,
                    clock_valid,
                    ev.alarm_requested,
                    ev.capture_ok,
                ]
            )
            f.flush()
            os.fsync(f.fileno())
