import csv
import json

import numpy as np
import pytest

from exhibit_guard import config
from exhibit_guard.alarm import AlarmState
from exhibit_guard.detection import Blob, GuardResult
from exhibit_guard.logger import CSV_HEADER, AuditLogger, EventLogger
from exhibit_guard.sources import Frame


def _make_result(state, triggered=False, ended=False, blobs=None, start_s=1.8, end_s=None):
    return GuardResult(
        state=state,
        triggered=triggered,
        ended=ended,
        blobs=blobs or [],
        tracks=[],
        view_blocked=False,
        bg_ready=True,
        bg_progress=1.0,
        fg_mask=np.zeros((480, 640), dtype=bool),
        event_start_s=start_s,
        event_end_s=end_s,
    )


def test_event_logger_writes_open_closed_csv_raw_pre_manifest_and_audit(tmp_path):
    cfg = config.load(config.DEFAULT_PATH)
    logger = EventLogger(events_dir=tmp_path, pre_dwell_frames=3, min_free_bytes=1)
    pre = Frame(np.full((480, 640, 3), 20, dtype=np.uint8), np.full((480, 640), 2.0, dtype=np.float64), 1.5)
    frame = Frame(np.zeros((480, 640, 3), dtype=np.uint8), np.full((480, 640), 1.5, dtype=np.float64), 2.0)
    blob = Blob(
        centroid_px=(320.0, 240.0),
        area_cm2=42.5,
        nearest_world=(0.01, -0.02, 0.25),
        min_depth_m=1.2,
        bbox_px=(300, 220, 40, 40),
    )

    logger.handle(pre, _make_result(AlarmState.SUSPECT), cfg)
    logger.handle(frame, _make_result(AlarmState.ALARM, triggered=True, blobs=[blob], start_s=1.8), cfg)
    assert (tmp_path / "0001_color.jpg").exists()
    assert (tmp_path / "0001_color_raw.jpg").exists()
    assert (tmp_path / "0001_pre_color.jpg").exists()
    assert (tmp_path / "0001_depth.png").exists()
    manifest = json.loads((tmp_path / "0001_manifest.json").read_text(encoding="utf-8"))
    assert "0001_color_raw.jpg" in manifest["sha256"]
    assert "0001_pre_color.jpg" in manifest["sha256"]

    # OPEN row exists immediately before end/close.
    with (tmp_path / "events.csv").open(newline="", encoding="utf-8") as f:
        rows_open = list(csv.reader(f))
    assert rows_open[0] == CSV_HEADER
    assert len(rows_open) == 2
    assert rows_open[1][1] == "OPEN"

    logger.handle(frame, _make_result(AlarmState.COOLDOWN, ended=True, start_s=1.8, end_s=3.0), cfg)
    logger.close()

    with (tmp_path / "events.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 3
    assert rows[2][0] == "1"
    assert rows[2][1] == "CLOSED"
    assert rows[2][4] == "1.200"
    assert rows[2][5] == "42.50"

    audit_lines = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(audit_lines) >= 2
    assert json.loads(audit_lines[0])["event_type"] == "alarm_open"


def test_event_logger_id_allocation_resists_row_deletion(tmp_path):
    cfg = config.load(config.DEFAULT_PATH)
    logger1 = EventLogger(events_dir=tmp_path, min_free_bytes=1)
    frame = Frame(np.zeros((480, 640, 3), dtype=np.uint8), np.full((480, 640), 1.5, dtype=np.float64), 1.0)
    logger1.handle(frame, _make_result(AlarmState.ALARM, triggered=True), cfg)
    logger1.handle(frame, _make_result(AlarmState.COOLDOWN, ended=True, end_s=2.0), cfg)
    # Delete row from CSV while leaving artifacts on disk.
    (tmp_path / "events.csv").write_text(",".join(CSV_HEADER) + "\r\n", encoding="utf-8")

    logger2 = EventLogger(events_dir=tmp_path, min_free_bytes=1)
    assert logger2._next_id == 2


def test_event_logger_raises_on_low_disk_and_audits(tmp_path, monkeypatch):
    from exhibit_guard import logger as logger_mod

    monkeypatch.setattr(logger_mod.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    cfg = config.load(config.DEFAULT_PATH)
    ev = EventLogger(events_dir=tmp_path, min_free_bytes=1024)
    frame = Frame(np.zeros((480, 640, 3), dtype=np.uint8), np.full((480, 640), 1.5, dtype=np.float64), 1.0)
    with pytest.raises(OSError, match="low disk space"):
        ev.handle(frame, _make_result(AlarmState.ALARM, triggered=True), cfg)
    audit = json.loads((tmp_path / "audit.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert audit["event_type"] == "storage_fault"


def test_audit_logger_appends_valid_jsonl(tmp_path):
    audit = AuditLogger(tmp_path / "audit.jsonl")
    audit.log("startup", "guard started", mode="guard")
    entry = json.loads((tmp_path / "audit.jsonl").read_text(encoding="utf-8").strip())
    assert entry["event_type"] == "startup"
    assert "wall_utc" in entry and isinstance(entry["clock_valid"], bool)
