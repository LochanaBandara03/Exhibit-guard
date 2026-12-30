import csv
from datetime import datetime

import numpy as np

from exhibit_guard import config
from exhibit_guard.alarm import AlarmState
from exhibit_guard.detection import Blob, GuardResult
from exhibit_guard.logger import CSV_HEADER, DATETIME_FMT, EventLogger
from exhibit_guard.sources import Frame


def test_event_logger_writes_csv_and_images(tmp_path):
    cfg = config.load(config.DEFAULT_PATH)
    logger = EventLogger(events_dir=tmp_path)
    frame = Frame(
        color=np.zeros((480, 640, 3), dtype=np.uint8),
        depth_m=np.full((480, 640), 1.5, dtype=np.float64),
        timestamp=2.0,
    )
    blob = Blob(
        centroid_px=(320.0, 240.0),
        area_cm2=42.5,
        nearest_world=(0.01, -0.02, 0.25),
        min_depth_m=1.2,
        bbox_px=(300, 220, 40, 40),
    )

    res_trig = GuardResult(
        state=AlarmState.ALARM,
        triggered=True,
        ended=False,
        blobs=[blob],
        tracks=[],
        view_blocked=False,
        bg_ready=True,
        bg_progress=1.0,
        fg_mask=np.zeros((480, 640), dtype=bool),
        event_start_s=1.8,
        event_end_s=None,
    )
    logger.handle(frame, res_trig, cfg)
    assert (tmp_path / "0001_color.jpg").exists()
    assert (tmp_path / "0001_depth.png").exists()

    res_end = GuardResult(
        state=AlarmState.COOLDOWN,
        triggered=False,
        ended=True,
        blobs=[],
        tracks=[],
        view_blocked=False,
        bg_ready=True,
        bg_progress=1.0,
        fg_mask=np.zeros((480, 640), dtype=bool),
        event_start_s=1.8,
        event_end_s=3.0,
    )
    logger.handle(frame, res_end, cfg)
    logger.close()

    with (tmp_path / "events.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == CSV_HEADER
    assert len(rows) == 2
    assert rows[1][0] == "1"
    datetime.strptime(rows[1][1], DATETIME_FMT)
    datetime.strptime(rows[1][2], DATETIME_FMT)
    assert rows[1][3] == "1.200"
    assert rows[1][4] == "42.50"
