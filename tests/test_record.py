import sys
from pathlib import Path

import pytest

from exhibit_guard import synthetic as sy
from exhibit_guard.sources import PlaybackSource

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import record  # noqa: E402

START = record.START_STOP_KEY
QUIT = record.QUIT_KEY


def _keys(sequence):
    it = iter(sequence)
    return lambda: next(it, -1)


def _source(duration=1.0):
    return sy.SyntheticSource(sy.Scenario("tiny", "test", duration_s=duration), seed=1)


def test_space_starts_and_stops_a_recording(tmp_path):
    src = _source()
    keys = [-1, -1, START, -1, -1, -1, START]
    written = record.run_session(src, tmp_path / "take", 30, 10.0, _keys(keys), lambda f, r: None, "synthetic", src.T_world_cam)
    assert written == 3
    play = PlaybackSource(tmp_path / "take")
    assert play.frame_count == 3 and play.origin == "synthetic"
    assert play.T_world_cam is not None


def test_recording_stops_at_the_duration_limit(tmp_path):
    src = _source()
    keys = [START] + [-1] * 30
    written = record.run_session(src, tmp_path / "limit", 30, 0.1, _keys(keys), lambda f, r: None, "synthetic")
    assert 2 <= written <= 4
    assert PlaybackSource(tmp_path / "limit").frame_count == written


def test_quit_before_start_writes_nothing(tmp_path):
    src = _source()
    written = record.run_session(src, tmp_path / "none", 30, 10.0, _keys([-1, QUIT]), lambda f, r: None, "synthetic")
    assert written == 0
    assert not (tmp_path / "none").exists()


def test_preview_shows_each_frame_with_recording_state(tmp_path):
    src = _source()
    seen = []
    record.run_session(src, tmp_path / "shows", 30, 10.0, _keys([START, -1, QUIT]), lambda f, r: seen.append(r), "synthetic")
    assert seen == [True, True]
