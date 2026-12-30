import subprocess
import sys
import types

import cv2
import numpy as np
import pytest

from exhibit_guard import sources
from exhibit_guard.config import Intrinsics
from exhibit_guard.sources import (
    CameraError,
    DepthSource,
    EndOfSource,
    Frame,
    PlaybackSource,
    RealSenseSource,
    RecordingWriter,
)

INTR = Intrinsics(fx=610.0, fy=610.0, cx=320.0, cy=240.0, width=64, height=48, source="placeholder")


def _smooth_colour(rng, shift):
    yy, xx = np.mgrid[0:48, 0:64]
    base = np.stack([(xx * 3 + shift) % 256, yy * 5 % 256, (xx + yy) % 256], axis=-1).astype(float)
    base[10:30, 20:40] = (200, 60, 30)
    return np.clip(base + rng.normal(0, 2.0, base.shape), 0, 255).astype(np.uint8)


def _frames(n, fps=30.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        color = _smooth_colour(rng, i)
        depth_mm = rng.integers(0, 3000, size=(48, 64), dtype=np.uint16)
        depth_mm[0, :5] = 0
        out.append(Frame(color=color, depth_m=sources.mm_to_m(depth_mm), timestamp=i / fps))
    return out


def _record(folder, frames, fps=30.0):
    writer = RecordingWriter(folder, INTR, fps, origin="test", T_world_cam=np.eye(4))
    for f in frames:
        writer.write(f)
    writer.close()


def test_frame_has_color_depth_and_timestamp():
    frame = _frames(1)[0]
    assert frame.color.shape == (48, 64, 3)
    assert frame.depth_m.shape == (48, 64)
    assert frame.timestamp == 0.0


def test_playback_source_satisfies_depth_source_protocol(tmp_path):
    _record(tmp_path / "rec", _frames(2))
    assert isinstance(PlaybackSource(tmp_path / "rec"), DepthSource)


def test_depth_round_trips_exactly_and_colour_within_jpeg_tolerance(tmp_path):
    # JPEG quality 95 on these frames measured mean 2.4, p99 28, max 77 levels (worst at sharp colour edges).
    # The tolerance is mean <= 3 and p99 <= 32; depth must match exactly.
    frames = _frames(5)
    _record(tmp_path / "rec", frames)
    src = PlaybackSource(tmp_path / "rec")
    diffs = []
    for original in frames:
        got = src.read()
        np.testing.assert_array_equal(got.depth_m, original.depth_m)
        assert got.timestamp == original.timestamp
        diffs.append(np.abs(got.color.astype(int) - original.color.astype(int)).ravel())
    diffs = np.concatenate(diffs)
    assert diffs.mean() <= 3.0
    assert np.percentile(diffs, 99) <= 32
    with pytest.raises(EndOfSource):
        src.read()


def test_depth_is_stored_as_16_bit_millimetres(tmp_path):
    frames = _frames(1)
    _record(tmp_path / "rec", frames)
    raw = cv2.imread(str(tmp_path / "rec" / "depth" / "000000.png"), cv2.IMREAD_UNCHANGED)
    assert raw.dtype == np.uint16
    np.testing.assert_array_equal(raw, np.rint(frames[0].depth_m / 0.001).astype(np.uint16))


def test_meta_and_timestamps_files_are_written(tmp_path):
    _record(tmp_path / "rec", _frames(3, fps=15.0), fps=15.0)
    assert (tmp_path / "rec" / "meta.yaml").exists()
    lines = (tmp_path / "rec" / "timestamps.csv").read_text().splitlines()
    assert lines[0] == "index,timestamp_s" and len(lines) == 4
    src = PlaybackSource(tmp_path / "rec")
    assert src.fps == 15.0 and src.frame_count == 3 and src.origin == "test"
    assert src.intrinsics == INTR
    np.testing.assert_array_equal(src.T_world_cam, np.eye(4))


def test_writer_refuses_a_non_empty_folder(tmp_path):
    _record(tmp_path / "rec", _frames(1))
    with pytest.raises(FileExistsError):
        RecordingWriter(tmp_path / "rec", INTR, 30.0, origin="test")


def test_realtime_playback_sleeps_for_each_timestamp_gap(tmp_path):
    _record(tmp_path / "rec", _frames(4, fps=10.0), fps=10.0)
    slept = []
    src = PlaybackSource(tmp_path / "rec", realtime=True, sleep=slept.append)
    for _ in range(4):
        src.read()
    assert slept == pytest.approx([0.1, 0.1, 0.1])


def test_fast_playback_never_sleeps(tmp_path):
    _record(tmp_path / "rec", _frames(4, fps=10.0), fps=10.0)
    slept = []
    src = PlaybackSource(tmp_path / "rec", sleep=slept.append)
    for _ in range(4):
        src.read()
    assert slept == []


def test_playback_rejects_a_folder_without_meta(tmp_path):
    with pytest.raises(FileNotFoundError):
        PlaybackSource(tmp_path)


def test_import_works_without_the_camera_sdk():
    code = (
        "import sys; sys.modules['pyrealsense2'] = None\n"
        "import exhibit_guard.sources as s\n"
        "assert s.RealSenseSource and s.PlaybackSource\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_realsense_without_sdk_gives_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", None)
    with pytest.raises(CameraError, match="pyrealsense2 is not installed"):
        RealSenseSource()


def _fake_realsense(devices, depth_scale=0.001):
    rs = types.SimpleNamespace()
    rs.stream = types.SimpleNamespace(depth="depth", color="color")
    rs.format = types.SimpleNamespace(z16="z16", bgr8="bgr8")
    rs.option = types.SimpleNamespace(
        emitter_enabled="emitter_enabled",
        visual_preset="visual_preset",
        filter_magnitude="filter_magnitude",
        filter_smooth_alpha="filter_smooth_alpha",
        filter_smooth_delta="filter_smooth_delta",
        holes_fill="holes_fill",
    )
    rs.log = []

    class Context:
        def query_devices(self):
            return list(range(devices))

    class Config:
        def enable_stream(self, *args):
            rs.log.append(("enable", args))

    class Intr:
        fx, fy, ppx, ppy, width, height = 612.0, 611.0, 319.5, 239.5, 64, 48

    class ColorProfile:
        def get_intrinsics(self):
            return Intr()

    class DepthSensor:
        def get_depth_scale(self):
            return depth_scale

        def supports(self, opt):
            return True

        def set_option(self, opt, val):
            rs.log.append(("sensor_option", opt, val))

    class Profile:
        def get_device(self):
            return types.SimpleNamespace(first_depth_sensor=lambda: DepthSensor())

        def get_stream(self, kind):
            rs.log.append(("stream", kind))
            return types.SimpleNamespace(as_video_stream_profile=lambda: ColorProfile())

    class Pipeline:
        def start(self, cfg):
            return Profile()

        def wait_for_frames(self):
            return "frameset"

        def stop(self):
            rs.log.append(("stop",))

    class Aligned:
        def get_depth_frame(self):
            return types.SimpleNamespace(get_data=lambda: np.full((48, 64), 2000, dtype=np.uint16))

        def get_color_frame(self):
            return types.SimpleNamespace(get_data=lambda: np.full((48, 64, 3), 7, dtype=np.uint8))

        def get_timestamp(self):
            return 1500.0

    class Align:
        def __init__(self, kind):
            rs.log.append(("align", kind))

        def process(self, frameset):
            assert frameset == "frameset"
            rs.log.append(("align_process",))
            return Aligned()

    def _make_filter_cls(name):
        class Filter:
            def set_option(self, opt, val):
                rs.log.append((f"{name}_option", opt, val))

            def process(self, frame):
                rs.log.append((name,))

                def _as_depth():
                    rs.log.append(("as_depth_frame",))
                    return frame

                return types.SimpleNamespace(as_depth_frame=_as_depth)

        return Filter

    rs.context = Context
    rs.config = Config
    rs.pipeline = Pipeline
    rs.align = Align
    rs.spatial_filter = _make_filter_cls("spatial")
    rs.temporal_filter = _make_filter_cls("temporal")
    return rs


def test_realsense_wiring_uses_factory_intrinsics_depth_scale_and_alignment(monkeypatch):
    fake = _fake_realsense(devices=1, depth_scale=0.0005)
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake)
    src = RealSenseSource()
    assert src.intrinsics == Intrinsics(fx=612.0, fy=611.0, cx=319.5, cy=239.5, width=64, height=48, source="factory")
    assert ("align", "color") in fake.log
    frame = src.read()
    np.testing.assert_allclose(frame.depth_m, 2000 * 0.0005)
    assert frame.color.shape == (48, 64, 3) and frame.timestamp == pytest.approx(1.5)
    src.close()
    assert ("stop",) in fake.log
    assert isinstance(src, DepthSource)


def test_realsense_with_no_device_gives_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", _fake_realsense(devices=0))
    with pytest.raises(CameraError, match="no RealSense device found"):
        RealSenseSource()


def test_realsense_timeout_raises_camera_error(monkeypatch):
    fake = _fake_realsense(devices=1)
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake)
    src = RealSenseSource(warmup_frames=0)

    def boom():
        raise RuntimeError("Frame didn't arrive within 5000")

    src._pipeline.wait_for_frames = boom
    with pytest.raises(CameraError, match="RealSense frame timeout"):
        src.read()
    src.close()


def test_realsense_applies_spatial_and_temporal_filters_and_preset(monkeypatch):
    fake = _fake_realsense(devices=1)
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake)
    src = RealSenseSource(warmup_frames=1, enable_filters=True)
    assert ("sensor_option", "emitter_enabled", 1.0) in fake.log
    assert ("sensor_option", "visual_preset", 1.0) in fake.log
    assert ("align", "color") in fake.log
    fake.log.clear()
    src.read()
    assert fake.log == [
        ("align_process",),
        ("spatial",),
        ("as_depth_frame",),
        ("temporal",),
        ("as_depth_frame",),
    ]
    src.close()


def test_realsense_can_disable_depth_filters(monkeypatch):
    fake = _fake_realsense(devices=1)
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake)
    src = RealSenseSource(warmup_frames=0, enable_filters=False)
    fake.log.clear()
    src.read()
    assert fake.log == [("align_process",)]
    assert ("spatial",) not in fake.log
    assert ("temporal",) not in fake.log
    src.close()
