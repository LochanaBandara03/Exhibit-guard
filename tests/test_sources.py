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


def _fake_realsense(devices, depth_scale=0.001, width=64, height=48, serial="SN12345", skew_ms=0.0, frozen=False):
    rs = types.SimpleNamespace()
    rs.stream = types.SimpleNamespace(depth="depth", color="color")
    rs.format = types.SimpleNamespace(z16="z16", bgr8="bgr8")
    rs.camera_info = types.SimpleNamespace(serial_number="serial")
    rs.option = types.SimpleNamespace(
        emitter_enabled="emitter_enabled",
        laser_power="laser_power",
        enable_auto_exposure="enable_auto_exposure",
        exposure="exposure",
    )
    rs.log = []
    rs.frame_counter = 0

    class Context:
        def query_devices(self):
            return list(range(devices))

    class Config:
        def enable_stream(self, *args):
            rs.log.append(("enable", args))

        def enable_device(self, s):
            rs.log.append(("device", s))

    class Intr:
        fx, fy, ppx, ppy = 612.0, 611.0, 319.5, 239.5
        coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]

    Intr.width = width
    Intr.height = height

    class ColorProfile:
        def get_intrinsics(self):
            return Intr()

    class Sensor:
        def get_depth_scale(self):
            return depth_scale

        def supports(self, opt):
            return opt == "emitter_enabled"

        def get_option(self, opt):
            return 1.0

    class Device:
        def first_depth_sensor(self):
            return Sensor()

        def get_info(self, key):
            return serial

    class Profile:
        def get_device(self):
            return Device()

        def get_stream(self, kind):
            rs.log.append(("stream", kind))
            return types.SimpleNamespace(as_video_stream_profile=lambda: ColorProfile())

    class Pipeline:
        def start(self, cfg):
            return Profile()

        def wait_for_frames(self, timeout_ms=5000):
            rs.frame_counter += 1
            return ("frameset", rs.frame_counter)

        def stop(self):
            rs.log.append(("stop",))

    class Aligned:
        def __init__(self, idx):
            self._idx = idx

        def get_depth_frame(self):
            val = 2000 if frozen else 2000 + self._idx
            return types.SimpleNamespace(
                get_data=lambda: np.full((height, width), val, dtype=np.uint16),
                get_timestamp=lambda: 1500.0 + skew_ms,
                get_frame_number=lambda: self._idx,
            )

        def get_color_frame(self):
            return types.SimpleNamespace(
                get_data=lambda: np.full((height, width, 3), 7, dtype=np.uint8),
                get_timestamp=lambda: 1500.0,
                get_frame_number=lambda: self._idx,
            )

        def get_timestamp(self):
            return 1500.0

    class Align:
        def __init__(self, kind):
            rs.log.append(("align", kind))

        def process(self, frameset):
            assert frameset[0] == "frameset"
            return Aligned(frameset[1])

    rs.context = Context
    rs.config = Config
    rs.pipeline = Pipeline
    rs.align = Align
    return rs


def test_realsense_wiring_uses_factory_intrinsics_depth_scale_and_alignment(monkeypatch):
    fake = _fake_realsense(devices=1, depth_scale=0.0005, width=64, height=48, serial="SN99")
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake)
    src = RealSenseSource(width=64, height=48)
    assert src.intrinsics == Intrinsics(
        fx=612.0,
        fy=611.0,
        cx=319.5,
        cy=239.5,
        width=64,
        height=48,
        source="factory",
        dist=(0.0, 0.0, 0.0, 0.0, 0.0),
        device_serial="SN99",
    )
    assert ("align", "color") in fake.log
    frame = src.read()
    # 15 warmup frames + 1 read frame -> counter is 16 -> depth value is 2016.
    np.testing.assert_allclose(frame.depth_m, 2016 * 0.0005)
    assert frame.color.shape == (48, 64, 3) and frame.timestamp == pytest.approx(1.5)
    assert frame.device_serial == "SN99"
    assert frame.color_frame_number == frame.depth_frame_number
    src.close()
    assert ("stop",) in fake.log
    assert isinstance(src, DepthSource)


def test_realsense_with_no_device_gives_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", _fake_realsense(devices=0))
    with pytest.raises(CameraError, match="no RealSense device found"):
        RealSenseSource()


def test_realsense_timeout_raises_camera_error(monkeypatch):
    fake = _fake_realsense(devices=1, width=64, height=48)
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake)
    src = RealSenseSource(width=64, height=48, warmup_frames=0)

    def boom(timeout_ms=5000):
        raise RuntimeError("Frame didn't arrive within 5000")

    src._pipeline.wait_for_frames = boom
    with pytest.raises(CameraError, match="RealSense frame timeout"):
        src.read()
    src.close()


def test_realsense_rejects_sync_skew_and_frozen_depth(monkeypatch):
    skewed = _fake_realsense(devices=1, width=64, height=48, skew_ms=100.0)
    monkeypatch.setitem(sys.modules, "pyrealsense2", skewed)
    src = RealSenseSource(width=64, height=48, warmup_frames=0, max_sync_skew_ms=33.0)
    with pytest.raises(CameraError, match="sync skew"):
        src.read()
    src.close()

    frozen = _fake_realsense(devices=1, width=64, height=48, frozen=True)
    monkeypatch.setitem(sys.modules, "pyrealsense2", frozen)
    src2 = RealSenseSource(width=64, height=48, warmup_frames=0)
    src2.read()
    with pytest.raises(CameraError, match="frozen"):
        src2.read()
    src2.close()


def test_playback_uses_meta_depth_scale_m(tmp_path):
    import yaml

    rec = tmp_path / "rec_scale"
    intr = Intrinsics(fx=610.0, fy=610.0, cx=32.0, cy=24.0, width=64, height=48, source="factory")
    writer = RecordingWriter(rec, intr, fps=10.0, origin="test")
    writer.write(Frame(np.zeros((48, 64, 3), dtype=np.uint8), np.full((48, 64), 2.0, dtype=np.float64), 0.0))
    writer.close()

    meta_path = rec / "meta.yaml"
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    meta["depth_scale_m"] = 0.0005
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    src = PlaybackSource(rec)
    frame = src.read()
    # Raw stored value is 2000; with depth_scale_m=0.0005 it must decode to 1.0 m.
    np.testing.assert_allclose(frame.depth_m, 1.0)
    src.close()


def test_check_rgb_quality_flags_dark_overexposed_and_flat():
    from exhibit_guard.sources import check_rgb_quality

    dark = np.zeros((48, 64, 3), dtype=np.uint8)
    ok, reason = check_rgb_quality(dark)
    assert not ok and "dark" in (reason or "")

    bright = np.full((48, 64, 3), 255, dtype=np.uint8)
    ok, reason = check_rgb_quality(bright)
    assert not ok and "overexposed" in (reason or "")

    flat = np.full((48, 64, 3), 120, dtype=np.uint8)
    ok, reason = check_rgb_quality(flat)
    assert not ok and "contrast" in (reason or "")

    rng = np.random.default_rng(0)
    textured = rng.integers(20, 230, size=(48, 64, 3), dtype=np.uint8)
    ok, reason = check_rgb_quality(textured)
    assert ok and reason is None
