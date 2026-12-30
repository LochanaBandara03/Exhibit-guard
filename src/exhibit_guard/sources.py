"""DepthSource interface, the recording format, playback and the RealSense source.

Recording folder layout:
  meta.yaml         origin, fps, depth_scale_m, frame_count, intrinsics, T_world_cam
  color/NNNNNN.jpg  BGR colour, JPEG (lossy, quality JPEG_QUALITY)
  depth/NNNNNN.png  16-bit, millimetres, 0 = unknown
  timestamps.csv    index, timestamp_s

Depth is stored in millimetres, so depth round-trips exactly. Colour does not.
"""

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np
import yaml

from exhibit_guard.config import Intrinsics

FORMAT_VERSION = 1
DEPTH_SCALE_M = 0.001
JPEG_QUALITY = 95
UINT16_MAX = 65535


class EndOfSource(Exception):
    pass


class CameraError(RuntimeError):
    pass


@dataclass(frozen=True)
class Frame:
    color: np.ndarray
    depth_m: np.ndarray
    timestamp: float


@runtime_checkable
class DepthSource(Protocol):
    intrinsics: Intrinsics

    def read(self) -> Frame: ...

    def close(self) -> None: ...


def mm_to_m(depth_mm):
    return np.asarray(depth_mm).astype(np.float64) * DEPTH_SCALE_M


def m_to_mm(depth_m):
    mm = np.rint(np.asarray(depth_m, dtype=np.float64) / DEPTH_SCALE_M)
    return np.clip(mm, 0, UINT16_MAX).astype(np.uint16)


def _encode(ext, image, params=None):
    ok, buf = cv2.imencode(ext, image, params or [])
    if not ok:
        raise ValueError(f"could not encode image as {ext}")
    return buf.tobytes()


def _decode(path, flags):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"could not decode {path}")
    return image


def _intrinsics_dict(intr):
    return {
        "fx": float(intr.fx),
        "fy": float(intr.fy),
        "cx": float(intr.cx),
        "cy": float(intr.cy),
        "width": int(intr.width),
        "height": int(intr.height),
        "source": intr.source,
    }


class RecordingWriter:
    def __init__(self, folder, intrinsics, fps, origin, T_world_cam=None):
        self.folder = Path(folder)
        if self.folder.exists() and any(self.folder.iterdir()):
            raise FileExistsError(f"{self.folder} is not empty; choose a new folder")
        (self.folder / "color").mkdir(parents=True, exist_ok=True)
        (self.folder / "depth").mkdir(parents=True, exist_ok=True)
        self._intrinsics = intrinsics
        self._fps = fps
        self._origin = origin
        self._T = None if T_world_cam is None else np.asarray(T_world_cam, dtype=float).tolist()
        self._timestamps = []

    def write(self, frame):
        index = len(self._timestamps)
        name = f"{index:06d}"
        color = _encode(".jpg", frame.color, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        (self.folder / "color" / f"{name}.jpg").write_bytes(color)
        depth = _encode(".png", m_to_mm(frame.depth_m))
        (self.folder / "depth" / f"{name}.png").write_bytes(depth)
        self._timestamps.append(float(frame.timestamp))

    def close(self):
        with (self.folder / "timestamps.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "timestamp_s"])
            for i, ts in enumerate(self._timestamps):
                writer.writerow([i, repr(ts)])
        meta = {
            "format_version": FORMAT_VERSION,
            "origin": self._origin,
            "fps": float(self._fps),
            "frame_count": len(self._timestamps),
            "depth_scale_m": DEPTH_SCALE_M,
            "intrinsics": _intrinsics_dict(self._intrinsics),
            "T_world_cam": self._T,
        }
        (self.folder / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")


class PlaybackSource:
    def __init__(self, folder, realtime=False, sleep=time.sleep):
        self.folder = Path(folder)
        meta_path = self.folder / "meta.yaml"
        if not meta_path.exists():
            raise FileNotFoundError(f"no meta.yaml in {self.folder}")
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported recording format in {self.folder}")
        self.origin = meta["origin"]
        self.fps = float(meta["fps"])
        self.intrinsics = Intrinsics(**meta["intrinsics"])
        self.T_world_cam = None if meta["T_world_cam"] is None else np.array(meta["T_world_cam"], dtype=float)
        self._timestamps = self._read_timestamps()
        if len(self._timestamps) != meta["frame_count"]:
            raise ValueError(f"timestamps.csv has {len(self._timestamps)} rows, meta says {meta['frame_count']}")
        self.realtime = realtime
        self._sleep = sleep
        self._index = 0

    @property
    def frame_count(self):
        return len(self._timestamps)

    def _read_timestamps(self):
        with (self.folder / "timestamps.csv").open(newline="", encoding="utf-8") as f:
            return [float(row["timestamp_s"]) for row in csv.DictReader(f)]

    def read(self):
        if self._index >= len(self._timestamps):
            raise EndOfSource(f"end of recording {self.folder}")
        i = self._index
        ts = self._timestamps[i]
        if self.realtime and i > 0:
            self._sleep(ts - self._timestamps[i - 1])
        name = f"{i:06d}"
        color = _decode(self.folder / "color" / f"{name}.jpg", cv2.IMREAD_COLOR)
        depth_raw = _decode(self.folder / "depth" / f"{name}.png", cv2.IMREAD_UNCHANGED)
        if depth_raw.dtype != np.uint16:
            raise ValueError(f"depth frame {name} is not 16-bit")
        self._index += 1
        return Frame(color=color, depth_m=mm_to_m(depth_raw), timestamp=ts)

    def close(self):
        pass


def _try_set_option(target, option, value: float) -> None:
    try:
        target.set_option(option, float(value))
    except RuntimeError:
        pass


class RealSenseSource:
    def __init__(self, width=640, height=480, fps=30, warmup_frames=15, enable_filters=True):
        try:
            import pyrealsense2 as rs
        except ImportError as err:
            raise CameraError(
                "pyrealsense2 is not installed; install the camera SDK with: uv sync --extra realsense"
            ) from err
        if len(rs.context().query_devices()) == 0:
            raise CameraError("no RealSense device found; check the USB connection and power")
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self._pipeline = rs.pipeline()
        try:
            profile = self._pipeline.start(cfg)
        except RuntimeError as err:
            raise CameraError(f"RealSense pipeline failed to start: {err}") from err
        depth_sensor = profile.get_device().first_depth_sensor()
        self._depth_scale = depth_sensor.get_depth_scale()
        if hasattr(rs, "option") and hasattr(depth_sensor, "supports"):
            if hasattr(rs.option, "emitter_enabled") and depth_sensor.supports(rs.option.emitter_enabled):
                _try_set_option(depth_sensor, rs.option.emitter_enabled, 1.0)
            if hasattr(rs.option, "visual_preset") and depth_sensor.supports(rs.option.visual_preset):
                # D400 Default preset (1.0) preserves depth on dark/low-texture surfaces like black boxes.
                _try_set_option(depth_sensor, rs.option.visual_preset, 1.0)
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        i = color_profile.get_intrinsics()
        self.intrinsics = Intrinsics(
            fx=i.fx, fy=i.fy, cx=i.ppx, cy=i.ppy, width=i.width, height=i.height, source="factory"
        )
        self._align = rs.align(rs.stream.color)
        self._depth_filters = []
        if enable_filters and hasattr(rs, "spatial_filter") and hasattr(rs, "temporal_filter"):
            spatial = rs.spatial_filter()
            if hasattr(rs, "option") and hasattr(spatial, "set_option"):
                for name, val in (
                    ("filter_magnitude", 2.0),
                    ("filter_smooth_alpha", 0.5),
                    ("filter_smooth_delta", 20.0),
                ):
                    if hasattr(rs.option, name):
                        _try_set_option(spatial, getattr(rs.option, name), val)
            temporal = rs.temporal_filter()
            if hasattr(rs, "option") and hasattr(temporal, "set_option"):
                for name, val in (
                    ("filter_smooth_alpha", 0.4),
                    ("filter_smooth_delta", 20.0),
                    ("holes_fill", 3.0),
                ):
                    if hasattr(rs.option, name):
                        _try_set_option(temporal, getattr(rs.option, name), val)
            self._depth_filters = [spatial, temporal]
        self.T_world_cam = None
        for _ in range(warmup_frames):
            try:
                frameset = self._pipeline.wait_for_frames()
            except RuntimeError as err:
                self.close()
                raise CameraError(f"RealSense warmup failed: {err}") from err
            if self._depth_filters:
                aligned = self._align.process(frameset)
                depth_frame = aligned.get_depth_frame()
                if depth_frame:
                    self._apply_depth_filters(depth_frame)

    def _apply_depth_filters(self, depth_frame):
        for flt in self._depth_filters:
            depth_frame = flt.process(depth_frame)
            if hasattr(depth_frame, "as_depth_frame"):
                depth_frame = depth_frame.as_depth_frame()
        return depth_frame

    def read(self):
        try:
            frameset = self._pipeline.wait_for_frames()
        except RuntimeError as err:
            raise CameraError(f"RealSense frame timeout: {err}") from err
        frames = self._align.process(frameset)
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            raise CameraError("RealSense returned an incomplete frameset")
        depth_frame = self._apply_depth_filters(depth_frame)
        depth = np.asanyarray(depth_frame.get_data()).astype(np.float64)
        color = np.asanyarray(color_frame.get_data()).copy()
        return Frame(
            color=color,
            depth_m=depth * self._depth_scale,
            timestamp=frames.get_timestamp() / 1000.0,
        )

    def close(self):
        if getattr(self, "_pipeline", None) is not None:
            self._pipeline.stop()
            self._pipeline = None
