"""DepthSource interface, the recording format, playback and the RealSense source.

Recording folder layout:
  meta.yaml         origin, fps, depth_scale_m, frame_count, intrinsics, T_world_cam
  color/NNNNNN.jpg  BGR colour, JPEG (lossy, quality JPEG_QUALITY)
  depth/NNNNNN.png  16-bit, millimetres, 0 = unknown
  timestamps.csv    index, timestamp_s

Depth is stored in millimetres, so depth round-trips exactly. Colour does not.
"""

import csv
import hashlib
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
    color_timestamp: float | None = None
    depth_timestamp: float | None = None
    color_frame_number: int | None = None
    depth_frame_number: int | None = None
    device_serial: str | None = None


def check_rgb_quality(
    color_bgr: np.ndarray,
    *,
    # Starting thresholds; calibrate against lab lighting in P2.3 (REQ-D435-01, D435-T04).
    min_brightness: float = 15.0,
    max_brightness: float = 245.0,
    min_contrast: float = 5.0,
    min_laplacian_var: float = 10.0,
) -> tuple[bool, str | None]:
    """Return (ok, reason) checking brightness, contrast, and Laplacian-variance blur."""
    if color_bgr.size == 0:
        return False, "empty RGB frame"
    gray = color_bgr if color_bgr.ndim == 2 else cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if mean < min_brightness:
        return False, f"RGB too dark (mean={mean:.1f})"
    if mean > max_brightness:
        return False, f"RGB overexposed (mean={mean:.1f})"
    if std < min_contrast:
        return False, f"RGB low contrast (std={std:.1f})"
    if lap_var < min_laplacian_var:
        return False, f"RGB blurry or occluded (lap_var={lap_var:.1f})"
    return True, None


def is_sync_skew_excessive(color_ts_s: float, depth_ts_s: float, max_sync_skew_ms: float = 33.0) -> bool:
    """True when |color_timestamp - depth_timestamp| exceeds max_sync_skew_ms."""
    return abs(float(color_ts_s) - float(depth_ts_s)) * 1000.0 > float(max_sync_skew_ms)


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
    d = {
        "fx": float(intr.fx),
        "fy": float(intr.fy),
        "cx": float(intr.cx),
        "cy": float(intr.cy),
        "width": int(intr.width),
        "height": int(intr.height),
        "source": intr.source,
    }
    if intr.dist:
        d["dist"] = [float(v) for v in intr.dist]
    if intr.device_serial is not None:
        d["device_serial"] = intr.device_serial
    return d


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
        self.depth_scale_m = float(meta.get("depth_scale_m", DEPTH_SCALE_M))
        if self.depth_scale_m <= 0:
            raise ValueError(f"invalid depth_scale_m {self.depth_scale_m} in {self.folder}")
        intr_meta = dict(meta["intrinsics"])
        if "dist" in intr_meta and intr_meta["dist"] is not None:
            intr_meta["dist"] = tuple(float(v) for v in intr_meta["dist"])
        self.intrinsics = Intrinsics(**intr_meta)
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
        return Frame(color=color, depth_m=depth_raw.astype(np.float64) * self.depth_scale_m, timestamp=ts)

    def close(self):
        pass


class RealSenseSource:
    def __init__(
        self,
        width=640,
        height=480,
        fps=30,
        warmup_frames=15,
        timeout_ms: int = 2000,
        max_sync_skew_ms: float = 33.0,
        expected_serial: str | None = None,
    ):
        try:
            import pyrealsense2 as rs
        except ImportError as err:
            raise CameraError(
                "pyrealsense2 is not installed; install the camera SDK with: uv sync --extra realsense"
            ) from err
        if len(rs.context().query_devices()) == 0:
            raise CameraError("no RealSense device found; check the USB connection and power")
        cfg = rs.config()
        if expected_serial is not None:
            cfg.enable_device(expected_serial)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self._pipeline = rs.pipeline()
        try:
            profile = self._pipeline.start(cfg)
        except RuntimeError as err:
            raise CameraError(f"RealSense pipeline failed to start: {err}") from err
        device = profile.get_device()
        self.device_serial: str | None = None
        try:
            self.device_serial = device.get_info(rs.camera_info.serial_number)
        except RuntimeError:
            self.device_serial = None
        if expected_serial is not None and self.device_serial != expected_serial:
            self.close()
            raise CameraError(
                f"RealSense serial mismatch: expected {expected_serial}, got {self.device_serial}"
            )
        depth_sensor = device.first_depth_sensor()
        self._depth_scale = float(depth_sensor.get_depth_scale())
        if self._depth_scale <= 0:
            self.close()
            raise CameraError(f"invalid RealSense depth scale: {self._depth_scale}")
        self.sensor_options: dict[str, float] = {}
        for opt_name in ("emitter_enabled", "laser_power", "enable_auto_exposure", "exposure"):
            opt = getattr(rs.option, opt_name, None)
            if opt is not None and depth_sensor.supports(opt):
                self.sensor_options[opt_name] = float(depth_sensor.get_option(opt))
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        i = color_profile.get_intrinsics()
        if (i.width, i.height) != (width, height):
            self.close()
            raise CameraError(
                f"RealSense active profile {(i.width, i.height)} does not match requested {(width, height)}"
            )
        dist = tuple(float(c) for c in getattr(i, "coeffs", ()))
        self.intrinsics = Intrinsics(
            fx=i.fx,
            fy=i.fy,
            cx=i.ppx,
            cy=i.ppy,
            width=i.width,
            height=i.height,
            source="factory",
            dist=dist,
            device_serial=self.device_serial,
        )
        self.timeout_ms = int(timeout_ms)
        self.max_sync_skew_ms = float(max_sync_skew_ms)
        self._last_color_frame_num: int | None = None
        self._last_depth_frame_num: int | None = None
        self._last_depth_digest: bytes | None = None
        self._last_color_digest: bytes | None = None
        self._align = rs.align(rs.stream.color)
        self.T_world_cam = None
        for _ in range(warmup_frames):
            try:
                self._pipeline.wait_for_frames(self.timeout_ms)
            except RuntimeError as err:
                self.close()
                raise CameraError(f"RealSense warmup failed: {err}") from err

    def read(self):
        try:
            frameset = self._pipeline.wait_for_frames(self.timeout_ms)
        except RuntimeError as err:
            raise CameraError(f"RealSense frame timeout: {err}") from err
        frames = self._align.process(frameset)
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            raise CameraError("RealSense returned an incomplete frameset")
        color_ts = color_frame.get_timestamp() / 1000.0
        depth_ts = depth_frame.get_timestamp() / 1000.0
        if is_sync_skew_excessive(color_ts, depth_ts, self.max_sync_skew_ms):
            raise CameraError(
                f"RealSense RGB/depth sync skew exceeded {self.max_sync_skew_ms} ms "
                f"(color={color_ts:.4f}s, depth={depth_ts:.4f}s)"
            )
        color_frame_num = int(color_frame.get_frame_number())
        depth_frame_num = int(depth_frame.get_frame_number())
        if (self._last_color_frame_num is not None and color_frame_num <= self._last_color_frame_num) or (
            self._last_depth_frame_num is not None and depth_frame_num <= self._last_depth_frame_num
        ):
            raise CameraError(
                f"RealSense non-monotonic/repeated frame number (color={color_frame_num}, depth={depth_frame_num})"
            )
        depth_raw = np.asanyarray(depth_frame.get_data())
        color = np.asanyarray(color_frame.get_data()).copy()
        depth_digest = hashlib.blake2b(depth_raw[::8, ::8].tobytes(), digest_size=16).digest()
        color_digest = hashlib.blake2b(color[::8, ::8].tobytes(), digest_size=16).digest()
        if (self._last_depth_digest is not None and depth_digest == self._last_depth_digest) and (
            self._last_color_digest is not None and color_digest == self._last_color_digest
        ):
            raise CameraError("RealSense RGB+depth frames appear frozen (identical subsampled digests)")
        self._last_color_frame_num = color_frame_num
        self._last_depth_frame_num = depth_frame_num
        self._last_depth_digest = depth_digest
        self._last_color_digest = color_digest
        depth = depth_raw.astype(np.float64)
        return Frame(
            color=color,
            depth_m=depth * self._depth_scale,
            timestamp=frames.get_timestamp() / 1000.0,
            color_timestamp=color_ts,
            depth_timestamp=depth_ts,
            color_frame_number=color_frame_num,
            depth_frame_number=depth_frame_num,
            device_serial=self.device_serial,
        )

    def close(self):
        if getattr(self, "_pipeline", None) is not None:
            self._pipeline.stop()
            self._pipeline = None
