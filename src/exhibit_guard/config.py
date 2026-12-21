"""Configuration: intrinsics, world transform, box and detection parameters."""

import hashlib
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config.yaml"
INTRINSICS_SOURCES = ("placeholder", "factory", "chessboard")
# Bounds per next_phase_plan.md P1.3 (0.05 m matches app.py setup floor; 5.0 m upper safety bound).
MIN_BOX_SIZE_M = 0.05
MAX_BOX_SIZE_M = 5.0


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    source: str
    dist: tuple[float, ...] = ()
    device_serial: str | None = None

    def matrix(self):
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class World:
    T_world_cam: tuple
    source: str

    def matrix(self):
        return np.array(self.T_world_cam, dtype=float)


@dataclass(frozen=True)
class Box:
    centre: tuple
    size: tuple
    yaw: float


@dataclass(frozen=True)
class Detection:
    background_k: float
    depth_floor_m: float
    min_blob_area_cm2: float
    dwell_ms: float
    cooldown_s: float
    box_margin_m: float


@dataclass(frozen=True)
class Exhibit:
    """Optional exhibit-frame transform (P3.1 three-frame coordinate model)."""

    T_world_exhibit: tuple
    source: str
    marker_id: int | None = None

    def matrix(self):
        return np.array(self.T_world_exhibit, dtype=float)


@dataclass(frozen=True)
class Config:
    intrinsics: Intrinsics
    world: World
    box: Box
    detection: Detection
    exhibit: Exhibit | None = None


def _section(data, name):
    if not isinstance(data, dict) or name not in data:
        raise ConfigError(f"missing key '{name}'")
    value = data[name]
    if not isinstance(value, dict):
        raise ConfigError(f"'{name}' must be a mapping")
    return value


def _field(section, name, path, cast):
    if name not in section or section[name] is None:
        raise ConfigError(f"missing key '{path}.{name}'")
    try:
        return cast(section[name])
    except (TypeError, ValueError) as err:
        raise ConfigError(f"'{path}.{name}' has an invalid value: {section[name]!r}") from err


def _vector(section, name, path, length):
    values = _field(section, name, path, list)
    if len(values) != length:
        raise ConfigError(f"'{path}.{name}' must have {length} numbers")
    return tuple(float(v) for v in values)


def _validate_rigid_transform(matrix: np.ndarray, label: str) -> None:
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ConfigError(f"'{label}' must be a finite 4x4 matrix")
    rot = matrix[:3, :3]
    if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-6) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ConfigError(f"'{label}' is not a rigid transform")
    if not np.isclose(np.linalg.det(rot), 1.0, atol=1e-4):
        raise ConfigError(f"'{label}' rotation matrix must have determinant +1 (no reflection)")


def _matrix4(section, name, path):
    rows = _field(section, name, path, list)
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        raise ConfigError(f"'{path}.{name}' must be a 4x4 matrix")
    matrix = np.array(rows, dtype=float)
    _validate_rigid_transform(matrix, f"{path}.{name}")
    return tuple(tuple(float(v) for v in r) for r in rows)


def _from_dict(data):
    intr = _section(data, "intrinsics")
    world = _section(data, "world")
    box = _section(data, "box")
    det = _section(data, "detection")
    dist_raw = intr.get("dist")
    if dist_raw is None:
        dist_tuple: tuple[float, ...] = ()
    elif isinstance(dist_raw, (list, tuple)):
        try:
            dist_tuple = tuple(float(v) for v in dist_raw)
        except (TypeError, ValueError) as err:
            raise ConfigError(f"'intrinsics.dist' has invalid values: {dist_raw!r}") from err
    else:
        raise ConfigError("'intrinsics.dist' must be a list of numbers")
    serial_raw = intr.get("device_serial")
    device_serial = None if serial_raw is None else str(serial_raw)
    exhibit_cfg = None
    if isinstance(data, dict) and data.get("exhibit") is not None:
        ex = _section(data, "exhibit")
        marker_id = None if ex.get("marker_id") is None else _field(ex, "marker_id", "exhibit", int)
        exhibit_cfg = Exhibit(
            T_world_exhibit=_matrix4(ex, "T_world_exhibit", "exhibit"),
            source=_field(ex, "source", "exhibit", str),
            marker_id=marker_id,
        )
    cfg = Config(
        intrinsics=Intrinsics(
            fx=_field(intr, "fx", "intrinsics", float),
            fy=_field(intr, "fy", "intrinsics", float),
            cx=_field(intr, "cx", "intrinsics", float),
            cy=_field(intr, "cy", "intrinsics", float),
            width=_field(intr, "width", "intrinsics", int),
            height=_field(intr, "height", "intrinsics", int),
            source=_field(intr, "source", "intrinsics", str),
            dist=dist_tuple,
            device_serial=device_serial,
        ),
        world=World(
            T_world_cam=_matrix4(world, "T_world_cam", "world"),
            source=_field(world, "source", "world", str),
        ),
        box=Box(
            centre=_vector(box, "centre", "box", 3),
            size=_vector(box, "size", "box", 3),
            yaw=_field(box, "yaw", "box", float),
        ),
        detection=Detection(
            background_k=_field(det, "background_k", "detection", float),
            depth_floor_m=_field(det, "depth_floor_m", "detection", float),
            min_blob_area_cm2=_field(det, "min_blob_area_cm2", "detection", float),
            dwell_ms=_field(det, "dwell_ms", "detection", float),
            cooldown_s=_field(det, "cooldown_s", "detection", float),
            box_margin_m=_field(det, "box_margin_m", "detection", float),
        ),
        exhibit=exhibit_cfg,
    )
    validate(cfg)
    return cfg


def validate(cfg):
    i = cfg.intrinsics
    if i.source not in INTRINSICS_SOURCES:
        raise ConfigError(f"'intrinsics.source' must be one of {INTRINSICS_SOURCES}")
    if not np.all(np.isfinite([i.fx, i.fy, i.cx, i.cy])):
        raise ConfigError("'intrinsics' values must be finite")
    if i.fx <= 0 or i.fy <= 0 or i.width <= 0 or i.height <= 0:
        raise ConfigError("'intrinsics' focal lengths and image size must be positive")
    if i.dist and not np.all(np.isfinite(i.dist)):
        raise ConfigError("'intrinsics.dist' values must be finite")
    _validate_rigid_transform(np.array(cfg.world.T_world_cam, dtype=float), "world.T_world_cam")
    if cfg.exhibit is not None:
        _validate_rigid_transform(np.array(cfg.exhibit.T_world_exhibit, dtype=float), "exhibit.T_world_exhibit")
    if not np.all(np.isfinite([*cfg.box.centre, *cfg.box.size, cfg.box.yaw])):
        raise ConfigError("'box' values must be finite")
    if any(s < MIN_BOX_SIZE_M or s > MAX_BOX_SIZE_M for s in cfg.box.size):
        raise ConfigError(f"'box.size' must be within [{MIN_BOX_SIZE_M}, {MAX_BOX_SIZE_M}] m in every axis")
    d = cfg.detection
    if not np.all(np.isfinite([d.background_k, d.depth_floor_m, d.min_blob_area_cm2, d.dwell_ms, d.cooldown_s, d.box_margin_m])):
        raise ConfigError("'detection' values must be finite")
    if d.background_k <= 0 or d.depth_floor_m < 0 or d.min_blob_area_cm2 < 0:
        raise ConfigError("'detection' background_k must be positive and the others non-negative")
    if d.dwell_ms < 0 or d.cooldown_s < 0 or d.box_margin_m < 0:
        raise ConfigError("'detection' timings and margin must be non-negative")


def load(path=DEFAULT_PATH):
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        raise ConfigError(f"{path} is empty")
    return _from_dict(data)


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write bytes atomically via temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def sha256_file(path: str | Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save(cfg, path=DEFAULT_PATH):
    validate(cfg)
    target = Path(path)
    payload = yaml.safe_dump(_plain(asdict(cfg)), sort_keys=False).encode("utf-8")
    atomic_write_bytes(target, payload)
    digest = hashlib.sha256(payload).hexdigest()
    atomic_write_bytes(target.with_name(f"{target.name}.sha256"), f"{digest}  {target.name}\n".encode())


def is_placeholder(cfg) -> bool:
    return cfg.intrinsics.source == "placeholder" or cfg.world.source == "placeholder"


def placeholder_warnings(cfg):
    warnings = []
    if cfg.intrinsics.source == "placeholder":
        warnings.append("intrinsics are a placeholder; replace with the real camera's values")
    if cfg.world.source == "placeholder":
        warnings.append("world transform is a placeholder; run marker calibration")
    return warnings
