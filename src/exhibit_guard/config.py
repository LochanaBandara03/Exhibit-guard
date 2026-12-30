"""Configuration: intrinsics, world transform, box and detection parameters."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config.yaml"
INTRINSICS_SOURCES = ("placeholder", "factory", "chessboard")
WORLD_SOURCES = ("placeholder", "camera", "marker")
HOME_RULES = ("centre", "full")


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
class Margins:
    left_right_m: float = 0.10
    top_m: float = 0.10
    bottom_m: float = 0.0
    front_back_m: float = 0.10


@dataclass(frozen=True)
class Artifact:
    configured: bool = False
    centre: tuple = (0.0, 0.0, 0.10)
    size: tuple = (0.20, 0.20, 0.20)
    roi_px: tuple = (0, 0, 0, 0)
    margins: Margins = Margins()


@dataclass(frozen=True)
class Tracking:
    enabled: bool = False
    home_margin_m: float = 0.0
    home_rule: str = "centre"
    artifact_pad_m: float = 0.02
    lost_timeout_s: float = 1.5


@dataclass(frozen=True)
class Config:
    intrinsics: Intrinsics
    world: World
    box: Box
    detection: Detection
    artifact: Artifact = Artifact()
    tracking: Tracking = Tracking()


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


def _matrix4(section, name, path):
    rows = _field(section, name, path, list)
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        raise ConfigError(f"'{path}.{name}' must be a 4x4 matrix")
    matrix = np.array(rows, dtype=float)
    rot = matrix[:3, :3]
    if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-6) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ConfigError(f"'{path}.{name}' is not a rigid transform")
    return tuple(tuple(float(v) for v in r) for r in rows)


def _from_dict(data):
    intr = _section(data, "intrinsics")
    world = _section(data, "world")
    box = _section(data, "box")
    det = _section(data, "detection")
    artifact = Artifact()
    if "artifact" in data and data["artifact"] is not None:
        art = _section(data, "artifact")
        margins = Margins()
        if "margins" in art and art["margins"] is not None:
            mar = _section(art, "margins")
            if "top_m" not in mar and "top_bottom_m" in mar:
                tb = _field(mar, "top_bottom_m", "artifact.margins", float)
                top_m, bottom_m = tb, tb
            else:
                top_m = _field(mar, "top_m", "artifact.margins", float)
                bottom_m = _field(mar, "bottom_m", "artifact.margins", float)
            margins = Margins(
                left_right_m=_field(mar, "left_right_m", "artifact.margins", float),
                top_m=top_m,
                bottom_m=bottom_m,
                front_back_m=_field(mar, "front_back_m", "artifact.margins", float),
            )
        roi_raw = _field(art, "roi_px", "artifact", list)
        if len(roi_raw) != 4:
            raise ConfigError("'artifact.roi_px' must have 4 numbers")
        try:
            roi_px = tuple(int(v) for v in roi_raw)
        except (TypeError, ValueError) as err:
            raise ConfigError(f"'artifact.roi_px' has an invalid value: {roi_raw!r}") from err
        artifact = Artifact(
            configured=bool(_field(art, "configured", "artifact", bool)),
            centre=_vector(art, "centre", "artifact", 3),
            size=_vector(art, "size", "artifact", 3),
            roi_px=roi_px,
            margins=margins,
        )
    tracking = Tracking()
    if "tracking" in data and data["tracking"] is not None:
        trk = _section(data, "tracking")
        tracking = Tracking(
            enabled=bool(_field(trk, "enabled", "tracking", bool)),
            home_margin_m=_field(trk, "home_margin_m", "tracking", float),
            home_rule=_field(trk, "home_rule", "tracking", str),
            artifact_pad_m=_field(trk, "artifact_pad_m", "tracking", float),
            lost_timeout_s=_field(trk, "lost_timeout_s", "tracking", float),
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
        artifact=artifact,
        tracking=tracking,
    )
    validate(cfg)
    return cfg


def validate(cfg):
    i = cfg.intrinsics
    if i.source not in INTRINSICS_SOURCES:
        raise ConfigError(f"'intrinsics.source' must be one of {INTRINSICS_SOURCES}")
    if i.fx <= 0 or i.fy <= 0 or i.width <= 0 or i.height <= 0:
        raise ConfigError("'intrinsics' focal lengths and image size must be positive")
    if cfg.world.source not in WORLD_SOURCES:
        raise ConfigError(f"'world.source' must be one of {WORLD_SOURCES}")
    if not np.all(np.isfinite(cfg.box.centre)) or not np.all(np.isfinite(cfg.box.size)):
        raise ConfigError("'box' centre and size must be finite numbers")
    if any(s <= 0 for s in cfg.box.size):
        raise ConfigError("'box.size' must be positive in every axis")
    d = cfg.detection
    if d.background_k <= 0 or d.depth_floor_m < 0 or d.min_blob_area_cm2 < 0:
        raise ConfigError("'detection' background_k must be positive and the others non-negative")
    if d.dwell_ms < 0 or d.cooldown_s < 0 or d.box_margin_m < 0:
        raise ConfigError("'detection' timings and margin must be non-negative")
    a = cfg.artifact
    if not np.all(np.isfinite(a.centre)) or not np.all(np.isfinite(a.size)):
        raise ConfigError("'artifact' centre and size must be finite numbers")
    if any(s <= 0 for s in a.size):
        raise ConfigError("'artifact.size' must be positive in every axis")
    m = a.margins
    margin_vals = (m.left_right_m, m.top_m, m.bottom_m, m.front_back_m)
    if not np.all(np.isfinite(margin_vals)) or any(v < 0 for v in margin_vals):
        raise ConfigError("'artifact.margins' values must be finite and non-negative")
    if a.configured and (a.roi_px[0] < 0 or a.roi_px[1] < 0 or a.roi_px[2] <= 0 or a.roi_px[3] <= 0):
        raise ConfigError("'artifact.roi_px' must have non-negative origin and positive size when configured")
    t = cfg.tracking
    if t.home_rule not in HOME_RULES:
        raise ConfigError(f"'tracking.home_rule' must be one of {HOME_RULES}")
    if not np.all(np.isfinite((t.home_margin_m, t.artifact_pad_m, t.lost_timeout_s))):
        raise ConfigError("'tracking' numeric values must be finite")
    if t.home_margin_m < 0 or t.artifact_pad_m < 0 or t.lost_timeout_s <= 0:
        raise ConfigError("'tracking' margins must be non-negative and lost_timeout_s must be positive")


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


def save(cfg, path=DEFAULT_PATH):
    validate(cfg)
    Path(path).write_text(yaml.safe_dump(_plain(asdict(cfg)), sort_keys=False), encoding="utf-8")


def has_saved_artifact(cfg: Config, bg_path: str | Path) -> bool:
    return (cfg.artifact.configured or cfg.world.source != "placeholder") and Path(bg_path).exists()


def placeholder_warnings(cfg):
    warnings = []
    if cfg.intrinsics.source == "placeholder":
        warnings.append("intrinsics are a placeholder; replace with the real camera's values")
    if cfg.world.source == "placeholder" and not cfg.artifact.configured:
        warnings.append("world transform is a placeholder; run marker calibration")
    return warnings
