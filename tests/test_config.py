import pytest
import yaml

from exhibit_guard import config


def test_round_trip_preserves_every_value(tmp_path):
    original = config.load(config.DEFAULT_PATH)
    path = tmp_path / "config.yaml"
    config.save(original, path)
    assert config.load(path) == original


def test_missing_key_gives_clear_error(tmp_path):
    data = yaml.safe_load(config.DEFAULT_PATH.read_text(encoding="utf-8"))
    del data["box"]["size"]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="box.size"):
        config.load(path)


def test_invalid_box_size_is_rejected(tmp_path):
    data = yaml.safe_load(config.DEFAULT_PATH.read_text(encoding="utf-8"))
    data["box"]["size"] = [0.4, -0.4, 0.4]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="box.size"):
        config.load(path)


def test_default_intrinsics_are_placeholder_for_640x480():
    cfg = config.load(config.DEFAULT_PATH)
    assert cfg.intrinsics.source == "placeholder"
    assert (cfg.intrinsics.width, cfg.intrinsics.height) == (640, 480)
    assert 600 <= cfg.intrinsics.fx <= 620
    assert cfg.intrinsics.fx == cfg.intrinsics.fy
    assert (cfg.intrinsics.cx, cfg.intrinsics.cy) == (320, 240)


def test_placeholder_warning_is_reported_until_replaced(tmp_path):
    cfg = config.load(config.DEFAULT_PATH)
    assert any("placeholder" in w for w in config.placeholder_warnings(cfg))
    real = config.Config(
        intrinsics=config.Intrinsics(615.0, 615.0, 320.0, 240.0, 640, 480, "factory"),
        world=cfg.world,
        box=cfg.box,
        detection=cfg.detection,
    )
    assert config.placeholder_warnings(real) == [
        p for p in config.placeholder_warnings(cfg) if "world" in p
    ]


def test_nan_inf_and_reflection_matrix_are_rejected(tmp_path):
    data = yaml.safe_load(config.DEFAULT_PATH.read_text(encoding="utf-8"))
    data["world"]["T_world_cam"] = [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    path = tmp_path / "reflect.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="determinant"):
        config.load(path)

    cfg = config.load(config.DEFAULT_PATH)
    bad_nan = config.Config(
        intrinsics=config.Intrinsics(float("nan"), 610.0, 320.0, 240.0, 640, 480, "factory"),
        world=cfg.world,
        box=cfg.box,
        detection=cfg.detection,
    )
    with pytest.raises(config.ConfigError, match="finite"):
        config.validate(bad_nan)


def test_box_size_bounds_enforced(tmp_path):
    cfg = config.load(config.DEFAULT_PATH)
    too_small = config.Config(
        intrinsics=cfg.intrinsics,
        world=cfg.world,
        box=config.Box(cfg.box.centre, (0.01, 0.4, 0.4), cfg.box.yaw),
        detection=cfg.detection,
    )
    with pytest.raises(config.ConfigError, match="box.size"):
        config.validate(too_small)

    too_large = config.Config(
        intrinsics=cfg.intrinsics,
        world=cfg.world,
        box=config.Box(cfg.box.centre, (0.4, 6.0, 0.4), cfg.box.yaw),
        detection=cfg.detection,
    )
    with pytest.raises(config.ConfigError, match="box.size"):
        config.validate(too_large)


def test_optional_exhibit_transform_round_trip_and_validation(tmp_path):
    base = config.load(config.DEFAULT_PATH)
    ex = config.Exhibit(
        T_world_exhibit=(
            (1.0, 0.0, 0.0, 0.5),
            (0.0, 1.0, 0.0, -0.2),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        source="marker",
        marker_id=12,
    )
    cfg = config.Config(base.intrinsics, base.world, base.box, base.detection, exhibit=ex)
    path = tmp_path / "cfg_exhibit.yaml"
    config.save(cfg, path)
    loaded = config.load(path)
    assert loaded.exhibit == ex

    bad_ex = config.Exhibit(
        T_world_exhibit=(
            (-1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        source="marker",
    )
    with pytest.raises(config.ConfigError, match="determinant"):
        config.validate(config.Config(base.intrinsics, base.world, base.box, base.detection, exhibit=bad_ex))
