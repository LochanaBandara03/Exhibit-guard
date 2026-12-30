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


def test_artifact_and_margins_round_trip(tmp_path):
    base = config.load(config.DEFAULT_PATH)
    art = config.Artifact(
        configured=True,
        centre=(0.02, -0.01, 1.11),
        size=(0.18, 0.16, 0.22),
        roi_px=(200, 150, 120, 140),
        margins=config.Margins(left_right_m=0.08, top_m=0.12, bottom_m=0.02, front_back_m=0.15),
    )
    cfg = config.Config(
        intrinsics=base.intrinsics,
        world=config.World(T_world_cam=base.world.T_world_cam, source="camera"),
        box=base.box,
        detection=base.detection,
        artifact=art,
    )
    path = tmp_path / "config.yaml"
    config.save(cfg, path)
    loaded = config.load(path)
    assert loaded == cfg


def test_legacy_yaml_without_artifact_defaults_unconfigured(tmp_path):
    data = yaml.safe_load(config.DEFAULT_PATH.read_text(encoding="utf-8"))
    data.pop("artifact", None)
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    loaded = config.load(path)
    assert loaded.artifact.configured is False


def test_invalid_artifact_and_margins_rejected(tmp_path):
    base = yaml.safe_load(config.DEFAULT_PATH.read_text(encoding="utf-8"))

    bad_margin = yaml.safe_load(yaml.safe_dump(base))
    bad_margin["artifact"]["margins"]["left_right_m"] = -0.01
    p1 = tmp_path / "bad_margin.yaml"
    p1.write_text(yaml.safe_dump(bad_margin), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="artifact.margins"):
        config.load(p1)

    bad_size = yaml.safe_load(yaml.safe_dump(base))
    bad_size["artifact"]["size"] = [0.2, 0.0, 0.2]
    p2 = tmp_path / "bad_size.yaml"
    p2.write_text(yaml.safe_dump(bad_size), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="artifact.size"):
        config.load(p2)

    bad_roi = yaml.safe_load(yaml.safe_dump(base))
    bad_roi["artifact"]["configured"] = True
    bad_roi["artifact"]["roi_px"] = [10, 10, 0, 50]
    p3 = tmp_path / "bad_roi.yaml"
    p3.write_text(yaml.safe_dump(bad_roi), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="artifact.roi_px"):
        config.load(p3)


def test_legacy_top_bottom_margin_yaml_loads_cleanly(tmp_path):
    data = yaml.safe_load(config.DEFAULT_PATH.read_text(encoding="utf-8"))
    data["artifact"]["margins"] = {
        "left_right_m": 0.07,
        "top_bottom_m": 0.09,
        "front_back_m": 0.11,
    }
    path = tmp_path / "legacy_margins.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    loaded = config.load(path)
    assert loaded.artifact.margins == config.Margins(
        left_right_m=0.07,
        top_m=0.09,
        bottom_m=0.09,
        front_back_m=0.11,
    )


def test_has_saved_artifact_checks_config_and_background(tmp_path):
    base = config.load(config.DEFAULT_PATH)
    bg_path = tmp_path / "background.npz"
    assert not config.has_saved_artifact(base, bg_path)
    bg_path.write_bytes(b"placeholder")
    assert not config.has_saved_artifact(base, bg_path)

    configured = config.Config(
        intrinsics=base.intrinsics,
        world=config.World(T_world_cam=base.world.T_world_cam, source="camera"),
        box=base.box,
        detection=base.detection,
        artifact=config.Artifact(configured=True, roi_px=(10, 10, 80, 80)),
    )
    assert config.has_saved_artifact(configured, bg_path)
    bg_path.unlink()
    assert not config.has_saved_artifact(configured, bg_path)


def test_tracking_schema_round_trip_and_validation(tmp_path):
    base = config.load(config.DEFAULT_PATH)
    cfg = config.Config(
        intrinsics=base.intrinsics,
        world=base.world,
        box=base.box,
        detection=base.detection,
        artifact=base.artifact,
        tracking=config.Tracking(
            enabled=True,
            home_margin_m=0.05,
            home_rule="full",
            artifact_pad_m=0.025,
            lost_timeout_s=2.0,
        ),
    )
    path = tmp_path / "trk.yaml"
    config.save(cfg, path)
    assert config.load(path).tracking == cfg.tracking

    # Legacy YAML without tracking defaults safely.
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw.pop("tracking", None)
    legacy_path = tmp_path / "legacy_trk.yaml"
    legacy_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert config.load(legacy_path).tracking == config.Tracking()

    bad = yaml.safe_load(path.read_text(encoding="utf-8"))
    bad["tracking"]["home_rule"] = "invalid"
    bad_path = tmp_path / "bad_trk.yaml"
    bad_path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="tracking.home_rule"):
        config.load(bad_path)
