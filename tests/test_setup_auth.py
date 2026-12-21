import json

import numpy as np
import pytest

from exhibit_guard.logger import AuditLogger
from exhibit_guard.setup_auth import SetupAuthorizer, hash_pin, pick_3d_point

K_TEST = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])


def test_pick_3d_point_deprojects_center_and_rejects_out_of_bounds_or_holes():
    depth = np.full((480, 640), 1.5, dtype=np.float64)
    res = pick_3d_point((320.0, 240.0), depth, K_TEST, np.eye(4))
    assert res.valid and not res.ambiguous
    np.testing.assert_allclose(res.point_world, [0.0, 0.0, 1.5], atol=1e-6)

    oob = pick_3d_point((900.0, 240.0), depth, K_TEST, np.eye(4))
    assert not oob.valid and not oob.ambiguous

    depth[237:244, 317:324] = np.nan
    hole = pick_3d_point((320.0, 240.0), depth, K_TEST, np.eye(4))
    assert not hole.valid and not hole.ambiguous


def test_pick_3d_point_rejects_ambiguous_depth_edge():
    depth = np.full((480, 640), 1.0, dtype=np.float64)
    depth[:, 320:] = 2.0  # step edge right through clicked pixel
    res = pick_3d_point((320.0, 240.0), depth, K_TEST, np.eye(4), window_radius_px=3, max_depth_spread_m=0.05)
    assert not res.valid
    assert res.ambiguous is True
    assert "ambiguous" in (res.reason or "")


def test_setup_authorizer_pin_hash_lockout_and_audit(tmp_path):
    salt, digest = hash_pin("2468")
    audit = AuditLogger(tmp_path / "audit.jsonl")
    auth = SetupAuthorizer(salt, digest, max_attempts=2, audit_logger=audit)

    assert auth.authorize("0000") is False
    assert not auth.locked
    assert auth.authorize("1111") is False
    assert auth.locked is True
    # Even the correct PIN is rejected once locked.
    assert auth.authorize("2468") is False

    events = [json.loads(line)["event_type"] for line in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events == ["auth_denied", "auth_locked", "auth_denied"]

    with pytest.raises(ValueError):
        hash_pin("")
