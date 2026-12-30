import csv
import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

_OPENER = build_opener(ProxyHandler({}))

import cv2
import numpy as np

from exhibit_guard import config, web_ui
from exhibit_guard.sources import Frame, RecordingWriter


def _make_base_cfg(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    base = config.load(config.DEFAULT_PATH)
    config.save(
        config.Config(
            intrinsics=base.intrinsics,
            world=config.World(T_world_cam=tuple(tuple(float(v) for v in r) for r in np.eye(4)), source="placeholder"),
            box=base.box,
            detection=config.Detection(
                background_k=base.detection.background_k,
                depth_floor_m=0.015,
                min_blob_area_cm2=base.detection.min_blob_area_cm2,
                dwell_ms=base.detection.dwell_ms,
                cooldown_s=base.detection.cooldown_s,
                box_margin_m=base.detection.box_margin_m,
            ),
            artifact=config.Artifact(configured=False),
        ),
        cfg_path,
    )
    return cfg_path


def _make_recording(folder):
    intr = config.Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480, source="factory")
    writer = RecordingWriter(folder, intr, fps=10.0, origin="test", T_world_cam=np.eye(4))
    bgr = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
    depth = np.full((480, 640), 2.4, dtype=np.float64)
    bgr[180:300, 270:370] = (35, 45, 160)
    for ri, r in enumerate(range(188, 292, 16)):
        for ci, c in enumerate(range(278, 362, 16)):
            if (ri + ci) % 2 == 0:
                bgr[r : r + 10, c : c + 10] = (230, 210, 50)
    depth[180:300, 270:370] = 1.10
    for i in range(6):
        writer.write(Frame(color=bgr, depth_m=depth, timestamp=i * 0.1))
    writer.close()


def _http_json(url: str, method: str = "GET", body: dict | None = None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    with _OPENER.open(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _start_test_server(tmp_path):
    cfg_path = _make_base_cfg(tmp_path)
    bg_path = tmp_path / "background.npz"
    events_dir = tmp_path / "events"
    session = web_ui.WebGuardSession(
        cfg_path=cfg_path,
        bg_path=bg_path,
        events_dir=events_dir,
        learn_frames=4,
    )
    server = web_ui.WebGuardServer(session, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, cfg_path, bg_path, events_dir


def test_index_html_served(tmp_path):
    server, thread, *_ = _start_test_server(tmp_path)
    try:
        with _OPENER.open(f"{server.url}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Exhibit Guard" in html
            assert "roiCanvas" in html
            assert "modeStaticBtn" not in html
            assert "relearnBgBtn" not in html
            assert "confirmArtifactBtn" in html
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_full_setup_and_monitor_workflow_over_http(tmp_path):
    rec = tmp_path / "rec"
    _make_recording(rec)
    server, thread, cfg_path, bg_path, _ = _start_test_server(tmp_path)
    try:
        status, state = _http_json(
            f"{server.url}/api/source/start",
            method="POST",
            body={"source": "recording", "recording_path": str(rec)},
        )
        assert status == 200
        assert state["mode"] == "SETUP_ROI"
        assert state["running"] is True

        status, state = _http_json(
            f"{server.url}/api/setup/roi",
            method="POST",
            body={"x": 240, "y": 150, "w": 160, "h": 180},
        )
        assert status == 200
        assert state["mode"] == "SETUP_EXTRACT"

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            _, state = _http_json(f"{server.url}/api/state")
            if state["mode"] == "SETUP_MARGINS":
                break
            time.sleep(0.05)
        assert state["mode"] == "SETUP_MARGINS"

        status, state = _http_json(
            f"{server.url}/api/setup/margins",
            method="POST",
            body={
                "obj_depth_cm": 28,
                "left_right_cm": 12,
                "top_cm": 15,
                "bottom_cm": 0,
                "front_back_cm": 14,
            },
        )
        assert status == 200
        assert state["obj_depth_cm"] == 28.0
        assert state["margins_cm"] == {
            "left_right": 12.0,
            "top": 15.0,
            "bottom": 0.0,
            "front_back": 14.0,
        }

        status, state = _http_json(f"{server.url}/api/setup/save", method="POST")
        assert status == 200
        assert state["mode"] == "MONITOR"
        assert "dynamic_mode" not in state
        assert cfg_path.exists()
        assert bg_path.exists()
        assert (tmp_path / "artifact_ref.npz").exists()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            _, state = _http_json(f"{server.url}/api/state")
            if state["monitor"]["track_status"] is not None:
                break
            time.sleep(0.05)
        assert state["monitor"]["track_status"] is not None

        for removed_route in ("/api/monitor/mode", "/api/monitor/relearn_bg"):
            try:
                _http_json(f"{server.url}{removed_route}", method="POST", body={})
                raise AssertionError(f"expected HTTP 404 for removed route {removed_route}")
            except HTTPError as err:
                assert err.code == 404

        status, state = _http_json(
            f"{server.url}/api/monitor/settings",
            method="POST",
            body={"depth_floor_mm": 20, "min_area_cm2": 40, "beep": False},
        )
        assert status == 200
        assert state["depth_floor_mm"] == 20.0
        assert state["min_area_cm2"] == 40.0
        assert state["beep_enabled"] is False

        with _OPENER.open(f"{server.url}/stream/color", timeout=5) as resp:
            ctype = resp.headers.get("Content-Type", "")
            assert "multipart/x-mixed-replace" in ctype
            chunk = resp.read(2048)
            assert b"\xff\xd8" in chunk

        status, state = _http_json(f"{server.url}/api/monitor/confirm", method="POST")
        assert status == 200
        assert state["monitor"]["unconfirmed_after_loss"] is False

        status, state = _http_json(f"{server.url}/api/source/stop", method="POST")
        assert status == 200
        assert state["mode"] == "IDLE"
        assert state["running"] is False

        try:
            _http_json(f"{server.url}/api/monitor/confirm", method="POST")
            raise AssertionError("expected HTTP 400 when confirming while IDLE")
        except HTTPError as err:
            assert err.code == 400
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_events_api_and_path_traversal_blocked(tmp_path):
    server, thread, _, _, events_dir = _start_test_server(tmp_path)
    try:
        events_dir.mkdir(parents=True, exist_ok=True)
        with (events_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["id", "start_time", "end_time", "duration_s", "area_cm2", "nearest_x_m", "nearest_y_m", "nearest_z_m", "reason"]
            )
            writer.writerow(
                [1, "2026-12-30 22:20:01", "2026-12-30 22:20:03", "1.500", "42.50", "0.0100", "0.0200", "1.0500", "intrusion"]
            )

        cv2.imwrite(str(events_dir / "0001_color.jpg"), np.zeros((48, 64, 3), dtype=np.uint8))
        cv2.imwrite(str(events_dir / "0001_depth.png"), np.full((48, 64), 1200, dtype=np.uint16))

        status, data = _http_json(f"{server.url}/api/events")
        assert status == 200
        assert len(data["events"]) == 1
        ev = data["events"][0]
        assert ev["id"] == 1
        assert ev["start_time"] == "2026-12-30 22:20:01"
        assert ev["end_time"] == "2026-12-30 22:20:03"
        assert ev["reason"] == "intrusion"
        assert ev["color_url"] == "/api/events/0001_color.jpg"
        assert ev["depth_url"] == "/api/events/0001_depth.png?colorize=1"

        with _OPENER.open(f"{server.url}/api/events/0001_depth.png?colorize=1", timeout=5) as resp:
            assert resp.status == 200
            assert "image/jpeg" in resp.headers.get("Content-Type", "")
            assert resp.read(2) == b"\xff\xd8"

        try:
            _OPENER.open(f"{server.url}/api/events/../../config.yaml", timeout=5)
            raise AssertionError("expected HTTP 400 for path traversal")
        except HTTPError as err:
            assert err.code == 400
    finally:
        server.shutdown()
        thread.join(timeout=3)
