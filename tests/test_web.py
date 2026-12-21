import json
import threading
import urllib.error
import urllib.request

import numpy as np

from exhibit_guard import config, synthetic
from exhibit_guard.sources import Frame
from exhibit_guard.web import GuardWebRuntime, make_server


class _FakeSource:
    intrinsics = synthetic.SYNTHETIC_INTRINSICS

    def __init__(self):
        self._frame = Frame(
            color=np.full((48, 64, 3), 120, dtype=np.uint8),
            depth_m=np.full((48, 64), 1.5, dtype=np.float64),
            timestamp=1.0,
        )

    def read(self):
        return self._frame

    def close(self):
        pass


def test_web_backend_serves_status_frame_pick_and_pin_auth(tmp_path):
    cfg = config.load(config.DEFAULT_PATH)
    rt = GuardWebRuntime(
        _FakeSource(),
        cfg,
        bg_path=tmp_path / "missing_bg.npz",
        events_dir=tmp_path / "events",
        learn_frames=1,
        allow_placeholder=True,
        pin="4321",
    )
    server = make_server(rt, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Status JSON
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status") as r:
            status = json.loads(r.read().decode())
        assert status["live"] is True
        assert status["auth"]["unlocked"] is False

        # Live JPEG frame
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/frame?mode=rgb") as r:
            assert r.headers["Content-Type"] == "image/jpeg"
            assert len(r.read()) > 100

        # Reset BG denied before PIN auth
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/reset-bg",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req)
            raise AssertionError("expected 403 before auth")
        except urllib.error.HTTPError as err:
            assert err.code == 403

        # Wrong PIN denied, right PIN unlocks and allows reset-bg
        def post(path, payload):
            rq = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(rq) as resp:
                return json.loads(resp.read().decode())

        assert post("/api/auth", {"pin": "0000"})["ok"] is False
        assert post("/api/auth", {"pin": "4321"})["ok"] is True
        assert post("/api/reset-bg", {})["ok"] is True
    finally:
        server.shutdown()
        server.server_close()
        rt.stop()
