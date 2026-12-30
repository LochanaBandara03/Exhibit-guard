# CLAUDE.md

Exhibit Guard: a depth-camera alarm for a protected 3-D box (CO4204 mini project A3, group of 3). Read [plan.md](plan.md) for the design, parameters, roles, timeline and test plan. Do not duplicate it here.

## Status

Tasks 1, 2, 3 and 4 (software) are done: `config.py`, `geometry.py` (with depth-occluded 3-D wireframes), `artifact.py` (GrabCut + 3rd-% `z_front` projection + `ArtifactReference`), `tracker.py` (hybrid ORB/template/HSV + depth lock + occlusion hold + `home_box` geofence + `unconfirmed_after_loss` latch), `sources.py` (RealSense `spatial_filter` + `temporal_filter` + `Default` preset + IR emitter), `synthetic.py`, `detection.py` (dynamic `DynamicGuard` 3-D Safety Shell), `alarm.py` (`AlarmReason`), `logger.py` (local system datetime + `reason` column + occluded evidence overlays), `baseline2d.py`, `app.py` (default local Web UI, dynamic-only CLI runtime, markerless RGB-ROI setup wizard), `web_ui.py` + `web/index.html` (zero-dependency all-in-one browser UI), `tools/record.py`, `tools/evaluate.py`, `tools/sweep.py`, and `tools/check_realsense.py`. Remaining: Task 4 clean-install test (T4.6), Task 5 (CI, ruff, report templates), and hardware tasks T-HW1..T-HW6. (`114` tests collected.)

## Commands

Use uv, never pip.

```
uv sync                      # install (add --extra realsense for the camera SDK)
uv run pytest                # tests
uv run exhibit-guard         # entry point (exhibit_guard.app:main)
uv add <pkg>                 # add a dependency; commit pyproject.toml and uv.lock together
```

## Things that are easy to get wrong

- **opencv-python is pinned to `==5.0.0.93`.** The network on this machine is very slow, so 5.1.0.95 never finished downloading. Use `uv run --offline` when nothing new is needed. Do not bump the pin without a fast connection.
- **ArUco comes from plain `opencv-python`.** Do not add `opencv-contrib-python`; the brief says it is not needed.
- **The camera is an assumption** (Intel RealSense, `pyrealsense2`, an optional extra) until the lab confirms it. Keep all camera access behind the `DepthSource` interface in `sources.py` so recorded playback works without hardware.
- **Parameters need measured reasons.** The rubric gives marks for justifying thresholds. Record where each number came from; do not invent values.
- **The system must work on a lab machine from the README alone.** Every library and its version goes in the README table; code taken from elsewhere is cited under "Citations".

## Repo conventions

- `recordings/`, `events/` and `report/` contents are git-ignored. Only the `.gitkeep` files are tracked.
- `References/` (the university brief) is git-ignored on purpose. Do not commit it.
- This folder has its own git repo, on `main`, with remote `origin` = https://github.com/LochanaBandara03/Exhibit-guard. A separate repo exists at the home directory, so run git from inside this folder.
- Commit only when asked. Never push without being asked.

## Code layout

See plan.md Section 6. Each of the three team members owns one area (plan.md Section 7), so keep changes inside the owner's modules where possible and keep module boundaries clean.
