# CLAUDE.md

Exhibit Guard: a depth-camera alarm for a protected 3-D box (CO4204 mini project A3, group of 3). Read [plan.md](plan.md) for the design, parameters, roles, timeline and test plan. Do not duplicate it here.

## Status

Skeleton only. The modules in `src/exhibit_guard/` are empty stubs except `app.py`, which prints versions. The smoke test passes. Update this section as modules get implemented.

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
