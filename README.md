# Exhibit Guard

A depth-camera museum alarm. It raises an alarm when something enters a protected 3-D box around an exhibit, and ignores people who walk behind or beside it.

CO4204 Computer Vision and Image Processing, Mini Project A3. The project plan is in [plan.md](plan.md).

**Status:** project skeleton only. The modules are empty stubs.

## Requirements

- Python 3.11
- [uv](https://docs.astral.sh/uv/) for the environment and dependencies
- A depth camera (assumed: Intel RealSense D4xx). Recorded playback will work without one.

## Setup

```
uv sync
```

To use a RealSense camera, install the optional SDK as well:

```
uv sync --extra realsense
```

## Run

```
uv run exhibit-guard
```

## Tests

```
uv run pytest
```

## Libraries

Exact versions are pinned in `uv.lock`.

| Library | Version | Used for |
|---|---|---|
| opencv-python | 5.1.0.95 | Image processing, ArUco markers, display |
| numpy | 2.4.6 | Array maths |
| pyyaml | 6.0.4 | Configuration file |
| pyrealsense2 (optional) | see `uv.lock` | RealSense camera access |
| pytest (development) | see `uv.lock` | Unit tests |

## Layout

```
src/exhibit_guard/   the package (see plan.md, Section 6)
tools/               record.py and evaluate.py
tests/               unit tests
recordings/          recorded sequences (not committed)
events/              alarm log and saved frames (not committed)
report/              report, block diagram, test table, video
References/          the project brief
```

## Citations

Code taken from tutorials, model zoos or other repositories is listed here and kept separate from our own work.

- None yet.
