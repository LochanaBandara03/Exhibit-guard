# Exhibit Guard

A depth-camera museum alarm. It raises an alarm when something enters a protected **3-D box** around an exhibit, while ignoring people who walk behind or beside it.

CO4204 Computer Vision and Image Processing · Mini Project A3. Design details are in [plan.md](plan.md).

**Status:** Core pipeline, RealSense D435 capture, Setup/Guard/Headless modes, Event Logger, 2-D MOG2 Baseline, Evaluator, and Parameter Sweep are implemented and tested (`86` unit tests passing). Remaining: CI/ruff/report templates (Task 5) and hardware calibration/testing (T-HW1..T-HW6).

---

## How the Pipeline Works

![Exhibit Guard Pipeline Architecture](docs/pipeline.png)

1. **Setup & Calibration (`--mode setup`)**
   - Reads aligned 640×480 colour + depth frames and automatically pulls the RealSense D435 **factory intrinsics** (`K`).
   - Detects a printed `DICT_4X4_50` ArUco marker on the plinth via `solvePnP` to recover the camera-to-world transform `T_world_cam` (world origin at the marker, Z pointing up).
   - Projects the 3-D protected box wireframe onto the live colour feed so you can position, resize, and rotate it without editing code.
   - Learns a per-pixel **median & standard deviation** depth background model over `N` static frames, then saves `config.yaml` and `background.npz`.

2. **Guard Runtime (`--mode guard`, ≥30 fps @ 640×480)**
   - **Depth Clean-up:** converts invalid/zero depth (`0`) to `NaN` and applies a hole-safe `3×3` median filter so depth holes never trigger false positives.
   - **2-D Nearer Filter:** compares each pixel against `bg_median - max(k · bg_std, depth_floor_m)`. Static pixels are skipped immediately.
   - **Selective 3-D Box Test:** deprojects *only* the nearer pixels to 3-D camera coordinates, transforms them via `T_world_cam`, and tests containment inside the 3-D box. People walking behind or beside the box fail containment and are ignored.
   - **Blobs & Tracking:** applies morphological opening, connected components, and metric area filtering (cm², using $Z^2 / (f_x f_y)$), then assigns persistent track IDs.
   - **View-Blocked Check:** warns if ≥50% of the projected box ROI is occluded or missing depth.
   - **Alarm State Machine:** timestamp-driven `IDLE → SUSPECT → ALARM → COOLDOWN` (dwell timer suppresses single-frame noise; cooldown prevents duplicate logs).
   - **Event Logger:** writes `events/events.csv` and saves `<id>_color.jpg` (with wireframe) and `<id>_depth.png` per alarm.

---

## Installation

Requires **Python 3.11+** and [uv](https://docs.astral.sh/uv/).

```bash
# Core dependencies (for synthetic & recorded playback)
uv sync

# Include Intel RealSense SDK (pyrealsense2) for live D435 camera
uv sync --extra realsense
```

---

## RealSense D435 Hardware Setup

Mount the D435 on a tripod **0.6–1.5 m** in front of the exhibit, looking down at roughly **30°–45°**.

### 1. Print an ArUco Marker
```bash
uv run python tools/make_marker.py --id 0 --out marker_0.png
```
Print `marker_0.png`, place it flat on the plinth, and measure the **black square side length** with calipers (e.g. `0.10` m).

### 2. Verify Camera & Measure Depth Noise
```bash
uv run --extra realsense python tools/check_realsense.py --measure-noise 60
```
Confirms USB connection, prints factory intrinsics, and measures static depth noise (`std` in mm) to suggest `detection.depth_floor_m` in `config.yaml`.

*(Optional chessboard verification: `uv run python tools/calibrate_chessboard.py --help`)*

### 3. Run Setup Mode
```bash
uv run --extra realsense exhibit-guard --mode setup --source realsense --marker-size 0.10
```
1. Point at the marker on the plinth and press **`c`** to capture `T_world_cam` (factory intrinsics are synced automatically).
2. Remove the marker from the plinth.
3. Adjust the wireframe box if needed:
   - **`i` / `k` / `j` / `l` / `u` / `o`** — move box centre (Y / X / Z)
   - **`r` / `f`** — rotate yaw (±5°)
   - **`1`–`6`** — shrink/grow box size (X, Y, Z)
4. With nobody in view, press **`b`** to learn the background model.
5. Press **`s`** to save `config.yaml` and `background.npz`, then **`q`** to quit.

### 4. Run Guard Mode
```bash
uv run --extra realsense exhibit-guard --mode guard --source realsense
```
- Press **`b`** to re-learn the background at any time; **`q`** or **`Esc`** to quit.
- Add `--no-display` for headless operation or `--no-beep` to mute the alarm sound.

---

## Offline Usage (No Camera Required)

### Run on Synthetic Scenarios
```bash
# Interactive window (scenarios: empty, walk_behind, wave_beside, reach_front, poke_side, reach_above, two_people)
uv run exhibit-guard --mode guard --source synthetic --scenario poke_side

# Headless check
uv run exhibit-guard --mode guard --source synthetic --scenario walk_behind --no-display
```

### Record & Replay Sequences
```bash
# Record from D435 (SPACE starts/stops, Q quits)
uv run --extra realsense python tools/record.py --source realsense --out recordings/lab1 --seconds 60

# Replay a recording through Guard mode
uv run exhibit-guard --mode guard --source recordings/lab1 --realtime

# Regenerate all synthetic scenarios in recordings/synthetic/
uv run python tools/make_synthetic.py
```

### Evaluate & Compare Against 2-D Baseline
```bash
# Score 3-D Depth Guard on all synthetic scenarios
uv run python tools/evaluate.py --all

# Side-by-side Markdown comparison table: 3-D Depth vs naive 2-D MOG2 baseline
uv run python tools/evaluate.py --all --compare

# Generate parameter sensitivity SVG plots in report/
uv run python tools/sweep.py --out-dir report
```

---

## Outputs

- `config.yaml` — intrinsics, `T_world_cam`, protected box geometry, and detection thresholds.
- `background.npz` — learned per-pixel depth median & std (auto-loaded by Guard mode when present).
- `events/events.csv` — `id, start_s, end_s, duration_s, area_cm2, nearest_x_m, nearest_y_m, nearest_z_m`.
- `events/<id>_color.jpg` & `events/<id>_depth.png` — triggering colour frame (with box overlay) and 16-bit depth frame.

---

## Tests

```bash
uv run pytest
```

---

## Libraries

Exact versions are pinned in `uv.lock`.

| Library | Version | Used for |
|---|---|---|
| opencv-python | 5.0.0.93 | Image processing, ArUco markers, display |
| numpy | 2.4.6 | Vectorised 3-D maths and masking |
| pyyaml | 6.0.4 | Configuration and recording metadata |
| pyrealsense2 (optional) | 2.59.2.11152 | Intel RealSense D435 capture & alignment |
| pytest (development) | 9.2.0 | Unit and performance tests |

---

## Layout

```
docs/                pipeline architecture diagram (pipeline.png)
src/exhibit_guard/   core package (sources, geometry, calibration, detection, alarm, logger, app)
tools/               record.py, check_realsense.py, make_marker.py, make_synthetic.py, calibrate_chessboard.py, evaluate.py
scenarios/           ground-truth files for synthetic scenarios
tests/               unit and synthetic-scenario tests
recordings/          recorded sequences (git-ignored)
events/              alarm log and saved frames (git-ignored)
report/              report, test table, video (git-ignored)
References/          project brief (git-ignored)
```

---

## Citations

Code taken from tutorials, model zoos or other repositories is listed here and kept separate from our own work.

- None yet.
