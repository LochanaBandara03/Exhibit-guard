# Exhibit Guard

A depth-camera museum alarm. It raises an alarm when something enters a protected **3-D box** around an exhibit, while ignoring people who walk behind or beside it.

CO4204 Computer Vision and Image Processing · Mini Project A3. Design details are in [plan.md](plan.md).

**Status:** Markerless artifact-first setup wizard, automatic startup routing, RealSense D435 capture, Guard/Headless modes, Event Logger, 2-D MOG2 Baseline, Evaluator, and Parameter Sweep are implemented and tested (`100` unit tests passing). Remaining: CI/ruff/report templates (Task 5) and hardware calibration/testing (T-HW1..T-HW6).

---

## How the Pipeline Works

![Exhibit Guard Pipeline Architecture](docs/pipeline.png)

1. **Auto-Routed Setup (`--mode auto`, first run or `--mode setup`)**
   - On startup, checks whether a saved artifact (`config.yaml` with `artifact.configured: true` or non-placeholder `world.source`) and `background.npz` exist. If missing, routes automatically into the 3-stage interactive setup wizard.
   - **Stage 1 — Select Artifact:** Reads aligned 640×480 colour + depth frames (automatically pulling RealSense D435 **factory intrinsics** `K`) and lets you click-and-drag a 2-D ROI box around the artifact on the live RGB feed.
   - **Stage 2 — Front-Face Extraction & Depth Growth:** Stabilizes depth over `N` static frames (default `30`), refines the foreground mask inside the ROI with depth-seeded RGB `cv2.grabCut` (separating dark/glossy objects from same-depth desks while preserving depth holes), anchors the 3-D front face to the exact 2-D projection at `z_front` (zero pixel shift on RGB), grows the artifact backward into depth (`+Z`), and previews its cyan mask and 3-D bounding box.
   - **Stage 3 — Object Depth & Safety Margins:** Trackbars (in cm: `Obj Depth cm` growing backward from `z_front`, uniform `Margin cm`, `Side X cm`, `Top Y cm`, `Bottom Y cm` defaulting to `0 cm` so the box stays flush with the desk, and `Depth Z cm`) let you preview both the inner cyan artifact box and outer green 3-D safety box. Saving writes `config.yaml` and `background.npz` and transitions directly into Guard monitoring in `--mode auto`.

2. **Guard Runtime (`--mode auto` / `--mode guard`, ≥30 fps @ 640×480)**
   - **Startup Verification:** Verifies depth inside the saved artifact region still matches `background.npz` and warns if the camera or artifact shifted.
   - **Depth Clean-up:** converts invalid/zero depth (`0`) to `NaN` and applies a hole-safe `3×3` median filter so depth holes never trigger false positives.
   - **2-D Nearer Filter:** compares each pixel against `bg_median - max(k · bg_std, depth_floor_m)`. Static pixels (including the artifact itself inside its box) are skipped immediately.
   - **Selective 3-D Box Test:** deprojects *only* the nearer pixels to 3-D camera coordinates, transforms them via `T_world_cam`, and tests containment inside the exact 3-D safety box. People walking behind or beside the box fail containment and are ignored.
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

Place the D435 on a tripod facing the exhibit within its accurate working range (roughly **0.6–1.5 m**). Neither chessboard calibration, printed ArUco markers, nor table-plane calibration is required — Exhibit Guard works directly in the camera's aligned 3-D metric coordinate frame (`X` right, `Y` down, `Z` depth away from the camera).

### 1. Run Exhibit Guard (`--mode auto`, default)
```bash
uv run --extra realsense exhibit-guard --source realsense
```
- **First run (no saved artifact / `background.npz`):** Automatically launches the 3-stage Setup Wizard:
  1. **Select Artifact:** Click and drag a 2-D box around the artifact on the live RGB feed (`Enter`/`Space` to confirm, `R` to redraw).
  2. **Extract Front Face:** Hold the scene still while 30 depth frames stabilize (~1 s). Review the cyan foreground mask and front-anchored 3-D bounding box (`Enter`/`Space` to continue, `R` to reselect).
  3. **Adjust Object Depth & Safety Margins:** Adjust `Obj Depth cm` (grows the cyan artifact box backward into depth from `z_front`) and `Margin cm` / `Side X cm` / `Top Y cm` / `Bottom Y cm` (default `0 cm` to stay flush with the desk) / `Depth Z cm` (or `[` / `]` keys for ±1 cm) while previewing both the inner cyan artifact box and outer green safety box. Press **`S`** or **`Enter`** to save `config.yaml` and `background.npz` and transition directly into continuous Guard monitoring.
- **Subsequent runs:** Automatically loads the saved artifact, verifies its depth presence, and enters continuous 3-D Guard monitoring.
- Press **`b`** during monitoring to re-learn the background; **`q`** or **`Esc`** to quit. Add `--no-display` for headless operation or `--no-beep` to mute the alarm sound.

To force re-registration at any time, run:
```bash
uv run --extra realsense exhibit-guard --mode setup --source realsense --margin-cm 10
```

### 2. Dynamic Tracking Mode (`--dynamic`, opt-in)
After running `--mode setup` once (which also saves `artifact_ref.npz`), run with `--dynamic` to track the artifact as it moves inside the original protected area (or as the camera moves) and detect dynamic strange objects inside its moving 3-D safety box:
```bash
uv run --extra realsense exhibit-guard --source realsense --dynamic
```
- **Grey wireframe:** Original protected area (`home_box`, from Setup).
- **Cyan wireframe:** Live tracked artifact.
- **Green / Yellow / Red wireframe:** Live moving 3-D safety box (3-D Safety Shell exclusion around the tracked artifact).
- **Alarm reasons logged in `events/events.csv`:** `intrusion` (strange object inside moving shell), `out_of_zone` (artifact moved outside `home_box`), `artifact_lost` (tracking lost past `lost_timeout_s`).

### 3. Optional Hardware Diagnostics & Verification
```bash
# Confirm USB connection, factory intrinsics, and measure static depth noise (std in mm)
uv run --extra realsense python tools/check_realsense.py --measure-noise 60

# Optional legacy ArUco marker generation & chessboard verification
uv run python tools/make_marker.py --id 0 --out marker_0.png
uv run python tools/calibrate_chessboard.py --help
```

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

- `config.yaml` — intrinsics, `T_world_cam`, saved `artifact` bounds + `margins`, final 3-D safety `box`, and detection thresholds.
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
