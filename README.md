# Exhibit Guard

A depth-camera museum alarm. It raises an alarm when something enters a protected **3-D box** around an exhibit, while ignoring people who walk behind or beside it.

CO4204 Computer Vision and Image Processing · Mini Project A3. Design details are in [plan.md](plan.md).

**Status:** Markerless artifact-first setup wizard, automatic startup routing, RealSense D435 capture with spatial/temporal depth filtering, dynamic RGB-D artifact tracking (`--dynamic`, 3-D Safety Shell, `home_box` geofence), depth-occluded 3-D box wireframes, Guard/Headless modes, Event Logger (`reason` column), 2-D MOG2 Baseline, Evaluator, and Parameter Sweep are implemented and tested (`115` tests collected). Remaining: Task 4 clean-install test (T4.6), Task 5 (CI, ruff, report templates), and hardware calibration/testing (T-HW1..T-HW6).

---

## How the Pipeline Works

![Exhibit Guard Pipeline Architecture](docs/pipeline.png)

1. **Auto-Routed Setup (`--mode auto`, first run or `--mode setup`)**
   - On startup, checks whether a saved artifact (`config.yaml` with `artifact.configured: true` or non-placeholder `world.source`) and `background.npz` exist. If missing, routes automatically into the 3-stage interactive setup wizard.
   - **Stage 1 — Select Artifact:** Reads aligned 640×480 colour + depth frames (automatically pulling RealSense D435 **factory intrinsics** `K`) and lets you click-and-drag a 2-D ROI box around the artifact on the live RGB feed.
   - **Stage 2 — Front-Face Extraction & Depth Growth:** Stabilizes depth over `N` static frames (default `30`), refines the foreground mask inside the ROI with depth-seeded RGB `cv2.grabCut` (separating dark/glossy objects from same-depth desks while preserving depth holes), anchors the 3-D front face to the exact 2-D projection at the **3rd-percentile** `z_front` (zero pixel shift on RGB, resilient to hollow/concave shapes), grows the artifact backward into depth (`+Z`), and previews its cyan mask and depth-occluded 3-D bounding box.
   - **Stage 3 — Object Depth, Safety Margins & Save:** Trackbars (in cm: `Obj Depth cm` growing backward from `z_front`, uniform `Margin cm`, `Side X cm`, `Top Y cm`, `Bottom Y cm` defaulting to `0 cm` so the box stays flush with the desk, and `Depth Z cm`) let you preview both the inner cyan artifact box and outer green 3-D safety box with depth occlusion. Saving writes `config.yaml`, `background.npz`, and `artifact_ref.npz` (cropped template, masked HSV histogram, ORB features, and 3-D size for `--dynamic`) and transitions directly into Guard monitoring in `--mode auto`.

2. **Static Guard Runtime (`--mode auto` / `--mode guard`, ≥30 fps @ 640×480)**
   - **RealSense Depth Filtering:** Enables the active IR projector (`emitter_enabled = 1.0`), `Default` visual preset (`1.0`, preserving depth on dark/matte objects), and continuous C++ `rs.spatial_filter` + `rs.temporal_filter` after alignment (`enable_filters=True`).
   - **Startup Verification:** Verifies depth inside the saved artifact region still matches `background.npz` and warns if the camera or artifact shifted.
   - **Depth Clean-up:** converts invalid/zero depth (`0`) to `NaN` and applies a hole-safe `3×3` median filter so depth holes never trigger false positives.
   - **2-D Nearer Filter:** compares each pixel against `bg_median - max(k · bg_std, depth_floor_m)`. Static pixels (including the artifact itself inside its box) are skipped immediately.
   - **Selective 3-D Box Test:** deprojects *only* the nearer pixels to 3-D camera coordinates, transforms them via `T_world_cam`, and tests containment inside the exact 3-D safety box. People walking behind or beside the box fail containment and are ignored.
   - **Blobs & Tracking:** applies morphological opening, connected components, and metric area filtering (cm², using $Z^2 / (f_x f_y)$), then assigns persistent track IDs.
   - **View-Blocked Check:** warns if ≥50% of the projected box ROI is occluded or missing depth.
   - **Alarm State Machine:** timestamp-driven `IDLE → SUSPECT → ALARM → COOLDOWN` (dwell timer suppresses single-frame noise; cooldown prevents duplicate logs).
   - **Event Logger & Depth-Occluded Overlays:** writes `events/events.csv` (with `reason`) and saves `<id>_color.jpg` (with depth-occluded 3-D wireframes) and `<id>_depth.png` per alarm.

3. **Dynamic Guard Runtime (`--dynamic`, ≥25 fps @ 640×480)**

   ![Dynamic Tracking & 3-D Safety Shell](docs/dynamic_tracking.png)

   - **Hybrid RGB-D Artifact Tracker (`tracker.py`):** Tracks the registered artifact using `artifact_ref.npz` via ORB matching + template silhouette verification + masked `TM_SQDIFF_NORMED` / HSV Bhattacharyya fallback (works for both textured and solid-colour objects).
   - **Concave-Safe Front Depth Lock:** Samples the inner 85% of the tracked box and locks `z_front` to the 3rd percentile of consistent depths, keeping curved/hollow fronts inside the exclusion box.
   - **Occlusion Hold (Anti-Hijack):** When a closer hand/object covers ≥45% of the artifact front, freezes the tracked box in `OCCLUDED` state so the intruder cannot hijack the tracker and instead triggers `INTRUSION`.
   - **3-D Safety Shell (`DynamicGuard`):** Replaces static pixel subtraction with $\mathcal{V}_{\text{safety}}(t) \setminus \mathcal{V}_{\text{artifact, padded}}(t)$ inside the projected 2-D hull so moving the artifact or camera produces zero false alarms while any strange object inside the moving box triggers `ALARM: INTRUSION`.
   - **Home-Zone Geofence (`home_box`):** Flags `ALARM: OUT_OF_ZONE` if the artifact leaves the original Setup safety box (configurable via `tracking.home_margin_m` and `tracking.home_rule`), or `ALARM: ARTIFACT_LOST` if unrecovered past `lost_timeout_s`.
   - **Depth-Occluded 3-Box HUD:** `geometry.draw_box_wireframe(..., depth_m=...)` hides wireframe segments lying behind the artifact or closer foreground objects across all three boxes (**Grey** `home_box`, **Cyan** tracked artifact, **Green/Yellow/Red** moving safety box).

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

- `config.yaml` — intrinsics, `T_world_cam`, saved `artifact` bounds + `margins`, final 3-D safety `box`, detection thresholds, and optional `tracking` settings (`enabled`, `home_margin_m`, `home_rule`, `artifact_pad_m`, `lost_timeout_s`).
- `background.npz` — learned per-pixel depth median & std (auto-loaded by static Guard mode when present).
- `artifact_ref.npz` — saved cropped RGB template, GrabCut mask, 16×16 masked HSV histogram, ORB keypoints/descriptors, 3-D size, and initial front depth (used by `--dynamic`).
- `events/events.csv` — `id, start_s, end_s, duration_s, area_cm2, nearest_x_m, nearest_y_m, nearest_z_m, reason`.
- `events/<id>_color.jpg` & `events/<id>_depth.png` — triggering colour frame (with depth-occluded 3-D box overlay; includes grey `home_box` in `--dynamic`) and 16-bit depth frame.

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
| opencv-python | 5.0.0.93 | Image processing, GrabCut, ORB/template tracking, ArUco markers, display |
| numpy | 2.4.6 | Vectorised 3-D maths and masking |
| pyyaml | 6.0.4 | Configuration and recording metadata |
| pyrealsense2 (optional) | 2.59.2.11152 | Intel RealSense D435 capture & alignment |
| pytest (development) | 9.2.0 | Unit and performance tests |

---

## Layout

```
docs/                pipeline architecture diagrams (pipeline.png, dynamic_tracking.png)
src/exhibit_guard/   core package (sources, geometry, calibration, artifact, tracker, detection, alarm, logger, baseline2d, app)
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
