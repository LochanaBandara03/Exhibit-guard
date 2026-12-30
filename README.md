# Exhibit Guard

A depth-camera museum alarm. It tracks an exhibit in **3-D** using an Intel RealSense D435 depth camera and raises an alarm when a strange object enters its moving **3-D safety box**, leaves its protected **home zone**, or goes missing past the loss timeout — while ignoring people walking behind or beside it.

CO4204 Computer Vision and Image Processing · Mini Project A3. Design details are in [plan.md](plan.md).

**Status:** Zero-dependency all-in-one local **Web UI** (`web_ui.py` + `web/index.html`, default launch mode), markerless front-anchored 3-D artifact setup wizard, RealSense D435 spatial/temporal depth filtering, **dynamic-only RGB-D tracking** (`DynamicGuard`, 3-D Safety Shell, `home_box` geofence), **return-after-loss operator confirmation** (`unconfirmed_after_loss` latch), depth-occluded 3-D box wireframes, **system-datetime event logging** (`events/events.csv`), 2-D MOG2 baseline, evaluator, and parameter sweep are implemented and tested (`118` tests collected).

---

## How the Pipeline Works

![Exhibit Guard Pipeline Architecture](docs/pipeline.png)

1. **All-in-One Local Web UI (`exhibit-guard`, default) & CLI Setup (`--mode setup` / `--mode auto`)**
   - Launches a zero-dependency local web server at `http://127.0.0.1:8765` combining source control (`RealSense D435`, `Synthetic Scenario`, `Recording Folder`), live RGB/Depth streams, Setup, Dynamic Monitoring, live tuning sliders, and an Event Log snapshot viewer in a single browser window.
   - **Stage 1 — Select Artifact:** Reads aligned 640×480 colour + depth frames (automatically pulling RealSense D435 **factory intrinsics** `K`) and lets you click-and-drag a 2-D ROI box around the artifact directly on the RGB `<canvas>`.
   - **Stage 2 — Front-Face Extraction & Depth Growth:** Stabilizes depth over `N` static frames (default `30`), refines the foreground mask inside the ROI with depth-seeded RGB `cv2.grabCut` (separating dark/glossy objects from same-depth desks while preserving depth holes), anchors the 3-D front face to the exact 2-D projection at the **3rd-percentile** `z_front` (zero pixel shift on RGB, resilient to hollow/concave shapes), and grows the artifact backward into depth (`+Z`).
   - **Stage 3 — Object Depth, Safety Margins & Save:** Live sliders (in cm: `Obj Depth (+Z)`, `Uniform Margin`, `Side X`, `Top Y`, `Bottom Y` defaulting to `0 cm` flush with the desk, and `Depth Z`) preview the inner cyan artifact box and outer green 3-D safety box with depth occlusion. Saving writes `config.yaml`, `background.npz`, and `artifact_ref.npz` (cropped RGB template, GrabCut mask, masked HSV histogram, ORB features, and 3-D size) and transitions directly into dynamic monitoring.

2. **Dynamic 3-D Guard Runtime (`DynamicGuard` — only active monitoring mode)**

   ![Dynamic Tracking & 3-D Safety Shell](docs/dynamic_tracking.png)

   - **Hybrid RGB-D Artifact Tracker (`tracker.py`):** Tracks the registered artifact using `artifact_ref.npz` via ORB feature matching + silhouette template verification + masked `TM_SQDIFF_NORMED` / HSV Bhattacharyya fallback (works for both textured and solid-colour objects).
   - **Concave-Safe Front Depth Lock:** Samples the inner 85% of the tracked box and locks `z_front` to the 3rd percentile of consistent depths with adaptive exponential smoothing, keeping curved/hollow fronts inside the exclusion box.
   - **Occlusion Hold (Anti-Hijack):** When a closer hand/object covers ≥45% of the artifact front (`< z_front - 5 cm`), freezes the tracked box in `OCCLUDED` state so the intruder cannot hijack the tracker and instead triggers `INTRUSION`.
   - **3-D Safety Shell (`DynamicGuard`):** Evaluates $\mathcal{V}_{\text{safety}}(t) \setminus \mathcal{V}_{\text{artifact, padded}}(t)$ inside the projected 2-D convex hull so moving the artifact or camera produces zero false alarms while any strange object inside the moving box triggers `ALARM: INTRUSION`.
   - **Home-Zone Geofence (`home_box`):** Flags `ALARM: OUT_OF_ZONE` if the artifact leaves the original Setup safety box (configurable via `tracking.home_margin_m` and `tracking.home_rule`), or `ALARM: ARTIFACT_LOST` if unrecovered past `lost_timeout_s`.
   - **Return-After-Loss Confirmation (`unconfirmed_after_loss`):** If the artifact stays missing past `lost_timeout_s` (`LOST`) and later returns and is re-identified (`TRACKING`), it stays flagged as **`UNCONFIRMED AFTER LOSS`** (amber box + warning banner) until an operator explicitly clicks **Confirm Artifact** (or presses **`C`** in CLI mode). Brief occlusions (`OCCLUDED` recovering before timeout) do **not** trigger this flag. Active `INTRUSION` / `OUT_OF_ZONE` alarms keep higher priority.
   - **Depth-Occluded 3-Box HUD & System-Datetime Event Logger:** `geometry.draw_box_wireframe(..., depth_m=...)` hides wireframe segments lying behind scene geometry across all three boxes (**Grey** `home_box`, **Cyan/Orange** tracked artifact, **Green/Yellow/Red** moving safety box). `EventLogger` writes local system datetimes (`YYYY-MM-DD HH:MM:SS`) to `events/events.csv` plus `<id>_color.jpg` and `<id>_depth.png` snapshots.

*(Note: the legacy static `Guard` class remains in `detection.py` solely for offline unit and baseline-evaluation tests; runtime CLI and Web UI rely exclusively on `DynamicGuard`.)*

---

## Algorithms & Filters by System Function

Every image-processing filter, computer-vision algorithm, geometric transform, and tracking/state-machine rule used in each module is listed below.

| System Function | Module / Function | Algorithms, Filters & Key Parameters |
|---|---|---|
| **Depth Capture & Hardware Filtering** | `sources.py` — `RealSenseSource` | - Hardware depth-to-RGB alignment: `rs.align(rs.stream.color)`<br>- Active IR projector: `emitter_enabled = 1.0`; D400 `visual_preset = 1.0` (`Default`, preserves depth on dark/matte surfaces)<br>- Edge-preserving **Spatial Filter** (`rs.spatial_filter`): `filter_magnitude = 2.0`, `filter_smooth_alpha = 0.5`, `filter_smooth_delta = 20.0`<br>- EMA **Temporal Filter** (`rs.temporal_filter`): `filter_smooth_alpha = 0.4`, `filter_smooth_delta = 20.0`, `holes_fill = 3.0`<br>- Casts filtered base frames via `.as_depth_frame()` before reading 16-bit depth (`× depth_scale` → metres) |
| **Depth Clean-up & Temporal Stabilization** | `detection.py` — `clean_depth`, `BackgroundModel` | - Invalid/non-positive depth masked to `NaN`<br>- Hole-preserving **3×3 Median Filter**: `cv2.medianBlur(filled, 3)` (restores `NaN` wherever input was invalid or blurred output is `0`, preventing depth-hole false positives)<br>- Per-pixel temporal statistics over `N = 30` static Setup frames: `np.nanmedian` and `np.nanstd` (requires ≥ `min_valid = 3` finite samples) |
| **Markerless 3-D Artifact Extraction** | `artifact.py` — `_find_depth_cutoff`, `_refine_with_grabcut`, `extract_artifact_from_roi`, `with_object_depth`, `compute_safety_box` | - **Depth-gap clustering**: sorts valid ROI depths and splits foreground from backdrop at the first jump `> 0.08 m` beyond `z_ref + 0.02 m`<br>- **Depth-seeded RGB GrabCut**: `cv2.grabCut(..., iterCount=3, mode=cv2.GC_INIT_WITH_MASK)` with a thin probable-background rim along ROI edges; marks definitely-farther depth pixels (`> z_cut`) as `GC_BGD` and near-outliers (`< z_ref - 0.15 m`) as `GC_PR_BGD` while preserving dark-surface depth holes inside the object<br>- **Front-face projection anchoring**: computes 3rd-percentile `z_front`, deprojects exact 2-D foreground mask bounds `(u_min, v_min, u_max, v_max)` via inverse pinhole matrix $K^{-1}$ (zero pixel shift on RGB), and grows strictly backward (`+Z`) by `object_depth_m`<br>- **Asymmetric 3-D safety box**: expands `±left_right_m`, `-top_m`, `+bottom_m` (default `0.0`), and `±front_back_m` (clamped at near Z) |
| **Appearance Reference Capture** | `artifact.py` — `build_artifact_reference` | - Cropped BGR template (`template_bgr`) + binary GrabCut mask (`fg_mask_crop`)<br>- **16×16 Masked HSV Histogram**: `cv2.calcHist` on channels `[H, S]` (`[0, 180, 0, 256]`) with L1 normalization (`cv2.normalize(..., NORM_L1)`)<br>- **ORB Keypoints & Descriptors**: `cv2.ORB_create(nfeatures=500, fastThreshold=10, edgeThreshold=10)` masked by the artifact silhouette; keypoints stored relative to crop centre |
| **Hybrid RGB-D Artifact Tracking** | `tracker.py` — `ArtifactTracker` | - **Front-occlusion detector** (`_is_front_occluded`): checks inner 60% of tracked bbox (`20%..80%`); if ≥45% of valid depth pixels are `< last_z_front - 0.05 m`, holds pose in `OCCLUDED` (prevents intruder hijacking)<br>- **Primary tracker — ORB + Consensus** (`_match_orb`): `cv2.BFMatcher(cv2.NORM_HAMMING)` + **Lowe's ratio test** (`0.75`, min 6 good matches) → **median-displacement inlier consensus** (`dist ≤ 12.0 px`, min 6 inliers) → **silhouette MAD verification** (`1 - MAD/255 × 2.5 ≥ 0.55`)<br>- **Fallback tracker — Template + HSV** (`_match_template_and_hist`): depth-scaled (0.5×–2.0×) 3-channel masked **Normalized Sum of Squared Differences** (`cv2.matchTemplate(..., cv2.TM_SQDIFF_NORMED, mask=mask_3ch)`) fused with **HSV Bhattacharyya histogram similarity** (`cv2.compareHist(..., cv2.HISTCMP_BHATTACHARYYA)`): `0.65 × match_score + 0.35 × hist_sim` (min `0.50`)<br>- **Concave-safe depth lock & smoothing**: samples inner 85% patch within `last_z_front ± 0.25 m`, takes **3rd-percentile** `z_front` (≥15 samples), and applies **adaptive EMA smoothing** (`α = 0.35` when 3-D step `< 6 mm`, `α = 0.85` when moving faster)<br>- **Search windowing**: local padded crop (`max(80 px, 0.8 × max(bw, bh))`) during tracking; full-frame re-acquisition every 5th frame when `OCCLUDED`/`LOST`<br>- **Geofence & loss latch**: checks `home_box.contains(...)` (`centre` or `full` corners rule) and latches `unconfirmed_after_loss = True` when recovering from `LOST` (`lost_dur ≥ lost_timeout_s`) until `confirm_artifact()` is called |
| **3-D Safety Shell Intrusion & Blob Tracking** | `detection.py` — `DynamicGuard`, `extract_blobs`, `CentroidTracker` | - **2-D convex hull gating**: projects the 8 corners of `active_safety_box`, builds `cv2.convexHull` + `cv2.fillConvexPoly`, and only deprojects valid depth pixels inside the hull<br>- **3-D Safety Shell set difference**: $\mathcal{V}_{\text{safety}}(t) \setminus \mathcal{V}_{\text{artifact, padded}}(t)$ with `front_pad = max(depth_floor_m, artifact_pad_m, 0.03 m)` (3 cm floor prevents curved/concave forehead self-triggers)<br>- **Morphological opening**: `cv2.morphologyEx(fg, cv2.MORPH_OPEN, ellipse_3x3)` removes isolated 1–2 px speckle<br>- **Connected components & metric area filter**: `cv2.connectedComponentsWithStats(..., connectivity=8)`; computes real physical surface area in cm² via $\sum Z^2 / (f_x f_y) \times 10^4$ and rejects blobs `< min_blob_area_cm2`<br>- **Persistent blob tracker** (`CentroidTracker`): greedy nearest-centroid matching with **constant-velocity prediction** (`max_distance_px = 80.0`) |
| **3-D Geometry & Depth-Occluded Wireframes** | `geometry.py` — `deproject_points`, `project_points`, `Box.contains`, `draw_box_wireframe` | - **Pinhole deprojection / projection**: vectorised $K^{-1}$ back-projection and $K$ forward projection<br>- **Rigid `SE(3)` transforms**: $T_{\text{world\_cam}}$ rotation + translation and inverse<br>- **3-D oriented box containment**: transforms points to box-local coordinates and checks `|local| ≤ size/2 + eps`<br>- **Depth-occluded edge rasterization**: samples each of the 12 wireframe edges per pixel, compares edge depth `z_edge` against scene depth (`z_edge ≤ depth_m + 0.025 m`), and draws only visible unoccluded segments |
| **Alarm State Machine** | `alarm.py` — `AlarmMachine` | - Timestamp-driven finite-state machine: `IDLE → SUSPECT → ALARM → COOLDOWN`<br>- **Dwell timer** (`dwell_ms`) suppresses transient single-frame spikes; **cooldown timer** (`cooldown_s`) prevents duplicate alarm bursts<br>- Reason priority: `OUT_OF_ZONE` > `ARTIFACT_LOST` > `INTRUSION` |
| **Event Logging & Depth Visualization** | `logger.py` — `EventLogger`; `app.py` — `_colorize_depth` | - Logs local **system datetime** (`datetime.now().strftime("%Y-%m-%d %H:%M:%S")`) alongside frame-based `duration_s`<br>- Saves annotated `<id>_color.jpg` and lossless 16-bit millimetre `<id>_depth.png`<br>- Depth visualization: normalized inverse depth `[0, 3 m]` mapped through **`cv2.COLORMAP_TURBO`** (invalid pixels rendered black) |
| **All-in-One Local Web UI** | `web_ui.py` & `web/index.html` | - Python stdlib `ThreadingHTTPServer` + REST JSON API<br>- Live **MJPEG** streaming (`multipart/x-mixed-replace`, `cv2.imencode(".jpg", quality=82)` for RGB; depth encoded on demand only when Depth View is open)<br>- Client-side HTML5 `<canvas>` drag-to-select ROI mapped 1:1 to source image dimensions<br>- Path-traversal guard via strict regex (`^\d{4}_(color\.jpg|depth\.png)$`) on `/api/events/<filename>` |
| **2-D Baseline (Evaluation Only)** | `baseline2d.py` — `Baseline2DGuard` | - **`cv2.createBackgroundSubtractorMOG2`** colour background subtraction inside the projected box convex hull (`detectShadows=False`, `varThreshold=25.0`) + `3×3` ellipse `MORPH_OPEN` |
| **Legacy Optional Calibration** | `calibration.py` — `marker_pose`, `calibrate_chessboard` | - ArUco marker detection (`DICT_4X4_50`, `CORNER_REFINE_SUBPIX`) + `cv2.solvePnP(..., SOLVEPNP_IPPE_SQUARE)` + `cv2.Rodrigues`<br>- Chessboard intrinsics (`cv2.findChessboardCorners` + `cv2.cornerSubPix` + `cv2.calibrateCamera`) |

### Key Concepts: Blobs, Dwell Timer & Cooldown

These three stages work together right after the **3-D Safety Shell** to separate real physical intrusions from single-pixel or single-frame depth noise:

- **Blob (Spatial Noise Filter — `detection.py`):** A contiguous group of foreground pixels inside the 3-D Safety Shell representing one strange object (e.g., a reaching hand or arm).
  1. A **3×3 elliptical morphological opening** removes isolated 1–2 px depth speckles.
  2. **8-connected components** (`cv2.connectedComponentsWithStats`) groups touching foreground pixels into separate candidate objects (blobs).
  3. Each blob's **real physical surface area in cm²** is computed using $\sum_{p \in \text{blob}} \frac{Z_p^2}{f_x f_y} \times 10^4$, so a hand measures the same area whether the camera is 0.7 m or 1.5 m away. Any blob smaller than `min_blob_area_cm2` (tunable live in the Web UI) is discarded as noise.
  4. Surviving blobs receive persistent IDs (`#1`, `#2`, …) from `CentroidTracker` and are drawn as orange bounding boxes.
- **Dwell Timer (Temporal Noise Filter — `alarm.py`):** `dwell_ms` (e.g., `200 ms` ≈ 6 frames at 30 fps) is how long an alert condition (a valid blob, `OUT_OF_ZONE`, or `ARTIFACT_LOST`) must **continuously persist** before triggering a real alarm:
  - `IDLE → SUSPECT`: on the first frame the condition appears, the safety box turns **yellow** and the dwell timer starts.
  - Transient glitches that clear before `dwell_ms` drop back to `IDLE` with **no alarm**.
  - `SUSPECT → ALARM`: if the condition persists for at least `dwell_ms`, the safety box turns **red**, the beep sounds, and `EventLogger` writes the event to `events/events.csv` (with local system datetime) plus RGB/depth snapshots.
- **Cooldown (`cooldown_s` — `alarm.py`):** After an alarm ends, `ALARM → COOLDOWN → IDLE` briefly suppresses re-triggering so an intruder hovering right on the box boundary does not spam duplicate log entries.

---

## Installation

Requires **Python 3.11+** and [uv](https://docs.astral.sh/uv/).

```bash
# Core dependencies (for Web UI, synthetic & recorded playback)
uv sync

# Include Intel RealSense SDK (pyrealsense2) for live D435 camera
uv sync --extra realsense
```

---

## Running Exhibit Guard

### 1. All-in-One Web UI (Default)
Place the RealSense D435 on a tripod facing the exhibit (roughly **0.6–1.5 m**). No chessboard calibration, ArUco markers, or table-plane fitting is needed.

```bash
# Launch Web UI (opens http://127.0.0.1:8765 automatically)
uv run --extra realsense exhibit-guard

# Or auto-start the RealSense D435 feed immediately
uv run --extra realsense exhibit-guard --source realsense
```

Optional Web UI flags: `--host 127.0.0.1`, `--port 8765`, `--no-browser`, `--no-beep`.

Inside the browser UI:
- **Header:** Choose source (`RealSense D435`, `Synthetic Scenario`, or `Recording Folder`), click **Start / Stop**, toggle **Depth View**, and watch live **FPS**.
- **Setup Tab (auto-opens on first run or via *Re-select Artifact*):** Drag a box on the RGB feed → **Confirm ROI** → 30-frame depth stabilization → tune `Obj Depth (+Z)` and safety margins → **Save & Start Monitoring**.
- **Monitor Tab:** Shows live **Guard Status** (`PROTECTED · CLEAR` / `SUSPECT` / `UNCONFIRMED AFTER LOSS` / `ALARM`), **Artifact Tracking** (`TRACKING XX%` / `OCCLUDED` / `LOST` + `IN HOME ZONE` / `OUT OF ZONE`), the **Confirm Artifact** button when returning from loss, **Re-select Artifact**, **Beep On/Off**, and live **Depth Floor (mm)** / **Min Blob Area (cm²)** sliders.
- **Events Tab:** Lists recorded alarms from `events/events.csv` with system datetime, duration, area, and click-to-preview color + Turbo depth snapshots.

### 2. CLI Modes (Optional)
```bash
# Auto-route (runs OpenCV setup wizard if missing config/artifact_ref, then dynamic guard)
uv run --extra realsense exhibit-guard --mode auto --source realsense

# Force re-registration of the artifact and margins
uv run --extra realsense exhibit-guard --mode setup --source realsense --margin-cm 10

# Dynamic guard directly (requires saved config.yaml + artifact_ref.npz)
uv run --extra realsense exhibit-guard --mode guard --source realsense
```
CLI keyboard controls during monitoring: **`C`** confirms an artifact returned after loss, **`Q`** / **`Esc`** quits. Add `--no-display` for headless operation or `--no-beep` to mute alarms.

### 3. Hardware Diagnostics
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
# In the Web UI: pick "Synthetic Scenario" from the dropdown and click Start
uv run exhibit-guard --source synthetic --scenario poke_side

# Headless recording replay
uv run exhibit-guard --mode guard --source recordings/lab1 --no-display
```

### Record & Replay Sequences
```bash
# Record from D435 (SPACE starts/stops, Q quits)
uv run --extra realsense python tools/record.py --source realsense --out recordings/lab1 --seconds 60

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

- `config.yaml` — intrinsics, `T_world_cam`, saved `artifact` bounds + `margins`, final 3-D safety `box`, detection thresholds, and `tracking` settings (`enabled`, `home_margin_m`, `home_rule`, `artifact_pad_m`, `lost_timeout_s`).
- `background.npz` — 30-frame stabilized depth median & std saved during Setup.
- `artifact_ref.npz` — cropped RGB template, GrabCut mask, 16×16 masked HSV histogram, ORB keypoints/descriptors, 3-D size, and initial front depth (required for `DynamicGuard`).
- `events/events.csv` — `id, start_time, end_time, duration_s, area_cm2, nearest_x_m, nearest_y_m, nearest_z_m, reason` (`start_time`/`end_time` use local system datetime `YYYY-MM-DD HH:MM:SS`).
- `events/<id>_color.jpg` & `events/<id>_depth.png` — triggering colour frame (with depth-occluded 3-D wireframes, alarm reason, and system datetime) and 16-bit millimetre depth frame.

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
| opencv-python | 5.0.0.93 | Image processing, GrabCut, ORB/template tracking, MOG2 baseline, ArUco, MJPEG encoding |
| numpy | 2.4.6 | Vectorised 3-D maths and masking |
| pyyaml | 6.0.4 | Configuration and recording metadata |
| pyrealsense2 (optional) | 2.59.2.11152 | Intel RealSense D435 capture, alignment, spatial/temporal filters |
| pytest (development) | 9.2.0 | Unit, Web UI HTTP, and synthetic-scenario tests |

---

## Layout

```
docs/                    pipeline architecture diagrams (pipeline.png, dynamic_tracking.png)
src/exhibit_guard/       core package (sources, geometry, calibration, artifact, tracker, detection, alarm, logger, baseline2d, app, web_ui)
src/exhibit_guard/web/   single-page offline Web UI (index.html)
tools/                   record.py, check_realsense.py, make_marker.py, make_synthetic.py, calibrate_chessboard.py, evaluate.py, sweep.py
scenarios/               ground-truth files for synthetic scenarios
tests/                   unit, Web UI HTTP, and synthetic-scenario tests
recordings/              recorded sequences (git-ignored)
events/                  alarm log and saved frames (git-ignored)
report/                  report, test table, video (git-ignored)
References/              project brief (git-ignored)
```

---

## Citations

Code taken from tutorials, model zoos or other repositories is listed here and kept separate from our own work.

- None yet.
