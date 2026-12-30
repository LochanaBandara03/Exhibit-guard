# Exhibit Guard

A fail-aware, integrity-protected depth-camera museum alarm. It raises an alarm when something enters a protected **3-D box** around an exhibit, while ignoring people who walk behind or beside it.

CO4204 Computer Vision and Image Processing · Mini Project A3. Design details are in [plan.md](plan.md) and the phased roadmap is in [next_phase_plan.md](next_phase_plan.md).

**Status:** Phases 0–2 hardening and evidence integrity are wired into the runtime, and Phase 3 building blocks (`CoordinateFrames`, `DualFiducialTracker`, 11-state `SystemState` / `HealthMonitor`, `pick_3d_point`, `SetupAuthorizer`) are implemented as unit-tested modules ready for runtime wiring (`130` tests passing, `ruff` clean, GitHub Actions CI active). Remaining: wiring Phase 3 modules into `app.py`/`detection.py`, physical exhibit calibration in `config.yaml`, and lab acceptance tests (`T-HW1..T-HW6`, `D435-T01..T12`, `T-01..T-24`, `MOV/SET/VOL`).

---

## How the Pipeline Works

![Exhibit Guard Pipeline Architecture](docs/pipeline.png)

```mermaid
flowchart TD
    A["DepthSource (D435 / Playback / Synthetic)"] --> B["Stream Health Checks<br/>(timeout, sync skew, frame #, frozen digest, RGB quality)"]
    B --> C["Depth Clean-up<br/>(0.3-5.0 m range bounds, unbiased hole-safe median)"]
    C --> D{"Background Ready?"}
    D -- "No" --> S["SystemState: STARTING"]
    D -- "Yes" --> E["2-D Nearer Filter + NaN BG Rule<br/>(bg_median - max(k·std, floor) | depth ≤ max_box_cam_z)"]
    E --> F["3-D Deprojection & Box Test<br/>(Camera → World frame; CoordinateFrames ready for Phase 3 wiring)"]
    F --> G["Blobs, Tracking & View-Blocked Gate<br/>(fail-closed on off-screen, behind-camera, or low BG coverage)"]
    G --> H["AlarmMachine & AlarmController<br/>(non-blocking audio + visual, command vs ack status)"]
    H -->|"Trigger BEFORE logging"| I["Alarm Output<br/>(winsound / stderr bell / HUD)"]
    H -->|"Isolated try/except"| J["EventLogger & AuditLogger<br/>(OPEN/CLOSED CSV, raw/overlay/pre-dwell, SHA-256, audit.jsonl)"]
    B -. "CameraError" .-> F1["SystemState: FAULT<br/>(retry recovery, HUD banner, audit)"]
    G -. "Blocked / Stale" .-> D1["SystemState: DEGRADED<br/>(N healthy frames → RECOVERY_CHECK → MONITORING)"]
```

### 1. Setup, Calibration & Safety Gates (`--mode setup` / startup)
- Reads aligned 640×480 colour + depth frames and binds factory intrinsics (`K`, optional distortion `dist`, and `device_serial`) from the RealSense D435.
- Validates `config.yaml` strictly: rejects `NaN`/`Inf`, non-orthonormal or reflection matrices (`det != +1`), and out-of-bounds box dimensions (`0.05–5.0 m`).
- Refuses to enter `MONITORING` with placeholder intrinsics/world (`CALIBRATION_REQUIRED`) unless `--allow-placeholder` is explicitly passed.
- Verifies loaded `background.npz` (`median` and `std` shapes) match `(intrinsics.height, intrinsics.width)`.
- Detects printed `DICT_4X4_50` ArUco markers via `solvePnP` with distortion coefficients, reprojection error validation, and duplicate/ambiguous marker rejection.
- Supports dual-fiducial pose tracking (`DualFiducialTracker` in `tracking.py`) and three-frame coordinate separation (`CoordinateFrames` in `geometry.py`: Camera, Scene/World, Exhibit).
- Includes ray-cast 3-D point picking (`pick_3d_point`) with depth-edge ambiguity rejection and salted PBKDF2 PIN-gated authorization (`SetupAuthorizer` in `setup_auth.py`).

### 2. Guard Runtime (`--mode guard`, ≥30 fps @ 640×480)
- **D435 Dual-Stream Health (`sources.py`):** Explicit `timeout_ms` on `wait_for_frames`, RGB/depth sync-skew rejection (`max_sync_skew_ms`), monotonic frame-number checks, subsampled frozen RGB+depth digest detection, sensor option recording, and independent RGB quality checks (brightness, contrast, Laplacian-variance blur) when running on live `--source realsense`.
- **Depth Clean-up (`detection.py`):** Enforces configurable `min_range_m` / `max_range_m` (`0.3–5.0 m` D435 default) and uses a hole-preserving median filter that recomputes the exact valid-only median around holes so zero-fill never biases valid depth downward.
- **2-D Filter & 3-D Box Containment (`detection.py`, `geometry.py`):** Compares against `bg_median - max(k · bg_std, depth_floor_m)`, applies a conservative check for valid depth over `NaN` background pixels (`depth <= max_box_cam_z`), and tests containment inside the trimmed protected volume (`monitored_box(cfg)` shared across `Guard`, HUD, and saved evidence).
- **11-State Fail-Aware Machine (`state.py`):** `STARTING`, `CALIBRATION_REQUIRED`, `SCENE_SETUP`, `EXHIBIT_SELECTION`, `VOLUME_CONFIGURATION`, `RELOCALIZATION_REQUIRED`, `MONITORING`, `DEGRADED`, `ALARM`, `FAULT`, and `RECOVERY_CHECK` (consecutive healthy-frame recovery gate), plus `HealthMonitor` heartbeats and `validate_restart_readiness()`.
- **Non-Blocking Alarm-Before-Log (`alarm.py`, `app.py`):** `AlarmController` coordinates visual (display-only) and daemon-thread audible outputs (Windows `winsound.Beep`; Linux/macOS terminal bell + `stderr`), tracking `requested` vs `acknowledged` status separately. Alarms always trigger **before** `EventLogger.handle()`, and logging errors are isolated with `try/except` so disk or encode failures never suppress an alarm.
- **Maintenance Reset Gate:** Pressing `b` to re-learn the background is blocked by default; pass `--allow-bg-reset` to enable the two-step `b` → `y` confirmation with audit logging.

---

## Installation

Requires **Python 3.11+** and [uv](https://docs.astral.sh/uv/).

```bash
# Core + dev dependencies (synthetic, playback, ruff, pytest)
uv sync

# Include Intel RealSense SDK (pyrealsense2) for live D435 camera
uv sync --extra realsense
```

---

## How to Run

### 1. RealSense D435 Hardware Setup

Mount the D435 on a tripod **0.6–1.5 m** in front of the exhibit, looking down at roughly **30°–45°**.

```bash
# Generate an ArUco marker to print and place flat on the plinth
uv run python tools/make_marker.py --id 0 --out marker_0.png

# Verify USB connection, factory intrinsics, and measure static depth noise
uv run --extra realsense python tools/check_realsense.py --measure-noise 60

# Guided Setup mode (replace 0.10 with your printed marker's measured side length in metres)
uv run --extra realsense exhibit-guard --mode setup --source realsense --marker-size 0.10

# Live Guard mode (add --exhibit-profile to also alarm if the exhibit is removed)
uv run --extra realsense exhibit-guard --mode guard --source realsense --exhibit-profile exhibit_profile.npz
```

**Setup mode walks you through four steps.** The top bar always shows the current step and what to do next, with a checklist on the right. The bottom bar shows only the keys that work at that moment.

1. **Marker:** lay the ArUco marker flat on the plinth, with its edges parallel to the plinth edges, and press `C`. This sets the world frame: origin at the marker, Z up.
2. **Exhibit:** press `E` to freeze a snapshot, then click the exhibit, or drag a rectangle around it. The depth inside the selection is turned into 3-D points, and points within 1 cm of the plinth surface are dropped. A box is fitted around the rest. It is padded on the sides and top (`+`/`-` changes the padding) and stands on the plinth. Press `Enter` to accept. You can fine-tune it with `J/L` (X), `I/K` (Y), `U/O` (Z), `R/F` (rotate) and `1`–`6` (resize).
3. **Background:** remove the marker, step out of view and press `B`. The exhibit stays in place.
4. **Save:** press `S`. This writes `config.yaml`, `background.npz` and `exhibit_profile.npz`.

The guard mode window uses the same layout. The top bar colour gives the state: green for monitoring, yellow for suspect, red for alarm, orange for degraded or view blocked, and purple for fault. The protected box is drawn in the same colour.

Optional flags for Guard mode:
- `--allow-placeholder` — permit `MONITORING` with placeholder intrinsics/world (dev/synthetic runs only).
- `--allow-bg-reset` — enable maintenance `b` + `y` background reset hotkey (logged to `audit.jsonl`).
- `--no-display` — run headlessly without OpenCV windows.
- `--no-beep` — disable audible alarm output.
- `--realtime` — play back recorded sequences at recorded frame intervals.

*(Optional chessboard calibration: `uv run python tools/calibrate_chessboard.py --help`)*

### 2. Offline Usage (No Camera Required)

```bash
# Synthetic scenarios: empty, walk_behind, wave_beside, reach_front, poke_side, reach_above, two_people
uv run exhibit-guard --mode guard --source synthetic --scenario poke_side --allow-placeholder

# Headless synthetic check
uv run exhibit-guard --mode guard --source synthetic --scenario walk_behind --allow-placeholder --no-display

# Record from D435 (SPACE starts/stops, Q quits) and replay offline
uv run --extra realsense python tools/record.py --source realsense --out recordings/lab1 --seconds 60
uv run exhibit-guard --mode guard --source recordings/lab1 --realtime --allow-placeholder

# Regenerate synthetic recordings
uv run python tools/make_synthetic.py
```

### 3. Evaluation & Parameter Sweep

```bash
# Score 3-D Depth Guard on all synthetic scenarios
uv run python tools/evaluate.py --all

# Side-by-side Markdown comparison: 3-D Depth vs naive 2-D MOG2 baseline
uv run python tools/evaluate.py --all --compare

# Generate parameter sensitivity SVG plots in report/
uv run python tools/sweep.py --out-dir report
```

### 4. Interactive UI Console Prototype

Open [docs/ui/index.html](docs/ui/index.html) directly in any browser (no server or build step needed) to explore the **simulated standalone** gallery monitoring console prototype (not yet connected to the Python backend):
- Switch between **Split**, **RGB + box**, and **Depth map** views.
- Simulate **Clear**, **Intrusion**, **Blocked view**, **Camera moved**, and **Camera fault**.
- Click on the scene to test **3-D ray-picking** and ambiguous edge rejection.
- Click **Unlock maintenance** (demo PIN: `2468`) to test PIN-gated lockout, background reset, relocalization confirmation, and live `audit.jsonl` updates.

### 5. Lint & Tests

```bash
uv run --offline ruff check
uv run --offline pytest -q
```

---

## Outputs

- `config.yaml` (+ `config.yaml.sha256`) — intrinsics (with optional `dist`/`device_serial`), `T_world_cam`, optional `exhibit` transform, protected box geometry, and detection thresholds, written atomically.
- `background.npz` (+ `background.npz.sha256`) — learned per-pixel depth median & std, written atomically.
- `events/events.csv` — `id, status (OPEN/CLOSED), start_s, end_s, duration_s, area_cm2, nearest_x_m, nearest_y_m, nearest_z_m, wall_utc, clock_valid, alarm_requested, capture_ok`.
- `events/<id>_color_raw.jpg` — raw unannotated trigger colour frame.
- `events/<id>_color.jpg` — trigger colour frame with trimmed `monitored_box` overlay.
- `events/<id>_depth.png` — 16-bit depth frame at trigger.
- `events/<id>_pre_color.jpg` — pre-dwell frame from the in-memory ring buffer.
- `events/<id>_manifest.json` — SHA-256 checksum manifest for all artifacts in the event.
- `events/audit.jsonl` — append-only, fsynced JSONL audit log (`startup`, `shutdown`, `state_transition`, `background_reset`, `alarm_open`, `alarm_closed`, `storage_fault`, `capture_fault`).

---

## Libraries

Exact versions are pinned in `uv.lock`.

| Library | Version | Used for |
|---|---|---|
| opencv-python | 5.0.0.93 | Image processing, ArUco markers, display |
| numpy | 2.4.6 | Vectorised 3-D maths and masking |
| pyyaml | 6.0.4 | Configuration and recording metadata |
| pyrealsense2 (optional) | 2.59.2.11152 | Intel RealSense D435 capture & alignment |
| pytest (development) | 9.2.0 | Unit, integration, and security regression tests |
| ruff (development) | 0.17.8 | Linting and import/style checks |

---

## Layout

```
.github/workflows/   CI workflow (uv sync, ruff check, pytest)
docs/                pipeline architecture diagram (pipeline.png) and UI prototype (ui/index.html)
src/exhibit_guard/   core package (sources, geometry, calibration, tracking, state, detection,
                     alarm, logger, setup_auth, baseline2d, synthetic, config, app)
tools/               record.py, check_realsense.py, make_marker.py, make_synthetic.py,
                     calibrate_chessboard.py, evaluate.py, sweep.py
scenarios/           ground-truth files for synthetic scenarios
tests/               130 unit, integration, performance, and security regression tests
recordings/          recorded sequences (git-ignored)
events/              alarm log, evidence manifests, and audit.jsonl (git-ignored)
report/              report, test table, video (git-ignored)
References/          project brief (git-ignored)
```

---

## Citations

Code taken from tutorials, model zoos or other repositories is listed here and kept separate from our own work.

- None yet.
