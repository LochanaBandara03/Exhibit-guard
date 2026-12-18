# Exhibit Guard — Next Phase Implementation Plan

**Date:** 2026-12-18  
**References:** [plan.md](plan.md), [task.md](task.md), [security_evaluation_swot.md](security_evaluation_swot.md), [museum_exhibit_guard_security_requirements_attack_surface_updated.md](museum_exhibit_guard_security_requirements_attack_surface_updated.md)  
**Goal:** Define a phased, actionable engineering roadmap from the current static-camera prototype to a fail-aware, integrity-protected system aligned with the security specification and existing team roles:
- **Role A — Capture & geometry:** [sources.py](src/exhibit_guard/sources.py), [geometry.py](src/exhibit_guard/geometry.py), [calibration.py](src/exhibit_guard/calibration.py), [tools/record.py](tools/record.py)
- **Role B — Detection & alarm:** [detection.py](src/exhibit_guard/detection.py), [alarm.py](src/exhibit_guard/alarm.py), parameter calibration
- **Role C — Application & evaluation:** [app.py](src/exhibit_guard/app.py), [logger.py](src/exhibit_guard/logger.py), [config.py](src/exhibit_guard/config.py), [baseline2d.py](src/exhibit_guard/baseline2d.py), [tools/evaluate.py](tools/evaluate.py)

---

## Phase 0 — Baseline Stabilization (Prerequisite)

Before implementing security hardening or architectural changes, stabilize the existing baseline and tooling from [task.md](task.md):

1. **Resolve existing test failure:** Run `uv run --offline pytest` to completion and investigate/fix the early failure (`...F`) observed during the interrupted test run. Confirm all unit and synthetic-scenario tests pass cleanly.
2. **Complete `T0.2` (CI workflow) & `T0.3` (linting/formatting):** Add `ruff` as a dev dependency with `[tool.ruff]` in [pyproject.toml](pyproject.toml) and a GitHub Actions workflow running `uv sync`, `uv run ruff check`, and `uv run pytest` so every hardening change is continuously verified.

---

## Phase 1 — Critical Safety & Fail-Awareness Hardening (P0, No New Dependencies)

Target the highest-severity gaps in [security_evaluation_swot.md](security_evaluation_swot.md) using only existing Python/NumPy/OpenCV dependencies.

### P1.1 Alarm Reliability & Non-Blocking Output
- **Owners:** B, C
- **Target files:** [alarm.py](src/exhibit_guard/alarm.py), [app.py](src/exhibit_guard/app.py)
- **Changes:**
  - Introduce an `AlarmController` abstraction supporting audible, visual, and extensible hardware (GPIO/relay) outputs, plus an explicit `AlarmState.FAULT` state (`REQ-ALM-03`, `REQ-ALM-04`).
  - Move audible playback off the main frame loop (worker thread or non-blocking backend) and add cross-platform support (Windows `winsound`; Linux/macOS non-silent fallback/stderr alert) instead of `except Exception: pass` in `_beep()` ([app.py](src/exhibit_guard/app.py#L20-L26)).
  - Reorder `run_guard` ([app.py](src/exhibit_guard/app.py#L121-L125)) so the alarm triggers **before** `logger.handle()`, and wrap `logger.handle()` in `try/except` so disk or encoding failures never block or suppress the alarm (`REQ-ALM-02`).
  - Track alarm command status separately from output feedback/acknowledgement status (`REQ-ALM-03`).

### P1.2 Explicit Fail-Aware System State Machine
- **Owners:** B, C
- **Target files:** new `src/exhibit_guard/state.py`, [detection.py](src/exhibit_guard/detection.py), [app.py](src/exhibit_guard/app.py)
- **Changes:**
  - Add a `SystemState` enum covering `STARTING`, `CALIBRATION_REQUIRED`, `MONITORING`, `DEGRADED`, `ALARM`, `FAULT`, and `RECOVERY_CHECK` (designed for clean extension to the 11 states in Phase 3; `REQ-RUN-01`, §7).
  - Report `STARTING` instead of `AlarmState.IDLE` while `bg_model` is still learning ([detection.py](src/exhibit_guard/detection.py#L362-L377)).
  - Catch `CameraError` inside `run_guard` ([app.py](src/exhibit_guard/app.py#L114-L117)): transition to `FAULT`, surface a visible/audible/logged fault indication, and attempt controlled recovery instead of crashing the process (`REQ-SEN-01`, `REQ-RUN-05`).
  - Promote `view_blocked` from HUD-only text ([app.py](src/exhibit_guard/app.py#L87-L88)) to `DEGRADED` with headless stdout/stderr alerts, fault logging, and a recovery gate requiring $N$ consecutive healthy frames before returning to `MONITORING` (`REQ-SEN-03`).
  - Fix `is_view_blocked` ([detection.py](src/exhibit_guard/detection.py#L276-L290)) to fail closed (`True` or an explicit `unobservable` flag) whenever `cam_corners[:, 2] <= 0` or `total == 0` (box behind the camera or outside the field of view).

### P1.3 Configuration & Calibration Safety Gates
- **Owners:** A, C
- **Target files:** [config.py](src/exhibit_guard/config.py), [app.py](src/exhibit_guard/app.py), [detection.py](src/exhibit_guard/detection.py), [logger.py](src/exhibit_guard/logger.py)
- **Changes:**
  - Refuse to enter `MONITORING` if `intrinsics.source == "placeholder"` or `world.source == "placeholder"` ([app.py](src/exhibit_guard/app.py#L276-L277)); transition to `CALIBRATION_REQUIRED` unless an explicit `--allow-placeholder` dev flag is passed (`REQ-CAL-01`, `REQ-VOL-04`).
  - Harden `config.validate()` and `_matrix4()` ([config.py](src/exhibit_guard/config.py#L90-L98), [config.py](src/exhibit_guard/config.py#L138-L150)): reject `NaN`/`Inf` with `np.isfinite`, enforce `np.linalg.det(rot) ≈ +1.0` (reject improper reflections), and enforce min/max box dimension bounds (e.g., `0.05 m` to `5.0 m`) (`REQ-CAL-03`, `REQ-VOL-01`).
  - Verify loaded `background.npz` shape matches `(intrinsics.height, intrinsics.width)` before monitoring; enter `CALIBRATION_REQUIRED`/`FAULT` on mismatch rather than failing mid-frame.
  - Gate or remove the unauthenticated `b` background-reset hotkey in `run_guard` ([app.py](src/exhibit_guard/app.py#L132-L133)) behind a controlled maintenance transition, explicit confirmation, and audit log entry (`REQ-VOL-02`, `REQ-VOL-09`).
  - Fix the `box_margin_m` visual/evidence mismatch: draw the actual trimmed monitored volume (`Guard.box`, [detection.py](src/exhibit_guard/detection.py#L347-L348)) in `_draw_guard_hud` ([app.py](src/exhibit_guard/app.py#L54)) and `EventLogger._save_frames` ([logger.py](src/exhibit_guard/logger.py#L93)).

### P1.4 Detection Robustness Quick Fixes
- **Owner:** B
- **Target files:** [detection.py](src/exhibit_guard/detection.py), [alarm.py](src/exhibit_guard/alarm.py)
- **Changes:**
  - Enforce configurable `min_range_m` / `max_range_m` (e.g., D435 `0.3 m`–`5.0 m`) in `clean_depth` / `Guard.process` so out-of-range measurements cannot be trusted (`REQ-D435-10`, `D435-T12`).
  - Fix hole-biased median filtering in `clean_depth` ([detection.py](src/exhibit_guard/detection.py#L20-L23)) so zero-filled holes do not pull neighboring valid depth pixels downward.
  - Address permanent blind spots where `bg_model.median` is `NaN` ([detection.py](src/exhibit_guard/detection.py#L381)): track valid background-model coverage within the box ROI (enter `DEGRADED` if insufficient) and define a conservative rule for valid foreground points appearing over `NaN` background pixels.
  - Enforce timestamp monotonicity and maximum permitted frame age across `Guard.process` and `AlarmMachine.update` (`REQ-DET-03`, `REQ-RUN-03`).

---

## Phase 2 — D435 Stream Health, Evidence Integrity & Hardware Validation (P1)

### P2.1 D435 Dual-Stream Monitoring & Calibration Binding
- **Owner:** A
- **Target files:** [sources.py](src/exhibit_guard/sources.py), [calibration.py](src/exhibit_guard/calibration.py), [config.py](src/exhibit_guard/config.py)
- **Changes:**
  - Extend `Frame` with optional backward-compatible metadata (`color_timestamp`, `depth_timestamp`, `color_frame_number`, `depth_frame_number`, `device_serial`).
  - Update `RealSenseSource.read()` ([sources.py](src/exhibit_guard/sources.py#L209-L225)) to pass an explicit `timeout_ms` to `wait_for_frames`, reject pairs exceeding `max_sync_skew_ms`, detect stale/frozen/repeated frames (frame number + lightweight image checksum/diff), and verify active stream profile/resolution/depth scale (`REQ-D435-01..07`).
  - Lock or record sensor options (exposure, IR emitter state) during monitoring and bind saved calibration to `device_serial` and `(width, height)` (`REQ-CAL-02`, `REQ-D435-07`).
  - Add independent RGB image-quality checks (brightness, contrast, blur via Laplacian variance) so an occluded/dark/overexposed RGB feed flags `DEGRADED` (`REQ-D435-01`, `D435-T04`).
  - Fix `PlaybackSource.read()` ([sources.py](src/exhibit_guard/sources.py#L170)) to scale depth using `meta["depth_scale_m"]` instead of hardcoded `0.001` (`mm_to_m` at [sources.py](src/exhibit_guard/sources.py#L54-L55)).
  - Store optional distortion coefficients (`dist`) in `Intrinsics`; update `calibration.marker_pose()` ([calibration.py](src/exhibit_guard/calibration.py#L27-L44)) to pass `dist`, validate `solvePnP` reprojection error, and reject ambiguous multi-marker detections when `marker_id` is `None`.

### P2.2 Evidence Integrity & Audit Logging
- **Owner:** C
- **Target files:** [logger.py](src/exhibit_guard/logger.py), [config.py](src/exhibit_guard/config.py)
- **Changes:**
  - Replace line-count ID allocation (`len(rows)` in `_existing_next_id`, [logger.py](src/exhibit_guard/logger.py#L46-L51)) with `max(id) + 1` or UUID4 so row deletions cannot cause ID collisions or image overwrites (`REQ-LOG-01`).
  - Write event records immediately upon trigger (`status=OPEN`) and update/append completion on end (`status=CLOSED`) so unexpected shutdowns never leave orphaned frames without a log entry (`REQ-LOG-05`).
  - Record wall-clock ISO-8601 UTC timestamps plus a clock-validity flag alongside frame timestamps (`REQ-LOG-02`, §6.9 #11).
  - Check `cv2.imwrite` return values ([logger.py](src/exhibit_guard/logger.py#L111-L113)), save raw unannotated frames (`<id>_color_raw.jpg`) alongside box overlays, and record `alarm_requested` separately from `capture_ok` (`REQ-LOG-03`).
  - Add a short in-memory frame ring buffer so the initial pre-dwell intrusion frame is preserved alongside the trigger frame (§6.9 #3).
  - Monitor free disk space before writing and surface a storage-exhaustion fault without suppressing alarms (`REQ-LOG-04`).
  - Use atomic file writes (`tmp` → `fsync` → `os.replace`) and SHA-256 checksums/manifests for `config.yaml`, `background.npz`, and event artifacts (`REQ-CAL-03`, `REQ-VOL-03`, `REQ-LOG-05`).
  - Add an append-only local audit log (`events/audit.jsonl`) recording startups/shutdowns, state transitions, sensor/storage faults, calibration updates, and config changes (`SO-10`, `REQ-SEN-04`, `REQ-CAL-04`).

### P2.3 Security Tests & Hardware Calibration
- **Owners:** A, B, C
- **Target files:** `tests/`, `tools/`, `scenarios/`, [config.yaml](config.yaml)
- **Changes:**
  - Add automated unit/integration tests for: `NaN`/reflection/out-of-bounds configs, placeholder rejection, alarm-before-log under simulated `OSError`, `CameraError` → `FAULT`, `view_blocked` & behind-camera → `DEGRADED`, frozen frames, RGB/depth timestamp skew, CSV ID collision resistance, `imwrite` failure, low disk space, and intrusion across all 6 box faces, 12 edges, and 8 corners (`REQ-DET-04`).
  - Execute hardware tasks `T-HW1..T-HW6` alongside physical security tests `D435-T01..T12` and `T-01..T-15`.
  - Replace all placeholder values in [config.yaml](config.yaml) with measured, justified parameters (`REQ-DET-05`).

---

## Phase 3 — Dynamic Movement & Interactive 3-D Setup (P2, Section 16)

### Architecture Decision Gate (Required Before Implementation)
Section 16 requires separating camera motion from exhibit/table motion and supporting mouse-based 3-D exhibit selection on an IMU-less D435. Before writing Phase 3 code, the team must select one tracking strategy:

| Option | Approach | Pros | Cons / Risks |
|---|---|---|---|
| **Option A (Recommended)** | **Dual-fiducial anchored tracking:** persistent room/stand ArUco anchor(s) for `T_world_cam`, plus plinth/exhibit ArUco anchor(s) for `T_world_exhibit`. | Deterministic, low-compute, high pose confidence, cleanly separates camera vs. table motion on an IMU-less D435. | Requires unobscured fiducial markers; tracks exhibit-on-plinth unless marker is on exhibit base. |
| **Option B** | **Markerless hybrid:** RGB-D visual/depth odometry (e.g., `open3d`) + cropped point-cloud FPFH/ICP registration. | No persistent markers required in scene. | Higher CPU/GPU load; prone to drift, local minima, and false matches on symmetric/texture-poor exhibits (§16.10). |
| **Option C** | **Hardware-assisted:** Upgrade to **D435i** (IMU) or add a tamper-evident mount switch + Option A. | Direct inertial cue for camera motion vs. exhibit motion. | Requires hardware change (`D435i` is a different model per §15.2 #6). |

### Phase 3 Work Breakdown (Contingent on Decision Gate)
- **P3.1 Three-frame coordinate model (`geometry.py`, `config.py`):** Explicitly separate **Camera**, **Scene/World**, and **Exhibit** frames; define and store the protected volume in the **Exhibit** frame and transform observations into the exhibit frame before containment testing (§8 Coordinate-frame rule, `REQ-MOV-03`).
- **P3.2 Independent pose tracking & movement separation (`CameraPoseEstimator`, `ExhibitRecognizer`, `ExhibitPoseTracker`, `PoseRegistration`):** Estimate camera and exhibit transforms independently, validate inlier counts/residuals/plausible rigid deltas, reject ambiguous matches, and enter `RELOCALIZATION_REQUIRED` or `DEGRADED` on uncertainty without overwriting the exhibit frame or redefining the box (`REQ-MOV-01..04`, `REQ-ID-01..04`, `REQ-REG-01..04`).
- **P3.3 Authorised interactive 3-D setup & mouse picking (`SceneViewer`, `ExhibitRegistrationManager`, `ProtectedVolumeManager`):** Replace the 2-D keyboard wireframe setup with a 3-D point-cloud/mesh viewer (e.g., `open3d` or `viser`), ray-cast mouse picking (`§16.9`), ambiguity checks against adjacent table/background points, multi-view 3-D box preview/editing, and local role/PIN-gated confirmation (`REQ-SET-01..05`, `REQ-VOL-05..09`).
- **P3.4 Full 11-state machine & restart revalidation (`SystemStateManager`, `HealthMonitor`):** Implement all 11 states from §7 (`STARTING`, `CALIBRATION_REQUIRED`, `SCENE_SETUP`, `EXHIBIT_SELECTION`, `VOLUME_CONFIGURATION`, `RELOCALIZATION_REQUIRED`, `MONITORING`, `DEGRADED`, `ALARM`, `FAULT`, `RECOVERY_CHECK`), task heartbeats, and mandatory post-restart pose/calibration/volume validation (`REQ-RUN-01..05`).
- **P3.5 Section 16 validation suite:** Execute physical tests `MOV-T01..T07`, `SET-T01..T04`, `VOL-T01..T04`, and `T-16..T-24`, measuring pose error, relocalisation rate, and tracking-loss detection latency (§10).

---

## Summary & Traceability

| Phase / Task | Priority | Owner | Key Target Files | New Dependencies | Requirements Covered |
|---|---|---|---|---|---|
| **P0** Baseline Stabilization | Prereq | All | [pyproject.toml](pyproject.toml), `tests/`, `.github/workflows/` | `ruff` (dev) | `T0.2`, `T0.3`, clean baseline |
| **P1.1** Alarm Reliability | P0 | B, C | [alarm.py](src/exhibit_guard/alarm.py), [app.py](src/exhibit_guard/app.py) | None | `REQ-ALM-01..04` |
| **P1.2** Fail-Aware State Machine | P0 | B, C | `state.py`, [detection.py](src/exhibit_guard/detection.py), [app.py](src/exhibit_guard/app.py) | None | `REQ-SEN-01..03`, `REQ-RUN-01..05` |
| **P1.3** Config & Setup Gates | P0 | A, C | [config.py](src/exhibit_guard/config.py), [app.py](src/exhibit_guard/app.py), [logger.py](src/exhibit_guard/logger.py) | None | `REQ-CAL-01/03`, `REQ-VOL-01/02/04/09` |
| **P1.4** Detection Quick Fixes | P0 | B | [detection.py](src/exhibit_guard/detection.py), [alarm.py](src/exhibit_guard/alarm.py) | None | `REQ-DET-03`, `REQ-D435-10`, `REQ-RUN-03` |
| **P2.1** D435 Health & Calibration | P1 | A | [sources.py](src/exhibit_guard/sources.py), [calibration.py](src/exhibit_guard/calibration.py), [config.py](src/exhibit_guard/config.py) | None | `REQ-CAL-02/04`, `REQ-D435-01..08` |
| **P2.2** Evidence & Audit Log | P1 | C | [logger.py](src/exhibit_guard/logger.py), [config.py](src/exhibit_guard/config.py) | None | `REQ-LOG-01..06`, `REQ-SEN-04`, `SO-10` |
| **P2.3** Security Tests & HW Cal | P1 | A, B, C | `tests/`, `tools/`, [config.yaml](config.yaml) | None | `REQ-DET-04/05`, `T-01..T-15`, `D435-T01..T12` |
| **P3.1–P3.5** Dynamic Pose & 3-D UI | P2 | A, B, C | `geometry.py`, `calibration.py`, `detection.py`, `app.py`, new pose/UI modules | TBD (e.g., `open3d` / `viser` if Option B/3-D UI) | `REQ-MOV-*`, `REQ-ID-*`, `REQ-REG-*`, `REQ-SET-*`, `REQ-VOL-05..08`, `T-16..T-24` |

---

## Verification & Definition of Done

### Verification Commands
```bash
# Unit & security regression suite
uv run --offline pytest

# Linting & formatting
uv run ruff check

# Synthetic evaluation & 2-D baseline comparison
uv run python tools/evaluate.py --all --compare

# RealSense D435 health & depth-noise baseline (lab hardware)
uv run --extra realsense python tools/check_realsense.py --measure-noise 60
```

### Exit Criteria by Phase
- **Phase 0 Done When:** `uv run --offline pytest` and `uv run ruff check` both exit `0` with zero failures/warnings.
- **Phase 1 Done When:** Alarm activates under simulated `EventLogger` failure; camera disconnect enters `FAULT`; obstructed/off-screen box enters `DEGRADED`; placeholder configs cannot enter `MONITORING`; `NaN`/reflection configs are rejected; HUD and saved evidence match `Guard.box`.
- **Phase 2 Done When:** D435 stream skew, frozen frames, and RGB-only/depth-only obstruction are detected and logged; `config.yaml` and `background.npz` have verified integrity and measured hardware parameters (`T-HW1..T-HW6`); `events.csv`, raw/overlay images, and `audit.jsonl` survive interrupted writes and row deletions without ID collisions; `T-01..T-15` and `D435-T01..T12` pass.
- **Phase 3 Done When:** Architecture decision is approved; all 16 items of the §13 Minimum Security Baseline are checked off; `MOV-T01..T07`, `SET-T01..T04`, `VOL-T01..T04`, and `T-16..T-24` pass within defined tolerances.
