# Exhibit Guard — Security Evaluation & SWOT Analysis

**Date:** 2026-12-18  
**Reference:** [museum_exhibit_guard_security_requirements_attack_surface_updated.md](museum_exhibit_guard_security_requirements_attack_surface_updated.md)  
**Scope:** Static code inspection of [src/exhibit_guard/](src/exhibit_guard), [config.yaml](config.yaml), [tools/](tools), and [plan.md](plan.md).

---

## Executive Summary

The current implementation in [src/exhibit_guard](src/exhibit_guard) is a **clean, well-structured static-camera 3-D depth-alarm prototype** built to satisfy the core course brief ([plan.md](plan.md)). However, when evaluated against [museum_exhibit_guard_security_requirements_attack_surface_updated.md](museum_exhibit_guard_security_requirements_attack_surface_updated.md), there is a **fundamental architectural gap**:

- **Current system assumes:** a fixed camera, a fixed exhibit/plinth, one-time ArUco calibration, a static per-pixel depth background model, keyboard-only 2-D setup, no authentication, and no fail-safe runtime state machine.
- **Security specification requires:** independent camera and exhibit/table motion tracking (Section 16), 3 distinct coordinate frames, interactive 3-D mouse-based exhibit registration, authorised setup controls, an 11-state fail-aware state machine, D435 dual-stream health/sync checks, storage-independent alarming, and tamper-evident event logging.

**Overall readiness against the §13 Minimum Security Baseline (16 items):**
- **Met:** 1 (consistent 3-D coordinate frame used for box storage/testing, though not an independent exhibit frame; plus `REQ-D435-08` no-IMU reliance).
- **Partially Met:** 4 (3-D intrusion test + boundary rule, basic occlusion check, basic alarm trigger, basic event logging).
- **Not Met:** 11 (dynamic camera/exhibit pose, movement separation, 3-D mouse registration, permissions/auth, fail-aware degraded/fault states, storage-independent alarm, atomic/integrity-protected config & logs, restart revalidation).

*(Note: Evaluation is based on static inspection of all source files and configs. A quick `uv run --offline pytest -q` run was started, showed an early failure (`...F`), and was cancelled because it ran long; [README.md](README.md) reports 86 passing tests, which is not independently verified here.)*

---

## Requirement Compliance Matrix

| Objective / Req Group | Status | Evidence & Key Gaps |
|---|---|---|
| **SO-01 / SO-02** Intrusion detection & background rejection (`REQ-DET-01..05`) | **Partially Met** | True 3-D deprojection, world transform, and yaw-oriented box test with explicit inclusive boundary (`<= half + _BOX_EPS`, NaN-safe) in [geometry.py](src/exhibit_guard/geometry.py#L110-L114). Selective 3-D testing + metric area ($Z^2 / (f_x \cdot f_y)$) in [detection.py](src/exhibit_guard/detection.py#L233). **Gaps:** pixels with `NaN` in `bg_model.median` are permanently blind ([detection.py](src/exhibit_guard/detection.py#L381)); no min/max range enforcement; no stale-frame rejection; `clean_depth` fills holes with `0.0` before `cv2.medianBlur` ([detection.py](src/exhibit_guard/detection.py#L20-L23)), biasing depths near holes; `box_margin_m` trims the monitored box height ([detection.py](src/exhibit_guard/detection.py#L347-L348)) while HUD and saved evidence draw the **untrimmed** box ([app.py](src/exhibit_guard/app.py#L54), [logger.py](src/exhibit_guard/logger.py#L93)); `config.yaml` thresholds are still unmeasured placeholders. |
| **SO-03 / SO-12** Coordinate frames & movement separation (`REQ-POSE-*`, `REQ-MOV-*`) | **Not Met** | Only 2 frames exist (camera and static world `T_world_cam`); no exhibit frame ([geometry.py](src/exhibit_guard/geometry.py#L5-L9)). Marker pose is captured once during setup and the marker is removed ([calibration.py](src/exhibit_guard/calibration.py#L27-L44)). No runtime camera pose estimation, relocalisation, or exhibit/table motion separation. `solvePnP` ignores lens distortion (`None`) and skips reprojection-error checks. |
| **SO-04** Configuration integrity (`REQ-CAL-*`, `REQ-VOL-01..04`) | **Minimally Met** | Uses `yaml.safe_load`, frozen dataclasses, positive-dimension checks, and `R @ R.T == I` check ([config.py](src/exhibit_guard/config.py#L90-L98)). **Gaps:** `validate()` does not check `np.isfinite` (`NaN` passes `<= 0` checks) or `det(R) == +1` (allows reflections); no min/max box bounds; no checksums or atomic writes (`Path.write_text` in [config.py](src/exhibit_guard/config.py#L171)); placeholder intrinsics/world only print a warning and still start monitoring ([app.py](src/exhibit_guard/app.py#L276-L277)); `_sync_intrinsics` silently overrides config without checking resolution match against `background.npz` ([app.py](src/exhibit_guard/app.py#L46-L49)); `dist` from chessboard calibration is discarded; pressing `b` in guard mode resets and re-learns the background with no auth, confirmation, or log ([app.py](src/exhibit_guard/app.py#L132-L133)). |
| **SO-05** Fail-aware monitoring & D435 health (`REQ-SEN-*`, `REQ-D435-*`) | **Weakly Met** | `REQ-D435-08` is met (no IMU used). `rs.align(rs.stream.color)` and device `depth_scale` are used ([sources.py](src/exhibit_guard/sources.py#L194-L200)). `is_view_blocked` checks $\ge$ 50% unknown/occluded ROI ([detection.py](src/exhibit_guard/detection.py#L265-L301)). **Gaps:** `view_blocked` is HUD-only text ([app.py](src/exhibit_guard/app.py#L87-L88))—invisible in `--no-display` mode, unlogged, no state transition; returns `False` when `bg_model` is not ready, a box corner is behind the camera (`cam_z <= 0`), or the box is off-screen ([detection.py](src/exhibit_guard/detection.py#L276-L290)). `CameraError` is **uncaught** inside `run_guard` ([app.py](src/exhibit_guard/app.py#L114-L117)), crashing on USB disconnect/timeout. No RGB quality checks, no frozen/repeated-frame detection, no separate RGB vs. depth timestamp-skew check ([sources.py](src/exhibit_guard/sources.py#L209-L225)), no explicit `wait_for_frames` timeout, no profile/emitter locking. `PlaybackSource` ignores `meta["depth_scale_m"]` and hardcodes `0.001` ([sources.py](src/exhibit_guard/sources.py#L54-L55)). |
| **SO-06** Alarm reliability (`REQ-ALM-01..04`) | **Weakly Met** | Clean, deterministic `AlarmMachine` (`IDLE -> SUSPECT -> ALARM -> COOLDOWN`) in [alarm.py](src/exhibit_guard/alarm.py#L23-L104). **Gaps:** **violates `REQ-ALM-02`**—`logger.handle()` runs *before* `_beep()` ([app.py](src/exhibit_guard/app.py#L121-L125)), so a storage failure/stall blocks the alarm. `_beep()` uses Windows-only `winsound.Beep(1000, 150)` inside `except Exception: pass` ([app.py](src/exhibit_guard/app.py#L20-L26)), silently doing nothing on Linux/macOS and blocking the main loop for 150 ms. No GPIO/hardware output, readback, or `FAULT` state. |
| **SO-07 / SO-10** Evidence integrity & auditability (`REQ-LOG-01..06`) | **Weakly Met** | Saves color JPEG, 16-bit depth PNG, and CSV row ([logger.py](src/exhibit_guard/logger.py#L36-L130)). **Gaps:** `_existing_next_id` counts CSV lines (`len(rows)`, [logger.py](src/exhibit_guard/logger.py#L46-L51)), so deleting a row causes ID collisions and overwrites images; CSV row is written only on event **end** (crash/power loss leaves orphaned images); uses raw sensor/relative `timestamp` instead of wall-clock UTC + validity flag; `cv2.imwrite` return values are unchecked ([logger.py](src/exhibit_guard/logger.py#L111-L113)); saves only the *annotated* post-dwell frame (no raw frame, no ring buffer); no checksums, atomic writes, disk-space checks, or audit log for faults/config changes. |
| **SO-08 / SO-09** Runtime & recovery integrity (`REQ-RUN-01..05`, §7) | **Not Met** | Only 4 alarm states; missing the 11-state system machine (`STARTING`, `CALIBRATION_REQUIRED`, `MONITORING`, `DEGRADED`, `FAULT`, `RECOVERY_CHECK`, etc.). Reports `IDLE` while learning background ([detection.py](src/exhibit_guard/detection.py#L366)). No heartbeats, watchdog, queue/drop tracking, timestamp monotonicity checks, or post-restart revalidation. |
| **SO-11** Exhibit registration & 3-D setup (`REQ-ID-*`, `REQ-REG-*`, `REQ-SET-*`, `REQ-VOL-05..09`) | **Not Met** | No exhibit recognition, pose tracking, or 3-D registration modules. Setup is a 2-D OpenCV wireframe view with keyboard nudging ([app.py](src/exhibit_guard/app.py#L141-L251))—no 3-D scene viewer or mouse picking. No user authentication/roles or confirmation prompts before overwriting config (`s` saves immediately). |

---

## SWOT Analysis

### Strengths (Internal, Positive)
- **Clean, modular architecture:** Hardware access is isolated behind the `DepthSource` protocol ([sources.py](src/exhibit_guard/sources.py#L46-L51)); `Guard`, `AlarmMachine`, and `EventLogger` are decoupled from OpenCV UI code, making hardening straightforward.
- **Genuine 3-D intrusion math:** Uses true deprojection, rigid transforms, yaw-oriented 3-D box containment, an explicit inclusive boundary rule (`_BOX_EPS`), and NaN-safe evaluation—correctly separating background movement behind the exhibit from intrusions.
- **Performance- and noise-conscious pipeline:** Selective 3-D deprojection (only on pixels nearer than the background), distance-invariant metric blob area filtering ($Z^2 / (f_x f_y)$), and per-pixel median/std background modeling.
- **Sound D435 fundamentals:** Aligns depth to color via `rs.align(rs.stream.color)`, reads factory intrinsics and device `depth_scale`, and does not rely on an onboard IMU (`REQ-D435-08`).
- **Strong offline testing & evaluation harness:** Includes 7 synthetic scenarios, a record/replay format, a naive 2-D MOG2 baseline ([baseline2d.py](src/exhibit_guard/baseline2d.py)), evaluator ([tools/evaluate.py](tools/evaluate.py)), parameter sweep, chessboard calibration tool, and D435 noise-check script ([tools/check_realsense.py](tools/check_realsense.py)).

### Weaknesses (Internal, Negative)
- **Static-world design vs. Section 16 requirements:** Completely lacks camera-pose tracking, exhibit/table tracking, an exhibit coordinate frame, exhibit recognition, and 3-D mouse-based registration.
- **Not fail-aware:** `view_blocked` is a cosmetic HUD warning only (and returns `False` when the box is behind/outside the view); `CameraError` crashes the process; RGB-only obstruction, frozen frames, and RGB/depth timestamp skew are undetected.
- **Zero access control or setup safeguards:** No authentication/roles, no confirmation before saving, and an unauthenticated `b` hotkey resets the background mid-monitoring.
- **Validation & geometry bugs:** `NaN` values and improper reflections (`det(R) = -1`) pass `config.validate()`; placeholder configs only warn instead of blocking guard mode; `box_margin_m` creates a mismatch between the monitored volume and the drawn/saved wireframe; `background.npz` shape/resolution is never verified against active intrinsics; lens distortion is dropped.
- **Fragile alarm & evidence path:** Logging runs *before* the alarm (violating `REQ-ALM-02`); `_beep()` is Windows-only, blocking (150 ms), and silently swallows errors; no hardware alarm output or readback; CSV rows are written only when an intrusion ends; `cv2.imwrite` failures are ignored; line-count IDs can collide/overwrite; no wall-clock timestamps, raw frames, checksums, disk-space checks, or audit logs.
- **Unverified hardware calibration:** [config.yaml](config.yaml) still holds placeholder intrinsics, identity `T_world_cam`, and unmeasured detection thresholds; hardware tasks (`T-HW1..T-HW6`) and CI/linting remain incomplete.

### Opportunities (External / Strategic)
- **High-impact, low-effort hardening ("Phase 1"):** A small set of focused edits (alarm-before-log, non-blocking `AlarmController`, catching `CameraError`, promoting `view_blocked` to `DEGRADED`, blocking placeholder configs, fixing `validate()`, atomic/hashed saves, immediate CSV-start writes, per-stream D435 timestamp checks, gating `b`) immediately resolves most Critical/High implementation flaws without changing the core vision algorithm.
- **Reusable evaluation harness for security tests:** `SyntheticSource`, `PlaybackSource`, and `evaluate.py` can be extended directly to automate security tests (`T-01..T-24`, `D435-T01..T12`, `MOV-T01..T07`).
- **Incremental path to dynamic tracking:** Before attempting full markerless 3-D registration (e.g., Open3D FPFH + ICP), adding persistent fiducials/ArUco anchors on both the room/stand and the plinth can cleanly separate camera motion from exhibit/table motion with high reliability.
- **3-D interactive setup via lightweight libraries:** Plugging `open3d` or a web-based viewer (e.g., `viser`) onto `DepthSource` enables 3-D point-cloud visualization, ray-cast mouse picking, and multi-view box editing (§16.2–16.3).
- **Clearer hardware/scope alignment:** If markerless 6-DoF tracking on a single IMU-less D435 exceeds project scope or reliability limits, formally constraining the operating concept (fixed/tamper-checked mount + fiducial, or upgrading to a D435i) aligns with §16.10.

### Threats (External / Adversarial / Environmental)
- **Trivial spatial bypass (`AT-04`, `AT-14`):** Nudging/rotating the D435 tripod or moving the exhibit/table silently shifts the physical scene relative to the static `T_world_cam` and `BackgroundModel`, creating blind spots or persistent false alarms.
- **Background poisoning (`AT-07`, `AT-16`):** Pressing `b` during monitoring—or placing an object/hand in view during the initial 30-frame startup learning—absorbs it into the permanent background model.
- **Silent sensing denial (`AT-01`, `AT-02`, `D435-T04/T05`):** Covering the RGB lens goes unnoticed; covering the depth lens or box triggers no fault state/alert in headless mode; unplugging USB or stalling frames crashes `run_guard` silently.
- **D435 physical limitations:** No onboard IMU (fast motion causes blur/tracking loss); reflective glass, dark/texture-poor surfaces, and competing IR/sunlight create depth holes—and holes present during background learning remain permanently blind; objects inside the D435 minimum range (~0.3 m) yield invalid depth.
- **Evidence loss & alarm suppression (`AT-08`, `AT-09`, `AT-10`, `AT-11`):** Exhausting disk space fails/blocks `logger.handle()`, which also suppresses `_beep()`; deleting a CSV row overwrites future evidence via ID collision; power loss during an intrusion drops the CSV record; quick pokes (<200 ms), single-frame depth flicker during dwell, or re-entry during the 2 s cooldown evade detection/logging.
- **Platform fragility:** Running on a Linux lab machine silently disables the only audible alarm (`winsound`).

---

## Recommended Priority Roadmap

1. **P0 — Immediate safety fixes (before any demo/test):**
   - Trigger the alarm **before** `logger.handle()`, wrap logging in `try/except`, and make the alarm non-blocking and cross-platform (plus a hardware/fault interface).
   - Catch `CameraError` inside `run_guard` and transition to an explicit `FAULT`/`DEGRADED` state; promote `view_blocked` (and off-screen/behind-camera box corners) into `DEGRADED` with audible/logged indication.
   - Refuse to start guard mode when `intrinsics.source == "placeholder"` or `world.source == "placeholder"` (unless an explicit `--allow-placeholder` dev flag is passed).
   - Fix `config.validate()` (`np.isfinite`, `det(R) == +1`, sane min/max bounds), remove/confirm the `b` hotkey in guard mode, and align the drawn/saved box wireframe with the `box_margin_m`-trimmed box.

2. **P1 — D435 health, evidence & config integrity:**
   - Track independent RGB and depth timestamps/frame numbers in `RealSenseSource`, reject skewed/stale/repeated pairs, add RGB quality checks, and detect `background.npz` shape mismatch.
   - Upgrade `EventLogger`: UUIDs or `max(id)+1`, write CSV row on event *start* (update on end), record wall-clock UTC timestamp, check `cv2.imwrite` return values, save raw unannotated frames alongside overlays, add disk-space checks, and create an audit log for faults/config changes.
   - Use atomic writes + SHA-256 checksums for `config.yaml` and `background.npz`; execute hardware calibration (`T-HW1..T-HW6`) to replace placeholder thresholds.

3. **P2 — Section 16 architecture (requires scope decision):**
   - Implement the full 11-state system state machine with restart revalidation and local role/password-gated setup.
   - Separate camera, world, and exhibit coordinate frames; add continuous pose tracking + relocalisation (fiducial-based or RGB-D odometry + 3-D registration).
   - Build the interactive 3-D scene viewer with ray-cast mouse picking, refinement, confirmation, and multi-view 3-D box editing.
