# Tasks

Software work that needs **no camera or lab time**, grouped into five tasks. Design details are in [plan.md](plan.md). Roles A, B, C are from plan.md Section 7.

Each sub-item keeps its original ID so the hardware tasks and commit messages can still refer to it. A top-level task is ticked only when every sub-item under it is ticked and its "Done when" is true.

Tick a box only when its "Done when" is true. Add new tasks at the bottom of the right section.

## The enabling idea

Almost everything can be built and tested against **synthetic depth frames** (S1) and, later, **recorded files** (S3). The camera is then only needed for capture, for measuring real depth noise, and for the final tests. Real data must always replace synthetic data before any parameter is fixed.

Rule: the synthetic scene is for proving the logic is correct. It is **not** evidence for the report. Test results in the report come from real recordings only.

## Task 1. Geometry, config and calibration (Owner: A)

Done when: every sub-item below is ticked. The geometry tests are unit tests with no camera.

- [x] **Task 1 complete**
  - [x] **T0.4** Decide a frame convention and write it at the top of `geometry.py`: units are metres, camera frame is X right, Y down, Z forward (the RealSense convention), world frame is X, Y on the plinth plane and Z up. Done when: stated once and every function docstring refers to it.
  - [x] **T1.1 `config.py` and `config.yaml`**: dataclasses for intrinsics, world transform, box (centre, size, yaw), and every detection parameter; load, validate and save. Done when: a round-trip load/save test passes and a missing key gives a clear error.
  - [x] **T1.2 Default intrinsics**: store an approximate pinhole model for 640x480 (fx = fy about 600 to 620, cx = 320, cy = 240) as a **placeholder**, clearly marked "replace with the real camera's values". Done when: config has `intrinsics.source: placeholder` and the app prints a warning while it is still `placeholder`.
  - [x] **T1.3 Deprojection**: vectorised `depth_to_points(depth_m, K)` returning an (H, W, 3) array, with zero depth giving NaN. Done when: tests check a known pixel/depth pair by hand and a 640x480 frame takes under 10 ms.
  - [x] **T1.4 Transforms**: 4x4 rigid transform helpers (build, invert, apply, compose). Done when: tests check inverse(T) · T = I and a known 90° rotation.
  - [x] **T1.5 Box model**: a box with centre, size and yaw in the world frame; `contains(points_world)`; the 8 corners. Done when: tests cover points inside, outside, exactly on a face, and a rotated box.
  - [x] **T1.6 Box projection**: project the 8 corners to image pixels with the intrinsics and the camera-to-world transform; `draw_box_wireframe(image, ...)`. Done when: projecting a box and then deprojecting a point on one corner returns the same corner within 1 mm in a test.
  - [x] **T1.11 Marker world frame**: detect an ArUco marker in the colour image, recover the pose with `solvePnP` and the known marker size, and return `T_world_cam`. Done when: on a synthetic rendered marker, the recovered pose is within 5 mm and 1° of the truth.
  - [x] **T1.12 Calibration chessboard script**: from a set of chessboard images, compute intrinsics and write them to the config. Takes the square size measured with calipers as an argument. Done when: it recovers known intrinsics from synthetic chessboard renders. (Real use is a hardware task; see T-HW2.)

## Task 2. Sources, recording and synthetic data (Owner: A)

Done when: every sub-item below is ticked. Synthetic data is produced by this task and used by all later tasks.

- [x] **Task 2 complete**
  - [x] **T1.7 `DepthSource` interface**: `read() -> Frame(color, depth_m, timestamp)`, `intrinsics`, `close()`. Done when: the interface is a `Protocol` and the other sources implement it.
  - [x] **T1.8 Recording format and `PlaybackSource`**: one folder per recording with `meta.yaml` (intrinsics, depth scale, fps), `color/NNNNNN.jpg`, `depth/NNNNNN.png` (16-bit, millimetres) and `timestamps.csv`. Playback supports real-time and as-fast-as-possible. Done when: a synthetic recording written by S3 plays back to identical arrays.
  - [x] **T1.9 `RealSenseSource` (written blind)**: depth-to-colour alignment, depth scale, factory intrinsics, and clean errors if `pyrealsense2` is missing or no device is found. Done when: it imports without the SDK installed and a test confirms the clear error. It is only truly done after T-HW1.
  - [x] **T1.10 `tools/record.py`**: records from any `DepthSource` to the T1.8 format, with a duration limit and a key to start and stop. Done when: recording from a synthetic source produces a playable folder.
  - [x] **S1 Synthetic scene generator (A)**: renders depth and colour frames for a virtual camera from primitive 3-D shapes (a plinth, an exhibit box, a "hand and arm" capsule, a "person" slab) with scripted motion, and **writes the ground truth** (intrusion start and end times). Includes a depth noise model (noise grows with distance, random holes, mixed pixels at edges). Done when: it generates the scenarios in S2.
  - [x] **S2 Scenario set (B)**: scripted scenarios matching the two-minute test in plan.md Section 9: empty, walk behind, wave beside, reach from the front, poke from the side, reach from above, two people. Done when: each has a recording and a ground-truth file.
  - [x] **S3 Synthetic recording writer (A)**: writes S1 output in the T1.8 format. Done when: `uv run python tools/make_synthetic.py` regenerates all scenarios.

## Task 3. Detection and alarm (Owner: B)

Done when: every sub-item below is ticked. The core claim (T2.4) must pass on synthetic data before any parameter is fixed from real data.

- [x] **Task 3 complete**
  - [x] **T2.1 Depth clean-up**: treat 0 as unknown (NaN), optional small median filter. Done when: tests show holes never produce foreground.
  - [x] **T2.2 Background model**: per-pixel median and standard deviation over N empty frames; "learn" and "is ready" states; unknown pixels stay unknown. Done when: tests show a learned static scene gives no foreground.
  - [x] **T2.3 Foreground mask**: a pixel is foreground if its 3-D point is inside the box **and** is nearer than the background by more than `k · sigma` (with a floor of a few millimetres). Done when: tests show an object inside the box is found and the same object placed just outside is ignored.
  - [x] **T2.4 Behind-the-exhibit case**: tests for a person behind the box, beside the box, and in front but outside the box. Done when: all three give zero foreground inside the box. *This is the core claim of the project.*
  - [x] **T2.5 Blobs**: morphological opening, connected components, and blob area converted to cm² using depth. Done when: a 10 cm² object gives the same area at 0.8 m and 1.5 m within 15%.
  - [x] **T2.6 Tracker**: nearest-centroid tracking with IDs and track age. Done when: two blobs crossing keep their IDs in a test.
  - [x] **T2.7 Alarm state machine**: `IDLE → SUSPECT → ALARM → COOLDOWN` with a dwell time and a cooldown, driven by frame timestamps rather than wall-clock time (so playback is deterministic). Done when: scripted sequences give exactly one alarm for one intrusion, none for a one-frame flicker, and a second alarm after the cooldown.
  - [x] **T2.8 View-blocked warning**: if more than a set fraction of the box's projected area has unknown depth or is much nearer than the background, flag "view blocked". Done when: a test with a wall placed in front of the box triggers the flag.
  - [x] **T2.9 Pipeline class**: `Guard.process(frame) -> GuardResult` that chains T2.1 to T2.8 and holds no UI code. Done when: a single function call per frame runs on a synthetic recording.
  - [x] **T2.10 Performance**: profile the pipeline on 640x480. Done when: it sustains 30 fps on the laptop, or the slow stage is identified and reduced.

## Task 4. Evaluation, baseline and application (Owner: C, with B for T3.4)

Done when: every sub-item below is ticked. Evaluation runs on the S2 scenarios and produces the comparison table used in the report.

- [ ] **Task 4 complete**
  - [ ] **T3.1 `tools/evaluate.py` (C)**: replays a recording through the guard, compares alarms with the ground truth, and prints intrusions caught, false alarms, and latency, plus a per-run pass or fail. Done when: it runs on all S2 scenarios and the result is deterministic.
  - [ ] **T3.2 Naive 2-D baseline (C)**: project the box to an image polygon and run MOG2 colour background subtraction inside it; same alarm logic and the same evaluate output. Done when: on the synthetic "walk behind" scenario the baseline false-alarms and the depth version does not.
  - [ ] **T3.3 Comparison table generator (C)**: a script that turns the evaluate output of both systems into a Markdown table for the report. Done when: it runs on the S2 scenarios.
  - [ ] **T3.4 Parameter sweep (B)**: sweep threshold, dwell, minimum area and noise level on the synthetic scenarios and plot catch rate and false alarms. Done when: plots exist. **Use only to understand sensitivity**; final values come from real data (T-HW3).
  - [x] **T4.1 `logger.py`**: `events.csv` (id, start, end, duration, area, nearest point) and saved colour image with the box overlay plus the depth image per event. Done when: a test runs the pipeline and checks the CSV columns and that the files exist.
  - [x] **T4.2 Guard mode (`app.py`)**: a live loop over any `DepthSource`, showing colour, depth, the wireframe box and alarm status; a `--source` option (`realsense`, a recording folder, or `synthetic`). Done when: it runs on a synthetic scenario and on a playback folder.
  - [x] **T4.3 Setup mode**: keys and trackbars to move, resize and rotate the box, with the wireframe updating live; keys to capture the marker pose, learn the background, and save to `config.yaml`. Done when: a box changed in setup mode is saved and reloaded identically, with no code edits.
  - [x] **T4.4 Headless mode**: `--no-display` for running on a machine without a screen, and for evaluate. Done when: the app runs with no window and exits cleanly.
  - [x] **T4.5 Alarm output**: an on-screen banner and an optional beep (`winsound` on Windows, with a fallback). Done when: the alarm is visible and audible in the live demo path.
  - [ ] **T4.6 Clean-install test**: someone who did not write the README follows it on a clean machine or a fresh clone. Done when: they run the synthetic demo with no questions. Do this twice: now, and again in week 4.

## Task 5. Tooling, CI and report (Owner: C, all for T5.4 and T5.5)

Done when: every sub-item below is ticked, and the report skeleton and README match the final code.

- [ ] **Task 5 complete**
  - [x] **T0.1** Repo, uv project, module stubs, README, `.gitignore`, smoke test. *(done)*
  - [ ] **T0.2** GitHub Actions workflow: `uv sync` then `uv run pytest` on every push. Owner: C. Done when: the badge is green on `main`.
  - [ ] **T0.3** Add `ruff` as a dev dependency and a `[tool.ruff]` section; format the stubs. Owner: C. Done when: `uv run ruff check` passes.
  - [ ] **T5.1 Block diagram** of the pipeline (from plan.md Section 4), as an image checked into `report/`. Owner: C.
  - [ ] **T5.2 Report skeleton** with the required sections: what it does, how it works, why this approach and what was rejected, test results, one failure analysed, who did what. Owner: C.
  - [ ] **T5.3 Test-results template**: the ten-run table from plan.md Section 9 and a blank failure-analysis page (what the system saw, what it concluded, which stage went wrong). Owner: C.
  - [ ] **T5.4 Rejected-approaches notes**: write down as we go which alternatives we dropped and why (for example, 2-D only, learned person detector, mesh instead of voxel box). The rubric asks for this. Owner: all.
  - [ ] **T5.5 Each member's contribution notes**, updated weekly, for the viva. Owner: each.
  - [ ] **T5.6 README**: usage for every mode, how to make and run synthetic scenarios, how to record, how to run evaluate. Owner: C.
  - [ ] **T5.7 Update CLAUDE.md** status section as modules land. Owner: whoever finishes the module.

## Needs the hardware (not in scope now)

Listed so nothing is forgotten. These depend on the software above being ready.

- [ ] **T-HW1** Run `RealSenseSource` on the real camera; fix alignment and units issues. Needs T1.9.
- [ ] **T-HW2** Real intrinsics (factory and chessboard check) and calipers-measured chessboard square. Needs T1.12.
- [ ] **T-HW3** Measure real depth noise at the working distance and set every parameter from it. Needs T2.2, T2.3.
- [ ] **T-HW4** Record real sequences: empty, reach, walk behind, walk beside. Needs T1.10.
- [ ] **T-HW5** Camera and marker placement; confirm the wireframe sits on the plinth. Needs T1.6, T1.11, T4.3.
- [ ] **T-HW6** Ten varied test runs, failure analysis, demo rehearsals, the two-minute video.

## Suggested order

1. Task 1 (geometry and calibration), starting with T1.3, T1.5 and T1.6, which are unit-testable.
2. Task 2 (sources and synthetic data): S1, S3, T1.7, T1.8.
3. Task 3 (detection and alarm), starting with T2.1 to T2.4, the core claim.
4. Task 4 (evaluation, baseline and application), starting with T3.1 and T3.2, then T4.2 and T4.3.
5. Task 5 (tooling and report), which can start any time; T0.2 and T5.x have no code dependencies.

Parallel split: A works on Tasks 1 and 2, B starts Task 3 once the S1 frames exist, C starts T0.2 and T3.1 and works on Tasks 4 and 5.
