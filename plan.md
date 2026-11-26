# Exhibit Guard — Project Plan

CO4204 Computer Vision and Image Processing · Mini Project · Category A (depth camera) · Project A3
Source brief: [References/CO4204_Mini_Project_Brief.pdf](References/CO4204_Mini_Project_Brief.pdf)

## 1. Goal

A museum alarm that knows the difference between someone **reaching for the exhibit** and someone **walking past behind it**.

**It works when:** over a two-minute scripted test the system catches every intrusion and raises no false alarms for people moving behind or beside the exhibit.

Required features (from the brief):

1. A protected volume defined as a box in 3-D space around the object, not a region in the image.
2. An alarm when anything enters the volume, with the triggering frame saved.
3. Everything outside the volume is ignored, including people and objects behind it.
4. An event log with timestamps and saved images.

Stretch: a side-by-side comparison against a naive 2-D version, showing which cases depth gets right.

## 2. Open questions (settle in the first two days)

| Question | Why it matters | Assumption until answered |
|---|---|---|
| Which depth camera are we allocated? | Decides the SDK, minimum range and noise | Intel RealSense D4xx with `pyrealsense2` |
| Lab machine OS and Python version? | The marker must run the code from the README | Windows or Ubuntu, Python 3.10+ |
| Exact LMS deadline and our lab slots? | Fixes the timeline below | Demo and viva in Week 15, discussion in Week 14 |
| Who takes which role? | Individual viva marks (10) depend on clear ownership | Roles A, B, C in Section 7 |

All camera access goes through one small interface (Section 4), so a different camera changes one file.

## 3. Physical setup

- Camera fixed on a tripod, **above and in front of the exhibit, looking down at roughly 30 to 45 degrees**. This keeps reaching arms visible and stops a person behind the exhibit from hiding anything.
- Exhibit on a plinth or table, 0.6 to 1.5 m from the camera. This is inside the accurate range of a RealSense and beyond its minimum distance (about 0.3 m).
- Protected volume: a box about 40 x 40 x 40 cm around the object, sitting on the plinth.
- A printed ArUco marker laid flat on the plinth during setup only. It defines the world frame: origin at the marker, Z pointing up from the plinth.
- Avoid direct sunlight and glossy, transparent or very dark exhibits. These give holes in the depth image.

The camera must not move after setup. If it moves, setup is repeated.

## 4. How it works

```
Depth camera ──> Capture + align ──> Depth clean-up ──> Deproject to 3-D ──> Transform to world frame
 (or recording)   depth to colour     holes, median      using intrinsics     using the marker pose
                                                                                     │
Event log <── Alarm state machine <── Blob detect + track <── Foreground mask <── Inside box?
 CSV + images    dwell timer             area in cm²            vs background model
```

| Stage | Method | Notes |
|---|---|---|
| Capture | Depth and colour streams, depth aligned to colour, 640x480 at 30 fps | `DepthSource` interface with two implementations: live camera and recorded file |
| Clean-up | Treat depth 0 as "unknown", small median filter | Unknown pixels never count as an intrusion |
| Deprojection | `X = (u - cx) · Z / fx`, `Y = (v - cy) · Z / fy` using the factory intrinsics | Vectorised in NumPy for the whole frame |
| World frame | ArUco marker corners looked up in the depth image give `T_world_cam` | Saved to the config file; marker removed afterwards |
| Volume test | Transform points to the world frame, keep those inside the box limits | The box is axis-aligned in the world frame, so the test is six comparisons |
| Background model | Per-pixel median depth over about 60 frames of the empty scene | Needed because the exhibit itself is inside the box |
| Foreground | In the box **and** nearer than the background by more than a threshold | Threshold set from measured depth noise, not guessed |
| Blobs | Morphological opening, connected components, reject blobs under a minimum **metric** area | Pixel area alone changes with distance; convert using depth |
| Tracking | Nearest-centroid match between frames | Gives each intruder an ID and a duration |
| Dwell timer | A blob must persist for about 200 ms before the alarm fires | Suppresses single-frame depth noise |
| Alarm | States: `IDLE → SUSPECT → ALARM → COOLDOWN` | One event per intrusion, not one per frame |
| Overlay | The 8 box corners projected back to the image and drawn as a wireframe | This is the world-to-image conversion the brief asks for |

### Parameters and how each one is chosen

Every value below gets a measured reason. The rubric gives 25 marks for this.

| Parameter | Starting value | How we justify it |
|---|---|---|
| Background threshold | 3 x depth standard deviation | Record 100 frames of the static scene, compute per-pixel standard deviation at our working distance |
| Minimum blob area | about 10 cm² | Smaller than a hand (about 80 cm²), larger than noise specks we measure |
| Dwell time | 200 ms (6 frames) | Shortest time that removes the noise flicker seen in recordings; a fast poke lasts longer than this |
| Cooldown | 2 s | Stops one reach from creating several log entries |
| Box margin | Box starts 1 to 2 cm above the plinth | Stops plinth surface noise from entering the volume |

### Setup mode

No code edits are needed to move or resize the box:

1. Press `c` to capture the marker pose.
2. Use keys or trackbars to move and resize the box. The wireframe updates live on the colour image.
3. Press `b` to learn the background with nobody in view.
4. Press `s` to save everything to `config.yaml`.

### Event log

- `events/events.csv`: event ID, start time, end time, duration, blob area, nearest point in world coordinates.
- `events/<id>_color.jpg` and `events/<id>_depth.png`: the triggering frame, with the box overlay on the colour image.

### Naive 2-D baseline (stretch, but cheap)

The same box projected to an image polygon, with colour background subtraction (MOG2) inside it. It is run on the **same recordings** as the depth version. We expect it to raise false alarms for people behind the exhibit and under lighting changes. This gives a clear table for the report.

## 5. Risks we already know about

| Risk | Effect | Plan |
|---|---|---|
| Mixed pixels at depth edges | A person behind the exhibit creates thin false points along the exhibit outline | Morphological opening, minimum area, dwell timer |
| Depth holes on shiny or dark surfaces | Missed intrusions or unstable background | Choose a matte exhibit; treat holes as unknown |
| A person stands between the camera and the box | The box is hidden, so the system is blind | High camera position; show a "view blocked" warning; state it as a limitation |
| Thin objects (a finger, a stick) | Below the minimum blob area, so missed | Measure the smallest detectable object and report it honestly |
| Hardware fails on demo day | No live demonstration | Recorded-file playback mode and the two-minute video |
| Limited lab time with the camera | Slow progress | Record sequences in week 1 so everyone can develop at home |

## 6. Repository layout

```
exhibit-guard/
├── plan.md
├── README.md              run steps, every library and its version, citations
├── pyproject.toml         managed with uv; uv.lock pins the versions
├── config.yaml            box, world transform, parameters
├── src/exhibit_guard/
│   ├── sources.py         DepthSource: live camera and recorded playback
│   ├── geometry.py        deprojection, transforms, box test, box projection
│   ├── calibration.py     marker pose, background learning
│   ├── detection.py       foreground mask, blobs, tracking
│   ├── alarm.py           dwell timer, state machine
│   ├── logger.py          CSV and saved images
│   ├── baseline2d.py      naive 2-D comparison
│   └── app.py             setup mode and guard mode
├── tools/
│   ├── record.py          save a sequence for offline work
│   └── evaluate.py        replay a recording and score it against the script
├── tests/                 unit tests for geometry and the alarm state machine
├── recordings/            not committed if large
├── events/                output of the system
└── report/                report, block diagram, test table, video
```

Libraries: Python 3, `opencv-python` (includes ArUco), `numpy`, `pyyaml`, and the camera SDK (`pyrealsense2` if RealSense). Set up with `uv sync`, run with `uv run`. The README also gives a `requirements.txt` exported from the lock file in case the lab machine has no uv.

## 7. Roles

Each person owns one part and can explain it alone in the viva. Everyone joins the test runs.

| Role | Owns | Viva topics |
|---|---|---|
| **A — Capture and geometry** | `sources.py`, `geometry.py`, `calibration.py`, `tools/record.py` | Intrinsics, deprojection, the world transform, depth accuracy |
| **B — Detection and alarm** | `detection.py`, `alarm.py`, parameter measurements | Background model, blobs, tracking, dwell timer, parameter reasons |
| **C — Application and evaluation** | `app.py` setup mode, `logger.py`, `baseline2d.py`, `tools/evaluate.py`, report assembly | Setup workflow, test design, depth versus 2-D results |

## 8. Timeline

Four weeks, ending with the Week 14 discussion and the Week 15 demonstration. Shift the dates to match the LMS deadline.

### Week 1 — See depth, get geometry right

- Camera running; depth and colour shown side by side.
- `DepthSource` with live and playback modes; `record.py` working.
- Deprojection checked: measure a known object with a ruler and compare with the 3-D measurement (target: within 2 %).
- Marker pose gives the world frame; box wireframe drawn on the image.
- Record 5 or more sequences: empty scene, reach in, walk behind, walk beside.

**Milestone:** the wireframe box sits correctly on the plinth and stays there.

### Week 2 — End-to-end detection

- Background learning, in-box foreground mask, blobs, dwell timer, alarm state machine.
- Event log with saved frames.
- Unit tests for the box test and the state machine.
- Depth noise measured; first parameter values fixed with reasons.

**Milestone:** reaching in raises the alarm; walking behind does not. A rough version is acceptable.

### Week 3 — Setup mode, hardening, baseline

- Setup mode complete, with all settings saved to `config.yaml`.
- Fix the false alarms and misses found in the recordings.
- 2-D baseline and `evaluate.py`.
- Write the two-minute test script. Do a dry run.
- README tested on a lab machine by a member who did not write it.

**Milestone:** the scripted test passes at least once from a fresh setup.

### Week 4 — Test, report, video

- Ten or more scored runs (Section 9). Record every run.
- Choose one failure and analyse it stage by stage using the saved frames.
- Report (6 to 8 pages), block diagram, test table, contribution statement.
- Two-minute video.
- Rehearse the 10-minute demonstration, including one unrehearsed run by a visitor.

**Milestone:** everything submitted to the LMS before the deadline.

## 9. Test plan

### Two-minute script (one run)

| Time | Action | Expected |
|---|---|---|
| 0:00 | Empty scene | No alarm |
| 0:10 | Walk behind the exhibit, left to right | No alarm |
| 0:25 | Stand beside the exhibit and wave arms outside the box | No alarm |
| 0:40 | Reach in from the front, slowly | **Alarm** |
| 0:55 | Walk behind while a second person stands beside | No alarm |
| 1:10 | Fast poke from the side | **Alarm** |
| 1:25 | Lean over and point at the exhibit from outside the box | No alarm |
| 1:40 | Reach in from above | **Alarm** |
| 1:55 | Empty scene | No alarm |

A run passes only if all 3 intrusions are caught and there are 0 false alarms.

### Ten runs, with something real changed each time

| Run | What changes |
|---|---|
| 1 | Baseline: member A, room lights on |
| 2 | A different person (different height and clothing) |
| 3 | A person the team has not briefed |
| 4 | Lights dimmed |
| 5 | Window light or a lamp from the side |
| 6 | A different exhibit object (larger) |
| 7 | A dark or slightly shiny exhibit object |
| 8 | Camera moved to a new position, full setup repeated |
| 9 | Intrusion with an object (a ruler or a stick), not a hand |
| 10 | Two people moving behind at the same time during a reach |

For each run we record: intrusions caught out of 3, false alarms, pass or fail, and a note. We report the success rate as it is. The brief rewards honest failures and limits an untested system to 60 marks.

The same recordings are replayed through the 2-D baseline for the comparison table.

## 10. Deliverables against the rubric

| Deliverable | Rubric component | Owner | Done when |
|---|---|---|---|
| Live demonstration, 10 minutes, with one unrehearsed run | It works (30) | All | Rehearsed twice from a fresh setup |
| Method choices and parameter reasons | The computer vision (25) | A and B | Section 4 tables filled with measured values |
| Ten-run table, success rate, one failure analysed, one limitation stated | Testing and honesty (20) | C leads, all take part | Table and failure paragraph in the report |
| Report (6 to 8 pages) with block diagram; code with README and library versions | Report and code (15) | C assembles, each writes their own section | A lab machine runs it from the README alone |
| Each member explains their own part | Individual contribution (10) | Each | Each member can present their part without notes |
| Two-minute video | Insurance for demo day | C | Submitted with the report |

Any code taken from tutorials or repositories is cited in the README and kept separate from our own work.

## 11. First steps

1. Confirm the camera model and book lab time.
2. Create the repository and the uv project; install the camera SDK.
3. Show a live depth image and record the first sequence.
4. Print an ArUco marker and measure it with calipers.
