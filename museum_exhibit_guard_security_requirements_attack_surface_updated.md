# Museum Exhibit Guard
## Draft Security Requirements, Attack Surface Analysis, and Mitigation Methods

**Status:** Draft for design review  
**Scope:** Implementation-level risks in the system's algorithms, hardware interfaces, runtime behaviour, configuration, and local event storage.  
**Out of scope:** External services, cloud infrastructure, internet connectivity, third-party accounts, and attacks against unrelated infrastructure.

## 1. Purpose

The Museum Exhibit Guard monitors a three-dimensional (3D) protected volume around a museum exhibit. It should distinguish people or objects moving outside the volume—including behind the exhibit—from people or objects entering it. On a valid intrusion, it should trigger an alarm, save the triggering frame, and create a timestamped event record.

This draft identifies possible implementation-level attacks, security requirements, attack surfaces, and mitigation methods. It is based on the project description, not on inspected source code or a confirmed hardware design. Update it when the camera, processor, algorithms, alarm circuit, storage, and configuration interface are selected.

## 2. System scope and assumptions

### 2.1 In-scope components

1. Camera and depth acquisition (RGB, depth, frame timestamps, sensor status).
2. Camera calibration (intrinsic/extrinsic parameters and depth scale).
3. Camera-pose estimation and relocalisation.
4. Exhibit selection, identification, and object-pose estimation.
5. Supporting-table/platform movement detection where it affects the exhibit pose.
6. Interactive 3D scene selection and authorised exhibit registration when no reference is saved.
7. Protected-volume definition, validation, storage, and coordinate transformation.
6. Intrusion detection, including 3D position estimation and point/object-volume intersection.
7. Alarm control and output status.
8. Event image capture, timestamps, event records, and local storage.
9. Local configuration, setup mode, runtime state, reset, and recovery.

### 2.2 Assumptions to confirm

- Camera: Intel RealSense D435 RGB-D stereo depth camera.
- The protected volume is intended to be a 3D volume, not merely a 2D image region.
- The Intel RealSense D435 camera may be rotated or translated after initial configuration.
- The exhibit and/or the table or platform supporting it may also move independently of the camera.
- Movement may be accidental or caused by environmental/physical events, such as an earthquake, vibration, or contact with the display table.
- An exhibit may not have a saved reference when the system is first installed; an authorised user must be able to select and register it interactively in a 3D scene.
- Processing and event storage are local.
- The alarm is a local output such as a buzzer or warning light.
- A sensing or processing failure must not silently be treated as proof that the exhibit is safe.

**Important distinction:** If only the camera moves, validated camera-pose estimation and a persistent coordinate frame may be sufficient. If the exhibit itself can move, the system also needs reliable exhibit re-identification and exhibit-pose estimation.

## 3. Security objectives

| ID | Objective | Required property |
|---|---|---|
| SO-01 | Intrusion detection | Detect entry into the configured 3D protected volume. |
| SO-02 | Background rejection | Ignore movement that remains outside the volume, including behind the exhibit. |
| SO-03 | Coordinate-frame correctness | Keep the volume spatially correct when the camera, exhibit, or supporting platform moves. |
| SO-04 | Configuration integrity | Prevent invalid or unauthorised changes to the volume and calibration. |
| SO-05 | Fail-aware monitoring | Detect unreliable sensing/tracking and avoid silently reporting a safe state. |
| SO-06 | Alarm reliability | A confirmed intrusion causes an alarm activation request. |
| SO-07 | Evidence integrity | Preserve the association between an event, timestamp, and captured frame. |
| SO-08 | Runtime integrity | Detect stale data, invalid state transitions, and critical processing failures. |
| SO-09 | Recovery integrity | Revalidate security-critical state before monitoring resumes. |
| SO-11 | Exhibit registration | Allow an authorised user to select and register an exhibit when no saved reference exists. |
| SO-12 | Movement separation | Distinguish camera motion from exhibit/platform motion and update spatial references only after validation. |
| SO-10 | Auditability | Keep useful local records of events, faults, and configuration changes. |

## 4. Assets and security-critical data

| Asset | Why it matters | Impact if compromised |
|---|---|---|
| Protected-volume geometry | Defines the area being monitored. | Intrusion may occur outside a misplaced or reduced volume. |
| Camera calibration | Converts image/depth values into spatial measurements. | Incorrect 3D positions and missed/false detections. |
| Camera pose/world transform | Relates current camera coordinates to the persistent frame. | Volume can drift or rotate incorrectly. |
| Exhibit reference data | Identifies and localises the exhibit. | Wrong object may be treated as the exhibit. |
| RGB/depth frames | Detection pipeline input. | Invalid, stale, or misleading measurements. |
| Detection state | Determines whether an intrusion exists. | Incorrect alarm decision. |
| Alarm state/output | Controls physical warning. | Alarm may not activate. |
| Event images and records | Evidence of an incident. | Missing, mismatched, or modified evidence. |
| Configuration/calibration files | Define system behaviour. | Persistent unsafe configuration. |
| System-health state | Indicates whether monitoring is trustworthy. | Faults may appear as normal operation. |

## 5. Attack surface overview

An attack surface is an input, interface, state, or processing stage through which system security behaviour can be influenced.

| Attack surface | Inputs/interfaces | Security concern |
|---|---|---|
| Camera acquisition | RGB/depth frames, timestamps | Obstruction, frozen/stale frames, disconnection, invalid depth. |
| Calibration | Intrinsic/extrinsic parameters, depth scale | Incorrect or modified parameters distort 3D geometry. |
| Camera-pose estimation | Visual features, depth points, IMU if present | Drift, false relocalisation, pose jumps, tracking loss. |
| Exhibit recognition | Reference image, descriptors, model, point cloud | Wrong identity match or false acceptance. |
| 3D registration | Correspondences, transformation, alignment score | Incorrect alignment moves the volume away from the exhibit. |
| Protected-volume configuration | Dimensions, vertices, transform, configuration file | Volume can be reduced, misplaced, malformed, or changed. |
| Intrusion logic | Detections, depth, coordinates, confidence, thresholds | Filtering errors, boundary gaps, stale data, threshold weaknesses. |
| Runtime state machine | Initialisation, tracking, degraded, alarm, recovery | Unsafe state transitions can leave monitoring inactive. |
| Alarm output | GPIO, relay, driver, buzzer/light | Output failure, incorrect control, or software suppression. |
| Event capture | Frame buffer, event queue, image encoder | Wrong frame, dropped event, queue overflow. |
| Local storage | Images, event index/database, configuration | Deletion, overwrite, corruption, storage exhaustion. |
| Local configuration | Buttons, serial console, local UI, setup mode | Accidental or unauthorised configuration change. |
| Power/reset | Supply, reset, watchdog | Unexpected shutdown or incomplete recovery. |

## 6. Detailed threats and mitigation requirements

### 6.1 Camera obstruction, disconnection, or frozen frames

**Possible attack/failure**
- Cover or partially block the lens.
- Place an object close to the camera.
- Cause blur, glare, darkness, or depth dropouts.
- Disconnect the camera or interrupt frame acquisition.
- Cause the same frame to be processed repeatedly.

**Impact:** The protected volume is no longer reliably observable. The system could miss an intrusion while appearing normal.

**Mitigations**
1. Monitor frame arrival time, sequence number, and frame age.
2. Detect missing, frozen, or repeated frames.
3. Monitor image quality (brightness, contrast, blur, usable image area).
4. For depth cameras, monitor valid-depth ratio within the protected volume.
5. Enter `DEGRADED` or `SENSOR_FAULT` when visibility is insufficient.
6. Raise a local fault indication and record the fault.
7. Never report an unobservable volume as confirmed safe.
8. Require a recovery check before returning to monitoring.

**Requirements**
- REQ-SEN-01: Detect missing or stale frames within a configured timeout.
- REQ-SEN-02: Evaluate usable image/depth coverage of the protected volume.
- REQ-SEN-03: Indicate degraded sensing when coverage is insufficient.
- REQ-SEN-04: Record sensor faults and recovery events.

### 6.2 Incorrect or modified camera calibration

**Possible attack/failure**
- Load calibration for another camera or resolution.
- Change resolution without updating calibration.
- Modify depth scale or camera-to-device transform.
- Load malformed calibration parameters.

**Impact:** Pixel/depth values are converted into incorrect 3D coordinates.

**Mitigations**
1. Associate calibration with camera identity/model and resolution.
2. Validate parameter ranges and reject malformed files.
3. Store a checksum or authenticated integrity value for calibration data.
4. Validate calibration against known reference distances/points.
5. Require validation after camera or resolution changes.
6. Record calibration changes.
7. Provide a controlled recalibration procedure.

**Requirements**
- REQ-CAL-01: Validate calibration before enabling monitoring.
- REQ-CAL-02: Detect incompatible resolution or depth-scale settings.
- REQ-CAL-03: Reject malformed or unvalidated parameters.
- REQ-CAL-04: Record calibration changes.

### 6.3 Camera rotation, movement, and pose-estimation failure

**Possible attack/failure**
- Rotate or move the camera after volume configuration.
- Cause visual tracking drift or tracking loss.
- Cause false relocalisation or an implausible pose jump.
- Continue using the old camera transform after movement.

**Impact:** The protected volume no longer corresponds to the physical exhibit. Intrusions may be missed or background motion may be included.

**Mitigations**
1. Define a persistent world/exhibit coordinate frame during setup.
2. Store the protected volume in that frame, not only in image coordinates.
3. Estimate camera pose for each frame using the selected localisation method.
4. Transform current 3D observations into the persistent frame before intrusion testing.
5. Monitor pose confidence, feature inlier count, registration error, and pose-change magnitude.
6. Reject implausible pose jumps unless validated relocalisation confirms them.
7. Enter `DEGRADED` when tracking confidence is insufficient.
8. Resume monitoring only after successful relocalisation and consistency checks.
9. If the camera is intended to be fixed, consider mount-movement detection as an additional control.

**Requirements**
- REQ-POSE-01: Store the protected volume in a persistent coordinate frame.
- REQ-POSE-02: Validate camera pose before using camera-frame measurements.
- REQ-POSE-03: Monitor pose confidence and reject invalid estimates.
- REQ-POSE-04: Enter a degraded state when tracking is lost or unreliable.
- REQ-POSE-05: Never silently use a stale camera transform after movement is detected.

### 6.4 Incorrect exhibit identification/re-identification

**Possible attack/failure**
- A visually similar object is accepted as the exhibit.
- The exhibit is partly occluded or viewed from a new angle.
- Feature matching produces too few or geometrically inconsistent correspondences.
- A weak match is accepted due to a permissive threshold.

**Impact:** The protected volume may be attached to the wrong object or the actual exhibit may become unlocalised.

**Mitigations**
1. Combine appearance matching with geometric consistency checks where practical.
2. Use RANSAC or another robust estimator to reject inconsistent correspondences.
3. Check inlier count and spatial distribution, not only a match score.
4. Establish match thresholds using representative test data.
5. For RGB-D, use 3D geometric registration as an additional verification.
6. Use ICP only after a reasonable initial alignment; validate its residual and overlap.
7. Reject ambiguous matches instead of always choosing the highest score.
8. Consider a fixed fiducial marker on the stand if appropriate; ensure it cannot move independently.
9. Record match confidence and acceptance/rejection reason.

**Requirements**
- REQ-ID-01: Do not accept exhibit identity from a single weak or ambiguous match.
- REQ-ID-02: Validate geometric consistency for feature-based matches.
- REQ-ID-03: Report `UNKNOWN`/`UNLOCALIZED` when identity is uncertain.
- REQ-ID-04: Do not relocate the protected volume from an unverified identity match.

### 6.5 Incorrect 3D registration or transformation

**Possible attack/failure**
- False point-cloud alignment is accepted.
- ICP converges to an incorrect local minimum.
- Too little of the reference object is visible.
- Invalid transformation values or incorrect coordinate-frame order are used.

**Impact:** The protected volume is shifted or rotated incorrectly.

**Mitigations**
1. Use coarse/global registration to obtain initial alignment when required.
2. Refine with ICP only when initial alignment and overlap are adequate.
3. Validate fitness, inlier ratio, residual error, and overlap.
4. Check that the result is a valid rigid transformation.
5. Reject non-finite values and implausible translation/rotation.
6. Unit-test transformation composition and coordinate conventions.
7. Verify transformed reference points against known physical points.
8. Keep the last validated volume active until a new transform passes checks.

**Requirements**
- REQ-REG-01: Validate registration quality before accepting a new pose.
- REQ-REG-02: Reject invalid or implausible rigid transformations.
- REQ-REG-03: Preserve the last validated configuration while evaluating an update.
- REQ-REG-04: Record rejected registration attempts and quality measurements.

### 6.6 Protected-volume manipulation or configuration error

**Possible attack/failure**
- Reduce the volume dimensions.
- Move the volume away from the exhibit.
- Define malformed or self-intersecting geometry.
- Change its coordinate-frame identifier.
- Load an old or incorrect configuration.
- Enter setup mode during normal monitoring.

**Impact:** Part of the exhibit may no longer be protected.

**Mitigations**
1. Validate dimensions, orientation, and geometry before activation.
2. Define acceptable dimension ranges and protection margins.
3. Display the volume overlaid on the live 3D view during setup.
4. Require explicit confirmation before replacing an active volume.
5. Restrict changes to a deliberate setup/maintenance state.
6. Record old/new values and change time.
7. Use integrity protection and atomic configuration updates.
8. Validate configuration on startup.
9. Enter a fault state if validation fails; do not silently use defaults.

**Requirements**
- REQ-VOL-01: Validate protected-volume geometry before activation.
- REQ-VOL-02: Prevent accidental changes during monitoring.
- REQ-VOL-03: Record volume configuration changes.
- REQ-VOL-04: Do not monitor using invalid or unverified geometry.

### 6.7 Intrusion-detection logic bypass

**Possible attack/failure**
- Boundary points are incorrectly classified as outside.
- Depth noise is filtered in a way that suppresses a real intrusion.
- Temporal filtering suppresses a short intrusion.
- Stale object coordinates are reused.
- Confidence thresholds are too strict.
- A 2D region test is used instead of a 3D volume test.
- Coordinate units or axis conventions are inconsistent.

**Impact:** A real intrusion may not trigger an alarm.

**Mitigations**
1. Perform intrusion tests in one consistent coordinate frame.
2. Define whether boundary points count as inside.
3. Add a tested safety margin where appropriate.
4. Tune depth filtering without suppressing short valid intrusions.
5. Set a maximum age for detections and depth measurements.
6. Reject stale or invalid measurements.
7. Test faces, edges, corners, and different approach directions.
8. Use 3D point-in-volume or object-volume intersection logic.
9. Keep detection and alarm-control results separately observable.
10. Record position, confidence, and decision reason during testing.

**Requirements**
- REQ-DET-01: Intrusion decisions shall use 3D spatial information.
- REQ-DET-02: Boundary rules shall be explicit and consistent.
- REQ-DET-03: Reject stale or invalid spatial measurements.
- REQ-DET-04: Test all volume faces, edges, corners, and approach directions.
- REQ-DET-05: Justify thresholds and filtering using measured false-positive/false-negative results.

### 6.8 Alarm suppression or output failure

**Possible attack/failure**
- Detection creates an event but does not command the alarm.
- Alarm state is accidentally reset.
- Output pin/driver is configured incorrectly.
- Buzzer/light is disconnected or damaged.
- An exception interrupts alarm activation.
- A previous alarm state prevents a new event from being handled.

**Impact:** An intrusion is detected internally but no physical warning occurs.

**Mitigations**
1. Use an explicit alarm state machine (`INACTIVE`, `ACTIVE`, `FAULT`).
2. Keep alarm activation in a small, well-defined module.
3. Check output feedback if hardware supports it.
4. Use watchdog or independent monitoring where appropriate.
5. Do not make image saving a prerequisite for alarm activation.
6. Ensure storage/queue failures cannot block the alarm path.
7. Test alarm activation under high processing load and storage failure.
8. Record alarm command and output status separately when possible.

**Requirements**
- REQ-ALM-01: A confirmed intrusion shall request alarm activation.
- REQ-ALM-02: Image-storage failure shall not prevent the alarm request.
- REQ-ALM-03: Detect/report output faults where feedback is available.
- REQ-ALM-04: Alarm state transitions shall be deterministic and tested.

### 6.9 Event capture, log manipulation, and storage exhaustion

**Possible attack/failure**
- Wrong frame is saved.
- Triggering frame is overwritten before capture.
- Timestamp is missing or incorrect.
- Event exists without its image, or image without its event.
- Existing records are deleted or modified.
- Power loss interrupts a write.
- Storage fills and new evidence cannot be saved.

**Impact:** The alarm may occur without reliable evidence.

**Mitigations**
1. Assign a unique event ID to each event.
2. Associate event ID, timestamp, image path, and detection metadata.
3. Use a frame buffer so the triggering frame is retained.
4. Use atomic writes and consistent record-update procedures.
5. Verify image existence/readability before marking capture successful.
6. Use append-only records where practical.
7. Use checksums or authenticated integrity values to detect modification.
8. Restrict local record modification/deletion.
9. Monitor available storage and reserve space for event records.
10. Define explicit behaviour when storage is full.
11. Record time validity; mark timestamps uncertain if the clock is invalid/reset.
12. Detect or flag incomplete records after unexpected shutdown.

**Requirements**
- REQ-LOG-01: Every confirmed intrusion shall receive a unique event ID.
- REQ-LOG-02: Each event shall have a timestamp and associated image when capture succeeds.
- REQ-LOG-03: Distinguish alarm activation from successful evidence storage.
- REQ-LOG-04: Detect storage exhaustion and report capture failure.
- REQ-LOG-05: Detect incomplete/corrupt records where feasible.
- REQ-LOG-06: Protect records against unauthorised modification/deletion as supported by the local platform.

### 6.10 Runtime state, processing, and recovery failures

**Possible attack/failure**
- A processing task stops while the interface still says monitoring is active.
- Modules process frames with different timestamps.
- Queues fill and events are silently dropped.
- An exception leaves an unsafe state.
- Restart restores an old camera pose.
- Setup mode remains active after configuration.

**Impact:** The system appears operational but is not reliably monitoring.

**Mitigations**
1. Use explicit states such as `STARTING`, `CALIBRATION_REQUIRED`, `MONITORING`, `DEGRADED`, `ALARM`, `FAULT`, and `RECOVERY_CHECK`.
2. Define allowed state transitions and conditions.
3. Attach timestamps/sequence numbers to data passed between modules.
4. Reject data older than a defined maximum age.
5. Monitor task heartbeats and processing time.
6. Detect queue overflow and dropped frames/events.
7. Handle critical exceptions by entering a fault state.
8. On restart, validate pose, calibration, volume, and sensor health.
9. Do not resume from an unverified pose or configuration.

**Requirements**
- REQ-RUN-01: Expose the current operational state.
- REQ-RUN-02: Detect critical task failure or timeout.
- REQ-RUN-03: Detect stale or out-of-order sensor data.
- REQ-RUN-04: Validate security-critical state before resuming after restart.
- REQ-RUN-05: Indicate and log critical faults where storage is available.

## 7. Suggested system state machine

| State | Meaning | Monitoring status |
|---|---|---|
| `STARTING` | Hardware/software initialisation. | Not trusted yet. |
| `CALIBRATION_REQUIRED` | Camera calibration or stream validation is missing/invalid. | Disabled. |
| `SCENE_SETUP` | Establishing the local 3D scene/world reference. | Disabled. |
| `EXHIBIT_SELECTION` | An authorised user is selecting an exhibit in the 3D scene because no valid saved exhibit reference exists. | Disabled. |
| `VOLUME_CONFIGURATION` | An authorised user is defining and validating the 3D protection box around the selected exhibit. | Disabled. |
| `RELOCALIZATION_REQUIRED` | Camera/exhibit movement or tracking loss prevents a trusted spatial transform. | Suspended until validation. |
| `MONITORING` | Sensor, pose, configuration, and processing checks pass. | Active. |
| `DEGRADED` | Visibility, tracking, or processing confidence insufficient. | Reliability not guaranteed; fault indication required. |
| `ALARM` | Valid intrusion detected. | Alarm handling active. |
| `FAULT` | Critical component/configuration failure. | Not trusted. |
| `RECOVERY_CHECK` | Validating sensors, pose, configuration, and storage. | Not trusted yet. |

**Transition rules**
- Enter `MONITORING` only after camera calibration, scene reference, exhibit identity/pose, protected-volume geometry, and sensor-health checks pass.
- If no valid exhibit reference is stored, enter `EXHIBIT_SELECTION`; do not guess or automatically choose an object.
- After exhibit selection, enter `VOLUME_CONFIGURATION`; only an authorised user may define and confirm the protection box.
- Successful validation and explicit confirmation of the box are required before entering `MONITORING`.
- Tracking loss or invalid depth coverage moves the system to `DEGRADED` or `FAULT`.
- A camera or exhibit/platform movement that invalidates spatial references moves the system to `RELOCALIZATION_REQUIRED` or `DEGRADED`.
- A confirmed intrusion activates the alarm path even if image storage fails.
- Reconnecting a camera does not prove its pose is valid.
- After restart, revalidate camera pose and configuration before monitoring.

## 8. Recommended implementation architecture

| Module | Responsibility | Security checks |
|---|---|---|
| `CameraManager` | Acquire RGB/depth frames. | Timeout, sequence, validity, sensor status. |
| `CalibrationManager` | Load/validate camera parameters. | Ranges, camera/resolution match, integrity. |
| `CameraPoseEstimator` | Estimate camera pose. | Confidence, drift, pose jumps, tracking loss. |
| `ExhibitRecognizer` | Identify configured exhibit. | Match quality, geometry, ambiguity rejection. |
| `SceneViewer` | Render the live/reconstructed 3D scene and support mouse-based object selection. | Display freshness, coordinate consistency, selection validation. |
| `ExhibitRegistrationManager` | Save the authorisedly selected exhibit reference and its exhibit-frame pose. | User authorisation, identity confirmation, reference integrity. |
| `ExhibitPoseTracker` | Track exhibit pose independently of camera pose. | Confidence, registration quality, movement plausibility, tracking-loss handling. |
| `PoseRegistration` | Estimate alignment. | Fitness, residual, valid transform. |
| `ProtectedVolumeManager` | Store/transform 3D volume. | Geometry, integrity, coordinate-frame consistency. |
| `IntrusionDetector` | Decide volume intersection. | Data age, valid depth, boundary rules. |
| `SystemStateManager` | Manage operating states. | Valid transitions, fault and recovery handling. |
| `AlarmController` | Control physical alarm. | Deterministic activation, output feedback if available. |
| `EventRecorder` | Save image and event record. | Unique IDs, atomic writes, integrity, storage. |
| `HealthMonitor` | Monitor critical modules. | Heartbeats, timeouts, queue/resource status. |

### Coordinate-frame rule

Do not store the protected volume only in the original camera-image coordinate system.

The system must distinguish at least three spatial references:
- **Camera frame:** moves with the D435.
- **Scene/world frame:** a local reference established during setup and maintained by visual/depth tracking or relocalisation.
- **Exhibit frame:** moves with the exhibit. The protected volume is stored relative to this frame.

If the camera moves, estimate the camera pose relative to the scene/world frame. If the exhibit or its supporting table moves, estimate the exhibit pose relative to the scene/world frame. Transform current 3D observations into the exhibit frame before performing the intrusion test.

A table movement must not automatically be interpreted as camera movement, and camera movement must not automatically be interpreted as exhibit movement. If the system cannot determine which reference moved with sufficient confidence, it must enter `DEGRADED` or `RELOCALIZATION_REQUIRED` and suspend trusted intrusion decisions until an authorised/validated recovery procedure completes.

The scene/world frame is a local reference, not an assumption that the physical room is permanently immovable. If the entire scene changes or tracking is lost, the system must relocalise against validated reference data or require setup again.

## 9. Attack-to-mitigation summary

| ID | Attack/weakness | Main mitigation |
|---|---|---|
| AT-01 | Camera obstruction | Visibility/depth monitoring; degraded state. |
| AT-02 | Camera disconnection/frozen frames | Timeout and sequence checks; sensor fault state. |
| AT-03 | Calibration error/manipulation | Validation, integrity check, controlled recalibration. |
| AT-04 | Camera rotation/tracking drift | Persistent scene frame, pose confidence, validated relocalisation. |
| AT-14 | Exhibit/table movement | Independent exhibit-pose tracking; re-register or enter degraded state when uncertain. |
| AT-15 | Incorrect initial exhibit selection | Authorised 3D scene selection, explicit identity confirmation, validated reference capture. |
| AT-16 | Unauthorised or invalid bounding-box setup | Role/permission check, geometry validation, preview, confirmation, audit record. |
| AT-05 | False exhibit identity | Feature/geometric verification; reject ambiguous matches. |
| AT-06 | Incorrect 3D registration | Registration quality and transform validation. |
| AT-07 | Protected-volume modification | Geometry validation, restricted setup, change log. |
| AT-08 | Boundary/filtering bypass | 3D intersection, explicit boundary rules, measured thresholds. |
| AT-09 | Alarm suppression | Separate alarm path, output monitoring, storage-independent alarm request. |
| AT-10 | Missing/altered evidence | Event IDs, atomic writes, integrity checks, access control. |
| AT-11 | Storage exhaustion | Capacity monitoring, reserved space, explicit failure state. |
| AT-12 | Runtime/task failure | Heartbeats, timeouts, state machine, fault handling. |
| AT-13 | Unsafe restart | Revalidate calibration, pose, volume, and sensor health. |

## 10. Physical and software validation plan

Perform these tests only on the team's prototype in a controlled environment. Use dummy exhibits, test records, and designated test connections.

| Test ID | Scenario | Procedure | Expected result |
|---|---|---|---|
| T-01 | Background movement | Walk behind/around exhibit without entering volume. | No intrusion alarm. |
| T-02 | Valid intrusion | Reach a hand into protected volume. | Alarm request and associated event capture. |
| T-03 | Boundary intrusion | Enter through faces, edges, and corners. | Valid entries detected according to boundary rule. |
| T-04 | Camera rotation | Rotate camera by controlled, measured angles. | Pose updates and volume remains aligned, or system enters degraded state. |
| T-05 | Tracking loss | Obscure scene or remove visual features temporarily. | Tracking loss detected; stale pose not trusted. |
| T-06 | Relocalisation | Restore view after tracking loss. | Monitoring resumes only after pose validation. |
| T-07 | Similar-object challenge | Place a visually similar object in view. | It is not accepted without sufficient verification. |
| T-08 | Partial occlusion | Partly block exhibit or intrusion region. | Visibility degradation identified where supported. |
| T-09 | Calibration mismatch | Load invalid test calibration. | Configuration rejected. |
| T-10 | Invalid volume | Load malformed/out-of-range geometry. | Configuration rejected; monitoring does not start. |
| T-11 | Alarm-output fault | Apply a controlled test fault at prototype alarm connector. | Fault detected if output feedback exists. |
| T-12 | Storage full | Fill a dedicated test storage area. | Storage fault reported; no false claim that evidence was saved. |
| T-13 | Interrupted write | Interrupt power during a test record write. | Incomplete record detected or safely handled after restart. |
| T-14 | Restart after camera movement | Move camera, restart, inspect state. | Old pose is not blindly trusted. |
| T-15 | Configuration change | Attempt volume change during monitoring. | Blocked or requires maintenance transition and is logged. |
| T-16 | Exhibit movement | Move the dummy exhibit by a measured translation/rotation while keeping the camera fixed. | Exhibit pose is updated only after validation; otherwise monitoring is suspended and a fault/degraded state is shown. |
| T-17 | Supporting-table movement | Move/rotate the test table with the exhibit on it while the camera remains fixed. | The system tracks the exhibit's resulting pose; it does not incorrectly apply the table motion to the camera transform. |
| T-18 | Camera and exhibit move independently | Move the camera and exhibit by different measured amounts. | Camera and exhibit transforms are estimated independently; volume remains attached to the exhibit or monitoring is suspended. |
| T-19 | Unregistered exhibit setup | Start with no saved exhibit reference. | System enters exhibit-selection setup and does not enter monitoring. |
| T-20 | Mouse-based exhibit selection | Select a dummy exhibit in the rendered 3D scene. | The selected 3D object/region is highlighted and presented for authorised confirmation. |
| T-21 | Bounding-box configuration | Have an authorised user draw/adjust a 3D box around the selected exhibit. | Box dimensions/pose are validated and previewed; it is saved only after confirmation. |
| T-22 | Unauthorised setup attempt | Attempt exhibit selection or box modification without setup permission. | Operation is denied and recorded; active configuration remains unchanged. |
| T-23 | Invalid box geometry | Create a zero-sized, malformed, or clearly misplaced box. | Validation rejects it and monitoring remains disabled. |
| T-24 | Movement beyond tracking capability | Move/occlude the exhibit until pose estimation becomes unreliable. | System enters degraded/relocalisation-required state and does not silently use the last pose. |

### Measurements to collect

- Intrusion detection rate.
- False-positive rate.
- Detection latency.
- Image capture latency.
- Camera-pose error after rotation.
- Protected-volume alignment error.
- Tracking-loss detection time.
- Relocalisation success rate.
- Sensor-failure detection rate.
- Alarm-output fault detection rate, if feedback exists.
- Event-record completeness.
- Recovery time.

Define tolerances before testing. Report trial counts, failed trials, actual measurements, and limitations.

## 11. Prioritisation

| Priority | Area | Reason |
|---|---|---|
| Critical | Protected-volume integrity | A wrong or modified volume defeats the primary security function. |
| Critical | Camera pose/coordinate-frame correctness | Camera rotation can make the configured volume spatially incorrect. |
| Critical | Intrusion decision logic | Incorrect 3D decisions cause missed intrusions or false alarms. |
| High | Sensor health and occlusion | Missing observations must not silently appear safe. |
| High | Alarm control | Detected intrusion must produce a physical warning. |
| High | Event evidence integrity | Requirements include saved images and timestamped records. |
| High | Runtime state and recovery | The system must not appear active when it is not monitoring. |
| Medium | Exhibit re-identification | Priority depends on whether the exhibit itself can move. |
| Medium | Storage exhaustion handling | Important for sustained operation and evidence retention. |

## 12. Design decisions still required

1. Camera type: RGB, stereo, or RGB-D?
2. Can the camera rotate only, or translate as well?
3. Can the exhibit move or rotate independently, and can its supporting table/platform move?
4. How will the system distinguish camera motion from exhibit/platform motion?
5. If no exhibit reference exists, what 3D scene representation will be shown for mouse-based selection?
6. Will the authorised user select a reconstructed object, a point-cloud region, or a 3D bounding-box seed?
7. What rules define the minimum/maximum valid protection-box dimensions and safety margin?
8. Which camera-pose, exhibit-recognition, and object-pose algorithms will be used?
6. What processor and operating system will run the system?
7. What physical alarm output is used, and can its actual state be read back?
8. How are images and event records stored locally?
9. How can the protected volume and calibration be changed?
10. Should the system raise a separate fault warning whenever reliable monitoring cannot be guaranteed?

These decisions determine which threats apply and which mitigations are feasible.

## 13. Minimum security baseline

- [ ] Protected volume is stored and checked in a consistent 3D coordinate frame.
- [ ] Camera movement is detected or camera pose is re-estimated and validated.
- [ ] Exhibit and supporting-platform movement are handled independently of camera movement.
- [ ] Invalid/uncertain camera or exhibit pose cannot silently be used for intrusion decisions.
- [ ] If no exhibit reference exists, the system requires authorised selection in the 3D scene.
- [ ] Only an authorised user can define and confirm the 3D protection box.
- [ ] Exhibit identity is not accepted from a weak or ambiguous match.
- [ ] Invalid calibration and protected-volume configurations are rejected.
- [ ] Intrusion decisions use 3D measurements and tested boundary rules.
- [ ] Sensor obstruction, disconnection, and stale frames are detected where observable.
- [ ] A confirmed intrusion requests alarm activation.
- [ ] Image-capture/logging failure is reported separately from alarm status.
- [ ] Event records associate a unique ID, timestamp, and captured image.
- [ ] Storage exhaustion and incomplete writes are handled explicitly.
- [ ] Monitoring, degraded, alarm, and fault states are exposed.
- [ ] Monitoring resumes after failure only after required validation checks pass.

## 14. Conclusion

The primary implementation-level risk is not only whether the camera detects a person. The system must also maintain trustworthy spatial references, exhibit identity, protected-volume geometry, detection decisions, alarm behaviour, and event evidence.

Camera rotation is especially important. If the protected volume is stored only relative to the original camera view, rotation can make the volume incorrect. A persistent coordinate frame, validated camera-pose estimation, and explicit tracking-loss handling are therefore central design requirements.

The system should be fail-aware: when it cannot reliably observe the protected volume or establish the correct spatial relationship, it should report a degraded/fault condition rather than silently indicate that the exhibit is safe.

Revise this draft after the implementation architecture and hardware choices are confirmed. Mark a requirement as implemented only when it is supported by the actual design and has passed an appropriate test.


## 15. Camera-specific threat model: Intel RealSense D435

The selected camera is the **Intel RealSense D435**. It uses active infrared (IR) stereo depth sensing: two IR imagers capture the scene, while an IR projector adds a pattern that helps stereo matching on surfaces with limited natural texture. The D435 also has a separate RGB camera. The depth imagers use a global shutter, while the RGB sensor is rolling shutter. The D435 does **not** include an IMU; do not assume that it can directly provide inertial camera-orientation measurements. These characteristics create specific implementation and validation requirements. [D435 product information](https://www.realsenseai.com/products/stereo-depth-camera-d435/) · [D400 Series datasheet](https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf)

### 15.1 D435-specific attack surfaces

| Component / feature | Possible attack or failure | Security impact | Mitigation |
|---|---|---|---|
| Left/right IR stereo images | IR obstruction, strong competing IR sources, low texture, repetitive patterns, or difficult lighting | Incorrect disparity or missing depth values | Monitor depth validity and confidence; test under expected lighting; treat insufficient depth as degraded sensing. |
| IR projector | Projector obstruction or disabling it where the scene depends on projected texture | Reduced depth quality on texture-poor surfaces | Monitor depth quality; do not assume the projector guarantees valid depth on every material. |
| Depth map | Depth holes, outliers, flying pixels, or abrupt invalid regions | Intruder position may be wrong or unavailable | Apply conservative validity checks; use spatial/temporal filtering carefully; never convert invalid depth to a normal background value. |
| RGB camera | RGB image is obscured, overexposed, underexposed, or blurred | Person/object detector may fail even while depth is available | Monitor RGB image quality separately from depth quality. |
| RGB/depth alignment | Incorrect stream profiles, calibration, or alignment operation | RGB detection is assigned an incorrect 3D point | Use SDK calibration/extrinsics and alignment; verify with known targets throughout the working volume. |
| Different stream timing | RGB and depth frames from different capture times are combined | Moving hand/person is projected to an incorrect 3D position | Use frame timestamps and frame numbers; enforce a maximum permitted time difference; discard mismatched pairs. |
| Camera movement | D435 is rotated or translated after setup | Old camera-to-world transform becomes invalid | Re-estimate pose; validate tracking quality; enter degraded state on tracking loss. |
| USB connection / stream pipeline | Disconnect, bandwidth issue, pipeline restart, frame timeout | Monitoring silently stops or uses stale frames | Detect pipeline errors, frame timeouts, sequence gaps, and reconnection; require recovery validation. |
| Camera options / profiles | Runtime changes to resolution, frame rate, exposure, emitter, or depth units | Previously tuned thresholds and calibration assumptions may no longer apply | Lock operational profiles during monitoring; validate every profile change and log it. |
| Camera calibration | Corrupt or incompatible intrinsics/extrinsics | Spatial measurements and volume alignment become inaccurate | Validate calibration/profile compatibility and known-distance test points before monitoring. |

### 15.2 Important D435 limitations to account for

1. **No built-in IMU on the D435.** The standard D435 is not the D435i. Camera rotation must therefore be estimated using visual/depth-based tracking, an external IMU, or a mechanically constrained camera mount. Do not write requirements that depend on D435-provided gyroscope or accelerometer readings.
2. **RGB and depth are different sensors.** Their fields of view, shutter behaviour, and capture timing differ. A pixel in the RGB image must not be treated as the same pixel in the depth image unless the streams have been correctly aligned using the camera calibration.
3. **Depth is an estimate, not ground truth.** Stereo matching can fail or become noisy depending on surface texture, reflectivity, lighting, distance, and occlusion. Invalid depth must remain explicitly invalid.
4. **Minimum range matters.** Confirm the actual camera-to-exhibit and camera-to-protected-volume distances. Do not place any monitored region inside the camera's minimum reliable depth range. Check the exact D435 operating profile and firmware documentation; published minimum-range figures vary by mode and document revision.
5. **Depth and RGB frame rates can differ.** Do not assume one-to-one frame pairing based only on the order in which frames arrive.
6. **D435i is a different model.** If an IMU is required for camera-motion estimation, confirm the hardware model before designing around it.

### 15.3 D435-specific security requirements

- REQ-D435-01: The system shall monitor the availability and freshness of both RGB and depth streams independently.
- REQ-D435-02: The system shall detect invalid or insufficient depth coverage inside the protected volume.
- REQ-D435-03: Invalid depth samples shall not be interpreted as valid distant/background measurements.
- REQ-D435-04: RGB detections shall be mapped to depth coordinates using validated stream alignment and camera calibration.
- REQ-D435-05: RGB/depth pairs shall satisfy a defined maximum timestamp difference before being used together.
- REQ-D435-06: The system shall detect stream interruption, pipeline restart, and stale/repeated frames.
- REQ-D435-07: Runtime changes to stream profile or depth-related settings shall be blocked during monitoring or trigger revalidation.
- REQ-D435-08: The system shall not rely on an onboard IMU for the standard D435 model.
- REQ-D435-09: Camera-pose uncertainty or tracking loss shall cause a degraded/fault state rather than continued use of an unverified transform.
- REQ-D435-10: Depth quality shall be validated using representative exhibit materials, approach distances, and lighting conditions.

### 15.4 D435 physical test cases

| Test ID | Test | Procedure | Expected result |
|---|---|---|---|
| D435-T01 | IR/depth obstruction | Partially cover one or both IR camera apertures or the projector aperture using a controlled test cover. | Depth-quality/coverage check detects degradation; no silent safe state. |
| D435-T02 | Texture-poor surface | Place a plain, low-texture test object at several distances. | Invalid/noisy depth is detected or bounded; detection confidence is not overstated. |
| D435-T03 | Reflective/transparent material | Test representative glass-like and reflective display materials. | Depth holes/outliers are identified; system reports reduced observability where needed. |
| D435-T04 | RGB-only obstruction | Cover the RGB camera without covering the stereo imagers. | RGB health failure is detected independently; depth availability does not falsely imply person detection is healthy. |
| D435-T05 | Depth-only obstruction | Obstruct the stereo imagers while leaving RGB available. | 3D intrusion monitoring is marked degraded; RGB alone is not treated as reliable depth. |
| D435-T06 | RGB-depth alignment | Place a known target at several positions and distances across the field of view. | RGB detections map to the correct 3D positions within a defined tolerance. |
| D435-T07 | Moving-object synchronisation | Move a hand/object quickly across the scene while recording RGB/depth timestamps. | Mismatched frame pairs are rejected or remain within the specified timing tolerance. |
| D435-T08 | Camera rotation | Rotate the D435 by measured angles and compare estimated pose with the reference. | Volume remains aligned after validated pose update, or system enters degraded state. |
| D435-T09 | Camera translation | Translate the D435 by a measured distance. | Pose update is correct, or monitoring is suspended until relocalisation succeeds. |
| D435-T10 | USB interruption | Disconnect/reconnect the camera during a controlled test. | Stream failure is detected; monitoring does not continue using stale frames; recovery checks run. |
| D435-T11 | Profile change | Change resolution/frame rate in a test configuration. | Monitoring is stopped or the profile/calibration/threshold set is revalidated. |
| D435-T12 | Working-distance boundary | Place targets near the closest and farthest intended operating distances. | The system identifies unsupported or unreliable range regions and does not claim reliable detection there. |

### 15.5 Suggested D435 data-validation pipeline

For each processing cycle:

1. Acquire RGB and depth frames with their timestamps and frame numbers.
2. Verify that both streams are present, fresh, and from the expected active profiles.
3. Check RGB image quality and depth valid-pixel coverage independently.
4. Reject frame pairs whose timestamp difference exceeds the configured limit.
5. Align or project RGB detections into the depth coordinate system using validated calibration.
6. Reject detections whose associated depth is invalid or outside the supported operating range.
7. Transform valid 3D measurements into the persistent world/exhibit coordinate frame using a validated camera pose.
8. Perform the 3D protected-volume intersection test.
9. Send confirmed intrusion events to the alarm path without waiting for image-storage completion.
10. Record sensor-health, pose-confidence, detection, and event-capture status.

### 15.6 References for D435 implementation

- RealSense D435 product specifications: https://www.realsenseai.com/products/stereo-depth-camera-d435/
- RealSense D400 Series datasheet (model features and operating specifications): https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf
- RealSense depth-camera tuning guidance: https://dev.realsenseai.com/docs/tuning-depth-cameras-for-best-performance/
- RealSense projector explanation: https://dev.realsenseai.com/docs/projectors/


## 16. Revised operating concept: movable camera, movable exhibit, and interactive setup

This section supersedes any earlier assumption that only the camera may move or that an exhibit reference is always available. The system must support independent camera movement and exhibit/supporting-table movement. The Intel RealSense D435 remains the selected RGB-D camera.

### 16.1 Physical movement scenarios

The design must account for these distinct cases:

1. **Camera movement only:** The D435 is rotated or translated while the exhibit remains stationary.
2. **Exhibit movement only:** The exhibit is displaced or rotated while the camera remains stationary.
3. **Supporting-table movement:** The table/platform and exhibit move together, for example due to accidental contact, vibration, or an earthquake.
4. **Independent movement:** The camera and exhibit move by different amounts.
5. **Unobservable movement:** The exhibit is occluded, leaves the field of view, or the scene changes enough that its pose cannot be estimated reliably.

The system must not assume that every observed scene change is camera movement. It must estimate camera pose and exhibit pose as separate quantities. Where the exhibit is rigidly attached to a moving table, the exhibit's measured pose is the relevant reference; a separate table tracker is optional unless the implementation needs it to explain or validate the motion.

### 16.2 Initial setup when no exhibit is registered

If the system has no valid saved exhibit reference, it must not select an object automatically and must not enter `MONITORING`.

The setup workflow is:

1. Initialise the D435 and validate RGB/depth streams, calibration, and working distance.
2. Build or display a current 3D scene using the available depth data (for example, a point cloud or a 3D surface representation).
3. Allow an authorised user to inspect the scene and select the intended exhibit with the mouse.
4. Convert the mouse selection into a 3D selection using the displayed scene's camera model and depth data. A 2D screen click alone is not a complete 3D object definition.
5. Highlight the selected object/region and show the user what has been selected.
6. Validate that the selection contains sufficient valid 3D data and is distinguishable from nearby background/supporting structures.
7. Capture and store a reference for later recognition and pose estimation. Depending on the selected implementation, this may include a cropped point cloud, geometric descriptors, appearance features, object dimensions, and the selected object's initial pose.
8. Require explicit user confirmation before proceeding.

If the scene representation cannot separate the exhibit from its table or nearby objects, the UI must allow the user to refine the selection or cancel setup. It must not silently register the table or background as the exhibit.

### 16.3 Authorised 3D protection-box definition

After the exhibit has been selected and registered:

1. Enter `VOLUME_CONFIGURATION`.
2. Show the selected exhibit and live 3D scene.
3. Allow a permitted user to create and adjust a 3D bounding box around the exhibit. The box must be a 3D oriented or axis-aligned box in a clearly identified coordinate frame, not merely a 2D rectangle on the RGB image.
4. Display the box over the exhibit from multiple viewpoints where possible.
5. Validate finite coordinates, positive dimensions, permitted size ranges, correct coordinate frame, and a configured protection margin.
6. Check that the box is not accidentally attached to the camera frame if it is intended to follow the exhibit.
7. Require the permitted user to review and confirm the final box.
8. Save the exhibit reference, exhibit-frame transform, box geometry, calibration/profile identifiers, configuration version, user identity/role, and configuration timestamp as one consistent configuration update.
9. Enter `MONITORING` only after the saved configuration is reloaded/verified and all sensor, pose, and health checks pass.

A configuration change during operation must require a transition to a setup/maintenance state. It must not silently modify the active protection box.

### 16.4 Runtime movement handling

For every monitoring cycle, the system should:

1. Acquire synchronised, valid RGB and depth frames from the D435.
2. Estimate the current camera pose relative to the local scene/world reference.
3. Detect and estimate the exhibit pose independently of the camera pose.
4. Evaluate camera-pose and exhibit-pose confidence and registration quality.
5. Transform the protected volume from the exhibit frame into the current scene/world frame, or transform observed 3D points into the exhibit frame.
6. Perform intrusion testing in the exhibit frame.
7. If either required transform is invalid, stale, or uncertain, enter `DEGRADED` or `RELOCALIZATION_REQUIRED`; do not continue with a stale transform as though it were current.

When the exhibit moves but remains identifiable, the box follows the exhibit through the validated exhibit pose. When movement cannot be tracked confidently, the system suspends trusted intrusion decisions and requests recovery/re-registration. The system must not automatically redefine the box from the newly observed scene, because doing so could unintentionally reduce or shift the protected region.

### 16.5 Setup permissions and configuration integrity

- Only a permitted user may enter exhibit-selection or volume-configuration mode.
- The system must distinguish viewing the 3D scene from changing the registered exhibit or protected volume.
- Require explicit confirmation for initial registration and every replacement of an existing registration.
- Record the previous and new exhibit reference/box configuration, time, and authenticated local user identity where available.
- Use validated, atomic configuration updates. If saving fails, retain the previous validated configuration and do not claim that the new setup is active.
- On startup, verify the stored configuration before enabling monitoring.
- If the configuration is absent, corrupt, incompatible, or fails validation, enter setup or fault state rather than creating an automatic default exhibit.

### 16.6 New and revised requirements

| ID | Requirement |
|---|---|
| REQ-MOV-01 | The system shall estimate camera pose and exhibit pose as separate spatial quantities. |
| REQ-MOV-02 | The system shall handle camera-only, exhibit-only, supporting-table, and independent camera/exhibit movement. |
| REQ-MOV-03 | The protected volume shall remain defined relative to the registered exhibit frame. |
| REQ-MOV-04 | If camera or exhibit pose is unreliable, the system shall suspend trusted intrusion decisions and indicate a degraded/relocalisation-required state. |
| REQ-SET-01 | If no valid exhibit reference exists, the system shall enter exhibit setup rather than monitoring. |
| REQ-SET-02 | The system shall present a 3D scene derived from current sensor data for exhibit selection. |
| REQ-SET-03 | An authorised user shall be able to select the intended exhibit in the 3D scene using a mouse or equivalent pointing input. |
| REQ-SET-04 | The system shall map the user's selection to valid 3D data and show a selection preview for confirmation. |
| REQ-SET-05 | The system shall not register an ambiguous selection or silently select an object automatically. |
| REQ-VOL-05 | Only a permitted user shall be able to create, modify, and confirm the 3D protection box. |
| REQ-VOL-06 | The protection box shall be defined in the exhibit coordinate frame and shall have validated dimensions and geometry. |
| REQ-VOL-07 | The system shall preview the 3D box around the exhibit before activation. |
| REQ-VOL-08 | Monitoring shall begin only after explicit confirmation and successful validation/persistence of the exhibit and box configuration. |
| REQ-VOL-09 | Configuration changes during monitoring shall require a controlled transition out of monitoring and shall be audited. |

### 16.7 Additional state transitions

- `STARTING` → `CALIBRATION_REQUIRED` if camera calibration/profile validation is missing or invalid.
- `CALIBRATION_REQUIRED` → `SCENE_SETUP` after camera and depth-stream checks pass.
- `SCENE_SETUP` → `EXHIBIT_SELECTION` when no valid exhibit reference is stored.
- `SCENE_SETUP` → `VOLUME_CONFIGURATION` when a valid exhibit reference exists but no valid protection box exists.
- `EXHIBIT_SELECTION` → `VOLUME_CONFIGURATION` only after authorised selection, validation, and confirmation.
- `VOLUME_CONFIGURATION` → `MONITORING` only after authorised box confirmation, configuration persistence, and all runtime checks pass.
- `MONITORING` → `DEGRADED` or `RELOCALIZATION_REQUIRED` when camera/exhibit tracking becomes unreliable or movement cannot be resolved.
- `RELOCALIZATION_REQUIRED` → `MONITORING` only after validated recovery; otherwise remain suspended or require authorised setup.
- Any state → `FAULT` on a critical hardware, configuration, or processing failure.

### 16.8 Additional physical validation cases

| Test ID | Scenario | Procedure | Expected result |
|---|---|---|---|
| MOV-T01 | Camera-only rotation | Rotate the D435 while the exhibit remains fixed. | Camera pose changes; exhibit pose in the scene frame remains consistent. |
| MOV-T02 | Camera-only translation | Translate the D435 along a measured path. | Camera transform updates; box remains aligned to the stationary exhibit. |
| MOV-T03 | Exhibit-only translation | Move the exhibit while keeping the camera fixed. | Exhibit pose updates and the protection box follows only after validation. |
| MOV-T04 | Exhibit-only rotation | Rotate the exhibit by a measured angle. | Exhibit orientation and box orientation update within the defined tolerance. |
| MOV-T05 | Table and exhibit move together | Move the supporting table with the exhibit secured on it. | The exhibit pose follows the table movement; the camera transform is not incorrectly changed. |
| MOV-T06 | Independent camera and exhibit motion | Move both by different measured translations/rotations. | Both transforms are independently estimated, or monitoring is suspended safely. |
| MOV-T07 | Earthquake-like disturbance simulation | Apply a controlled, safe shake/displacement to the test table or camera mount; do not use an actual earthquake or unsafe vibration. | Motion/tracking uncertainty is detected; the system does not silently continue with stale geometry. |
| SET-T01 | No saved exhibit | Clear the test registration and start the system. | System enters exhibit-selection setup and does not monitor. |
| SET-T02 | 3D mouse selection | Select a dummy exhibit in the 3D scene. | Correct 3D region is highlighted and shown for confirmation. |
| SET-T03 | Ambiguous selection | Select a region containing the exhibit and adjacent table/background. | System requests refinement or rejects the selection. |
| SET-T04 | Unauthorised selection | Attempt to register an exhibit without setup permission. | Registration is denied and logged. |
| VOL-T01 | Box creation | Draw a 3D box around the registered dummy exhibit. | Box is visible in the 3D scene and can be reviewed from multiple views. |
| VOL-T02 | Invalid box | Create zero-sized, malformed, or out-of-range geometry. | Box is rejected; monitoring remains disabled. |
| VOL-T03 | Box confirmation | Confirm a valid box as an authorised user. | Configuration is saved and verified before monitoring begins. |
| VOL-T04 | Box edit during monitoring | Attempt to resize or move the active box. | Edit is blocked until a controlled setup/maintenance transition occurs. |

### 16.9 Implementation note: mouse selection in a 3D scene

A mouse click on the rendered 3D view normally identifies a screen-space ray, not a complete 3D point or object by itself. The implementation must use the current view/projection matrices and valid depth or a 3D picking structure (for example, a point-cloud/mesh ray intersection) to determine what the user selected. The selected point/region should then be mapped into the scene/world frame and checked against the depth data.

The UI should make the selection understandable: highlight the selected object/region, show its approximate 3D extent, allow refinement, and require confirmation. If depth is invalid or multiple objects overlap along the selection ray, the system should ask for another selection or reject it rather than guessing.

### 16.10 Important limitation and safety behaviour

A single D435 provides depth observations from its current viewpoint; it does not guarantee that a fully occluded or visually indistinguishable exhibit can be tracked after arbitrary movement. The standard D435 also has no built-in IMU. Therefore, the system must define a supported movement range and tracking conditions, measure pose error experimentally, and fail safely when the exhibit cannot be re-identified. For larger scene changes, full occlusion, or movement outside the field of view, an authorised re-registration may be required.
