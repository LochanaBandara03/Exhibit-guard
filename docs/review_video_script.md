# Exhibit Guard — 2-Minute Project Review Video Script & Recording Guide

A timed **2-minute (120 s)** voiceover script (~290 words at a natural speaking pace) paired with a shot list and step-by-step screen-recording instructions for capturing the 6 short test clips.

---

## Part 1: Short Test Clips Shot List (6 Clips, ~10–20 s each)

| Clip | Filename | Length | What to Record on Screen | UI Settings |
|---|---|---|---|---|
| **Clip 1 — Markerless Setup** | `clip1_setup.mp4` | ~20 s | Drag ROI around the exhibit → 30-frame stabilization bar → slide **Obj Depth (+Z)** and **Safety Margins** (live 3-D depth-occluded boxes) → click **Save & Start Monitoring**. | Depth View: **On** |
| **Clip 2 — Passer-by Ignored** | `clip2_passerby.mp4` | ~12 s | Someone walks **behind** and waves **beside** the exhibit outside the green 3-D box. Status stays green **`PROTECTED · CLEAR`**. | Depth View: **On** |
| **Clip 3 — Dynamic Tracking** | `clip3_dynamic_tracking.mp4` | ~15 s | Slowly slide the exhibit left/right inside the **grey `home_box`**. Cyan artifact box + green safety box track smoothly (`TRACKING %`) with **0 false alarms**. | Depth View: **Off** |
| **Clip 4 — Intrusion & Live Tuning** | `clip4_intrusion.mp4` | ~15 s | Reach a hand into the moving safety box (even right in front of the exhibit). Yellow **`SUSPECT`** → red **`ALARM: INTRUSION`** + orange cm² blob box (`OCCLUDED` anti-hijack hold). Briefly show **Depth Floor** / **Min Blob Area** sliders. | Depth View: **Off** |
| **Clip 5 — Geofence & Return-After-Loss** | `clip5_geofence_loss.mp4` | ~20 s | Move exhibit outside grey `home_box` → **`ALARM: OUT OF ZONE`**; remove from view (~2.5 s) → **`ALARM: ARTIFACT LOST`**; return it → amber **`UNCONFIRMED AFTER LOSS`** → click **Confirm Artifact** → back to green. | Depth View: **Off** |
| **Clip 6 — Event Log & Snapshots** | `clip6_events.mp4` | ~12 s | Open **Events** tab → show system-datetime entries (`INTRUSION`, `OUT OF ZONE`, `ARTIFACT LOST`) → click an event to preview saved color + Turbo depth snapshots. | Depth View: **Off** |

---

## Part 2: 2-Minute Review Video Script

### **0:00 – 0:15 · Intro & Problem**
*Visual: Title slide / Architecture diagram [pipeline.png](pipeline.png)*

> "Hi, this is **Exhibit Guard** — a 3-D depth-camera museum alarm built with an Intel RealSense D435. Standard 2-D cameras raise false alarms whenever visitors walk behind an exhibit. Exhibit Guard protects a true **3-D volume** around the artifact in real time through an all-in-one local Web UI."

### **0:15 – 0:40 · Markerless 3-D Setup**
*Visual: **Clip 1** (`clip1_setup.mp4`)*

> "Everything runs from a single browser interface with no markers or chessboard calibration. In Setup, we simply drag a 2-D box around the exhibit on the RGB feed. The system stabilizes 30 depth frames, runs depth-seeded **GrabCut** to isolate the object from the desk, and anchors its 3-D front face at the 3rd-percentile depth so there is zero pixel shift. Using the live sliders, we set the object's depth and asymmetric safety margins — keeping the bottom flush with the table — then click **Save** to start monitoring."

### **0:40 – 0:55 · Depth Filtering & Ignoring Passers-by**
*Visual: **Clip 2** (`clip2_passerby.mp4`)*

> "Hardware spatial and temporal depth filters plus a hole-safe median filter keep the depth feed stable even under lighting changes. Notice how the 3-D wireframes are depth-occluded behind the exhibit, and when someone walks behind or beside the safety box, their 3-D coordinates fall outside the volume — producing **zero false alarms**."

### **0:55 – 1:15 · Dynamic Tracking & Moving Safety Shell**
*Visual: **Clip 3** (`clip3_dynamic_tracking.mp4`) + brief flash of [dynamic_tracking.png](dynamic_tracking.png)*

> "If the exhibit is shifted inside its original protected area — shown by the grey **home box** — our hybrid **ORB, masked template, and HSV tracker** locks onto it continuously. Instead of static background subtraction, we use a **3-D Safety Shell** that subtracts the padded artifact volume from the moving safety box, so the protection moves smoothly with the exhibit."

### **1:15 – 1:32 · Intrusion Detection, Anti-Hijack & Dwell Timer**
*Visual: **Clip 4** (`clip4_intrusion.mp4`)*

> "When a hand enters the moving safety shell, a front-occlusion check freezes the tracker so the intruder cannot hijack the box. Strange pixels are filtered into physical **cm² blobs**, and a **200-millisecond dwell timer** rejects single-frame glitches before triggering **ALARM: INTRUSION** with an audible beep. Operators can also tune **Depth Floor** and **Min Blob Area** live."

### **1:32 – 1:48 · Geofence & Return-After-Loss Confirmation**
*Visual: **Clip 5** (`clip5_geofence_loss.mp4`)*

> "If the exhibit is moved outside the grey home zone, the system immediately flags **OUT OF ZONE**. If it disappears past the timeout, it triggers **ARTIFACT LOST**. Crucially, even if an object is returned and re-identified later, Exhibit Guard keeps it flagged as **UNCONFIRMED AFTER LOSS** until a human operator physically verifies it and clicks **Confirm Artifact**."

### **1:48 – 2:00 · Event Log & Wrap-Up**
*Visual: **Clip 6** (`clip6_events.mp4`)*

> "Every alarm is automatically logged with the local **system date and time**, duration, blob area, and alarm reason, along with depth-occluded RGB and 16-bit depth snapshots in the **Events** tab. That's Exhibit Guard — reliable, markerless, dynamic 3-D exhibit protection. Thank you!"

---

## Part 3: Step-by-Step Screen-Recording Instructions

### Before You Hit Record (One-Time Prep — ~2 minutes)

1. **Position hardware & exhibit:**
   - Mount the RealSense D435 on the tripod facing the exhibit at **0.8–1.2 m** on a flat table/desk.
   - Leave clear space **behind** the exhibit (at least ~0.5–1.0 m) so someone can walk behind it in Clip 2.
2. **Clear old test events (so Clip 6 looks clean):**
   ```powershell
   Remove-Item events\0*.jpg, events\0*.png, events\events.csv -ErrorAction SilentlyContinue
   ```
3. **Launch the Web UI:**
   ```powershell
   uv run --extra realsense exhibit-guard --source realsense
   ```
   - Maximize the browser window (`F11` or full-screen 1080p) at `100%` zoom.
4. **Set up your screen recorder** (OBS Studio or `Win + Shift + R` Snipping Tool):
   - Record **only the browser window** (no taskbar or notifications).
   - Mute your microphone while recording the clips (add clean voiceover afterward).

---

### Clip 1 — Markerless 3-D Setup (`clip1_setup.mp4`, ~20 s)

**Goal:** Show dragging ROI → depth stabilization → GrabCut & 3-D box margin tuning → Save.

1. **Before clicking Record:**
   - Click **`Depth View: Off`** in the header so it switches to **`Depth View: On`** (RGB + Turbo Depth side-by-side).
   - If the app auto-started in **Monitor** mode, click **`Re-select Artifact`** to sit cleanly on **Setup · Step 1 (ROI)**.
2. **Hit Record:**
   - **0–2 s:** Pause briefly so the viewer sees the live RGB + Turbo Depth feeds.
   - **2–6 s:** Click and drag a yellow dashed box tightly around the exhibit on the RGB feed, then click **`Confirm ROI`**.
   - **6–9 s:** Hold still and let the **Stabilizing 3-D Depth** progress bar run to `100%` (auto-switches to Step 3 with cyan artifact box + green safety box).
   - **9–16 s:** Slowly drag two sliders so viewers see the 3-D boxes update live:
     - Adjust **`Obj Depth (+Z)`** to match the exhibit's physical thickness.
     - Adjust **`Uniform Margin`** (e.g., `12–15 cm`), leaving **`Bottom Y Margin`** at `0 cm` (flush with the table).
   - **16–20 s:** Click **`Save & Start Monitoring`** → wait 2 s to show status turn green **`PROTECTED · CLEAR`** and the 3-box HUD appear.
3. **Stop Recording** → save as `clip1_setup.mp4`.

---

### Clip 2 — Passer-by Ignored / Zero False Alarms (`clip2_passerby.mp4`, ~12 s)

**Goal:** Prove depth-based 3-D protection ignores people behind and beside the exhibit.

1. **Before clicking Record:**
   - Keep **`Depth View: On`** so viewers can see the person in the depth map at a deeper distance while the box stays green.
   - Confirm status says **`PROTECTED · CLEAR`**.
2. **Hit Record:**
   - **0–2 s:** Steady shot of the clear exhibit.
   - **2–7 s:** Have a teammate walk **behind** the exhibit (visually behind the green box on RGB, at least 30–50 cm behind the safety box).
   - **7–11 s:** Have them wave a hand **beside** the exhibit (just outside the left/right green edge).
   - **11–12 s:** Pause — confirm the box stayed **green** and status remained **`PROTECTED · CLEAR`** the entire time.
3. **Stop Recording** → save as `clip2_passerby.mp4`.

---

### Clip 3 — Dynamic Tracking Inside Home Zone (`clip3_dynamic_tracking.mp4`, ~15 s)

**Goal:** Show the exhibit moving inside the grey `home_box` with the cyan + green boxes following smoothly and 0 false alarms.

1. **Before clicking Record:**
   - Click **`Depth View: On`** → **`Depth View: Off`** so the RGB feed fills the main area cleanly.
   - Confirm **`TRACKING (XX%)`** and **`IN HOME ZONE`** are both green in the **Artifact Tracking** card.
2. **Hit Record:**
   - **0–2 s:** Steady exhibit centered inside the grey **`home_box`**.
   - **2–7 s:** Grip the exhibit gently from behind/bottom (or slide its base/mat) and move it **smoothly 5–10 cm to the right**, keeping its center inside the grey `home_box`.
   - **7–9 s:** Remove your hand so the exhibit sits still — cyan + green boxes lock onto the new position and status stays green **`PROTECTED · CLEAR`**.
   - **9–14 s:** Slide it **back toward the center** (or slightly left) inside the grey `home_box` and pull your hand away.
   - **14–15 s:** Pause on the green **`PROTECTED · CLEAR`** state.
3. **Stop Recording** → save as `clip3_dynamic_tracking.mp4`.

---

### Clip 4 — Intrusion Detection, Occlusion Hold & Live Tuning (`clip4_intrusion.mp4`, ~15 s)

**Goal:** Trigger **`ALARM: INTRUSION`**, show the orange cm² blob + tracker anti-hijack hold, and showcase live tuning sliders.

1. **Before clicking Record:**
   - Keep **`Depth View: Off`** and confirm status is **`PROTECTED · CLEAR`**.
2. **Hit Record:**
   - **0–2 s:** Clear exhibit.
   - **2–7 s:** Reach your hand **into the green safety box** (near the side or directly in front of the exhibit) and **hold for ~3 s**:
     - Box flashes **yellow (`SUSPECT`)** during the `200 ms` dwell timer, then turns **red (`ALARM: INTRUSION`)** with an orange `#id XXcm2` blob box around your hand.
     - Cyan exhibit box stays frozen in place (`OCCLUDED` hold) instead of jumping onto your hand.
   - **7–10 s:** Pull your hand back out — wait ~2 s for cooldown to return to green **`PROTECTED · CLEAR`**.
   - **10–15 s:** Move the cursor to **Live Detection Tuning** on the right panel and nudge **`Min Blob Area`** slightly up and back (e.g., `25 → 45 → 25 cm²`) and hover over **`Depth Floor`**.
3. **Stop Recording** → save as `clip4_intrusion.mp4`.

---

### Clip 5 — Out-of-Zone & Return-After-Loss Confirmation (`clip5_geofence_loss.mp4`, ~20 s)

**Goal:** Demonstrate **`OUT OF ZONE`**, **`ARTIFACT LOST`**, **`UNCONFIRMED AFTER LOSS`**, and clicking **`Confirm Artifact`**.

1. **Before clicking Record:**
   - Keep **`Depth View: Off`**, exhibit centered, status green **`PROTECTED · CLEAR`**.
2. **Hit Record:**
   - **0–5 s (`OUT OF ZONE`):** Slide the exhibit **outside** the grey `home_box` (far left or right) and hold ~2 s until **`ALARM: OUT OF ZONE`** and red **`OUT OF ZONE`** appear.
   - **5–10 s (`ARTIFACT LOST`):** Lift the exhibit completely out of the camera's view and hold **~2.5 s** (past the `1.5 s` timeout) until **`LOST`** and **`ALARM: ARTIFACT LOST`** trigger.
   - **10–15 s (`UNCONFIRMED AFTER LOSS`):** Place the exhibit **back inside the grey `home_box`** and pull your hands away. Hold ~3 s so viewers see:
     - Tracker locks back on (`TRACKING %`)
     - Guard Status turns **amber** **`UNCONFIRMED AFTER LOSS`**
     - Amber banner **`Returned after loss — not confirmed`** + **`Confirm Artifact`** button appear
   - **15–20 s (`Confirm`):** Click **`Confirm Artifact`** → warning disappears and Guard Status returns to green **`PROTECTED · CLEAR`**.
3. **Stop Recording** → save as `clip5_geofence_loss.mp4`.

---

### Clip 6 — Event Log & Snapshots (`clip6_events.mp4`, ~12 s)

**Goal:** Show recorded alarm history with system datetime and color + depth snapshots.

1. **Before clicking Record:**
   - Stay in the browser window right after Clip 5 (fresh `INTRUSION`, `OUT OF ZONE`, and `ARTIFACT LOST` events are now logged).
2. **Hit Record:**
   - **0–2 s:** Click the **`Events`** tab in the right sidebar (click **`Refresh`** if needed).
   - **2–5 s:** Pause so viewers can read `#ID — REASON`, local **system date & time** (`YYYY-MM-DD HH:MM:SS`), duration, and blob area.
   - **5–9 s:** Click the **`INTRUSION`** event → pause 3–4 s on the **Event Preview** showing both the depth-occluded **color snapshot** (with timestamp & red box) and the **Turbo depth snapshot**.
   - **9–12 s:** Click the **`OUT OF ZONE`** or **`ARTIFACT LOST`** event briefly to show another logged snapshot.
3. **Stop Recording** → save as `clip6_events.mp4`.

---

### Quick Verification After Recording

Skim the 6 clips before shutting down the camera setup to confirm:
- **Clip 1:** ROI drag → progress bar → sliders → Save.
- **Clip 2:** Stays **green** the whole time while someone walks behind/beside.
- **Clip 3:** Stays **green** while the exhibit moves inside the grey box.
- **Clip 4:** Red **`ALARM: INTRUSION`** + orange `cm²` blob.
- **Clip 5:** **`OUT OF ZONE`** → **`ARTIFACT LOST`** → **`UNCONFIRMED AFTER LOSS`** → click **`Confirm Artifact`** → green.
- **Clip 6:** **System datetime** + both **color and Turbo depth previews**.
