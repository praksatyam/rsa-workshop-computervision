# RSA Workshop — Computer Vision Requirements

## Project overview
A computer-vision pipeline, delivered as a Jupyter notebook, that watches a
video of the RoboArm Stacker arena and tracks the cuboid blocks that the
robot will pick and stack. Each block carries a unique ArUco marker; a static
catalog keyed by marker id gives the block's class, dimensions, and mass.
The pipeline's job is to produce per-frame telemetry in the robot's board
frame so a planner can consume it.

Input: `arena_synthetic_1080p.mp4` (1920×1080, 30 fps, 843 frames, ~28.1 s).

Authoritative rules source:
<https://docs.rsadelft.nl/roboarm/Competition/> (RoboArm 2026 — Stacker
Challenge). This file mirrors what matters for the CV pipeline; if the two
disagree, the source of truth is the live competition page.

## Arena (per competition rules)

- **Field:** 1000 × 1000 mm square, with 25 mm perimeter walls.
- **Robot boundary box:** 450 × 450 × 300 mm. The robot must stay inside it
  for the whole run; fitting the start and end states inside this box earns a
  bonus.
- **Stacking footprint:** 175 × 175 mm. A block only scores if it rests
  entirely inside this footprint at the end of the run.
- **Clearances:** minimum 50 mm between blocks, walls, and the robot base.
- **Coordinate frame:** origin `(0, 0)` is the exact centre of the robot's
  base plate. Units: millimetres. Yaw: 0°–360°.
- **Initial deployment:** 16 blocks (4 of each type) placed in randomised
  positions across the arena.

## Block catalog (per competition rules)

The rules define exactly 16 blocks, assigned ArUco ids 1–16:

| Marker IDs | Class            | L × W × H (mm) | Mass  | Base points | Notes                       |
|------------|------------------|----------------|-------|-------------|-----------------------------|
| 1–4        | Light Cube       | 50 × 50 × 50   | 30 g  | 1           | Standard profile            |
| 5–8        | Heavy Cube       | 50 × 50 × 50   | 240 g | 3           | Steel ball bearings inside  |
| 9–12       | Horizontal Balk  | 100 × 50 × 50  | 60 g  | 2           | Long side down              |
| 13–16      | Vertical Balk    | 50 × 50 × 100  | 60 g  | 2           | Short side down             |

ArUco dictionary: not stated in the rules and not confirmed from the video
yet. First notebook step is still to scan candidate dictionaries against
frame 0 and lock it in. `DICT_4X4_50` in the notebook is a placeholder.

## Scoring (reference — the planner cares, the CV pipeline doesn't score)

- Base points per block as above.
- Height multiplier by layer (block's base elevation above the stacking
  footprint): layer 1 (0–50 mm) ×1.0, layer 2 (51–100) ×1.5, layer 3
  (101–150) ×2.0, layer 4 (151–200) ×2.5, layer 5+ (201+) continues to
  stack. The CV pipeline must therefore report each block's z-height so the
  planner can compute its layer.
- Bonuses: +5 for completion under 3 min; +5 for staying inside the
  boundary box at start and end. Judges hold a 20-point pool for
  engineering design (up to +10).
- Penalty: dragging a block (continuous sliding/pushing >25 mm) voids its
  points.
- Scoring eligibility: the stack must remain standing unassisted for ≥5 s
  after the run ends, and each scoring block must be entirely inside the
  175 × 175 mm footprint.
- Match duration: 6 minutes, fully autonomous.
- Tie-breaker: shortest completion time.

## Functional requirements (CV pipeline)

1. **Board coordinate frame** — establish a mapping from image pixels to the
   board frame (origin at robot base centre, mm). The rules do **not**
   require corner ArUco markers, so the calibration strategy depends on
   what the actual video shows. Candidates, in order of preference:
   (a) corner / fiducial markers if the synthetic video happens to include
   them; (b) a known arena feature of known dimension (e.g. the 175 × 175
   stacking square, or the 1000 × 1000 field edge) manually or
   automatically picked; (c) camera intrinsics + extrinsics if a
   calibration step is added later. **Step 1 of the real pipeline is to
   inspect frame 0 and pick (a)/(b)/(c).**
2. **Block detection** — detect every ArUco marker in each frame, filter to
   ids 1–16, and look up class + dimensions + mass from the catalog.
3. **Pose estimation** — using the catalog's known physical marker size
   (the full top-face edge for cubes; TBD for balks — the marker is
   assumed to sit on one specific face, which we'll confirm from the
   video) and a camera matrix, estimate each marker's 6-DoF pose.
4. **Virtual 3D bounding box** — draw the block's 3D bounding box in image
   space from its pose and catalog dimensions, and also report its 2D
   footprint on the board plane.
5. **Per-frame telemetry** — for each visible block:
   `{id, class, x_mm, y_mm, z_mm, yaw_deg, zone}` where `zone ∈ {field,
   stacking}` and the stacking test is "footprint entirely inside the
   175 × 175 mm square". Units and sign conventions match the rules
   (mm, 0°–360°).
6. **Stacking memory** — when a block is placed on top of another inside
   the stacking footprint, remember the stack so an occluded lower block's
   last known pose is still reported. Layer index (1, 2, 3, …) is reported
   so the planner can apply the height multiplier.
7. **Robot-handoff payload** — emit per-frame output matching the rules'
   on-wire format, one JSON array per newline, e.g.
   `[{"id": 2, "x": 150.5, "y": -45.0, "theta": 90.0}, ...]`. In the
   notebook we just print / log this; the serial link (115200 8N1) is a
   downstream concern.

## Technical requirements

- **Python:** 3.14.7 (system toolchain).
- **Virtual environment:** `.venv/` at the repo root. Activate with
  `source .venv/bin/activate`.
- **Packages** (`pip install -r requirements.txt`):
  - `opencv-contrib-python` (5.1.0) — ArUco detection + pose estimation.
  - `numpy` — array math, homography, pose vectors.
  - `matplotlib` — inline frame/overlay visualisation in the notebook.
  - `jupyterlab`, `ipykernel` — notebook runtime and kernel registration.
- **Jupyter kernel:** `rsa-cv` (display name "Python (rsa-workshop-cv)").
- **Entry point:** `arena_cv.ipynb`.
- **Assets:** `arena_synthetic_1080p.mp4` in the repo root.

## Open questions / unknowns

- **ArUco dictionary** — not specified in the rules. To be identified from
  frame 0.
- **Which face carries the marker on each block** — cube top is the obvious
  guess; for balks it's unclear whether the marker sits on the 100×50 face
  or the 50×50 face. Will confirm visually.
- **Physical marker edge length** — needed for pose estimation. Likely a
  fixed fraction of the smallest block face, but to be measured in the
  video.
- **Calibration strategy for pixel → mm** — depends on what the synthetic
  video includes. Decide at step 1.
- **Camera intrinsics** — unknown for the synthetic video. If pose
  accuracy matters we may need to estimate them (checkerboard, or trust
  the known arena geometry).

## Out of scope (for now)

- Robot motion planning / inverse kinematics.
- Serial / UART wire layer (115200 8N1). We produce the JSON payload; the
  robot side consumes it.
- Multi-camera fusion.
- Full camera-intrinsic calibration from a calibration board unless
  required.
