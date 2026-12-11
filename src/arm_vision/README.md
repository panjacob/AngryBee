# arm_vision — automatic grasping from the wrist camera

`grasp_node` uses camera 1, the Microsoft LifeCam on the wrist (USB). It:

1. Segments the two black gripper jaws with OpenCV: dark pixels growing up from the bottom of
   the image. From the jaws' inner edges it gets the grasp point (between the jaws) and the jaw
   gap in pixels.
2. Finds the object with YOLO-World, an open-vocabulary YOLO. You name the object in text
   (`prompts`, default `kiwi, kiwi fruit`), so it works for things COCO has no class for.
3. Moves joint1–3 with visual servoing until the object is centred on the grasp point and
   fills `fill` (75 %) of the open jaw gap.
   - The image Jacobian is measured with small probe moves (`probe_deg`), then refined after
     every step (Broyden). No camera calibration is needed.
4. Closes the gripper (joint4) until the jaws stop moving in the image, then squeezes
   `gripper_squeeze_deg` more.
5. Lifts by retracing the approach back to the start pose.

## Install

The detector needs torch + ultralytics (CPU build; `--no-deps` keeps pip from replacing
ROS's numpy/OpenCV):

```bash
pip install --user --break-system-packages "numpy<2"
pip install --user --break-system-packages torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --user --break-system-packages --no-deps ultralytics ultralytics-thop \
    git+https://github.com/ultralytics/CLIP.git
pip install --user --break-system-packages py-cpuinfo polars psutil tqdm ftfy regex
```

The weights (`yolov8s-worldv2.pt` + CLIP, ~400 MB) download on first start.

## Run

```bash
ros2 launch arm_start arm.launch.py use_hardware:=true                        # kiwi (grasp:=true is the default)
ros2 launch arm_start arm.launch.py use_hardware:=true grasp_prompts:="apple,orange"
# or next to a running launch:
ros2 run arm_vision grasp_node --ros-args -p prompts:="['kiwi']"
```

The launch starts the node with perception off (`perception_enabled:=false`), so the detector
is not loaded until needed. On the main dashboard (http://localhost:8080), the **Gripper
segmentation** button in the Cameras panel switches it on and off (`/grasp/enable`,
`std_srvs/SetBool`). The first enable loads the model in about 15 s. While it is on, the camera 1
preview shows the overlay (`/vision.mjpg`). Starting a grasp switches perception on automatically.

Open http://localhost:8090 for the grasp page. It shows:

- the jaw mask (red), with the inner edges in green and blue
- the grasp point (magenta)
- the detections (yellow = target)

The buttons are Start grasp, Abort, Open and Close gripper. The same actions are ROS services
(`std_srvs/Trigger`): `/grasp/start_grasp`, `/grasp/abort`, `/grasp/open_gripper` and
`/grasp/close_gripper`. The status is published as JSON on `vision/status`, and the annotated
image on `vision/annotated/compressed`.

The arm must be homed and armed (START). Motion goes through the bridge's `joint_command`.

## Gripper (joint4)

By default the open/closed angles of joint4 are not needed:

- The closing direction is found on the first grasp by moving joint4 by
  `gripper_step_deg` and watching the jaw gap.
- Closing stops when the gap stops shrinking.

Once you know the values, set them for faster, repeatable grasps:

| parameter | meaning |
|---|---|
| `gripper_close_direction` | `1` or `-1` (0 = auto) |
| `gripper_open_deg` | joint4 angle of the open gripper; opened before each grasp |
| `gripper_closed_deg` | close straight to this angle instead of the image-based stop |
| `gripper_max_travel_deg` | safety limit for the image-based close (default 360) |

## Tuning

- `dark_threshold` (100): maximum gray value of the jaws. Lower it if a dark background
  merges with the jaws.
- `fill`: how wide the object should be relative to the jaw gap before closing.
- `center_tolerance_px` and `width_tolerance_px`: when the approach counts as converged.
- `max_step_deg`, `servo_speed_deg_s`, `max_travel_deg`: limit each step, the speed and the
  total travel from the start pose.
- `device`: `cuda:0` with a CUDA torch build. CPU runs at about 40 ms/frame at 320 px.

Note: the URDF/MoveIt still model joint4 as a wrist pitch joint. The grasp node doesn't use
MoveIt, so this only matters for TCP planning.

## Jaw edges and camera homing (`gripper_jaws`)

`gripper_jaws` is a light node (OpenCV only, no model) that finds the inner edges of the two
jaws in camera 1 and converts the gap to a jaw angle. `arm.launch.py` starts it on hardware with
cameras enabled.

### Calibration from a recording

The calibration in [config/gripper_jaws.yaml](config/gripper_jaws.yaml) was learned from the
640×480 open/close recording `20261210T204303_243625Z_5cc8499f` (joint4 0 → open → 0):

```bash
ros2 run arm_vision learn_gripper_jaws ~/ROS2/Recordings/<recording dir> -o src/arm_vision/config/gripper_jaws.yaml
```

The learner:

1. Finds the gap column and the rows where both jaw faces are visible.
2. Measures the gap in every frame.
3. Fits gap(px) against joint4(°), using only the steady-speed parts of the opening and closing
   moves. `--px-per-deg K` skips this fit, for recordings without a clean move.

The recording showed:

| finding | value |
|---|---|
| scale | ≈ 2.92 px of gap per joint4 degree (640×480 image) |
| band / centre line | rows 41–87 % of the height, gap centre x ≈ 0.53 × width |
| after closing back to 0° | ≈ **2.3° short of closed**; the jaws touch at about −2.2° |

So the commanded 0 does not close the gripper; the backlash depends on the direction of the
last move.

**The camera shifts between sessions.** A calibration learned in one session reads up to 10°
(median) wrong on another session's recording. Re-learn after remounting the camera, or use the
segmentation model below, which does not depend on a fixed band or centre line.

### Learned segmentation model and FastSAM (GPU, optional)

`gripper_jaws` can use a custom YOLO-seg jaw model (`jaw_left`, `jaw_right`) instead of the
classical edges: `ros2 launch arm_start arm.launch.py gripper_seg_model:=gripper_seg.pt`.
FastSAM-s is then prompted inside the measured jaw corridor and supplies a class-free `object`
mask, without training an object class on this robot's few recordings. The gap is measured
between the jaw masks and converted with `px_per_deg`; the state reports `detector: model` and
`objects: FastSAM`. Relative model paths resolve to this package's config. If the jaw model
cannot be loaded, the node logs an error and keeps the classical tracker; if only FastSAM
fails, jaw measurement continues without object masks. The ROS Python needs `torch` (cu128 for
RTX 50xx) and `ultralytics`. Training: [docs/10-train-gripper-1.md](../../docs/10-train-gripper-1.md).

### Gripped objects: jaw shape templates and object detection

When the gripper holds something dark (recording **Grip kiwi 2**: a kiwi held at joint4 = 43°),
the bright gap disappears. Measured from the gap alone, the jaws look "closed".

The learner therefore also stores
[config/gripper_jaws_templates.npz](config/gripper_jaws_templates.npz): the look of each jaw at
17 openings (every ~8 px of gap) from the same recording. For each jaw it keeps:

- the image patch of the dark jaw silhouette plus a 2 px rim of background,
- the edges measured in that frame.

In every frame, each jaw is matched against the keyframes near the previous gap with masked
normalised cross-correlation, searching ±8 px sideways. The keyframe edges move by the best
shift. Most of the silhouette is away from the gap, so an object does not hide it.

- When the bright gap agrees with the shape (within 6 px), the precise gap result is kept
  (`source: gap`). Homing precision on an empty gripper is unchanged.
- Otherwise the shape result is used (`source: template`, `score` = match per jaw, at least 0.4).

| check | result |
|---|---|
| shape only vs bright gap, Full move 0 to 100 | median 0.4 px, max 3.9 px error |
| Grip kiwi 2, holding | gap ≈ 110 px = 72° of jaw opening (motor at 43°: the jaws stalled on the kiwi) |
| speed | ≈ 30 ms per 320×240 frame |

### Segmentation: jaws and any object between them

Every frame is segmented into **jaws** and **object** (`masks` in Python, polygon outlines in
`~/state` `segments`).

- **Jaws**: each jaw's learned silhouette (from the keyframe that matched), moved by the matched
  shift. Holes such as the bolt are filled. This needs no bright gap, so it also works while
  gripping.
- **Object**: no object class is assumed (kiwi, box, can, …). The background behind the jaws is
  bright and grey, so any pixel darker or more saturated than it is foreground.
  - The search starts from the largest foreground blob in the corridor between the jaw edges,
    above the jaw base.
  - From there the object is followed over the whole image except the jaws, so a part sticking
    out above the jaw tips is included.
  - Skin-coloured pixels (a hand placing the object) are left out. A hand alone is reported as
    `label: hand`; everything else is `label: object`.
  - A hand holding the object is also cut off by shape, even when it is in shadow. Starting
    from the jaw tips, each row of the object is compared with the object's width between
    the jaws. The first rows that are much wider (×1.3) and stay wide are the hand or arm.
    Everything from there to the image edge is removed, and `hand: true` is set. Rows that span
    from jaw to jaw are never cut, so a held object is kept whole.
  - `width_px` is the object's width across the jaws (90th percentile of its row widths). The
    pale, lit side of an object can be missed, so this tends to be too small (battery 19–47 px
    vs 49 px).
  - `box` is the bounding box of the object mask. `held` means it touches both jaws.
- Limitations:
  - An object as bright and grey as the background is not seen.
  - A hand that is no wider than the object (e.g. only fingertips) can still be included.
  - A skin-coloured object (e.g. a peach) may be mistaken for a hand.

| check | result |
|---|---|
| Grip kiwi 2, frames 90–190 (held) | the jaws and the whole fruit are segmented, including the part above the tips; no overlap |
| Grip battery, frames 42–175 (hand holding the battery) | the hand is cut off; held frames (190+) keep the whole battery |
| synthetic blue, yellow and black boxes | IoU > 0.85 with the true box |
| speed | ≈ 36 ms per 320×240 frame including segmentation; ≈ 1 kB of polygons per state message |

### Jaws hidden by the object: `hold`

When neither the bright gap nor the templates find the jaws (e.g. a hand and an object cover
them), `JawTracker` reuses the last good measurement while the gripper motor has not moved
(within 0.3°): `source: hold`. A measurement whose angle is more than 25° below the motor angle
is rejected, because the jaws cannot close past the motor.

YOLO-World (`grasp_node`) does not find the kiwi this close to the camera: the best score was
0.02 ("ball"), so this class-free segmentation covers that case. Camera homing refuses to start
while an object is between the jaws.

### Topics and services

| Interface | Type | Description |
|---|---|---|
| `image_topic` (sub) | `sensor_msgs/CompressedImage` | default `camera/image_raw/compressed`; the launch uses camera 1 |
| `~/state` (pub) | `std_msgs/String` | JSON at `rate` Hz: `ok`, `gap_px`, `jaw_deg` (0 = touching), `closed`, `edges` `[[y, left_x, right_x], …]`, `source` (`gap`/`template`/`hold`), `score`, `object` (`label` `object`/`hand`, `box`, `area`, `held`, `width_px`, `hand`), `segments` (`jaws`, `object`: polygons `[x, y, x, y, …]`), `image`, `motor_deg`, `homing`, `grip` (`enabled`, `state`, `message`, `width_px`, …) |
| `~/home` (srv) | `std_srvs/Trigger` | Start camera homing (in the background; progress in `~/state` `homing`) |
| `~/abort` (srv) | `std_srvs/Trigger` | Stop camera homing |
| `~/grip` (srv) | `std_srvs/SetBool` | Turn **Grip object** on/off (see below) |
| `jog_topic` (pub) | `std_msgs/String` | default `/jog`: the bridge jog command, used by Grip object |

Camera homing uses the bridge's `joint_command`, `~/set_position` and `~/set_zero_<joint>`. It
needs the arm armed (START). STOP aborts it. The steps are:

1. Open to `open_deg` (30°), then close to `approach_deg` (15°). After this, every move is a
   closing move, so the backlash is taken up.
2. Close in steps until the camera sees the jaws touch. Each step is a fraction of the
   measured opening.
   - Between steps, the joint position is relabelled with `~/set_position`, so targets stay
     inside the soft limits.
3. Press a further `press_deg` (0.5°), then make that position the new 0 with
   `~/set_zero_<joint>`.

Other parameters: `homing_speed_deg` (10), `settle_s` (0.4), `homing_frames` (5, frames
averaged per measurement), `margin_deg` (2) and `calibration_file`.

On the dashboard:

- The camera 1 preview shows the left and right jaw edges, the measured gap, and a badge with
  the jaw angle. The edges turn green when the jaws are closed. Turn the overlay off with
  **Jaw edges: on/off**.
- The joint4 position gauge has a second, honey-coloured ring: the camera's jaw angle. A dashed
  line joins it to the motor dot.
- Chips under the gauge show the motor angle, the camera angle, Δ (motor − camera) and the gap
  in px.
- The preview colours the jaws red and an object between them green (the segmentation), with
  a label (`object · held`) and a chip under the gauge. Δ is hidden while an object is there,
  because a stalled gripper is expected. **by jaw shape** marks frames where the edges come
  from the templates.
- **Home (camera)** runs camera homing. The button changes to **Abort camera homing** while it
  runs.
- **Grip object: off/on** (next to the camera buttons) turns automatic gripping on, see below.
  The state is shown next to it.

### Grip object (`~/grip`, `auto_grip.py`)

While on, the gripper follows what the wrist camera sees:

| state | what happens |
|---|---|
| `opening` | No object between the jaws (for `vanish_s` 1 s): open to `open_deg` (75°), then wait. |
| `waiting` | Open, waiting for an object. |
| `closing` | An object is seen: close at `fast` (20°/s), slowing to `slow` (6°/s) once the gap is within 1.4 × object width + `slow_px` (30 px). |
| `holding` | Contact: the motor is stopped and holds its position. |

Not crushing the object: the gripper stops (and holds where it is; the drivers stay on) as soon as

- the object touches both jaws (`held`) and the gap is within `held_px` (5 px) of the object width, or
- the jaws stop closing while the motor still turns (stall: the gap shrinks less than
  `stall_px` 1.5 px over `stall_deg` 3° of motor travel for `stall_s` 0.4 s). The backlash at
  the start of a closing move (≈ 30°, the jaws do not move) is not counted as a stall: stall
  detection starts only once the jaws are seen to follow the motor, and after
  `backlash_deg` (35°) without that the gripper stops anyway.

If the jaws close completely (gap ≤ 2 px) the object was missed: it opens again. If the
object goes away while holding, it opens. It turns itself off when the arm is disarmed (STOP)
and refuses to start while camera homing runs (and the other way round).

| replay | stops at | true object width |
|---|---|---|
| Grip battery | gap 51 px | 49 px |
| Grip kiwi 2 | gap 110 px | 110 px |

Grip object moves joint4 through the bridge's jog topic at `grip_rate` (20 Hz), and only while
it moves. A jog message stops every joint it does not name, so do not jog other joints while
it is closing or opening. Parameters are `grip_<name>` for every name above (e.g.
`grip_slow`, `grip_held_px`), plus `grip_stale_s` (0.5, the newest measurement must be this
fresh) and `jog_topic`.
