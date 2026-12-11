# 10. Training the gripper model (gripper-1)

This guide uses two segmentation stages on the wrist camera (camera 1):

1. A custom YOLO11-seg model finds the robot-specific **left jaw** and **right jaw**.
2. Pretrained **FastSAM-s** is prompted between the jaw masks and segments an arbitrary object.

`gripper_jaws` measures the opening from the jaw masks, while FastSAM handles the object without
fine-tuning an `object` class. This is deliberate: a small training set with one battery would
teach only "pink battery", not the general feature "something the gripper can hold".

The classical OpenCV pipeline remains the auto-labeller for jaws and the runtime fallback. It
depends on a fixed band and centre line; camera movement between sessions can produce up to 10°
median error. The learned jaw model avoids that dependency.

| item | value |
|---|---|
| jaw model | custom YOLO11s-seg, 2 classes: `jaw_left`, `jaw_right` |
| object model | pretrained `FastSAM-s.pt`, no custom classes |
| input | 640×480 camera frames (`imgsz 640`) |
| GPU | RTX 5060 Ti 16 GB (sm_120: **cu128** torch); jaw training uses ≈ 6 GB |
| outputs | `gripper_seg.pt` and `FastSAM-s.pt` in `src/arm_vision/config` |

## 10.1 Record training data

Record with the web panel recorder ([docs/06](06-ros2-software.md#recording-demonstrations-for-vla-training)).
Each recording is saved as `Recordings/<id>/` with `camera.avi` (640×480, 15 fps) and the
joint states. The recording's task text decides how it is labelled, so name it clearly.

1. **Open/close recordings** (task text without "grip"/"object"). Close fully, open fully and
   close again, with nothing between the jaws. These give clean jaw labels and the
   `px_per_deg` scale. Record at least one per camera mounting.
2. **Grip recordings** (task text contains "grip" or "object", e.g. `Grip battery`). These add
   jaw views behind or beside an object. FastSAM, not the trained jaw model, learns no object
   identity from these frames.

Guidelines:

- Vary camera mounting, jaw opening, lighting and background.
- Keep both jaws in view; the custom model still needs clear jaw examples.
- Grip varied objects to test FastSAM (bright, dark, shiny, matte and partially occluded).
- Hands are okay: the jaw labels are used, while FastSAM is evaluated separately.
- After remounting the camera, make a new open/close recording first.

## 10.2 Calibrate the session (`px_per_deg`)

The model gives pixels. The calibration converts them to degrees and supplies the measured
band of rows:

```powershell
. .\tools\ros_env.ps1
ros2 run arm_vision learn_gripper_jaws Recordings\<open/close id> -o src\arm_vision\config\gripper_jaws.yaml
```

Check the result in the YAML: `px_per_deg` should be ≈ 2.9 at 640×480. The fit needs a
recording with a full move. For a recording without one, pass a known scale with
`--px-per-deg 2.92`.

## 10.3 Python environment for training (Windows, RTX 50xx)

The ROS pixi environment has no torch. Train in a separate venv:

```powershell
uv venv .venv-vision --python 3.12
uv pip install --python .venv-vision\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-vision\Scripts\python.exe ultralytics opencv-python pyyaml
.venv-vision\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

RTX 50xx cards (Blackwell, sm_120) need a **cu128** build. Older CUDA builds fail with
"no kernel image is available".

## 10.4 Build the dataset (auto-labelling)

```powershell
$env:PYTHONPATH = "src\arm_vision"
.venv-vision\Scripts\python.exe tools\gripper_seg_dataset.py `
    Recordings\20261210T204303_243625Z_5cc8499f Recordings\20261210T204346_608013Z_bc71f858 `
    Recordings\20261210T204429_766706Z_ec7689df Recordings\20261210T204521_466923Z_1fc667c6 `
    Recordings\20261210T204601_389409Z_11d678d4 Recordings\20261210T205006_024415Z_d997f7b2 `
    --val 11d678d4 --overwrite
```

For each recording, the tool:

1. Learns that recording's band and centre line. Each recording gets its own calibration
   because the camera shifts. The scale comes from the fit or from `--px-per-deg`.
2. Runs the classical tracker over every `--every`-th frame (default every 2nd).
3. Writes only two YOLO-seg polygons, `jaw_left` and `jaw_right`, split at the measured gap.

Frames are skipped only when the jaws are not measured or the jaw mask is implausibly small or
large. An object is never converted into a target for the custom model.

Output in `Recordings/datasets/gripper_seg/`:

- `images/` and `labels/` (`train` and `val`)
- `data.yaml`
- `summary.json`: labelled and skipped frames per recording
- `previews/`: frames with the jaw labels drawn

**Check the previews before training.** Leave out a recording if its auto-labelled jaw masks
are cut short or misplaced. Object masks do not need correction because FastSAM creates them at
runtime.

Grip2 and Grip3 are still excluded because the classical tracker found only part of their jaws.
They are useful FastSAM test footage, but bad training examples until the jaw labels are fixed.

### Why no flips

`fliplr=0` and `flipud=0`: a horizontal flip turns the left jaw into the right one while the
label still says `jaw_left`.

## 10.5 Test FastSAM objects

The jaw model supplies the geometry; FastSAM receives a point in the middle of the jaw corridor
and returns a class-free mask. `gripper_seg.py` removes jaw pixels and rejects masks that cover
most of the image borders, which avoids treating the plain background as an object.

Use recordings with an empty gripper and with several different objects to verify both sides of
the decision. No object annotation tool is needed. If a new object is missed, lower
`fastsam_conf`, improve the jaw-corridor prompt, or increase FastSAM size. Do not add a custom
object class unless a narrow class is actually required.

## 10.6 Train

```powershell
.venv-vision\Scripts\python.exe tools\train_gripper_seg.py *> log\train_gripper_seg.log
```

| argument | default | meaning |
|---|---|---|
| `--data` | `Recordings/datasets/gripper_seg/data.yaml` | dataset |
| `--model` | `yolo11s-seg.pt` | starting weights (downloaded on first use); `yolo11m-seg.pt` for more accuracy |
| `--epochs` | 120 | stops early after 40 epochs without improvement |
| `--imgsz` | 640 | matches the camera width |
| `--batch` | 16 | ≈ 6 GB of GPU memory |
| `--device` | 0 | GPU index |
| `--install` | `src/arm_vision/config/gripper_seg.pt` | copy accepted weights here |
| `--min-mask-map` | 0.90 | reject lower mask mAP50-95 |
| `--max-p95-deg` | 3.0 | reject higher p95 validation jaw-angle error |
| `--eval-only W` | | skip training, evaluate weights `W` |
| `--export` | | `onnx` or `engine` (TensorRT) as well |

Augmentation for the wrist camera:

- **position, size and tilt**: translate 0.2, scale 0.35, rotation 8°, slight perspective.
  These cover camera shifts.
- **colour and lighting**: strong HSV.
- **composition**: mosaic, with copy-paste disabled in new jaws-only data configurations.

Runs are written to `Recordings/runs/gripper_seg*/`; see `results.png` and the `val_batch*`
images there.

## 10.7 Evaluate

After training, the script:

1. Prints mask mAP50-95 and mAP50 per class.
2. Compares the model's jaw gap with the classical measurement on the val recordings. Only
   frames where the classical measurement is reliable are compared (source `gap`, no object).
   It reports:

| metric | goal |
|---|---|
| `found` | jaws found in ≈ 100 % of frames |
| `median_err_deg` | < 1° |
| `p95_err_deg` | < 3° |
| `closed_gap_px_p95` | gap the model reads when the jaws are closed. Set `closed_px` in `GripperSegmenter` slightly above it. |

The accepted current jaw checkpoint produced: mask mAP50 **1.000**, mAP50-95 **0.966**,
242/242 jaws found, median angle error **0.80°** and p95 error **2.18°**. The 658-image train
set and 121-image val set contain jaws only. FastSAM is evaluated separately on occupied and
empty grip frames.

Also look at predictions on recordings that are not in the dataset, for example Grip2 and Grip3:

```powershell
.venv-vision\Scripts\yolo.exe segment predict model=src\arm_vision\config\gripper_seg.pt source=Recordings\20261210T205141_419712Z_16223f07\camera.avi save=True
```

## 10.8 Deploy

1. `best.pt` is copied to `src/arm_vision/config/gripper_seg.pt`. Download FastSAM once and put
   it beside the jaw weights:

   ```powershell
   .venv-vision\Scripts\python.exe -c "from ultralytics import FastSAM; FastSAM('FastSAM-s.pt')"
   Move-Item FastSAM-s.pt src\arm_vision\config\FastSAM-s.pt
   ```

   `colcon build --merge-install --packages-select arm_vision` installs both with `config/*`.
2. Install `torch` (cu128) and `ultralytics` into the Python that runs ROS. Alternatively,
   export the jaw model to ONNX; FastSAM still needs its own runtime.
3. Launch:

   ```powershell
   ros2 launch arm_start arm.launch.py gripper_seg_model:=gripper_seg.pt `
       gripper_fastsam_model:=FastSAM-s.pt gripper_seg_device:=cuda:0
   ```

These are the default launch models, so the normal hardware command already enables them; use
`gripper_seg_model:=''` to force the classical detector. The startup log reports `detector:
model` and `objects: FastSAM`. If the jaw model fails, the node uses the classical tracker. If
FastSAM alone fails, jaw measurement continues without an object mask. `auto_grip` treats
`model` measurements like the classical `gap` source.

## 10.9 Limitations and next steps

- FastSAM can return the background for a point that falls on an empty, uniform gap. Rejecting
  masks that cover the image borders prevents the common case; test empty and occupied frames.
- FastSAM does not classify the object or distinguish a hand from an object. That is useful for
  arbitrary gripping, but semantic naming still needs YOLO-World or another classifier, and
  hands can be segmented while approaching an object.
- The jaw labels come from the classical tracker, so the model can reproduce its errors. Improve
  the jaw annotations by hand only if the previews show bad jaw geometry.
- The angle still depends on `px_per_deg`. Re-learn it after mechanical changes to the gripper.
