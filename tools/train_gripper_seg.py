r"""Train only the two gripper-jaw classes (YOLO-seg) on the GPU and install arm_vision weights.

    .venv-vision\Scripts\python.exe tools\train_gripper_seg.py [--model yolo11s-seg.pt] [--epochs 120]

The dataset contains jaw_left and jaw_right. Arbitrary objects are not fine-tuned: pretrained
FastSAM is prompted in the jaw corridor at runtime. The best weights are copied to
src/arm_vision/config/gripper_seg.pt and checked against the classical jaw opening measurement.
See docs/10-train-gripper-1.md. Needs the .venv-vision environment (torch CUDA + ultralytics).
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'arm_vision'))
from arm_vision import jaw_edges as je  # noqa: E402
from arm_vision.gripper_seg import GripperSegmenter  # noqa: E402


def evaluate(weights, recordings, device, every=1):
    """Per recording: model vs classical (calibrated on that recording) jaw opening."""
    report = {}
    for directory in recordings:
        frames, degrees, _, _ = je.load_recording(directory)
        try:
            cal, _, templates = je.learn_from_recording(directory)
        except ValueError as error:
            print(f'{os.path.basename(directory)}: no reference ({error})')
            continue
        tracker = je.JawTracker(cal, templates)
        seg = GripperSegmenter(weights, cal, device=device)
        errors, closed_gaps, found, total = [], [], 0, 0
        for i, (frame, deg) in enumerate(zip(frames, degrees)):
            ref = tracker.update(frame, deg)
            if i % every:
                continue
            total += 1
            m = seg.measure(frame)
            found += m.ok
            if m.ok and ref.ok and ref.source == 'gap' and not ref.object:
                errors.append(m.gap_px - ref.gap_px)
                if ref.closed:
                    raw = np.median([r - l for _, l, r in m.edges])
                    closed_gaps.append(float(raw))
        errors = np.abs(errors) / cal.px_per_deg if errors else np.array([np.nan])
        report[os.path.basename(directory)] = {
            'found': f'{found}/{total}',
            'compared': int(np.isfinite(errors).sum()),
            'median_err_deg': round(float(np.nanmedian(errors)), 2),
            'p95_err_deg': round(float(np.nanpercentile(errors, 95)), 2),
            'closed_gap_px_p95': round(float(np.percentile(closed_gaps, 95)), 2) if closed_gaps
            else None,
        }
        print(os.path.basename(directory), report[os.path.basename(directory)])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=os.path.join(ROOT, 'Recordings', 'datasets',
                                                       'gripper_seg', 'data.yaml'))
    parser.add_argument('--model', default='yolo11s-seg.pt',
                        help='start weights (COCO pretrained, downloaded once) or a .pt to continue')
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--device', default='0')
    parser.add_argument('--name', default='gripper_seg')
    parser.add_argument('--install', default=os.path.join(ROOT, 'src', 'arm_vision', 'config',
                                                          'gripper_seg.pt'),
                        help="copy an accepted best.pt here ('' = do not install)")
    parser.add_argument('--min-mask-map', type=float, default=0.90,
                        help='do not install below this mask mAP50-95')
    parser.add_argument('--max-p95-deg', type=float, default=3.0,
                        help='do not install above this p95 jaw-opening error in validation')
    parser.add_argument('--eval-only', metavar='WEIGHTS', help='skip training, evaluate WEIGHTS')
    parser.add_argument('--export', choices=['onnx', 'engine'], help='also export the model')
    args = parser.parse_args(argv)

    from ultralytics import YOLO  # noqa: PLC0415

    if args.eval_only:
        best = args.eval_only
    else:
        model = YOLO(args.model)
        model.train(
            data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=args.device, project=os.path.join(ROOT, 'Recordings', 'runs'), name=args.name,
            exist_ok=False, patience=40, workers=4, seed=0,
            # Never mirror: a flip turns the left jaw into a right one.
            fliplr=0.0, flipud=0.0,
            # The camera mount shifts between sessions: move, scale and tilt the image a lot.
            translate=0.2, scale=0.35, degrees=8.0, perspective=0.0005,
            # Lighting changes (auto exposure, room light).
            hsv_h=0.02, hsv_s=0.6, hsv_v=0.5,
            mosaic=1.0, close_mosaic=15, copy_paste=0.0)
        best = os.path.join(str(model.trainer.save_dir), 'weights', 'best.pt')
        print('best weights:', best)

    metrics = YOLO(best).val(data=args.data, imgsz=args.imgsz, device=args.device, plots=False,
                             verbose=False)
    names = metrics.names
    per_class = {names[c]: round(float(metrics.seg.maps[c]), 3) for c in names}
    print('mask mAP50-95:', round(float(metrics.seg.map), 3), 'mAP50:',
          round(float(metrics.seg.map50), 3), 'per class:', per_class)

    summary_path = os.path.join(os.path.dirname(args.data), 'summary.json')
    val_recordings = []
    if os.path.exists(summary_path):
        with open(summary_path, encoding='utf-8') as f:
            val_recordings = [os.path.join(ROOT, 'Recordings', s['recording'])
                              for s in json.load(f) if s.get('split') == 'val']
    device = 'cpu' if args.device == 'cpu' else f'cuda:{args.device}'
    opening_report = {}
    if val_recordings:
        print('jaw opening, model vs classical on the validation recordings:')
        opening_report = evaluate(best, val_recordings, device)

    mask_map = float(metrics.seg.map)
    p95_errors = [value['p95_err_deg'] for value in opening_report.values()
                  if np.isfinite(value['p95_err_deg'])]
    accepted = mask_map >= args.min_mask_map and all(
        error <= args.max_p95_deg for error in p95_errors)
    if args.install and accepted:
        shutil.copy2(best, args.install)
        print('installed', args.install)
    elif args.install:
        print(f'NOT installed: mask mAP50-95 {mask_map:.3f} (requires {args.min_mask_map:g}) '
              f'and p95 opening errors {p95_errors or "unavailable"} '
              f'(each must be <= {args.max_p95_deg:g} deg)')
    if args.export:
        print('exported', YOLO(best).export(format=args.export, imgsz=args.imgsz, half=True,
                                            device=args.device))


if __name__ == '__main__':
    main()
