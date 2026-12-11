"""Auto-label wrist camera recordings for the gripper segmentation model (YOLO-seg format).

    python tools/gripper_seg_dataset.py [recordings ...] [--out Recordings/datasets/gripper_seg]

Every recording (Recordings/<episode>, default: all) is labelled by the classical pipeline of
arm_vision.jaw_edges with a calibration learned from that very recording, because the camera
mount can shift between sessions. Only jaw_left / jaw_right are labelled: the custom model
learns jaw geometry while pretrained FastSAM segments arbitrary objects at runtime.
Frames the classical pipeline is unsure about are left out (see the counts it prints): jaws not
found by gap or shape, or a jaw mask much smaller or larger than usual.

Output: images/{train,val}, labels/{train,val} (one polygon per line: class x y x y ... normalised),
data.yaml for Ultralytics and previews/<episode>.jpg with the labels drawn for review.
Recordings matching --val go to the validation split (default: the last open/close and the last
grip recording). Needs only numpy, opencv and pyyaml (runs in the ROS env or .venv-vision).
"""

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'arm_vision'))
from arm_vision import jaw_edges as je  # noqa: E402

CLASSES = ['jaw_left', 'jaw_right']
COLOURS = [(0, 0, 220), (220, 0, 0)]


def split_jaws(jaws, m, cal):
    """(left, right) uint8 masks: the jaw mask split at the centre line, each cut at its edge."""
    height, width = jaws.shape
    ys, xs = np.mgrid[:height, :width]
    a, b = cal.center
    left_half = xs < (a + b * ys / height) * width
    out = []
    for half, side in ((left_half, 'L'), (~left_half, 'R')):
        mask = ((jaws > 0) & half).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if count < 2:
            return None
        mask = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        # Make the inner border the measured edge (the mask may stop short of a lit inner face).
        for y, l, r in m.edges:
            row = np.flatnonzero(mask[y])
            if not row.size:
                continue
            if side == 'L':
                edge = int(round(l))
                mask[y, row.max():edge] = 1
                mask[y, max(edge, 0):] = 0
            else:
                edge = int(round(r))
                mask[y, edge:row.min() + 1] = 1
                mask[y, :max(edge, 0)] = 0
        out.append(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    return out


def polygon(mask, epsilon=1.0):
    """Largest outer contour of a mask as a flat [x, y, ...] list (px), or None."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 50:
        return None
    points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    return points if len(points) >= 3 else None


def learn(directory, px_per_deg):
    try:
        return je.learn_from_recording(directory)
    except ValueError:
        # No clean open/close move (a grip recording): band, centre line and shapes only.
        return je.learn_from_recording(directory, px_per_deg=px_per_deg)


def label_recording(directory, px_per_deg, every):
    """[(frame index, image, {class: polygon})], counts of skipped frames by reason."""
    frames, degrees, _, meta = je.load_recording(directory)
    cal, _, templates = learn(directory, px_per_deg)
    tracker = je.JawTracker(cal, templates)
    results = [tracker.update(f, d) for f, d in zip(frames, degrees)]
    labelled, skipped = [], {}

    def skip(reason):
        skipped[reason] = skipped.get(reason, 0) + 1

    split = {}
    for i, m in enumerate(results):
        if m.ok and m.masks and 'jaws' in m.masks:
            split[i] = split_jaws(m.masks['jaws'], m, cal)
    clean = [split[i] for i, m in enumerate(results)
             if split.get(i) is not None and m.source == 'gap' and not m.object]
    if not clean:
        raise ValueError(f'{directory}: no frame with both jaws and the bright gap between them')
    usual = [np.median([s[k].sum() for s in clean]) for k in (0, 1)]
    for i, m in enumerate(results):
        if i % every:
            continue
        jaws = split.get(i)
        if jaws is None:
            skip('jaws not found')
            continue
        if any(not 0.5 * u <= s.sum() <= 1.6 * u for s, u in zip(jaws, usual)):
            skip('unusual jaw mask')
            continue
        polygons = {0: polygon(jaws[0]), 1: polygon(jaws[1])}
        if any(p is None for p in polygons.values()):
            skip('no polygon')
            continue
        labelled.append((i, frames[i], polygons))
    return labelled, skipped, cal, meta


def draw(image, polygons):
    out = image.copy()
    overlay = image.copy()
    for k, points in polygons.items():
        cv2.fillPoly(overlay, [points.astype(np.int32)], COLOURS[k])
        cv2.polylines(out, [points.astype(np.int32)], True, COLOURS[k], 2)
    return cv2.addWeighted(overlay, 0.35, out, 0.65, 0)


def main(argv=None):
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('recordings', nargs='*', help='recording directories (default: all)')
    parser.add_argument('--out', default=os.path.join(root, 'Recordings', 'datasets', 'gripper_seg'))
    parser.add_argument('--val', nargs='*', default=None,
                        help='recording ids (or parts) for the validation split')
    parser.add_argument('--every', type=int, default=2, help='use every n-th frame')
    parser.add_argument('--px-per-deg', type=float, default=None,
                        help='scale for recordings without an open/close move '
                             '(default: from the installed calibration)')
    parser.add_argument('--overwrite', action='store_true',
                        help='replace an existing dataset in --out')
    args = parser.parse_args(argv)

    recordings = args.recordings or sorted(
        os.path.dirname(p) for p in glob.glob(os.path.join(root, 'Recordings', '*', 'metadata.json')))
    if not recordings:
        parser.error('no recordings found')
    tasks = {}
    for r in recordings:
        with open(os.path.join(r, 'metadata.json'), encoding='utf-8') as stream:
            tasks[r] = json.load(stream).get('task', '')
    val = args.val
    if val is None:   # one open/close and one grip recording, the latest of each
        grips = [r for r in recordings if 'grip' in tasks[r].lower()]
        moves = [r for r in recordings if r not in grips]
        val = [os.path.basename(group[-1]) for group in (moves, grips) if len(group) > 1]
    px_per_deg = args.px_per_deg
    if px_per_deg is None:
        cal = je.load_calibration()
        px_per_deg = cal.px_per_deg * 640.0 / cal.image_size[0]   # recordings are 640 px wide

    subs = ('images/train', 'images/val', 'labels/train', 'labels/val', 'previews')
    existing = [p for sub in subs for p in glob.glob(os.path.join(args.out, sub, '*'))]
    if existing and not args.overwrite:
        parser.error(f'{args.out} already has a dataset (maybe with corrected labels): '
                     'use another --out or --overwrite')
    for path in existing:
        os.remove(path)
    for sub in subs:
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    summary = []
    for r in recordings:
        episode = os.path.basename(os.path.normpath(r))
        part = 'val' if any(v in episode for v in val) else 'train'
        try:
            labelled, skipped, cal, _ = label_recording(r, px_per_deg, args.every)
        except ValueError as exc:
            print(f'{episode}: skipped ({exc})')
            continue
        shown = set(np.linspace(0, len(labelled) - 1, min(12, len(labelled))).astype(int))
        previews = []
        for n, (i, image, polygons) in enumerate(labelled):
            name = f'{episode}_{i:05d}'
            cv2.imwrite(os.path.join(args.out, 'images', part, name + '.jpg'), image,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            height, width = image.shape[:2]
            with open(os.path.join(args.out, 'labels', part, name + '.txt'), 'w') as stream:
                for k, points in sorted(polygons.items()):
                    flat = (points / [width, height]).ravel()
                    stream.write(f'{k} ' + ' '.join(f'{v:.5f}' for v in flat) + '\n')
            if n in shown:
                previews.append(cv2.resize(draw(image, polygons), (320, 240)))
        if previews:
            previews += [np.zeros_like(previews[0])] * (-len(previews) % 4)
            sheet = np.vstack([np.hstack(previews[k:k + 4]) for k in range(0, len(previews), 4)])
            cv2.imwrite(os.path.join(args.out, 'previews', episode + '.jpg'), sheet)
        summary.append({'recording': episode, 'task': tasks[r], 'split': part,
                        'labelled': len(labelled), 'with_object': 0, 'skipped': skipped,
                        'px_per_deg': cal.px_per_deg})
        print(f'{episode} [{part}] "{tasks[r]}": {len(labelled)} frames, skipped {skipped}')

    data = {'path': os.path.abspath(args.out), 'train': 'images/train', 'val': 'images/val',
            'names': dict(enumerate(CLASSES))}
    with open(os.path.join(args.out, 'data.yaml'), 'w', encoding='utf-8') as stream:
        yaml.safe_dump(data, stream, sort_keys=False)
    with open(os.path.join(args.out, 'summary.json'), 'w', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2)
    print(f'written {args.out} (data.yaml, previews/)')


if __name__ == '__main__':
    main()
