"""Custom gripper-jaw segmentation plus pretrained FastSAM for arbitrary objects.

The trained YOLO-seg model finds jaw_left and jaw_right (older three-class weights are accepted
but their object head is ignored). FastSAM is then prompted inside the measured jaw corridor to
produce a class-free object mask. The inner jaw edges become a JawMeasurement like the classical
pipeline, so camera homing and automatic grip work unchanged. px_per_deg still comes from the
calibration. Needs torch, ultralytics and FastSAM-s.pt for object detection.
"""

import math

import cv2
import numpy as np

from .jaw_edges import JawMeasurement

JAW_CLASSES = ('jaw_left', 'jaw_right')
CLASSES = (*JAW_CLASSES, 'object')  # compatibility with earlier three-class training sets


def _largest(mask):
    """Largest connected part of a bool mask (uint8), or None if empty."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 2:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == best).astype(np.uint8)


def measure_masks(left, right, obj, cal, scores=(1.0, 1.0), row_step=None, closed_px=1.5):
    """JawMeasurement from the left / right jaw masks and an object mask (or None).

    The measured rows are where both jaws are segmented, without their tips (top 15 %) and base
    (bottom 10 %). In each row the left edge is the right border of the left jaw and the right
    edge the left border of the right jaw. closed_px: gap at or below this (at the calibration
    width) = jaws touch (mask borders are not sub-pixel exact).
    """
    height, width = left.shape
    scale = width / cal.image_size[0]
    left, right = _largest(left > 0), _largest(right > 0)
    if left is None or right is None:
        return JawMeasurement(False, image_size=(width, height), source='model', score=scores)
    both = np.flatnonzero(left.any(axis=1) & right.any(axis=1))
    if both.size < 6:
        return JawMeasurement(False, image_size=(width, height), source='model', score=scores)
    top, bottom = int(both[0]), int(both[-1])
    length = bottom - top
    top, bottom = top + int(0.15 * length), bottom - int(0.10 * length)
    step = row_step or max(1, round(cal.row_step * height / cal.image_size[1]))
    xs = np.arange(width)
    edges = []
    for y in range(top, bottom + 1, step):
        lrow, rrow = left[y] > 0, right[y] > 0
        if not lrow.any() or not rrow.any():
            continue
        l = float(xs[lrow].max() + 1)            # border right of the last left jaw pixel
        r = float(xs[rrow].min())
        if r < l:                                # touching / overlapping: meet in the middle
            l = r = (l + r) / 2.0
        edges.append((y, l, r))
    rows_total = len(range(top, bottom + 1, step))
    if len(edges) < max(3, 0.5 * rows_total):
        return JawMeasurement(False, rows_valid=len(edges), rows_total=rows_total,
                              image_size=(width, height), source='model', score=scores)
    gap = float(np.median([r - l for _, l, r in edges]))
    closed = gap <= max(cal.closed_px, closed_px) * scale
    if closed:
        gap = 0.0
    jaw_deg = gap / (cal.px_per_deg * scale) if cal.px_per_deg > 0 else None
    m = JawMeasurement(True, gap, jaw_deg, closed, len(edges), rows_total, edges, (width, height),
                       'model', tuple(float(s) for s in scores), shape_ok=True)
    jaws = (left | right).astype(np.uint8)
    m.masks = {'jaws': jaws}
    if obj is not None:
        found = _object(obj, m, left, right, cal)
        if found is not None:
            m.masks['object'] = found.pop('mask')
            m.object = found
    return m


def _object(mask, m, left, right, cal):
    """Object dict like jaw_edges.detect_object() for a segmented object, or None."""
    mask = _largest(mask > 0)
    if mask is None or m.gap_px < 4.0:
        return None
    height, width = mask.shape
    scale = width / cal.image_size[0]
    lefts = np.array([l for _, l, _ in m.edges])
    rights = np.array([r for _, _, r in m.edges])
    x0, x1 = int(math.ceil(np.median(lefts))), int(np.median(rights))
    bottom = m.edges[-1][0] + 1
    corridor = max(1, (x1 - x0) * bottom)
    area = int(mask[:bottom, x0:x1].sum())
    if area == 0:
        return None                               # not between the jaws
    reach = max(2, int(round(4 * scale)))
    near = cv2.dilate(mask, np.ones((2 * reach + 1,) * 2, np.uint8)) > 0
    top = m.edges[0][0]
    held = bool((near[top:bottom] & (left[top:bottom] > 0)).any()
                and (near[top:bottom] & (right[top:bottom] > 0)).any())
    ys, xs = np.nonzero(mask)
    widths = []
    for y, _, _ in m.edges:
        row = np.flatnonzero(mask[y])
        if len(row):
            widths.append(row[-1] - row[0] + 1)
    return {'label': 'object', 'box': [int(xs.min()), int(ys.min()), int(xs.max()) + 1,
                                       int(ys.max()) + 1],
            'area': round(area / corridor, 3), 'held': held, 'hsv': None,
            'width_px': round(float(np.percentile(widths, 90)), 1) if widths else None,
            'hand': False, 'mask': mask}


class GripperSegmenter:
    """Custom jaw model plus optional zero-shot FastSAM object segmentation."""

    def __init__(self, model_path, cal, device='cuda:0', conf=0.4, imgsz=640,
                 fastsam_path='', fastsam_conf=0.4, half=None):
        from ultralytics import YOLO  # noqa: PLC0415 - optional, heavy dependency
        self.model = YOLO(model_path, task='segment')
        self.cal, self.device, self.conf, self.imgsz = cal, device, conf, imgsz
        self.half = str(device).startswith('cuda') if half is None else half
        names = getattr(self.model, 'names', None) or {}
        self.classes = {name: int(k) for k, name in dict(names).items()}
        missing = [name for name in JAW_CLASSES if name not in self.classes]
        if missing:
            raise ValueError(f'{model_path}: model lacks the jaw classes {missing}')
        self.fastsam = None
        self.fastsam_error = None
        if fastsam_path:
            try:
                from ultralytics import FastSAM  # noqa: PLC0415 - optional, heavy dependency
                self.fastsam = FastSAM(fastsam_path)
            except Exception as exc:  # noqa: BLE001 - retain working jaw segmentation
                self.fastsam_error = str(exc)
        self.fastsam_conf = fastsam_conf

    def masks(self, image):
        """Return the best jaw masks and their confidence at the source image size."""
        result = self.model.predict(image, device=self.device, conf=self.conf, imgsz=self.imgsz,
                                    retina_masks=True, verbose=False)[0]
        out = {}
        if result.masks is None:
            return out
        data = result.masks.data.cpu().numpy() > 0.5
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        height, width = image.shape[:2]
        for name in JAW_CLASSES:
            picks = np.flatnonzero(classes == self.classes[name])
            if picks.size:
                best = picks[int(np.argmax(confs[picks]))]
                mask = data[best]
                if mask.shape != (height, width):
                    mask = cv2.resize(mask.astype(np.uint8), (width, height),
                                      interpolation=cv2.INTER_NEAREST) > 0
                out[name] = (mask, float(confs[best]))
        return out

    def fastsam_mask(self, image, left, right, measurement):
        """Segment the prompt point in the jaw corridor, rejecting jaw/background-sized masks."""
        if self.fastsam is None or not measurement.edges or measurement.gap_px < 4.0:
            return None
        left_x = float(np.median([l for _, l, _ in measurement.edges]))
        right_x = float(np.median([r for _, _, r in measurement.edges]))
        top = measurement.edges[0][0]
        bottom = measurement.edges[-1][0]
        points = [[(left_x + right_x) / 2.0, (top + bottom) / 2.0]]
        labels = [1]
        result = self.fastsam.predict(image, points=points, labels=labels,
                                      device=self.device, conf=self.fastsam_conf,
                                      imgsz=self.imgsz, retina_masks=True, verbose=False)[0]
        if result.masks is None:
            return None
        masks = result.masks.data.cpu().numpy() > 0.5
        height, width = image.shape[:2]
        corridor = np.zeros((height, width), np.uint8)
        x0, x1 = int(max(0, math.floor(left_x))), int(min(width, math.ceil(right_x)))
        corridor[top:bottom + 1, x0:x1] = 1
        jaw_pixels = (left | right) > 0
        corridor_pixels = int(corridor.sum())
        prompt_x, prompt_y = int(points[0][0]), int(points[0][1])
        best, best_score = None, -1.0
        for mask in masks:
            if mask.shape != (height, width):
                mask = cv2.resize(mask.astype(np.uint8), (width, height),
                                  interpolation=cv2.INTER_NEAREST) > 0
            mask = _largest(mask & ~jaw_pixels)
            if mask is None or not mask[prompt_y, prompt_x] or int(mask.sum()) < 20:
                continue
            border = max(2, int(round(0.02 * min(height, width))))
            border_hits = sum((bool(mask[:border].any()), bool(mask[-border:].any()),
                               bool(mask[:, :border].any()), bool(mask[:, -border:].any())))
            if border_hits >= 3:
                continue
            overlap = int((mask & (corridor > 0)).sum())
            outside = int(mask.sum()) - overlap
            if overlap < max(1, 0.02 * corridor_pixels) or outside > 12 * max(1, overlap):
                continue
            score = overlap / max(1, corridor_pixels) - outside / max(1, height * width)
            if score > best_score:
                best, best_score = mask, score
        return best

    def measure(self, image):
        found = self.masks(image)
        height, width = image.shape[:2]
        if 'jaw_left' not in found or 'jaw_right' not in found:
            scores = tuple(found[n][1] if n in found else 0.0 for n in JAW_CLASSES)
            return JawMeasurement(False, image_size=(width, height), source='model', score=scores)
        (left, sl), (right, sr) = found['jaw_left'], found['jaw_right']
        measurement = measure_masks(left, right, None, self.cal, (sl, sr))
        if measurement.ok and self.fastsam is not None:
            obj = self.fastsam_mask(image, left, right, measurement)
            if obj is not None:
                found = _object(obj, measurement, left, right, self.cal)
                if found is not None:
                    measurement.masks['object'] = found.pop('mask')
                    measurement.object = found
        return measurement
