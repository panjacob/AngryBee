"""Inner edges of the parallel gripper jaws in the wrist camera, and their calibration.

The wrist camera looks between the two black jaws against a bright background. In a band of rows
both jaws are visible; in every row of the band the bright gap is searched next to a learned centre
line (parallel jaws open symmetrically, so the gap centre does not move with the opening). The gap
width is measured with sub-pixel accuracy as the area of normalised brightness between the jaws:
a 1 px hairline counts as about one pixel even after blur, and touching jaws give exactly 0.

JawCalibration is learned from a recording of a full open/close move (learn_from_recording,
command line: ros2 run arm_vision learn_gripper_jaws <recording dir>):
  - the measured band and the centre line come from the widest open frames,
  - px_per_deg is the slope of gap [px] over the gripper joint [deg] while moving,
  - the frames at rest after closing tell how much the jaws still lack to be fully closed.

jaw_deg = gap_px / px_per_deg is the jaw opening in degrees of the gripper joint, 0 = jaws touch.
"""

from dataclasses import asdict, dataclass, field, replace
import json
import math
import os

import cv2
import numpy as np


@dataclass
class JawCalibration:
    image_size: tuple = (320, 240)   # width, height the calibration was learned at
    rows: tuple = (0.40, 0.77)       # measured band, fractions of the image height
    row_step: int = 2                # px between measured rows (at the calibration height)
    center: tuple = (0.444, 0.0)     # gap centre line: x / width = a + b * y / height
    search: float = 0.02             # fraction of the width searched for the gap off the centre line
    span: float = 0.35               # fraction of the width around the centre used for the dark level
    threshold: float = 0.25          # bright: above dark + threshold * (bright - dark)
    min_contrast: float = 40.0       # bright - dark below this (V, 0-255) = row not measurable
    min_valid: float = 0.5           # fraction of band rows that must be measurable
    px_per_deg: float = 1.56         # gap growth per degree of the joint (at the calibration width)
    closed_px: float = 0.8           # gap at or below this = jaws touch
    joint: str = 'joint4'
    templates: str = ''              # jaw shape templates (.npz) next to the calibration file
    learned: dict = field(default_factory=dict)

    def to_dict(self):
        data = asdict(self)
        data['image_size'] = list(self.image_size)
        data['rows'] = list(self.rows)
        data['center'] = list(self.center)
        return data

    @classmethod
    def from_dict(cls, data):
        known = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        for key in ('image_size', 'rows', 'center'):
            if key in known:
                known[key] = tuple(known[key])
        return cls(**known)


@dataclass
class JawMeasurement:
    ok: bool
    gap_px: float = None              # median gap over the measurable rows
    jaw_deg: float = None             # gap converted to joint degrees, 0 = jaws touch
    closed: bool = False
    rows_valid: int = 0
    rows_total: int = 0
    edges: list = field(default_factory=list)   # [(y, left x, right x)] per measurable row
    image_size: tuple = (0, 0)
    source: str = 'gap'               # 'gap': bright gap, 'template': jaw shapes, 'hold': unmoved
    #                                   jaws remembered from an earlier frame (JawTracker)
    score: tuple = None               # template match (left, right), -1..1
    object: dict = None               # something between the jaws (detect_object)
    masks: dict = None                # pixel masks: 'jaws' and 'object' (uint8, image size)
    shape_ok: bool = False            # jaws confirmed by their learned shape (templates)

    def segments(self, epsilon=1.0, min_area=20):
        """Mask outlines as polygons {'jaws': [[x, y, x, y, ...]], 'object': [...]} (image px)."""
        out = {}
        for name, mask in (self.masks or {}).items():
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            polygons = []
            for contour in contours:
                if cv2.contourArea(contour) < min_area:
                    continue
                points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
                if len(points) >= 3:
                    polygons.append([int(v) for v in points.ravel()])
            out[name] = polygons
        return out

    def to_dict(self, every=2, digits=1):
        return {
            'ok': self.ok,
            'gap_px': None if self.gap_px is None else round(self.gap_px, 2),
            'jaw_deg': None if self.jaw_deg is None else round(self.jaw_deg, 2),
            'closed': self.closed,
            'rows': [self.rows_valid, self.rows_total],
            'edges': [[int(y), round(float(l), digits), round(float(r), digits)]
                      for y, l, r in self.edges[::every]],
            'image': list(self.image_size),
            'source': self.source,
            'shape_ok': self.shape_ok,
            'score': None if self.score is None else [round(float(s), 3) for s in self.score],
            'object': self.object,
            'segments': self.segments(),
        }


def brightness(bgr):
    value = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    return cv2.GaussianBlur(value.astype(np.float32), (3, 3), 0)


def _band_rows(cal, height):
    step = max(1, round(cal.row_step * height / cal.image_size[1]))
    top = int(round(cal.rows[0] * height))
    bottom = int(round(cal.rows[1] * height))
    return range(max(0, top), min(height, bottom), step)


def _bright_level(value):
    return float(np.percentile(value[:max(1, value.shape[0] // 5)], 90))


def measure_row(row, cx, cal, bright, width):
    """(left x, right x, gap px) of one row, or None if the row is not measurable."""
    span = cal.span * width
    lo, hi = max(0, int(cx - span)), min(width, int(cx + span) + 1)
    dark = float(np.percentile(row[lo:hi], 10))
    if bright - dark < cal.min_contrast:
        return None
    mask = row > dark + cal.threshold * (bright - dark)
    c = int(round(cx))
    reach = max(3, int(round(cal.search * width)))
    candidates = [x for x in range(c - reach, c + reach + 1) if 0 <= x < width and mask[x]]
    if not candidates:
        return cx, cx, 0.0                       # dark across the centre line: jaws touch
    x = min(candidates, key=lambda v: abs(v - c))
    a = b = x
    while a > 0 and mask[a - 1]:
        a -= 1
    while b < width - 1 and mask[b + 1]:
        b += 1
    if a <= 2 or b >= width - 3:
        return None                              # not bounded by both jaws (above the tips)
    if b - a > 12:
        # Wide gap: uneven lighting makes the background here dimmer than the brightest level.
        bright = min(bright, float(np.median(row[a + 4:b - 3])))
    a2, b2 = max(0, a - 3), min(width, b + 4)
    weight = np.clip((row[a2:b2] - dark) / (bright - dark), 0.0, 1.0)
    gap = float(weight.sum())
    middle = float((weight * np.arange(a2, b2)).sum() / max(gap, 1e-6))
    return middle - gap / 2.0, middle + gap / 2.0, gap


def measure(image, cal, templates=None, prior=None, objects=True, reference=None):
    """Measure the jaw edges in a BGR (or brightness) image.

    Without templates only the bright gap is measured. With JawTemplates (learned shapes of the
    jaws) the jaws are also located by their shape, which still works when something between the
    jaws hides the gap (a gripped object is as dark as the jaws). The precise bright-gap result is
    kept whenever both agree. prior: gap px of the previous frame (speeds up the template search).
    objects: also look for an object between the jaws (needs a colour image).
    reference: a recent trustworthy JawMeasurement taken while the gripper motor has not moved
    since (see JawTracker). The jaws are then still where it found them, so when neither the
    shapes nor the bright gap (hidden by an object being placed) confirm them, its edges are used
    (source 'hold').
    """
    value = brightness(image)
    result = _measure_gap(value, cal)
    if templates is None and reference is None:
        return result
    height, width = value.shape
    scale = width / cal.image_size[0]
    jaws = None
    if templates is not None:
        tracked = templates.track(value, prior=None if prior is None else prior / scale)
        if tracked is not None:
            gap, edges, score, placement = tracked
            gap *= scale
            result.score = score
            if min(score) >= templates.min_score:
                tolerance = max(templates.agree_px * scale, 0.08 * gap)
                if not (result.ok and abs(result.gap_px - gap) <= tolerance):
                    edges = [(int(round(y * scale)), l * scale, r * scale) for y, l, r in edges]
                    jaw_deg = gap / (cal.px_per_deg * scale) if cal.px_per_deg > 0 else None
                    result = JawMeasurement(True, gap, jaw_deg, gap <= cal.closed_px * scale,
                                            len(edges), len(edges), edges, (width, height),
                                            'template', score)
                result.shape_ok = True
                jaws = templates.jaw_mask(placement, (height, width))
    if jaws is None and reference is not None and reference.ok \
            and tuple(reference.image_size) == (width, height):
        tolerance = max(JawTemplates.agree_px * scale, 0.08 * reference.gap_px)
        if not (result.ok and abs(result.gap_px - reference.gap_px) <= tolerance):
            result = replace(reference, source='hold', object=None, masks=None)
        result.shape_ok = reference.shape_ok
        jaws = (reference.masks or {}).get('jaws')
    if jaws is None and result.ok and result.source == 'gap':
        jaws = _gap_jaw_mask(value, result, cal)
    result.masks = {} if jaws is None else {'jaws': jaws}
    if objects and getattr(image, 'ndim', 2) == 3:
        found = detect_object(image, result, cal, jaws=jaws)
        if found is not None:
            result.masks['object'] = found.pop('mask')
        result.object = found
    return result


class JawTracker:
    """measure() over a video stream of the wrist camera.

    Passes the previous gap as the template search prior and remembers the last trustworthy jaw
    geometry together with the gripper motor angle. While the motor has not moved since, the jaws
    cannot have moved either, so that geometry is handed to measure() as `reference`: an object
    being placed between the open jaws (with the hand holding it) can hide the bright gap and spoil
    the shape match, but the jaws are still found and the object is still segmented.
    """

    still_deg = 0.3        # motor change that invalidates the remembered geometry
    slack_deg = 25.0       # jaws measured more closed than the motor by this much: a misreading

    def __init__(self, cal, templates=None):
        self.cal, self.templates = cal, templates
        self.last = None
        self._reference = None
        self._reference_motor = None

    def update(self, image, motor_deg=None):
        prior = self.last.gap_px if self.last is not None and self.last.ok else None
        reference = None
        if (motor_deg is not None and self._reference is not None
                and abs(motor_deg - self._reference_motor) <= self.still_deg):
            reference = self._reference
        m = measure(image, self.cal, self.templates, prior, reference=reference)
        if (m.ok and motor_deg is not None and m.jaw_deg is not None
                and m.jaw_deg < motor_deg - self.slack_deg):
            # An object can stop the jaws before the motor (jaws more open than the motor), but
            # never close them further: a dark object hiding the gap reads as closed jaws.
            m = JawMeasurement(False, image_size=m.image_size, score=m.score)
        trusted = m.ok and m.source != 'hold' and (m.shape_ok or not m.object)
        if trusted and motor_deg is not None:
            self._reference, self._reference_motor = m, motor_deg
        elif reference is None:
            self._reference = None
        self.last = m
        return m


def _measure_gap(value, cal):
    height, width = value.shape
    bright = _bright_level(value)
    rows = _band_rows(cal, height)
    a, b = cal.center
    edges = []
    for y in rows:
        cx = (a + b * y / height) * width
        result = measure_row(value[y], cx, cal, bright, width)
        if result is not None:
            edges.append((y, result[0], result[1], result[2]))
    total = len(rows)
    if not total or len(edges) < cal.min_valid * total:
        return JawMeasurement(False, rows_valid=len(edges), rows_total=total,
                              edges=[(y, l, r) for y, l, r, _ in edges], image_size=(width, height))
    gap = float(np.median([g for *_, g in edges]))
    scale = width / cal.image_size[0]
    jaw_deg = gap / (cal.px_per_deg * scale) if cal.px_per_deg > 0 else None
    return JawMeasurement(True, gap, jaw_deg, gap <= cal.closed_px * scale, len(edges), total,
                          [(y, l, r) for y, l, r, _ in edges], (width, height))


# ----------------------------------------------------------------- jaw shape templates

class JawTemplates:
    """Learned look of each jaw at several openings (keyframes of the calibration recording).

    Each jaw is a rigid dark shape that slides sideways. A keyframe stores, per jaw, the image
    patch of the jaw (masked to the jaw silhouette plus a thin rim of background) and the jaw edges
    measured in that frame. Tracking finds, per jaw, the keyframe and horizontal shift that match
    best (normalised cross-correlation with the mask) and moves that keyframe's edges by the shift.
    The jaw silhouette is mostly away from the gap, so an object between the jaws does not hide it.
    """

    min_score = 0.4        # weaker match: jaws not found by shape (an object can hide part of a jaw)
    agree_px = 6.0         # bright gap within this of the template gap: keep the bright gap
    search_px = 8          # shift searched around each keyframe position
    prior_px = 30.0        # with a prior gap, first try keyframes within this of it

    def __init__(self, size, keys):
        self.size = tuple(int(v) for v in size)     # width, height of the calibration images
        self.keys = keys     # [{'gap', 'edges' [N,3], 'L'/'R': (y0, x0, mask, patch)}]

    # -- learning

    @classmethod
    def build(cls, frames, results, cal, spacing=8.0, rim=2):
        """Keyframes every `spacing` px of gap from frames whose bright gap was measured."""
        candidates = sorted((r.gap_px, i) for i, r in enumerate(results)
                            if r.ok and len(r.edges) >= 0.8 * r.rows_total)
        picked = []
        for gap, i in candidates:
            if not picked or gap - picked[-1][0] >= spacing:
                picked.append((gap, i))
        if candidates and picked[-1] != candidates[-1]:
            if candidates[-1][0] - picked[-1][0] < spacing / 2:
                picked.pop()
            picked.append(candidates[-1])               # always the widest opening
        keys = []
        for gap, i in picked:
            sides = _jaw_patches(brightness(frames[i]), results[i], cal, rim)
            if sides is not None:
                keys.append({'gap': float(gap), 'edges': np.array(results[i].edges, np.float32),
                             'L': sides[0], 'R': sides[1]})
        if len(keys) < 2:
            raise ValueError('jaw templates: not enough frames with both jaws found')
        height, width = frames[0].shape[:2]
        return cls((width, height), keys)

    # -- storage (numpy .npz next to the calibration YAML)

    def save(self, path):
        data = {'size': np.array(self.size), 'count': np.array(len(self.keys))}
        for k, key in enumerate(self.keys):
            data[f'{k}_gap'] = np.array(key['gap'])
            data[f'{k}_edges'] = key['edges']
            for side in 'LR':
                y0, x0, mask, patch = key[side]
                data[f'{k}_{side}_at'] = np.array([y0, x0])
                data[f'{k}_{side}_mask'] = mask.astype(bool)
                data[f'{k}_{side}_patch'] = np.clip(np.round(patch), 0, 255).astype(np.uint8)
        with open(path, 'wb') as stream:
            np.savez_compressed(stream, **data)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            keys = []
            for k in range(int(data['count'])):
                key = {'gap': float(data[f'{k}_gap']), 'edges': data[f'{k}_edges'].astype(np.float32)}
                for side in 'LR':
                    y0, x0 = (int(v) for v in data[f'{k}_{side}_at'])
                    key[side] = (y0, x0, data[f'{k}_{side}_mask'].astype(np.uint8),
                                 data[f'{k}_{side}_patch'].astype(np.float32))
                keys.append(key)
            return cls(tuple(data['size']), keys)

    # -- tracking

    def _match(self, value, side, keys):
        """Best (score, key index, shift px) of one jaw over the given keyframes."""
        height, width = value.shape
        best = (-2.0, 0, 0.0)
        for k in keys:
            y0, x0, mask, patch = self.keys[k][side]
            h, w = patch.shape
            a, b = max(0, x0 - self.search_px), min(width, x0 + w + self.search_px)
            if b - a < w + 2 or y0 + h > height:
                continue
            r = cv2.matchTemplate(value[y0:y0 + h, a:b], patch, cv2.TM_CCOEFF_NORMED, mask=mask)[0]
            r = np.nan_to_num(r, nan=-1.0, posinf=-1.0, neginf=-1.0)
            j = int(np.argmax(r))
            if r[j] <= best[0]:
                continue
            shift = float(j + a - x0)
            if 0 < j < len(r) - 1:                       # sub-pixel peak
                den = r[j - 1] - 2.0 * r[j] + r[j + 1]
                if den < 0:
                    shift += float(0.5 * (r[j - 1] - r[j + 1]) / den)
            best = (float(r[j]), k, shift)
        return best

    def track(self, value, prior=None):
        """(gap px, edges [(y, l, r)], (left score, right score), placement) at the template size,
        or None. placement: ((key, shift px), (key, shift px)) of the left and right jaw."""
        if value.shape[::-1] != self.size:
            value = cv2.resize(value, self.size, interpolation=cv2.INTER_AREA)
        value = value.astype(np.float32)
        everything = range(len(self.keys))
        result = {}
        for side in 'LR':
            keys = everything
            if prior is not None:
                keys = [k for k in everything if abs(self.keys[k]['gap'] - prior) <= self.prior_px]
            best = self._match(value, side, keys)
            if best[0] < 0.6 and len(keys) < len(self.keys):
                best = max(best, self._match(value, side, everything))
            result[side] = best
        (sl, kl, dl), (sr, kr, dr) = result['L'], result['R']
        left = {int(y): float(l) + dl for y, l, _ in self.keys[kl]['edges']}
        right = {int(y): float(r) + dr for y, _, r in self.keys[kr]['edges']}
        rows = sorted(set(left) & set(right))
        if not rows:
            return None
        edges = []
        for y in rows:
            l, r = left[y], right[y]
            if r < l:                                    # touching: meet in the middle
                l = r = (l + r) / 2.0
            edges.append((y, l, r))
        gap = float(np.median([r - l for _, l, r in edges]))
        return max(gap, 0.0), edges, (sl, sr), ((kl, dl), (kr, dr))

    def jaw_mask(self, placement, shape, rim=2):
        """uint8 mask (1 = jaw) of both jaw silhouettes placed as tracked, at image `shape`."""
        width, height = self.size
        out = np.zeros((height, width), np.uint8)
        kernel = np.ones((2 * rim + 1,) * 2, np.uint8)
        for side, (k, shift) in zip('LR', placement):
            y0, x0, mask, _ = self.keys[k][side]
            m = cv2.erode(mask.astype(np.uint8), kernel)          # drop the background rim
            h, w = m.shape
            canvas = np.zeros((height, width), np.float32)
            canvas[y0:y0 + h, x0:x0 + w] = m
            moved = cv2.warpAffine(canvas, np.float32([[1, 0, shift], [0, 1, 0]]), (width, height))
            out |= (moved > 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = cv2.drawContours(np.zeros_like(out), contours, -1, 1, cv2.FILLED)   # fill bolt holes
        if (height, width) != tuple(shape[:2]):
            out = cv2.resize(out, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        return out


def _jaw_patches(value, result, cal, rim=2):
    """Per jaw (y0, x0, mask, patch): the dark connected region next to its measured edge."""
    height, width = value.shape
    bottom = int(round(cal.rows[1] * height))
    dark = (value < 0.45 * _bright_level(value)).astype(np.uint8)
    dark[bottom:] = 0
    _, labels = cv2.connectedComponents(dark)
    ys, xs = np.mgrid[:height, :width]
    a, b = cal.center
    left_half = xs < (a + b * ys / height) * width
    out = []
    # The lit inner face of an open jaw is bright: look past it for the dark jaw body.
    reach = max(8, int(round(0.06 * width)))
    for side, half in (('L', left_half), ('R', ~left_half)):
        votes = []
        for y, l, r in result.edges:
            for offset in range(2, reach):
                x = int(round(l)) - offset if side == 'L' else int(round(r)) + offset
                if 0 <= x < width and labels[y, x] and half[y, x]:
                    votes.append(labels[y, x])
                    break
        if not votes:
            return None
        jaw = (labels == np.bincount(votes).argmax()) & half
        if rim:   # a thin rim of background gives the edge contrast to match
            jaw = cv2.dilate(jaw.astype(np.uint8), np.ones((2 * rim + 1,) * 2, np.uint8)) > 0
            jaw &= half
            jaw[bottom:] = False
        rows, cols = np.nonzero(jaw)
        if rows.size < 200:
            return None
        y0, y1, x0, x1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        out.append((int(y0), int(x0), jaw[y0:y1, x0:x1].astype(np.uint8),
                    value[y0:y1, x0:x1].astype(np.float32)))
    return out


def _gap_jaw_mask(value, result, cal):
    """uint8 mask of both jaws next to the bright-gap edges (no templates), or None."""
    sides = _jaw_patches(value, result, cal, rim=0)
    if sides is None:
        return None
    out = np.zeros(value.shape, np.uint8)
    for y0, x0, mask, _ in sides:
        h, w = mask.shape
        out[y0:y0 + h, x0:x0 + w] |= mask
    contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros_like(out), contours, -1, 1, cv2.FILLED)


# ----------------------------------------------------------------- object between the jaws

def _largest(mask, k):
    """Largest connected part of a bool mask after an opening with a k x k square, or None."""
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None, 0
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == best, int(stats[best, cv2.CC_STAT_AREA])


def detect_object(image, result, cal, min_area=0.03, jaws=None):
    """Any object between the jaws (above the jaw base): None or a dict

    {'label': 'object' | 'hand', 'box': [x0, y0, x1, y1] px, 'area': fraction of the corridor
     between the jaws, 'held': touches both jaws in the measured band, 'hsv': median colour,
     'width_px': object width across the measured band (90th percentile, None if not there),
     'hand': a hand holding the object was cut off, 'mask': uint8 pixel mask of the object}.

    No object class is assumed. The background behind the jaws is bright and grey, so anything
    darker or more saturated than it is foreground. Skin-coloured pixels (a hand passing or
    holding the object) are left out of the object; a hand alone is reported as 'hand'. A hand
    in shadow can look like the object, so it is also cut off by shape (_cut_hand).
    Starting from the foreground in the corridor between the jaw edges, the object is followed
    over the whole image except the jaws (`jaws`: jaw pixel mask), as it may stick out above
    the jaw tips. Limitation: an object as bright and grey as the background is not seen.
    """
    if not result.ok or not result.edges or result.gap_px < 4.0:
        return None
    height, width = image.shape[:2]
    lefts = np.array([l for _, l, _ in result.edges])
    rights = np.array([r for _, _, r in result.edges])
    x0, x1 = int(math.ceil(np.median(lefts) + 3)), int(np.median(rights) - 3)
    bottom = int(round(cal.rows[1] * height))
    if x1 - x0 < 4 or bottom < 4:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, sat, val = (hsv[:, :, c].astype(np.int16) for c in range(3))
    background = float(np.median(val[:max(1, height // 5)]))
    # Warm light tints the whole background, so saturation counts only well above its own.
    background_sat = float(np.median(sat[:max(1, height // 5)]))
    found = (val < 0.75 * background) | (sat > max(90.0, background_sat + 50.0))
    skin = (((hue <= 25) | (hue >= 170)) & (sat >= 30) & (sat <= 150) & (val >= 0.28 * background))
    found[bottom:] = False
    corridor = np.zeros((height, width), bool)
    corridor[:bottom, x0:x1] = True
    k = max(3, int(round(5 * width / cal.image_size[0])) | 1)
    label = 'object'
    blob, area = _largest(found & ~skin & corridor, k)
    if blob is None or area < min_area * corridor.sum():
        blob, area = _largest(found & corridor, k)
        label = 'hand'
        if blob is None or area < min_area * corridor.sum():
            return None
    h, s, v = (float(np.median(c[blob])) for c in (hue, sat, val))
    top = int(round(cal.rows[0] * height))
    reach = max(2, int(round(4 * width / cal.image_size[0])))
    whole = blob
    if jaws is not None:
        grow = found & ~skin if label == 'object' else found.copy()
        grow &= cv2.dilate(jaws.astype(np.uint8), np.ones((k, k), np.uint8)) == 0
        grow = cv2.morphologyEx(grow.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        _, parts = cv2.connectedComponents(grow)
        seeds = parts[blob & (parts > 0)]
        if seeds.size:
            whole = parts == np.bincount(seeds).argmax()
    whole = _filled(whole)
    hand = False
    if label == 'object':
        keep, hand = _cut_hand(whole > 0, width / cal.image_size[0], (x0 + reach, x1 - reach))
        if hand:
            whole, _ = _largest(whole.astype(bool) & keep, 1)
            if whole is None:
                return None
            whole = _filled(whole)
            blob = blob & (whole > 0)
            area = int(blob.sum())
            if area < min_area * corridor.sum():
                return None
    band = blob[top:bottom]
    held = bool(band[:, x0:x0 + reach].any() and band[:, x1 - reach:x1].any())
    ys, xs = np.nonzero(whole)
    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    widths = []
    for y, _, _ in result.edges:
        row = np.flatnonzero(whole[y]) if 0 <= y < height else ()
        if len(row):
            widths.append(row[-1] - row[0] + 1)
    width_px = round(float(np.percentile(widths, 90)), 1) if widths else None
    return {'label': label, 'box': box, 'area': round(area / corridor.sum(), 3),
            'held': held, 'hsv': [round(h), round(s), round(v)], 'width_px': width_px,
            'hand': hand, 'mask': whole}


def _filled(mask):
    """uint8 mask with the holes of its outer contours filled."""
    mask = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros_like(mask), contours, -1, 1, cv2.FILLED)


def _cut_hand(mask, scale, between=None, ratio=1.3, start=1.08):
    """(keep mask, hand found) for an object mask that may include the hand holding it.

    In the shadow a hand has the colour of many objects (a pink battery, a kiwi), so it is found by
    shape: the hand reaches in from below, and the mask suddenly gets wider than the object above
    it. Going down from the object's top, the first row (in the lower 70 %) wider than `ratio`
    times the median width above marks the hand; from where that widening started, only the
    object's own column band is kept (its centre line fitted over the rows above, so a tilted
    object is followed). Fingers in front of the object within that band stay. Rows reaching
    from jaw to jaw (between: (left x, right x) just inside the jaw edges) are the gripped object itself
    and never count as the hand.
    """
    keep = np.ones(mask.shape, bool)
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size < 12:
        return keep, False
    top = rows[0]
    span = mask[top:rows[-1] + 1]
    present = span.any(axis=1)
    left = np.argmax(span, axis=1)
    right = span.shape[1] - 1 - np.argmax(span[:, ::-1], axis=1)
    width = np.where(present, right - left + 1, 0).astype(np.float64)
    count = len(width)
    padded = np.pad(width, 2, mode='edge')
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, 5), axis=1)
    if between is not None:
        spanning = present & (left <= between[0]) & (right >= between[1])
        spanning = np.median(np.lib.stride_tricks.sliding_window_view(
            np.pad(spanning, 2, mode='edge'), 5), axis=1) > 0
    else:
        spanning = np.zeros(count, bool)
    first = max(int(round(10 * scale)), int(0.3 * count))
    extra = 6.0 * scale
    cut = None
    for i in range(first, count):
        if not spanning[i] and smooth[i] > ratio * np.median(smooth[:i]) + extra:
            cut = i
            break
    if cut is None:
        return keep, False
    body = np.median(smooth[:cut])
    begin = cut
    while begin > first and smooth[begin - 1] > start * body + 2.0 * scale:
        begin -= 1
    fit = np.arange(max(0, begin - int(round(40 * scale))), begin)
    fit = fit[present[fit]]
    if fit.size < 3:
        return keep, False
    centre = (left + right) / 2.0
    slope, offset = np.polyfit(fit, centre[fit], 1)
    half = np.median(width[fit]) / 2.0 + 2.0 * scale
    below = np.arange(begin, count)
    xs = np.arange(mask.shape[1])[None, :]
    keep[top + below] = np.abs(xs - (slope * below + offset)[:, None]) <= half
    return keep, True


# ----------------------------------------------------------------- calibration file

def default_calibration_path():
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('arm_vision'), 'config', 'gripper_jaws.yaml')
    except Exception:  # noqa: BLE001 - not installed: source tree layout
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'config', 'gripper_jaws.yaml')


def load_calibration(path=None):
    import yaml
    path = path or default_calibration_path()
    with open(path, encoding='utf-8') as stream:
        return JawCalibration.from_dict(yaml.safe_load(stream))


def load_templates(cal, path=None):
    """JawTemplates named by the calibration (relative to its file), or None if it has none."""
    if not cal.templates:
        return None
    path = path or default_calibration_path()
    return JawTemplates.load(os.path.join(os.path.dirname(os.path.abspath(path)), cal.templates))


def save_calibration(cal, path, templates=None):
    import yaml
    if templates is not None:
        name = os.path.splitext(os.path.basename(path))[0] + '_templates.npz'
        templates.save(os.path.join(os.path.dirname(os.path.abspath(path)), name))
        cal.templates = name
    learned = cal.learned or {}
    header = [
        '# Gripper jaw edges in the wrist camera (arm_vision jaw_edges.py), learned from the',
        f"# recording \"{learned.get('task', '?')}\" ({learned.get('recording', '?')})",
        '# with: ros2 run arm_vision learn_gripper_jaws <recording dir> [-o this file]',
        '# jaw_deg = gap_px / px_per_deg (0 = jaws touch). See learned: for what the recording showed.',
        '',
    ]
    with open(path, 'w', encoding='utf-8') as stream:
        stream.write('\n'.join(header))
        yaml.safe_dump(cal.to_dict(), stream, sort_keys=False, default_flow_style=None)


# ----------------------------------------------------------------- learning

def load_recording(directory, camera='camera', joint=None):
    """(frames [N,h,w,3], joint degrees per frame, joint name, metadata) of a recording."""
    with open(os.path.join(directory, 'metadata.json'), encoding='utf-8') as stream:
        meta = json.load(stream)
    video = meta.get('cameras', {}).get(camera, {}).get('video', f'{camera}.avi')
    capture = cv2.VideoCapture(os.path.join(directory, video))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    with open(os.path.join(directory, 'samples.jsonl'), encoding='utf-8') as stream:
        samples = [json.loads(line) for line in stream if line.strip()]
    with open(os.path.join(directory, 'joints.jsonl'), encoding='utf-8') as stream:
        joints = [json.loads(line) for line in stream if line.strip()]
    if not frames or not samples or not joints:
        raise ValueError(f'{directory}: no frames, samples or joint states')
    names = joints[0]['names']
    if joint is None:
        # The gripper is the joint that moved the most.
        spans = [np.ptp([j['positions_rad'][i] for j in joints]) for i in range(len(names))]
        joint = names[int(np.argmax(spans))]
    index = names.index(joint)
    times = np.array([j['received_monotonic_ns'] for j in joints], dtype=np.float64) * 1e-9
    degrees = np.degrees([j['positions_rad'][index] for j in joints])
    count = min(len(frames), len(samples))
    frame_times = np.array([s['cameras'][camera]['received_monotonic_ns'] for s in samples[:count]],
                           dtype=np.float64) * 1e-9
    return np.array(frames[:count]), np.interp(frame_times, times, degrees), joint, meta


def _bounded_run(row, cx, cal, bright, width):
    """Bright run through cx bounded by dark on both sides: (left, right) or None."""
    result = measure_row(row, cx, cal, bright, width)
    if result is None or result[2] <= 0.0:
        return None
    return result


def _fit_line(x, y):
    slope, intercept = np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)
    return float(slope), float(intercept)


def learn(frames, degrees, joint='joint4', base=None, info=None, px_per_deg=None):
    """Learn a JawCalibration from frames of a full open/close move and the joint per frame.

    px_per_deg: use this scale instead of fitting it (a recording without a clean move, e.g.
    gripping objects: only the band, the centre line and the templates are learned from it).
    """
    base = base or JawCalibration()
    height, width = frames[0].shape[:2]
    degrees = np.asarray(degrees, float)
    lo, hi = float(degrees.min()), float(degrees.max())
    if hi - lo < 20.0:
        raise ValueError(f'{joint} moved only {hi - lo:.1f} deg; record a full open/close move')

    # 1. Band and centre line from the widest open frames: every row whose bright gap through the
    #    image centre is bounded by both jaws.
    open_frames = [f for f, d in zip(frames, degrees) if d >= hi - 0.5]
    probe = JawCalibration(**{**base.to_dict(), 'search': 0.0, 'rows': (0.0, 1.0)})
    hits = {}
    for frame in open_frames:
        value = brightness(frame)
        bright = _bright_level(value)
        for y in range(height):
            run = _bounded_run(value[y], width / 2.0, probe, bright, width)
            if run is not None:
                hits.setdefault(y, []).append((run[0] + run[1]) / 2.0)
    good = sorted(y for y, mids in hits.items() if len(mids) >= 0.8 * len(open_frames))
    if len(good) < 10:
        raise ValueError('jaws not found: no rows with a bright gap between two dark jaws')
    # Longest contiguous run of good rows (tolerating 2 px holes).
    runs, start = [], good[0]
    for prev, y in zip(good, good[1:]):
        if y - prev > 3:
            runs.append((start, prev))
            start = y
    runs.append((start, good[-1]))
    top, bottom = max(runs, key=lambda r: r[1] - r[0])
    length = bottom - top
    top, bottom = top + int(0.15 * length), bottom - int(0.10 * length)   # skip tips and base
    ys = [y for y in range(top, bottom + 1) if y in hits]
    b, a = _fit_line([y / height for y in ys], [np.median(hits[y]) / width for y in ys])
    cal = JawCalibration(**{**base.to_dict(), 'image_size': (width, height),
                            'rows': (round(top / height, 4), round(bottom / height, 4)),
                            'center': (round(a, 5), round(b, 5)), 'joint': joint, 'learned': {}})

    # 2. Gap of every frame.
    results = [measure(f, cal) for f in frames]
    gaps = np.array([r.gap_px if r.ok else np.nan for r in results])

    # 3. px_per_deg from the moving frames, per direction (backlash shifts the lines, not the slope).
    velocity = np.gradient(degrees)            # deg per frame
    moving = np.abs(velocity) > 0.3
    # Only steady speed: ramps mix camera delay into the slope.
    steady = np.abs(velocity) > 0.7 * np.percentile(np.abs(velocity), 95)
    usable = steady & np.isfinite(gaps) & (gaps > 8.0) & (degrees < hi - 2.0) & (degrees > lo + 2.0)
    fits = {}
    for name, sign in (('opening', 1), ('closing', -1)):
        pick = usable & (np.sign(velocity) == sign)
        if px_per_deg is None and pick.sum() >= 5:
            fits[name] = _fit_line(degrees[pick], gaps[pick])
    if px_per_deg is not None:
        k = float(px_per_deg)
    elif not fits:
        raise ValueError('not enough moving frames with open jaws to fit px_per_deg')
    else:
        k = float(np.mean([slope for slope, _ in fits.values()]))
    if k <= 0:
        raise ValueError(f'gap does not grow with {joint} (slope {k:.3f} px/deg)')
    cal.px_per_deg = round(k, 4)

    # 4. What the rest positions show.
    still = ~moving
    at_closed = still & (degrees <= lo + 0.5) & np.isfinite(gaps)
    first_motion = int(np.argmax(moving)) if moving.any() else len(degrees)
    before = at_closed & (np.arange(len(degrees)) < first_motion)
    after = at_closed & (np.arange(len(degrees)) > first_motion)
    closed_noise = float(np.nanstd(gaps[before])) if before.any() else 0.0
    cal.closed_px = round(max(base.closed_px, 4.0 * closed_noise), 3)
    learned = dict(info or {})
    learned.update({
        'joint': joint,
        'frames': int(len(frames)),
        'joint_range_deg': [round(lo, 2), round(hi, 2)],
        'gap_at_open_px': round(float(np.nanmedian(gaps[still & (degrees >= hi - 0.5)])), 2)
        if (still & (degrees >= hi - 0.5)).any() else None,
    })
    for name, (slope, intercept) in fits.items():
        learned[f'{name}_px_per_deg'] = round(slope, 4)
        # Joint angle where the moving jaws would touch (includes backlash and camera delay).
        learned[f'{name}_touch_deg'] = round(-intercept / slope, 2)
    if 'opening' in fits and 'closing' in fits:
        learned['reversal_dead_zone_deg'] = round(
            learned['opening_touch_deg'] - learned['closing_touch_deg'], 2)
    if before.any():
        learned['gap_closed_at_start_px'] = round(float(np.nanmedian(gaps[before])), 2)
    if after.any():
        rest = float(np.nanmedian(gaps[after]))
        learned['gap_after_closing_px'] = round(rest, 2)
        # The jaws stopped this far before touching: close this much more to be fully closed.
        learned['closing_deficit_deg'] = round(rest / k, 2)
        learned['touch_after_closing_deg'] = round(lo - rest / k, 2)
    cal.learned = learned
    return cal, gaps


def learn_templates(frames, cal, spacing=8.0):
    """JawTemplates (jaw shapes at several openings) from the frames of a learned calibration."""
    value_cal = JawCalibration(**{**cal.to_dict(), 'templates': ''})
    results = [_measure_gap(brightness(f), value_cal) for f in frames]
    return JawTemplates.build(frames, results, value_cal, spacing=spacing)


def learn_from_recording(directory, joint=None, px_per_deg=None):
    """(calibration, gap per frame, JawTemplates) from a recording of a full open/close move."""
    frames, degrees, joint, meta = load_recording(directory, joint=joint)
    info = {'recording': os.path.basename(os.path.normpath(directory)),
            'task': meta.get('task', '')}
    cal, gaps = learn(frames, degrees, joint, info=info, px_per_deg=px_per_deg)
    return cal, gaps, learn_templates(frames, cal)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        description='Learn the gripper jaw edge calibration from a recording of a full '
                    'open/close move (Recordings/<episode>).')
    parser.add_argument('recording', help='recording directory (metadata.json, camera.avi, ...)')
    parser.add_argument('-o', '--output', default=None,
                        help='calibration YAML to write (default: print only)')
    parser.add_argument('--joint', default=None, help='gripper joint (default: the one that moved most)')
    parser.add_argument('--px-per-deg', type=float, default=None,
                        help='known gap growth per joint degree (skip fitting it, e.g. for a '
                             'recording that only grips objects)')
    args = parser.parse_args(argv)
    cal, gaps, templates = learn_from_recording(args.recording, args.joint, args.px_per_deg)
    print(json.dumps(cal.to_dict(), indent=2))
    measured = int(np.isfinite(gaps).sum())
    print(f'measured {measured}/{len(gaps)} frames, '
          f'{len(templates.keys)} jaw shape keyframes (gap {templates.keys[0]["gap"]:.0f}'
          f'..{templates.keys[-1]["gap"]:.0f} px)')
    if args.output:
        save_calibration(cal, args.output, templates)
        print(f'written {args.output} and {cal.templates}')
    deficit = cal.learned.get('closing_deficit_deg')
    if deficit is not None and math.isfinite(deficit):
        print(f'After closing, the jaws lacked {deficit:.2f} deg to touch: '
              f'fully closed = {cal.learned["touch_after_closing_deg"]:+.2f} deg in the recording.')


if __name__ == '__main__':
    main()
