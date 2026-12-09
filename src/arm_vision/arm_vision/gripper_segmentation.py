"""Find the two black gripper jaws in the wrist camera image (OpenCV only).

The wrist camera looks past the jaws, so they come up from the bottom of the image: the left jaw
lives in the left half and the right jaw in the right half. Dark pixels (HSV value below
dark_threshold) are segmented, each half keeps its largest dark blob reaching the bottom part of
the image and the jaws' inner edges are measured row by row. Rows where the dark region crosses
the image centre (a dark band below the jaws, or closed jaws) carry no gap and are skipped.

The grasp point is the middle between the inner edges, grasp_depth of the way down from the jaw
tips. Pixels of a detected object can be excluded so a dark object between the jaws (a kiwi) is
not mistaken for a jaw.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class JawParams:
    dark_threshold: int = 100      # HSV value below this is "black"
    min_area_frac: float = 0.004   # smallest jaw blob as a fraction of the image
    min_bottom_frac: float = 0.6   # a jaw blob must reach below this fraction of the height
    grasp_depth: float = 0.3       # 0 = jaw tips, 1 = lowest measured row
    center_margin: int = 2         # px; rows whose edge is this close to the centre are skipped


@dataclass
class JawResult:
    found: bool
    mask: np.ndarray                         # uint8 0/255, both jaws
    grasp_point: tuple = None                # (x, y) px
    gap_px: float = None                     # gap between inner edges at the grasp row
    tip_y: int = None                        # highest measured jaw row
    left_edge: dict = field(default_factory=dict)   # row -> inner (rightmost) x of the left jaw
    right_edge: dict = field(default_factory=dict)  # row -> inner (leftmost) x of the right jaw


def dark_mask(bgr, threshold):
    value = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    value = cv2.GaussianBlur(value, (5, 5), 0)
    mask = np.where(value < threshold, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _largest_bottom_blob(mask, min_area, min_bottom):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best, best_area = None, 0
    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]
        bottom = stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]
        if area >= min_area and bottom >= min_bottom and area > best_area:
            best, best_area = i, area
    if best is None:
        return None
    return np.where(labels == best, 255, 0).astype(np.uint8)


def segment_jaws(bgr, params=None, exclude=None):
    """Segment the jaws. exclude: (x1, y1, x2, y2) boxes ignored (detected objects)."""
    params = params or JawParams()
    h, w = bgr.shape[:2]
    mask = dark_mask(bgr, params.dark_threshold)
    for x1, y1, x2, y2 in exclude or ():
        mask[max(0, int(y1)):max(0, int(y2)), max(0, int(x1)):max(0, int(x2))] = 0
    half = w // 2
    min_area = params.min_area_frac * w * h
    min_bottom = params.min_bottom_frac * h
    left = _largest_bottom_blob(np.ascontiguousarray(mask[:, :half]), min_area, min_bottom)
    right = _largest_bottom_blob(np.ascontiguousarray(mask[:, half:]), min_area, min_bottom)
    jaws = np.zeros_like(mask)
    if left is not None:
        jaws[:, :half] = left
    if right is not None:
        jaws[:, half:] = right
    if left is None or right is None:
        return JawResult(False, jaws)

    left_edge, right_edge = {}, {}
    for y in range(h):
        xs_l = np.flatnonzero(left[y])
        xs_r = np.flatnonzero(right[y])
        if not len(xs_l) or not len(xs_r):
            continue
        lx, rx = int(xs_l[-1]), int(xs_r[0]) + half
        if lx >= half - 1 - params.center_margin or rx <= half + params.center_margin:
            continue  # dark across the centre: band under the jaws or closed jaws
        left_edge[y], right_edge[y] = lx, rx
    if not left_edge:
        return JawResult(False, jaws, left_edge=left_edge, right_edge=right_edge)

    rows = sorted(left_edge)
    top, bottom = rows[0], rows[-1]
    target = top + params.grasp_depth * (bottom - top)
    grasp_y = min(rows, key=lambda y: abs(y - target))
    # Middle of the gap over a few rows around the grasp row, robust to ragged edges.
    near = [y for y in rows if abs(y - grasp_y) <= 4]
    mids = [(left_edge[y] + right_edge[y]) / 2 for y in near]
    gaps = [right_edge[y] - left_edge[y] for y in near]
    return JawResult(True, jaws, (float(np.median(mids)), float(grasp_y)), float(np.median(gaps)),
                     int(top), left_edge, right_edge)


class JawTracker:
    """Smooths the jaw measurement over frames and keeps the last good one when a frame fails."""

    def __init__(self, params=None, alpha=0.3):
        self.params = params or JawParams()
        self.alpha = alpha
        self.grasp_point = None
        self.gap_px = None
        self.last = None

    def update(self, bgr, exclude=None):
        result = segment_jaws(bgr, self.params, exclude)
        self.last = result
        if result.found:
            if self.grasp_point is None:
                self.grasp_point, self.gap_px = result.grasp_point, result.gap_px
            else:
                a = self.alpha
                self.grasp_point = tuple(
                    (1 - a) * old + a * new for old, new in zip(self.grasp_point, result.grasp_point))
                self.gap_px = (1 - a) * self.gap_px + a * result.gap_px
        return result

    def reset(self):
        self.grasp_point = self.gap_px = self.last = None

    @property
    def ready(self):
        return self.grasp_point is not None
