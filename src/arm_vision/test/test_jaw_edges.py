"""Gripper jaw edges (jaw_edges.py) and camera homing (jaw_homing.py), offline."""

import os

import numpy as np
import pytest

from arm_vision.jaw_edges import (JawCalibration, JawTracker, learn, learn_templates,
                                  load_calibration, load_recording, load_templates, measure,
                                  save_calibration)
from arm_vision.jaw_homing import CameraHoming, HomingAborted
from arm_vision.jaw_node import GripperJaws

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RECORDING = os.path.join(ROOT, 'Recordings', '20261209T195652_971785Z_d4c876a8')
KIWI = os.path.join(ROOT, 'Recordings', '20261209T200135_526845Z_9b673ce1')   # "Grip kiwi 2"
BATTERY = os.path.join(ROOT, 'Recordings', '20261209T211924_681344Z_4bb90ab7')  # "Grip battery"
CAL = JawCalibration(rows=(0.4, 0.85), center=(0.5, 0.0), px_per_deg=1.5)


def test_segmentation_model_loads_only_when_enabled():
    node = object.__new__(GripperJaws)
    node._segmenter = None
    node._segmenter_error = None
    node._segment_params = ('jaw.pt', 'cuda:0', 0.4, 'sam.pt', 0.4)
    calls = []

    def load(*params):
        calls.append(params)
        return object()

    node._load_segmenter = load
    assert node._enable_segmenter()
    assert calls == [node._segment_params]
    assert node._enable_segmenter()
    assert len(calls) == 1


def jaws(gap, width=320, height=240, centre=160.0):
    """Bright background, two dark jaws from 30% of the height down, `gap` px apart (sub-pixel)."""
    image = np.full((height, width, 3), 220, np.uint8)
    x = np.arange(width, dtype=np.float32)
    left, right = centre - gap / 2.0, centre + gap / 2.0
    cover = np.clip(left - x + 0.5, 0, 1) + np.clip(x + 0.5 - right, 0, 1)
    shade = (220 - 200 * np.clip(cover, 0, 1)).astype(np.uint8)
    image[int(0.3 * height):, :, :] = shade[None, :, None]
    return image


@pytest.mark.parametrize('gap', [3.0, 10.0, 40.5, 120.0])
def test_measure_gap(gap):
    m = measure(jaws(gap), CAL)
    assert m.ok and not m.closed
    assert m.gap_px == pytest.approx(gap, abs=0.6)
    assert m.jaw_deg == pytest.approx(gap / 1.5, abs=0.5)
    y, left, right = m.edges[0]
    assert left == pytest.approx(160 - gap / 2, abs=0.6) and right == pytest.approx(160 + gap / 2, abs=0.6)


def test_measure_closed_and_scaled():
    m = measure(jaws(0.0), CAL)
    assert m.ok and m.closed and m.gap_px == 0.0 and m.jaw_deg == 0.0
    big = measure(jaws(20.0, 640, 480, 320.0), CAL)   # twice the calibration size
    assert big.ok and big.jaw_deg == pytest.approx(20.0 / 3.0, abs=0.3)


def test_measure_no_jaws():
    image = np.full((240, 320, 3), 220, np.uint8)
    assert not measure(image, CAL).ok


def test_learn_synthetic():
    degrees = np.concatenate([np.zeros(10), np.linspace(0, 80, 40), np.full(10, 80),
                              np.linspace(80, 0, 40), np.zeros(10)])
    # Closing back leaves a 4 px gap: the jaws did not close fully.
    gaps = [max(0.0, 1.5 * d) if i < 60 else 4.0 + 1.5 * d * (1 - 4.0 / 120) for i, d in enumerate(degrees)]
    cal, _ = learn([jaws(g) for g in gaps], degrees, base=JawCalibration(rows=(0.4, 0.85)))
    assert cal.px_per_deg == pytest.approx(1.5, rel=0.1)
    assert cal.learned['closing_deficit_deg'] == pytest.approx(4.0 / 1.5, abs=0.5)


def test_learn_given_scale():
    """No clean open/close move (a grip recording): the scale is given, not fitted."""
    degrees = np.linspace(0.0, 40.0, 30)          # the jaws stalled on an object: gap constant
    cal, _ = learn([jaws(60.0)] * 30, degrees, base=JawCalibration(rows=(0.4, 0.85)),
                   px_per_deg=1.5)
    assert cal.px_per_deg == 1.5
    assert cal.center[0] == pytest.approx(0.5, abs=0.01)


def model_masks(gap, width=640, height=480, centre=320, tilt=0.0):
    """Left / right jaw masks like the segmentation model gives, gap px apart."""
    ys, xs = np.mgrid[:height, :width]
    shift = tilt * (ys - height / 2)
    jaw = ys > 0.3 * height
    left = jaw & (xs < centre - gap / 2 + shift) & (xs > 40)
    right = jaw & (xs >= centre + gap / 2 + shift) & (xs < width - 40)
    return left.astype(np.uint8), right.astype(np.uint8)


@pytest.mark.parametrize('gap', [0, 6, 50, 200])
def test_measure_masks(gap):
    from arm_vision.gripper_seg import measure_masks
    cal = JawCalibration(rows=(0.4, 0.85), center=(0.5, 0.0), px_per_deg=3.0,
                         image_size=(640, 480))
    m = measure_masks(*model_masks(gap, tilt=0.05), None, cal, (0.9, 0.8))
    assert m.ok and m.source == 'model' and m.closed == (gap == 0)
    assert m.gap_px == pytest.approx(gap, abs=1.0)
    assert m.jaw_deg == pytest.approx(gap / 3.0, abs=0.4)
    half = measure_masks(*model_masks(gap / 2, 320, 240, 160), None, cal)   # half resolution
    assert half.jaw_deg == pytest.approx(gap / 3.0, abs=0.7)


def test_measure_masks_object_and_missing_jaw():
    from arm_vision.gripper_seg import measure_masks
    cal = JawCalibration(rows=(0.4, 0.85), center=(0.5, 0.0), px_per_deg=3.0,
                         image_size=(640, 480))
    left, right = model_masks(100)
    obj = np.zeros_like(left)
    obj[150:420, 272:368] = 1                     # 96 px wide, touching neither jaw (2 px)
    m = measure_masks(left, right, obj, cal)
    assert m.ok and m.gap_px == pytest.approx(100, abs=1)
    assert m.object['label'] == 'object' and m.object['held']
    assert m.object['width_px'] == pytest.approx(96, abs=1)
    assert set(m.masks) == {'jaws', 'object'}
    assert not measure_masks(left, np.zeros_like(right), None, cal).ok


def test_fastsam_rejects_background_and_keeps_object():
    from arm_vision.gripper_seg import GripperSegmenter, measure_masks
    from types import SimpleNamespace

    class Tensor:
        def __init__(self, value):
            self.value = value

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    class FastSAM:
        def __init__(self, mask):
            self.mask = mask

        def predict(self, *args, **kwargs):
            masks = SimpleNamespace(data=Tensor(np.asarray([self.mask], np.uint8)))
            return [SimpleNamespace(masks=masks)]

    cal = JawCalibration(rows=(0.4, 0.85), center=(0.5, 0.0), px_per_deg=3.0,
                         image_size=(640, 480))
    left, right = model_masks(100)
    measurement = measure_masks(left, right, None, cal)
    segmenter = GripperSegmenter.__new__(GripperSegmenter)
    segmenter.device, segmenter.imgsz, segmenter.fastsam_conf = 'cpu', 640, 0.4
    image = np.zeros((480, 640, 3), np.uint8)
    segmenter.fastsam = FastSAM(np.ones_like(left))
    assert segmenter.fastsam_mask(image, left, right, measurement) is None
    obj = np.zeros_like(left)
    obj[150:420, 272:368] = 1
    segmenter.fastsam = FastSAM(obj)
    found = segmenter.fastsam_mask(image, left, right, measurement)
    assert iou(found, obj) > 0.99


def test_installed_calibration():
    cal = load_calibration()                       # 640x480 wrist camera, about 2.9 px/deg
    assert cal.joint == 'joint4' and 2.0 < cal.px_per_deg < 4.0
    assert 1.0 < cal.learned['closing_deficit_deg'] < 5.0
    templates = load_templates(cal)
    assert templates is not None and len(templates.keys) >= 10


def test_templates_find_jaws_behind_object(tmp_path):
    import cv2
    templates = learn_templates([jaws(g) for g in np.arange(0.0, 121.0, 4.0)], CAL)
    path = str(tmp_path / 'jaws.yaml')
    save_calibration(JawCalibration.from_dict(CAL.to_dict()), path, templates)
    cal = load_calibration(path)
    templates = load_templates(cal, path)
    assert cal.templates == 'jaws_templates.npz' and len(templates.keys) >= 10

    empty = measure(jaws(60.0), cal, templates)
    assert empty.ok and empty.source == 'gap' and empty.object is None
    assert empty.gap_px == pytest.approx(60.0, abs=0.6)

    image = jaws(60.0)
    cv2.ellipse(image, (160, 150), (34, 70), 0, 0, 360, (15, 35, 55), -1)   # dark brown fruit in the gap
    assert measure(image, cal).closed                        # the bright gap alone: "closed"
    held = measure(image, cal, templates)
    assert held.ok and held.source == 'template' and not held.closed
    assert held.gap_px == pytest.approx(60.0, abs=1.5)
    assert held.object['label'] == 'object' and held.object['held']
    fruit = np.zeros(image.shape[:2], np.uint8)
    cv2.ellipse(fruit, (160, 150), (34, 70), 0, 0, 360, 1, -1)
    fruit[int(CAL.rows[1] * 240):] = 0                       # below the jaw band: not looked at
    jaw = (jaws(60.0)[:, :, 0] < 120) & (fruit == 0)
    jaw[int(CAL.rows[1] * 240):] = False
    assert iou(held.masks['object'], fruit) > 0.8
    assert (held.masks['jaws'][jaw] > 0).mean() > 0.8 and (held.masks['jaws'][fruit > 0] > 0).mean() < 0.1
    segments = held.to_dict()['segments']
    assert len(segments['jaws']) == 2 and len(segments['object']) == 1


@pytest.mark.parametrize('colour', [(200, 60, 30), (40, 200, 230), (30, 30, 30)])
def test_any_object_between_jaws(colour):
    """Not a kiwi detector: a blue box, a yellow can, a black block are all 'object'."""
    import cv2
    templates = learn_templates([jaws(g) for g in np.arange(0.0, 121.0, 4.0)], CAL)
    image = jaws(80.0)
    cv2.rectangle(image, (125, 60), (195, 190), colour, -1)
    m = measure(image, CAL, templates)
    assert m.ok and m.gap_px == pytest.approx(80.0, abs=2.0)
    assert m.object['label'] == 'object' and m.object['held']
    box = np.zeros(image.shape[:2], np.uint8)
    box[60:191, 125:196] = 1
    assert iou(m.masks['object'], box) > 0.85


def test_hand_holding_object_is_cut_off():
    """A hand in shadow has the object's colour: it is cut off by shape (wider than the object)."""
    import cv2
    templates = learn_templates([jaws(g) for g in np.arange(0.0, 141.0, 4.0)], CAL)
    image = jaws(140.0)
    colour = (200, 60, 30)
    cv2.rectangle(image, (140, 50), (179, 195), colour, -1)          # the object
    cv2.rectangle(image, (105, 150), (215, 235), colour, -1)         # the hand holding it
    m = measure(image, CAL, templates)
    assert m.ok and m.object['label'] == 'object' and m.object['hand']
    assert not m.object['held']
    box = np.zeros(image.shape[:2], np.uint8)
    box[50:196, 140:180] = 1
    assert iou(m.masks['object'], box) > 0.8
    assert m.object['width_px'] == pytest.approx(40, abs=5)


def test_held_object_is_not_a_hand():
    """Narrow on top (lit cap missed), as wide as the gap between the jaws: no hand."""
    import cv2
    templates = learn_templates([jaws(g) for g in np.arange(0.0, 121.0, 4.0)], CAL)
    image = jaws(60.0)
    colour = (200, 60, 30)
    cv2.rectangle(image, (150, 30), (169, 100), colour, -1)
    cv2.rectangle(image, (130, 100), (189, 200), colour, -1)
    m = measure(image, CAL, templates)
    assert m.ok and m.object['label'] == 'object' and m.object['held']
    assert not m.object['hand']
    assert m.object['width_px'] == pytest.approx(60, abs=8)       # minus the jaw borders


def iou(a, b):
    a, b = a > 0, b > 0
    return (a & b).sum() / max(1, (a | b).sum())


@pytest.mark.skipif(not os.path.isdir(KIWI), reason='recording not available')
def test_recording_object_between_jaws():
    import cv2
    cal = load_calibration()
    templates = load_templates(cal)
    capture = cv2.VideoCapture(os.path.join(KIWI, 'camera.avi'))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    empty = measure(frames[0], cal, templates)
    assert empty.ok and empty.source == 'gap' and empty.object is None and empty.gap_px > 130
    assert empty.masks['jaws'].mean() > 0.15 and 'object' not in empty.masks
    for frame in frames[130::15]:                            # the jaws stalled on the kiwi
        m = measure(frame, cal, templates)
        assert m.ok and m.source == 'template' and 100.0 < m.gap_px < 120.0
        assert m.object['label'] == 'object' and m.object['held']
        fruit, jaw = m.masks['object'] > 0, m.masks['jaws'] > 0
        assert 0.1 < fruit.mean() < 0.35 and not (fruit & jaw).any()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        assert np.median(hsv[:, :, 2][fruit]) < 60 and np.median(hsv[:, :, 2][jaw]) < 60
        x0, _, x1, _ = m.object['box']
        assert x1 - x0 > m.gap_px                          # sticks out above the jaw tips


@pytest.mark.skipif(not os.path.isdir(RECORDING), reason='recording not available')
def test_recording_closed_then_gap():
    import cv2
    cal = load_calibration()
    capture = cv2.VideoCapture(os.path.join(RECORDING, 'camera.avi'))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    first, last = measure(frames[0], cal), measure(frames[-1], cal)
    assert first.ok and first.closed                       # fully closed at the start
    assert last.ok and not last.closed and 4.0 < last.gap_px < 7.0   # 0 again, but a gap


class Gripper:
    """Motor in steps of 0.1 deg; the jaws touch at motor `contact`; `slack` deg of backlash."""

    def __init__(self, contact=-3.4, slack=8.0, motor=0.0, noise=0.0, seed=1):
        self.contact, self.slack, self.motor, self.noise = contact, slack, motor, noise
        self.jaw = motor - contact                 # jaw opening, deg
        self.rng = np.random.default_rng(seed)
        self.zeroed = False
        self.moves = []

    def move(self, deg):
        deg = round(deg, 1)
        assert deg >= 0.0, 'soft limit (min 0) would refuse this'
        self.moves.append(deg)
        self.motor = deg
        rod = self.motor - self.contact
        # Backlash: the jaws follow only once the slack is taken up.
        self.jaw = max(0.0, min(max(self.jaw, rod - self.slack), rod) if rod >= 0 else 0.0)

    def set_position(self, deg):
        self.contact += round(deg, 1) - self.motor
        self.motor = round(deg, 1)

    def set_zero(self):
        self.set_position(0.0)
        self.zeroed = True

    def measure(self):
        gap = max(0.0, self.jaw * 1.5 + self.rng.normal(0, self.noise))
        return gap, gap / 1.5, gap <= 0.8


@pytest.mark.parametrize('contact,motor', [(-3.4, 0.0), (5.0, 50.0), (-25.0, 0.0), (0.0, 10.0),
                                           (40.0, 0.0)])
def test_homing_finds_contact(contact, motor):
    g = Gripper(contact=contact, motor=motor, noise=0.2)
    old_contact, steps = CameraHoming(g.move, g.set_position, g.set_zero, lambda: g.motor,
                                      g.measure).run()
    assert g.zeroed and g.motor == 0.0
    assert old_contact == pytest.approx(contact, abs=0.6)
    assert g.contact == pytest.approx(0.0, abs=0.6)        # the new 0 is where the jaws touch
    assert g.jaw < 0.1 and steps <= 6


def test_homing_abort_and_lost_edges():
    g = Gripper()
    with pytest.raises(HomingAborted):
        CameraHoming(g.move, g.set_position, g.set_zero, lambda: g.motor, g.measure,
                     aborted=lambda: len(g.moves) >= 2).run()
    with pytest.raises(RuntimeError, match='not visible'):
        CameraHoming(g.move, g.set_position, g.set_zero, lambda: g.motor, lambda: None).run()
    assert not g.zeroed


@pytest.mark.skipif(not os.path.isdir(BATTERY), reason='recording not available')
def test_recording_battery_with_hand():
    """A battery held by hand: the hand is not part of the object, unmoved jaws are remembered."""
    cal = load_calibration()
    tracker = JawTracker(cal, load_templates(cal))
    frames, deg, _, _ = load_recording(BATTERY)
    seen = {}
    for i in list(range(0, 56)) + list(range(60, 75, 3)) + list(range(80, 266, 10)):
        seen[i] = tracker.update(frames[i], float(deg[i]))
    # Placed into the still, wide open gripper: the battery hides the bright gap, the jaws are
    # remembered from the empty frames before ('hold'), the hand holding it is cut off.
    for i in range(44, 55):
        m = seen[i]
        assert m.ok and m.source == 'hold' and m.gap_px == pytest.approx(155, abs=4)
        assert m.object['label'] == 'object' and m.object['hand']
    for i in range(60, 73, 3):                       # closing: the hidden gap reads ~0, rejected
        assert not seen[i].ok or seen[i].gap_px > 100
    for i in range(80, 171, 10):                     # the hand below the battery is cut off
        m = seen[i]
        assert m.ok and m.object['label'] == 'object' and m.object['hand']
        x0, _, x1, _ = m.object['box']
        assert x1 - x0 < 70 and m.object['width_px'] < 55
    for i in range(190, 266, 10):                    # held between the jaws, 49 px wide
        m = seen[i]
        assert m.object['held'] and not m.object['hand']
        assert m.gap_px == pytest.approx(49, abs=2)
        assert m.object['width_px'] == pytest.approx(m.gap_px, abs=5)
