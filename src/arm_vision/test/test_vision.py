import numpy as np
import pytest

from arm_vision.gripper_segmentation import JawParams, JawTracker, segment_jaws
from arm_vision.object_detector import Detection, pick_target
from arm_vision.visual_servo import (broyden_update, converged, features, goal_features,
                                     jacobian_from_probes, servo_step)


def jaw_image(gap=100, w=320, h=240, tip=100, band=True):
    img = np.full((h, w, 3), 210, np.uint8)
    cx = w // 2
    img[tip:, :cx - gap // 2] = 20       # left jaw
    img[tip - 10:, cx + gap // 2:] = 25  # right jaw, taller
    if band:
        img[h - 20:, :] = 30             # dark strip across the bottom
    return img


def test_segment_jaws_finds_inner_edges_and_grasp_point():
    r = segment_jaws(jaw_image(gap=100))
    assert r.found
    assert r.gap_px == pytest.approx(100, abs=3)
    assert r.grasp_point[0] == pytest.approx(160, abs=2)
    assert 100 <= r.grasp_point[1] < 220   # between the tips and the dark band
    assert r.tip_y == pytest.approx(100, abs=3)


def test_segment_jaws_gap_follows_the_jaws():
    assert segment_jaws(jaw_image(gap=60)).gap_px < segment_jaws(jaw_image(gap=120)).gap_px


def test_segment_jaws_without_jaws():
    assert not segment_jaws(np.full((240, 320, 3), 200, np.uint8)).found


def test_dark_object_between_jaws_is_excluded():
    img = jaw_image(gap=140)
    img[120:170, 130:190] = 15  # dark kiwi touching nothing
    img[150:170, 90:130] = 15   # ... but bridging to the left jaw
    plain = segment_jaws(img)
    excluded = segment_jaws(img, exclude=[(88, 118, 192, 172)])
    assert excluded.gap_px == pytest.approx(140, abs=4)
    assert plain.found  # without exclusion the kiwi rows are absorbed, the rest still measured


def test_tracker_keeps_last_good_measurement():
    tracker = JawTracker(JawParams())
    tracker.update(jaw_image(gap=100))
    point = tracker.grasp_point
    tracker.update(np.full((240, 320, 3), 200, np.uint8))
    assert tracker.ready and tracker.grasp_point == point


def test_pick_target_prefers_the_tracked_object():
    a = Detection('kiwi', 0.9, (0, 0, 20, 20))
    b = Detection('kiwi', 0.5, (200, 200, 220, 220))
    assert pick_target([a, b]) is a
    assert pick_target([a, b], previous=Detection('kiwi', 0.6, (198, 202, 218, 222))) is b
    assert pick_target([]) is None


def test_features_and_goal():
    f = features((170, 120), 50, (160, 130))
    assert list(f) == [10, -10, 50]
    assert list(goal_features(100, 0.75)) == [0, 0, 75]


def test_jacobian_and_broyden():
    true_j = np.array([[4., 0., 0.], [0., -3., 2.], [0., 1., 1.5]])
    f0 = np.array([10., 20., 30.])
    probes = [(3.0, f0 + true_j[:, i] * 3.0) for i in range(3)]
    j = jacobian_from_probes(f0, probes)
    np.testing.assert_allclose(j, true_j)
    dq = np.array([1., 2., -1.])
    updated = broyden_update(np.eye(3), dq, true_j @ dq)
    np.testing.assert_allclose(updated @ dq, true_j @ dq)


def test_servo_converges_on_a_linear_plant_with_a_rough_jacobian():
    true_j = np.array([[5., 0.5, 0.], [0.3, -4., 3.], [0., 1.5, 2.]])
    goal = np.array([0., 0., 75.])
    q = np.zeros(3)
    jac = true_j * 1.3 + 0.2  # deliberately wrong estimate
    f = true_j @ q + np.array([60., -40., 30.])
    for _ in range(80):
        error = f - goal
        if converged(error, 2.0, 2.0):
            break
        dq = servo_step(jac, error, gain=0.6, max_step_deg=3.0)
        assert np.max(np.abs(dq)) <= 3.0 + 1e-9
        q += dq
        f_new = true_j @ q + np.array([60., -40., 30.])
        jac = broyden_update(jac, dq, f_new - f)
        f = f_new
    assert converged(f - goal, 2.0, 2.0)


def test_converged_accepts_a_target_wider_than_the_goal():
    assert converged(np.array([1., -1., 10.]), 3, 3)
    assert not converged(np.array([1., -1., -10.]), 3, 3)
    assert not converged(np.array([5., 0., 0.]), 3, 3)
