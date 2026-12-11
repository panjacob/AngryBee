import math

import pytest

from arm_vision.vla_grip import VlaGripper, bounded_joint4_target


def test_joint4_target_is_limited_and_bounded():
    assert bounded_joint4_target(math.radians(90), 20.0, 0.0, 100.0, 1.5) == 21.5
    assert bounded_joint4_target(math.radians(-90), 20.0, 0.0, 100.0, 1.5) == 18.5
    assert bounded_joint4_target(math.radians(120), 99.0, 0.0, 100.0, 1.5) == 100.0


def test_joint4_target_rejects_non_finite_values():
    with pytest.raises(ValueError, match='finite'):
        bounded_joint4_target(float('nan'), 20.0, 0.0, 100.0, 1.5)


def test_vla_snapshot_includes_runtime_log():
    node = object.__new__(VlaGripper)
    node._enabled = True
    node._testing = False
    node._state = 'loading'
    node._message = 'Loading Pi0.5 weights'
    node._joint = 'joint4'
    node._checkpoint = object()
    node._metadata = None
    node._grip_intent = 'idle'
    node._current_deg = 90.0
    node._target_deg = None
    node._speed_deg_s = 0.0
    node._raw_prediction_deg = None
    node._smoothed_prediction_deg = None
    from collections import deque
    node._events = deque(['[20:00:00] starting model worker'], maxlen=80)

    status = node.snapshot()
    assert status['enabled'] and status['state'] == 'loading'
    assert status['log'] == ['[20:00:00] starting model worker']
