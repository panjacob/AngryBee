"""End-to-end grasp sequence against a fake arm + camera: joint_command moves the joints at once,
the rendered image shows the jaws (gap from joint4) and a fake detector sees the "kiwi" at a
position that depends linearly on joint1..3."""

import math
import os
import threading
import time

import numpy as np
import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image, JointState

from arm_vision.grasp_node import GraspFailed, GraspNode, image_to_bgr
from arm_vision.object_detector import Detection

W, H = 320, 240
GRASP = (160.0, 150.0)
# Never talk to a real arm that may be running on this machine: own namespace + own domain.
NS = '/arm_vision_test'


class World:
    def __init__(self):
        self.lock = threading.Lock()
        self.q = {'joint1': 0.0, 'joint2': 0.0, 'joint3': 0.0, 'joint4': 0.0, 'joint5': 0.0}

    def kiwi(self):
        q = self.q
        u = 50 + 4.0 * q['joint1']
        v = -35 - 3.0 * q['joint2'] + 2.0 * q['joint3']
        width = 40 + 1.5 * q['joint2'] + 2.0 * q['joint3']
        return u, v, width

    def gap(self):
        u, v, width = self.kiwi()
        gap = 120 - self.q['joint4']
        grasped = abs(u) < 30 and abs(v) < 30  # kiwi between the jaws blocks them
        return max(gap, width) if grasped else max(gap, 20)

    def render(self):
        with self.lock:
            gap = int(self.gap())
        img = np.full((H, W, 3), 210, np.uint8)
        img[100:, :W // 2 - gap // 2] = 20
        img[100:, W // 2 + (gap - gap // 2):] = 20
        return img


class FakeDetector:
    def __init__(self, world):
        self.world = world

    def detect(self, frame):
        with self.world.lock:
            u, v, width = self.world.kiwi()
        cx, cy = GRASP[0] + u, GRASP[1] + v
        if not (0 < cx < W and 0 < cy < H):
            return []
        return [Detection('kiwi', 0.8, (cx - width / 2, cy - width / 2, cx + width / 2, cy + width / 2))]


class FakeArm(Node):
    def __init__(self, world):
        super().__init__('fake_arm', namespace=NS)
        self.world = world
        self.create_subscription(JointState, 'joint_command', self.on_command, 10)
        self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)
        self.image_pub = self.create_publisher(Image, 'camera/image_raw', 10)
        self.joint_timer = self.create_timer(0.02, self.publish_joints)
        self.create_timer(0.03, self.publish_image)

    def on_command(self, msg):
        with self.world.lock:
            for name, pos in zip(msg.name, msg.position):
                self.world.q[name] = math.degrees(pos)

    def publish_joints(self):
        with self.world.lock:
            q = dict(self.world.q)
        self.joint_pub.publish(JointState(name=list(q), position=[math.radians(v) for v in q.values()]))

    def publish_image(self):
        img = self.world.render()
        self.image_pub.publish(Image(height=H, width=W, encoding='bgr8', step=W * 3,
                                     data=img.tobytes()))


@pytest.fixture
def system():
    rclpy.init(domain_id=int(os.environ.get('ARM_VISION_TEST_DOMAIN', '97')))
    world = World()
    arm = FakeArm(world)
    params = [Parameter(n, value=v) for n, v in {
        'web_port': 0, 'settle_s': 0.02, 'samples': 2, 'servo_speed_deg_s': 200.0,
        'lift_speed_deg_s': 200.0, 'gripper_speed_deg_s': 400.0, 'center_tolerance_px': 4.0,
        'width_tolerance_px': 4.0, 'max_step_deg': 5.0, 'max_iterations': 80}.items()]
    grasp = GraspNode(detector=FakeDetector(world), parameter_overrides=params, namespace=NS)
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(arm)
    executor.add_node(grasp)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        wait_for_fake_arm(grasp)
        yield arm, grasp
    finally:
        executor.shutdown()
        thread.join(timeout=2)
        grasp.destroy_node()
        arm.destroy_node()
        rclpy.shutdown()


def wait_for_fake_arm(node, timeout=10.0):
    # The node starts in 'idle' even before ROS has connected the topics.
    required = node.servo_joints + [node.gripper_joint]

    def ready():
        try:
            node._current(required)
        except GraspFailed:
            return False
        return node._obs is not None and node._cmd_pub.get_subscription_count() > 0

    with node._cond:
        if not node._cond.wait_for(ready, timeout):
            age = f'{time.monotonic() - node._joints_time:.2f}s' if node._joints_time else 'never received'
            pytest.fail(f'FakeArm not ready after {timeout}s: joints={list(node._joints)}, '
                        f'joint_states age={age}, camera={node._obs is not None}, '
                        f'joint_command subscribers={node._cmd_pub.get_subscription_count()}')


def wait_state(node, states, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if node._state in states and not node._busy.locked():
            return node._state
        time.sleep(0.05)
    raise AssertionError(f'state {node._state}: {node._message}')


def test_image_to_bgr_handles_row_padding():
    data = bytes(range(2 * 8))  # 2 rows of 2 px (6 bytes) + 2 padding bytes each
    msg = Image(height=2, width=2, encoding='rgb8', step=8, data=data)
    frame = image_to_bgr(msg)
    assert frame.shape == (2, 2, 3) and list(frame[0, 0]) == [2, 1, 0] and list(frame[1, 0]) == [10, 9, 8]


def test_full_grasp_sequence(system):
    arm, node = system
    ok, message = node.start_grasp()
    assert ok, message
    assert wait_state(node, ('done', 'error', 'aborted'), 60) == 'done', node._message
    with arm.world.lock:
        q = dict(arm.world.q)
    # Back at the start pose with the gripper closed on the kiwi (stalled at its width + squeeze).
    for n in ('joint1', 'joint2', 'joint3'):
        assert q[n] == pytest.approx(0.0, abs=0.6)
    assert node._closing_dir == 1
    assert 10 < q['joint4'] < 90
    assert node._grasp_point[0] == pytest.approx(160, abs=3)


def test_grasp_rejects_stale_joint_states(system):
    arm, node = system
    arm.joint_timer.cancel()
    with node._cond:
        assert node._cond.wait_for(lambda: time.monotonic() - node._joints_time > 0.5, timeout=3)
    assert node.start_grasp()[0]
    assert wait_state(node, ('done', 'error', 'aborted'), 5) == 'error'
    assert 'No fresh joint_states' in node._message


def test_segmentation_toggle(system):
    _, node = system
    node._observations(1)
    assert node.status()['enabled'] and node.status()['detector'] == 'ready'
    assert node.set_enabled(False)[0]
    time.sleep(0.2)
    seq = node._jpeg_seq
    time.sleep(0.4)
    assert node._obs is None and node._jpeg_seq == seq  # perception idle
    assert node.set_enabled(True)[0]
    assert node._observations(2)[-1].jaws.found
    # A grasp turns perception on by itself and it can't be switched off meanwhile.
    node.set_enabled(False)
    node.settle = 0.3
    assert node.start_grasp()[0]
    assert node.status()['enabled']
    assert not node.set_enabled(False)[0]
    node.abort()
    wait_state(node, ('aborted', 'error'), 10)


def test_abort_holds_the_arm(system):
    _, node = system
    node.settle = 0.3
    assert node.start_grasp()[0]
    assert not node.start_grasp()[0]  # busy
    time.sleep(1.0)
    assert node.abort()[0]
    assert wait_state(node, ('aborted', 'error'), 10) == 'aborted', node._message
