"""Real ROS message boundaries with in-process mocks; never connects to hardware."""
import math
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory, GripperCommand
from geometry_msgs.msg import PoseStamped, TransformStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.srv import GetPositionFK
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from arm_web.joint_planning import joint_limits_from_urdf
from arm_web.gamepad_settings import GamepadSettings
from arm_web.tcp_planning import PointKinematics, quaternion_matrix
from arm_web.tcp_registry import TcpRegistry, quaternion_from_rpy_degrees
from arm_web.web_viewer import GRIPPER_JOINTS, StateStore, WebViewer, make_handler


def future(value):
    result = Future()
    result.set_result(value)
    return result


def multiply(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return [w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X,
            w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z]


class Planner:
    def __init__(self, node):
        self.node = node
        self.requests = []
        self.code = MoveItErrorCodes.SUCCESS
        self.finish_hook = lambda: None
        self.endpoint_shift = 0.
        self.cancelled = False

    def wait_for_server(self, **_):
        return True

    def send_goal_async(self, goal):
        self.requests.append(goal)
        result = MoveGroup.Result()
        result.error_code.val = self.code
        result.trajectory_start.joint_state = goal.request.start_state.joint_state
        trajectory = result.planned_trajectory.joint_trajectory
        trajectory.joint_names = (list(self.node._point_kinematics.names)
                                  if goal.request.group_name == 'arm' else list(self.node.joint_limits))
        positions = {c.joint_name: c.position for c in goal.request.goal_constraints[0].joint_constraints}
        endpoint = JointTrajectoryPoint(positions=[positions[name] for name in trajectory.joint_names])
        endpoint.positions[1] += self.endpoint_shift
        endpoint.time_from_start.sec = 3
        start = result.trajectory_start.joint_state
        initial = dict(zip(start.name, start.position))
        trajectory.points = [JointTrajectoryPoint(
            positions=[initial[name] for name in trajectory.joint_names]), endpoint]

        def finished():
            self.finish_hook()
            return future(SimpleNamespace(result=result))

        def cancel():
            self.cancelled = True

        return future(SimpleNamespace(accepted=True, get_result_async=finished, cancel_goal_async=cancel))


class Fk:
    def __init__(self, node):
        self.node = node
        self.requests = []
        self.shift = 0.
        self.roll_shift = 0.
        self.available = True

    def wait_for_service(self, **_):
        return self.available

    def call_async(self, request):
        self.requests.append(request)
        joints = dict(zip(request.robot_state.joint_state.name, request.robot_state.joint_state.position))
        xyz = self.node._point_kinematics.point(joints, [0., 0., 0.])
        yaw, shoulder, elbow, wrist, roll = [joints[f'joint{i}'] for i in range(1, 6)]
        pitch = shoulder+elbow+wrist
        rotation = multiply(multiply([0., 0., math.sin(yaw/2), math.cos(yaw/2)],
                                     [0., math.sin(pitch/2), 0., math.cos(pitch/2)]),
                            [0., 0., math.sin((roll + self.roll_shift)/2),
                             math.cos((roll + self.roll_shift)/2)])
        pose = PoseStamped()
        pose.header.frame_id = request.header.frame_id
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, xyz)
        pose.pose.position.x += self.shift
        pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = rotation
        response = GetPositionFK.Response()
        response.error_code.val = MoveItErrorCodes.SUCCESS
        response.fk_link_names = ['tool0']
        response.pose_stamped = [pose]
        return future(response)


@pytest.fixture
def viewer(tmp_path):
    node = object.__new__(WebViewer)
    urdf = (Path(__file__).resolve().parents[2] / 'arm_description/urdf/arm_concept.urdf').read_text()
    node.robot_name, node.joint_limits = joint_limits_from_urdf(urdf)
    node._point_kinematics = PointKinematics(urdf, node.joint_limits)
    node.tcps = TcpRegistry(tmp_path/'tcp.json')
    node.tcps.save('bent_tool', [.04, -.025, .12], [37., -61., 83.])
    node.store = StateStore()
    node.store.update_joints(JointState(name=list(node.joint_limits), position=[0.]*5))
    node._plan_lock = threading.Lock()
    node._plan_state_lock = threading.Lock()
    node._plan_generation = 0
    node._plan_record = None
    node._plan_status = {'state': 'none', 'message': 'No plan'}
    node._execution_goal_handle = None
    node._execution_pending = False
    node.reference_frame = 'world'
    node.velocity_scaling = node.acceleration_scaling = .3
    node.previews = []
    node._preview_pub = SimpleNamespace(publish=node.previews.append)
    node._plan_client = Planner(node)
    node._fk_client = Fk(node)
    node.call = lambda *_: (True, 'mock bridge stopped')
    node.get_logger = lambda: SimpleNamespace(error=lambda _: None)
    return node


def goal(node):
    tcp = next(t for t in node.tcps.snapshot()['tcps'] if t['name'] == node.tcps.snapshot()['selected_tcp'])
    point = node._point_kinematics.point(dict(zip(node.joint_limits, [.3, .4, -.6, .7, 1.])), tcp['xyz_m'])
    return {'tcp_name': tcp['name'], **{f'{axis}_mm': float(value)*1000 for axis, value in zip('xyz', point)}}


def test_tcp_step_translates_along_rotated_active_tcp_axis_and_executes(viewer):
    start = dict(zip(viewer.joint_limits, [.3, .4, -.6, .7, 1.]))
    viewer.store.update_joints(JointState(name=list(start), position=list(start.values())))
    state = viewer.tcps.snapshot()
    tcp = next(t for t in state['tcps'] if t['name'] == 'bent_tool')
    rotation = quaternion_matrix(*quaternion_from_rpy_degrees([0., math.degrees(.5), math.degrees(.3)]))
    rotation = rotation @ quaternion_matrix(*quaternion_from_rpy_degrees([0., 0., math.degrees(1.)]))
    rotation = rotation @ quaternion_matrix(*quaternion_from_rpy_degrees(tcp['rpy_deg']))
    executed = []
    viewer._execute_trajectory = lambda record: (executed.append(record) is None, 'Executed')
    assert viewer.step_tcp({'tcp_name': 'bent_tool', 'kind': 'translate', 'axis': 'y', 'step': -5})[0]
    record, = executed
    trajectory = record['trajectory'].joint_trajectory
    end = dict(zip(trajectory.joint_names, trajectory.points[-1].positions))
    point = viewer._point_kinematics.point
    assert point(end, tcp['xyz_m']) - point(start, tcp['xyz_m']) == pytest.approx(
        -.005 * rotation[:, 1], abs=.0001)
    assert viewer._plan_record is None


def test_tcp_step_rotates_in_place_and_checks_moveit_orientation(viewer):
    viewer.tcps.select('tool0')
    values = {'tcp_name': 'tool0', 'kind': 'rotate', 'axis': 'z', 'step': 3}
    executed = []
    viewer._execute_trajectory = lambda record: (executed.append(record) is None, 'Executed')
    assert viewer.step_tcp(values)[0]
    endpoint = executed[0]['trajectory'].joint_trajectory.points[-1]
    assert endpoint.positions[0] + endpoint.positions[-1] == pytest.approx(math.radians(3), abs=.002)
    viewer._fk_client.roll_shift = .1
    ok, message = viewer.step_tcp(values)
    assert not ok and 'target orientation' in message
    assert len(executed) == 1


def test_tcp_step_rejects_invalid_or_unreachable_motion(viewer):
    viewer.tcps.select('tool0')
    values = {'tcp_name': 'tool0', 'kind': 'rotate', 'axis': 'x', 'step': 3}
    assert not viewer.step_tcp({**values, 'step': True})[0]
    assert not viewer.step_tcp({**values, 'step': 11})[0]
    ok, message = viewer.step_tcp(values)
    assert not ok and 'out of reach' in message
    assert not viewer._plan_client.requests


def test_gripper_uses_feedback_and_metre_targets_without_changing_the_arm_group(viewer):
    requests = []
    viewer.scene_ready = True
    viewer._jog_until = 0.0
    viewer._gripper_pending = False
    viewer._gripper_range = (16.0, 64.0)
    viewer.store.update_joints(JointState(name=list(GRIPPER_JOINTS), position=[.024, .025]))
    result = SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED, result=FollowJointTrajectory.Result())
    accepted = SimpleNamespace(accepted=True, get_result_async=lambda: future(result))
    viewer._gripper_client = SimpleNamespace(
        server_is_ready=lambda: True,
        send_goal_async=lambda command: (requests.append(command), future(accepted))[1])
    assert viewer._gripper_state()['opening_mm'] == pytest.approx(49)
    plan = viewer.plan_tcp(goal(viewer))
    assert plan[0]
    assert set(viewer._plan_client.requests[-1].request.start_state.joint_state.name) == {
        *viewer.joint_limits, *GRIPPER_JOINTS}
    for invalid in (True, float('nan'), 65, 15, '36'):
        assert not viewer.move_gripper(invalid)[0]
    assert viewer.move_gripper(36)[0]
    assert viewer._plan_record is None
    trajectory = requests[0].trajectory
    assert list(trajectory.joint_names) == list(GRIPPER_JOINTS)
    assert list(trajectory.points[0].positions) == pytest.approx([.018, .018])
    assert len(requests) == 1


@pytest.mark.parametrize('loaded', [False, True])
def test_grip_force_reports_confirmation_only_with_loaded_pads(viewer, loaded):
    pads = [True, loaded]
    viewer._banana_state = lambda: {'ready': True, 'pad_contact': pads}
    viewer._gripper_pending = False
    viewer._jog_until = 0.
    result = GripperCommand.Result(reached_goal=loaded, effort=3.8 if loaded else 0.)
    response = SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED, result=result)
    accepted = SimpleNamespace(accepted=True, get_result_async=lambda: future(response))
    viewer._force_client = SimpleNamespace(send_goal_async=lambda _: future(accepted))
    ok, message = viewer.grip_force(4.)
    assert ok == loaded
    assert ('Both pads loaded' if loaded else 'Only one pad') in message
    assert not viewer._gripper_pending


def test_gazebo_waits_for_scene_before_planning_or_execution(viewer):
    viewer.scene_ready = False
    assert not viewer.plan_tcp(goal(viewer))[0]
    assert not viewer.plan({})[0]
    assert not viewer.execute({'plan_id': 'old'})[0]
    assert not viewer._plan_client.requests
    viewer._scene_readiness(SimpleNamespace(data=True))
    assert viewer.plan_tcp(goal(viewer))[0]
    viewer._scene_readiness(SimpleNamespace(data=False))
    assert viewer._plan_record is None


def test_gazebo_rejects_unsupported_direct_motion(viewer):
    viewer.direct_motion_available = False
    assert not viewer.jog({'joint1': 5})[0]
    assert not viewer.goto({'joint1': 5})[0]
    assert not viewer.joy([1.0], [1])[0]


def test_gazebo_jog_works_without_enabling_direct_moves(viewer):
    import time
    viewer.direct_motion_available = False
    viewer.jog_available = True
    viewer.require_scene_ready = viewer.scene_ready = True
    viewer.max_jog_speed = 120.
    viewer._joint_state = lambda values, field: (values, field)
    published = []
    viewer._jog_pub = SimpleNamespace(publish=published.append)
    assert viewer.plan_tcp(goal(viewer))[0]
    assert viewer.jog({'joint1': 200})[0]
    assert published[-1] == ({'joint1': 120.}, 'velocity')
    assert viewer._plan_record is None
    assert not viewer.plan_tcp(goal(viewer))[0]
    assert not viewer.execute({'plan_id': 'old'})[0]
    assert not viewer.goto({'joint1': 0})[0]
    assert viewer.jog({'joint1': 0})[0]
    assert viewer._jog_until > time.monotonic()


def test_gazebo_jog_does_not_preempt_planned_execution(viewer):
    viewer.jog_available = True
    viewer.require_scene_ready = viewer.scene_ready = True
    viewer.max_jog_speed = 30.
    viewer._execution_pending = True
    assert not viewer.jog({'joint1': 5})[0]
    viewer._execution_pending = False
    viewer._plan_status['state'] = 'executing'
    assert not viewer.jog({'joint1': 5})[0]


@pytest.mark.parametrize('values', [{'unknown': 1}, {'joint1': float('nan')}, {'joint1': float('inf')}])
def test_jog_rejects_unknown_joints_and_nonfinite_speed(viewer, values):
    viewer.jog_available = True
    viewer.max_jog_speed = 30.
    assert not viewer.jog(values)[0]


def test_sensorless_home_joint_has_no_endstop_lamp(viewer):
    viewer.simulation = False
    viewer.joint_settings = {'joint1': {'homing': 'center', 'max_speed_deg_s': 45.},
                             'joint4': {'homing': 'sensorless', 'max_speed_deg_s': 45.},
                             'joint5': {'homing': 'none', 'max_speed_deg_s': 45.}}
    assert viewer.active_home_joints() == ['joint1', 'joint4']
    assert viewer.endstop_joints(['joint1', 'joint4']) == ['joint1']


def test_direct_move_publishes_scaled_joint_velocity_limits(viewer):
    from builtin_interfaces.msg import Time
    viewer.max_jog_speed = 120.
    viewer.joint_settings = {'joint1': {'max_speed_deg_s': 45.},
                             'joint2': {'max_speed_deg_s': 25.}}
    viewer.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time))
    published = []
    viewer._cmd_pub = SimpleNamespace(publish=published.append)
    assert viewer.goto({'positions': {'joint1': 10, 'joint2': -20}, 'speed_percent': 1})[0]
    msg = published[-1]
    assert list(msg.name) == ['joint1', 'joint2']
    assert list(msg.position) == pytest.approx([math.radians(10), math.radians(-20)])
    assert list(msg.velocity) == pytest.approx([math.radians(.45), math.radians(.25)])
    for speed in (0, 101, float('nan'), True, '1', None):
        assert not viewer.goto({'positions': {'joint1': 10}, 'speed_percent': speed})[0]
    assert not viewer.goto({'positions': {'unknown': 1}, 'speed_percent': 1})[0]
    assert not viewer.goto({'positions': {'joint3': 1}, 'speed_percent': 1})[0]
    assert len(published) == 1
    assert viewer.goto({'joint1': 10})[0]
    assert not published[-1].velocity


class MotorsClient:
    srv_name = '/nanobee_bridge/motors'

    def __init__(self):
        self.requests = []
        self.ready = True

    def service_is_ready(self):
        return self.ready

    def call_async(self, request):
        self.requests.append(request.data)
        return future(SimpleNamespace(success=True, message='Motors ' + ('on' if request.data else 'off')))


def test_motors_endpoint_calls_bridge_and_invalidates_plan(viewer):
    viewer.simulation = False
    viewer._motors_client = MotorsClient()
    assert viewer.plan_tcp(goal(viewer))[0]
    assert viewer.motors({'enable': False}) == (True, 'Motors off')
    assert viewer._plan_record is None
    assert viewer.motors({'enable': True})[0]
    assert viewer._motors_client.requests == [False, True]
    for body in ({}, {'enable': 'no'}, {'enable': 1}):
        assert not viewer.motors(body)[0]
    viewer._motors_client.ready = False
    assert not viewer.motors({'enable': True})[0]


def test_motors_rejected_in_simulation_and_during_execution(viewer):
    viewer._motors_client = MotorsClient()
    viewer.simulation = True
    assert not viewer.motors({'enable': False})[0]
    viewer.simulation = False
    viewer._execution_pending = True
    assert not viewer.motors({'enable': False})[0]
    viewer._execution_pending = False
    viewer._plan_status['state'] = 'executing'
    assert not viewer.motors({'enable': False})[0]
    assert viewer._motors_client.requests == []


def test_stopped_bridge_refuses_motion_until_start(viewer):
    viewer.simulation = False
    viewer.jog_available = True
    viewer.max_jog_speed = 30.
    viewer._joint_state = lambda values, field: (values, field)
    published = []
    viewer._jog_pub = viewer._cmd_pub = viewer._joy_pub = SimpleNamespace(publish=published.append)
    viewer._joy_mapped_pub = SimpleNamespace(publish=published.append)
    from builtin_interfaces.msg import Time
    viewer.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time))
    calls = []
    viewer.call = lambda name, timeout=5.0: (calls.append(name), (True, 'ok'))[1]
    viewer.store.update_status('armed', False)
    for result in (viewer.jog({'joint1': 5}), viewer.goto({'joint1': 5}),
                   viewer.joy([1.0], [0]), viewer.home('joint1'),
                   viewer.execute({'plan_id': 'x'})):
        assert result == (False, 'The arm is stopped; press START first.')
    assert published == [] and calls == []
    assert not viewer.joy([1.0] * 5, [], True)[0]
    assert viewer.jog({'joint1': 0})[0]  # releasing a jog is always allowed
    viewer.store.update_status('armed', True)
    assert viewer.joy([0.05, 0, 0, 0, 0], [], True)[0]
    assert not viewer.joy([float('nan')] * 5, [], True)[0]
    assert not viewer.joy([1.0], [], True)[0]
    assert viewer.goto({'joint1': 5})[0]
    assert viewer.home('joint1')[0] and calls == ['home_joint1']
    viewer.simulation = True
    viewer.store.update_status('armed', False)
    assert not viewer.stopped()


class PushConfigClient:
    srv_name = '/nanobee_bridge/push_config'

    def __init__(self, path, success=True):
        self.path, self.success, self.uploaded = path, success, []

    def service_is_ready(self):
        return True

    def call_async(self, _request):
        self.uploaded.append(Path(self.path).read_text())
        return future(SimpleNamespace(success=self.success, message='board says ' + str(self.success)))


def test_gamepad_settings_dispatch(viewer, tmp_path):
    viewer.gamepad_settings = GamepadSettings(tmp_path / 'gamepad.yaml')
    handler = object.__new__(make_handler(viewer, 'unused'))
    handler.path = '/api/gamepad_settings'
    snapshot = viewer.gamepad_settings.snapshot()
    snapshot['settings']['joints'][4]['control'] = 'lt_rt'
    ok, _, saved = handler._dispatch(snapshot)
    assert ok
    assert saved == GamepadSettings(tmp_path / 'gamepad.yaml').snapshot()
    with pytest.raises(ValueError, match='changed elsewhere'):
        handler._dispatch(snapshot)


def test_board_config_load_save_and_push(viewer, tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('motion:\n  blend: true\n')
    viewer.simulation = False
    viewer.board_config_path = str(path)
    viewer._board_config_lock = threading.Lock()
    viewer._push_config_client = PushConfigClient(path)
    assert viewer.board_config() == (True, f'Loaded {path}', {'yaml': 'motion:\n  blend: true\n',
                                                              'path': str(path)})
    assert viewer.plan_tcp(goal(viewer))[0]
    ok, message = viewer.push_board_config({'yaml': 'motion:\n  blend: false\n'})
    assert ok and 'board says True' in message
    assert viewer._push_config_client.uploaded == ['motion:\n  blend: false\n']
    assert path.read_text() == 'motion:\n  blend: false\n'
    assert viewer._plan_record is None

    viewer._push_config_client.success = False
    ok, message = viewer.push_board_config({'yaml': 'bogus: 1\n'})
    assert not ok and 'board says False' in message
    assert viewer._push_config_client.uploaded[-1] == 'bogus: 1\n'
    assert path.read_text() == 'motion:\n  blend: false\n'  # restored


def test_board_config_rejected_without_writing(viewer, tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('a: 1\n')
    viewer.board_config_path = str(path)
    viewer._board_config_lock = threading.Lock()
    viewer._push_config_client = PushConfigClient(path)
    viewer.simulation = True
    assert not viewer.push_board_config({'yaml': 'b: 2\n'})[0]
    viewer.simulation = False
    for body in ({}, {'yaml': ''}, {'yaml': 3}, {'yaml': 'x' * 40000}):
        assert not viewer.push_board_config(body)[0]
    viewer._execution_pending = True
    assert not viewer.push_board_config({'yaml': 'b: 2\n'})[0]
    assert path.read_text() == 'a: 1\n' and viewer._push_config_client.uploaded == []
    viewer.board_config_path = ''
    assert not viewer.board_config()[0]


@pytest.mark.parametrize('name', ['tool0', 'bent_tool'])
def test_position_plan_uses_collision_planner_and_verified_fk(viewer, name):
    viewer.tcps.select(name)
    outcome = viewer.plan_tcp(goal(viewer))
    assert outcome[0], outcome
    request = viewer._plan_client.requests[-1]
    assert request.planning_options.plan_only
    assert request.request.pipeline_id == 'ompl'
    start = request.request.start_state.joint_state
    snapshot = viewer.store.snapshot()['joints']
    assert dict(zip(start.name, start.position)) == {
        name: point['position_rad'] for name, point in snapshot.items()}
    assert 2 <= len(request.request.goal_constraints) <= 24
    assert all(len(c.joint_constraints) == 5 for c in request.request.goal_constraints)
    assert all(not c.orientation_constraints for c in request.request.goal_constraints)
    assert len(viewer._fk_client.requests) == 1
    assert viewer._plan_record['tcp_context']['endpoint_error_mm'] <= 1.
    assert outcome[2]['plan_id'] == viewer._plan_record['id']
    assert viewer.plan_snapshot()['state'] == 'ready'
    assert viewer.previews[-1].trajectory


def test_rubik_start_plan_uses_live_offset_and_points_gripper_down(viewer):
    viewer.tcps.save('gripper_center', [0., 0., .072], [0., 0., 0.])
    viewer._banana_state = lambda: {
        'ready': True, 'target_mm': [261.5, -75., 140.],
        'placement_target_mm': [261.5, 100., 122.],
    }
    result = viewer.plan_tcp({**goal(viewer), 'rubik_start': 'left'})
    assert result[0], result
    context = viewer._plan_record['tcp_context']
    assert context['target_m'] == pytest.approx([.2615, -.045, .140])
    assert context['rotation'][:, 2] == pytest.approx([0., 0., -1.])
    viewer._banana_state = lambda: {'ready': False}
    assert not viewer.plan_tcp({**goal(viewer), 'rubik_start': 'left'})[0]


@pytest.mark.parametrize('position', ['left', 'random', 'repeat'])
def test_reset_episode_rejects_recording_and_invalidates_old_plan(viewer, position):
    viewer.require_scene_ready = True
    viewer._episode_gate = threading.Lock()
    viewer._gripper_pending = False
    viewer._jog_until = 0.
    viewer.recorder = SimpleNamespace(snapshot=lambda: {'state': 'recording'})
    calls = []

    def reset(name, timeout):
        assert viewer._gripper_pending
        assert viewer._episode_gate.locked()
        calls.append(name)
        return True, 'Cube reset.'

    viewer.call = reset
    assert not viewer.reset_episode(position)[0]
    assert calls == []
    viewer.recorder.snapshot = lambda: {'state': 'completed'}
    viewer._plan_record = {'id': 'previous'}
    assert viewer.reset_episode(position)[0]
    assert calls == [f'reset_cube_{position}']
    assert viewer._plan_record is None
    assert not viewer._gripper_pending and not viewer._episode_gate.locked()


@pytest.mark.parametrize('code', [MoveItErrorCodes.GOAL_IN_COLLISION, MoveItErrorCodes.PLANNING_FAILED,
                                 MoveItErrorCodes.START_STATE_IN_COLLISION])
def test_moveit_rejections_never_produce_executable_preview(viewer, code):
    viewer._plan_client.code = code
    assert not viewer.plan_tcp(goal(viewer))[0]
    assert viewer._plan_record is None
    assert viewer.plan_snapshot()['state'] == 'failed'
    assert all(not preview.trajectory for preview in viewer.previews)
    assert not viewer._fk_client.requests


def test_unreachable_goal_never_calls_planner(viewer):
    body = goal(viewer)
    body['x_mm'] = 100000.
    assert not viewer.plan_tcp(body)[0]
    assert not viewer._plan_client.requests
    assert viewer._plan_record is None


@pytest.mark.parametrize('fault', ['endpoint', 'model', 'unavailable_fk'])
def test_endpoint_validation_fails_closed(viewer, fault):
    if fault == 'endpoint':
        viewer._plan_client.endpoint_shift = .1
    elif fault == 'model':
        viewer._fk_client.shift = .01
    else:
        viewer._fk_client.available = False
    assert not viewer.plan_tcp(goal(viewer))[0]
    assert viewer._plan_record is None
    assert all(not preview.trajectory for preview in viewer.previews)


@pytest.mark.parametrize('change', ['stop', 'manual', 'select', 'edit', 'delete'])
def test_inflight_plan_cannot_resurrect_after_command(viewer, change):
    def mutate():
        if change == 'stop':
            viewer.stop()
        elif change == 'manual':
            viewer._invalidate_plan()
        elif change == 'select':
            viewer.select_tcp({'name': 'tool0'})
        elif change == 'delete':
            viewer.delete_tcp({'name': 'bent_tool'})
        else:
            viewer.save_tcp({'name': 'bent_tool', 'x_mm': 40., 'y_mm': 20., 'z_mm': 120.,
                             'roll_deg': 1., 'pitch_deg': 2., 'yaw_deg': 3.})
    viewer._plan_client.finish_hook = mutate
    outcome = viewer.plan_tcp(goal(viewer))
    assert not outcome[0]
    assert 'invalidated' in outcome[1]
    assert viewer._plan_record is None
    assert viewer.plan_snapshot()['state'] != 'ready'
    assert all(not preview.trajectory for preview in viewer.previews)


def test_ready_plan_invalidated_by_tcp_edit_and_execute_rechecks_context(viewer):
    result = viewer.plan_tcp(goal(viewer))
    assert result[0]
    viewer.tcps.save('bent_tool', [.1, .2, .3], [0., 0., 0.])  # simulate out-of-band registry change
    assert not viewer.execute({'plan_id': result[2]['plan_id']})[0]
    assert viewer._plan_record is None


def test_tcp_mutations_rejected_during_execution(viewer):
    viewer._plan_status['state'] = 'executing'
    with pytest.raises(ValueError, match='execution'):
        viewer.select_tcp({'name': 'tool0'})
    assert viewer.tcps.snapshot()['selected_tcp'] == 'bent_tool'


def test_tcp_plan_uses_existing_single_use_executor(viewer):
    result = viewer.plan_tcp(goal(viewer))
    assert result[0]
    executed = []
    viewer._execute_trajectory = lambda record: (executed.append(record) is None, 'Executed')
    assert viewer.execute(result[2])[0]
    assert len(executed) == 1
    assert executed[0]['tcp_context']['tcp']['name'] == 'bent_tool'
    assert not viewer.execute(result[2])[0]


def test_joint_plan_still_works_without_fk_and_manual_race_is_rejected(viewer):
    result = viewer.plan(dict.fromkeys(viewer.joint_limits, 0.))
    assert result[0]
    assert not viewer._fk_client.requests
    viewer._plan_client.finish_hook = viewer._invalidate_plan
    assert not viewer.plan(dict.fromkeys(viewer.joint_limits, 10.))[0]
    assert viewer._plan_record is None


def test_external_reference_frame_is_transformed(viewer):
    viewer.reference_frame = 'fixture'
    transform = TransformStamped()
    transform.transform.translation.x = .1
    transform.transform.translation.y = .2
    transform.transform.rotation.z = math.sqrt(.5)
    transform.transform.rotation.w = math.sqrt(.5)
    calls = []
    def lookup(target, source, stamp):
        calls.append((target, source))
        return transform
    viewer._tf_buffer = SimpleNamespace(lookup_transform=lookup)
    rotation, translation = viewer._reference_in_root()
    assert np.allclose(rotation @ [.2, .3, .4] + translation, [-.2, .4, .4])
    assert np.allclose(rotation, [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert calls == [('world', 'fixture')]


def test_missing_reference_transform_fails_before_planning(viewer):
    from tf2_ros import TransformException
    viewer.reference_frame = 'missing_fixture'
    def lookup(*_):
        raise TransformException('missing')
    viewer._tf_buffer = SimpleNamespace(lookup_transform=lookup)
    result = viewer.plan_tcp(goal(viewer))
    assert not result[0]
    assert 'Cannot transform target' in result[1]
    assert not viewer._plan_client.requests


def test_http_dispatch_exposes_tcp_planning(viewer):
    from arm_web.web_viewer import make_handler
    handler_type = make_handler(viewer, '/unused')
    handler = object.__new__(handler_type)
    handler.path = '/api/plan_tcp'
    result = handler._dispatch(goal(viewer))
    assert result[0]
    assert result[2]['plan_id']


@pytest.mark.parametrize('stop_phase', ['server_wait', 'acceptance'])
def test_stop_blocks_replacement_plan_until_old_execution_finishes(viewer, stop_phase):
    result = viewer.plan_tcp(goal(viewer))
    assert result[0]
    sent, cancelled = [], []

    def stop_and_try_replacement():
        viewer.stop()
        retry = viewer.plan_tcp(goal(viewer))
        assert not retry[0]
        assert 'current execution' in retry[1]
        with pytest.raises(ValueError, match='execution'):
            viewer.select_tcp({'name': 'tool0'})

    def wait_for_server(**_):
        if stop_phase == 'server_wait':
            stop_and_try_replacement()
        return True

    def send(request):
        sent.append(request)
        response = SimpleNamespace(result=SimpleNamespace(error_code=SimpleNamespace(val=MoveItErrorCodes.SUCCESS)))
        handle = SimpleNamespace(
            accepted=True, cancel_goal_async=lambda: cancelled.append(True),
            get_result_async=lambda: future(response))
        if stop_phase != 'acceptance':
            return future(handle)
        pending = Future()

        def accept_after_stop():
            try:
                stop_and_try_replacement()
                pending.set_result(handle)
            except Exception as exc:
                pending.set_exception(exc)

        threading.Thread(target=accept_after_stop, daemon=True).start()
        return pending

    viewer._execute_client = SimpleNamespace(wait_for_server=wait_for_server, send_goal_async=send)
    assert not viewer.execute(result[2])[0]
    assert viewer.plan_snapshot()['state'] == 'stopped'
    assert not viewer._execution_pending
    assert bool(sent) == (stop_phase == 'acceptance')
    assert bool(cancelled) == (stop_phase == 'acceptance')
    assert viewer.plan_tcp(goal(viewer))[0]


def test_lapa_tcp_plan_keeps_jaw_motor_at_measured_angle(viewer):
    import xacro
    source = Path(__file__).resolve().parents[2] / 'arm_description/urdf/lapa.urdf.xacro'
    urdf = xacro.process_file(str(source)).toxml()
    viewer.robot_name, viewer.joint_limits = joint_limits_from_urdf(urdf)
    arm = viewer.joint_limits.copy()
    arm.pop('joint4')
    viewer._point_kinematics = PointKinematics(urdf, arm)
    viewer.tcps.select('tool0')
    viewer.store.update_joints(JointState(name=list(viewer.joint_limits),
                                          position=[0., 0., 0., .87, 0.]))
    assert viewer.plan_tcp(goal(viewer))[0]
    assert viewer._plan_client.requests[-1].request.group_name == 'arm'
    trajectory = viewer._plan_record['trajectory'].joint_trajectory
    assert set(trajectory.joint_names) == set(viewer.joint_limits)
    assert all(point.positions[trajectory.joint_names.index('joint4')] == .87
               for point in trajectory.points)
    assert viewer.plan(dict.fromkeys(viewer.joint_limits, 0.))[0]
    assert viewer._plan_client.requests[-1].request.group_name == 'arm_with_gripper'


def set_jaw_gaps(viewer, left_mm, right_mm):
    from arm_gazebo.linkage import hinge_angle
    viewer.store.update_joints(JointState(
        name=list(GRIPPER_JOINTS), position=[hinge_angle(mm / 1000.) for mm in (left_mm, right_mm)]))


@pytest.fixture
def rubik(viewer):
    """Run the actual worker and MoveIt/web command paths with in-process action servers."""
    import xacro
    source = Path(__file__).resolve().parents[2] / 'arm_description/urdf/lapa.urdf.xacro'
    urdf = xacro.process_file(str(source), mappings={
        'gazebo': 'true', 'gazebo_flat_pads': 'true'}).toxml()
    viewer.robot_name, viewer.joint_limits = joint_limits_from_urdf(urdf)
    viewer.joint_limits.pop(GRIPPER_JOINTS[0])
    assert GRIPPER_JOINTS[1] not in viewer.joint_limits
    viewer._point_kinematics = PointKinematics(urdf, viewer.joint_limits)
    viewer.simulation = viewer.require_scene_ready = viewer.scene_ready = viewer.jog_available = True
    viewer.max_jog_speed = 120.
    viewer._stop_pending = viewer._gripper_pending = False
    viewer._episode_gate = threading.Lock()
    viewer._jog_until = 0.
    viewer._gripper_range = (16., 64.)
    set_jaw_gaps(viewer, 31., 31.)
    viewer.cube = {
        'state': 'whole', 'ready': True, 'pose_valid': True, 'cube_edge_mm': 40.,
        'table_top_mm': 0., 'cube_center_mm': [520., -100., 20.], 'target_mm': [520., -100., 140.],
        'placement_target_mm': [520., 100., 122.], 'hold_force_n': 4., 'pad_contact': [False, False],
        'platform_size_mm': [82.5, 82.5], 'platform_top_mm': 100.,
        'cube_orientation_xyzw': [0., 0., 0., 1.],
        'scene_attachment': {'position_mm': [0., 0., 20.], 'orientation_xyzw': [0., 0., 0., 1.]},
        'placed': False, 'holding': False, 'grip_ready': False, 'scene_attached': False,
    }
    viewer._banana_state = lambda: dict(viewer.cube, sim_time_s=time.monotonic())
    viewer.events, viewer.moves, viewer.stops = [], [], []
    viewer.recorder = SimpleNamespace(action=lambda kind, data: viewer.events.append((kind, data)))
    viewer.call = lambda name: (viewer.stops.append(name) is None, 'Stopped')

    def complete(result):
        response = SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED, result=result)
        return future(SimpleNamespace(accepted=True, get_result_async=lambda: future(response)))

    def jaws(goal):
        if isinstance(goal, GripperCommand.Goal):
            set_jaw_gaps(viewer, 20., 20.)
            viewer.cube.update(grip_ready=True, pad_contact=[True, True],
                               target_force_n=goal.command.max_effort)
            return complete(GripperCommand.Result(reached_goal=True))
        set_jaw_gaps(viewer, 31., 31.)
        if viewer.cube['holding']:
            viewer.cube.update(placed=True, holding=False, grip_ready=False, target_force_n=None,
                               scene_attached=False,
                               pad_contact=[False, False], cube_center_mm=[520., 100., 120.],
                               target_mm=[520., 100., 240.])
        return complete(FollowJointTrajectory.Result())

    def execute(goal):
        trajectory = goal.trajectory.joint_trajectory
        end = trajectory.points[-1].positions
        viewer.store.update_joints(JointState(name=trajectory.joint_names, position=end))
        q = dict(zip(trajectory.joint_names, end))
        xyz = 1000 * viewer._point_kinematics.point(q, [0.] * 3)
        viewer.moves.append(xyz)
        if viewer.cube['grip_ready']:
            viewer.cube.update(holding=True, scene_attached=True,
                               cube_center_mm=list(xyz - [0., 0., 14.]), target_mm=None)
        return complete(SimpleNamespace(error_code=MoveItErrorCodes(val=MoveItErrorCodes.SUCCESS)))

    viewer._execute_client = SimpleNamespace(wait_for_server=lambda **kw: True, send_goal_async=execute)
    viewer._gripper_client = viewer._force_client = SimpleNamespace(
        server_is_ready=lambda: True, send_goal_async=jaws)
    return viewer


@pytest.mark.parametrize('y', [-75., -100., -125.])
def test_rubik_pick_place_uses_live_pose_and_returns_to_start(rubik, y):
    rubik.cube['target_mm'][1] = rubik.cube['cube_center_mm'][1] = y
    handler = make_handler(rubik, '')
    assert handler._dispatch(SimpleNamespace(path='/api/pick_place'), {})[0]
    rubik._pick_place.join(5.)
    status = rubik._pick_place_status(rubik.cube)
    assert status['state'] == 'completed', status
    assert not status['available'] and not rubik.stops
    approach, pick, lift, raised, transfer, place, retreat, home = rubik.moves
    assert approach == pytest.approx([520., y, 140.], abs=.06)
    assert pick == pytest.approx([520., y, 34.], abs=.06)
    assert pick[2] < lift[2] < raised[2]
    assert transfer[2] == pytest.approx(raised[2], abs=.06)
    assert place == pytest.approx([520., 100., 144.], abs=.06)
    assert retreat == pytest.approx(transfer)
    assert home == pytest.approx([0., 2., 810.5])
    for request in rubik._plan_client.requests[1:-1]:
        level, = request.request.path_constraints.joint_constraints
        assert level.joint_name == 'joint5' and level.position == 0.
    requests = [data for kind, data in rubik.events if kind == 'web_request']
    assert [r['body'] for r in requests] == [
        {'opening_mm': 62.}, {'force_n': 4.}, {'opening_mm': 62.}]
    responses = [data for kind, data in rubik.events if kind == 'web_response' and data['ok']]
    assert [data['request_id'] for data in responses] == [r['request_id'] for r in requests]
    assert not rubik.start_pick_place()[0]


def test_pick_place_raises_goal_for_moveit_cube_corner(rubik):
    # A cube that moved down in the jaws during pickup. Its centre clears
    # the platform at the old goal, but a corner of the attached box does not.
    offset = [0., -9., 19.]
    rubik.cube['scene_attachment']['position_mm'] = offset
    assert rubik.start_pick_place()[0]
    rubik._pick_place.join(4.)
    assert rubik._pick_place.status['state'] == 'completed', rubik._pick_place.status
    request = rubik._plan_client.requests[5].request
    q = {c.joint_name: c.position for c in request.goal_constraints[0].joint_constraints}
    kin = rubik._point_kinematics
    old = kin.solve([.52, .1, .144], [0.] * 3, q, fixed_joints={'joint5': 0.}, max_solutions=1)[0]

    def lowest_corner(joints):
        from itertools import product
        p, rotation = kin.pose(joints, np.zeros(3), np.eye(3))
        return min((p * 1000 + rotation @ (np.array(offset) + corner))[2]
                   for corner in product([-20., 20.], repeat=3))

    assert lowest_corner(old) < 100.
    assert lowest_corner(q) >= 104.
    assert 144. < rubik.moves[5][2] < rubik.moves[4][2]


def test_pick_place_accounts_for_live_tilt_after_attachment(rubik):
    from arm_web.pick_place import placement_goal, waypoints

    kin = rubik._point_kinematics
    goals = waypoints(kin, dict.fromkeys(kin.names, 0.), rubik.cube, lambda: False)
    held = dict(rubik.cube, cube_center_mm=[520., 100., 174.],
                cube_orientation_xyzw=quaternion_from_rpy_degrees([45., 0., 0.]))
    place = placement_goal(kin, goals['transfer'], goals['place'], held, lambda: False)
    x, y, z = kin.point(place, [0.] * 3) * 1000
    assert [x, y] == pytest.approx([520., 100.], abs=.06)
    assert 155. < z < 170.
    held['scene_attachment'] = None
    with pytest.raises(RuntimeError, match='attachment'):
        placement_goal(kin, goals['transfer'], goals['place'], held, lambda: False)


def test_pick_place_allows_lateral_compliance_with_both_pads_loaded(rubik):
    def settle():
        if len(rubik.moves) == 2:
            set_jaw_gaps(rubik, 17.56, 22.40)
        if len(rubik.moves) == 3:
            set_jaw_gaps(rubik, 20., 20.)

    rubik._plan_client.finish_hook = settle
    assert rubik.start_pick_place()[0]
    rubik._pick_place.join(4.)
    assert rubik._pick_place.status['state'] == 'completed'
    assert len(rubik.moves) == len(rubik._plan_client.requests) == 8


@pytest.mark.parametrize('gaps', [(21.5, 20.), (24., 16.)])
def test_pick_place_replans_short_lift_from_new_grip_without_regripping(rubik, gaps):
    from arm_gazebo.linkage import half_gap

    def shift():
        if len(rubik._plan_client.requests) == 3:
            set_jaw_gaps(rubik, *gaps)

    rubik._plan_client.finish_hook = shift
    assert rubik.start_pick_place()[0]
    rubik._pick_place.join(4.)
    assert rubik._pick_place.status['state'] == 'completed'
    assert len(rubik._plan_client.requests) == 9 and len(rubik.moves) == 8
    retry = rubik._plan_client.requests[3].request.start_state.joint_state
    q = dict(zip(retry.name, retry.position))
    assert [1000 * half_gap(q[name]) for name in GRIPPER_JOINTS] == pytest.approx(gaps)
    assert sum(kind == 'web_request' and data['endpoint'] == '/api/grip_force'
               for kind, data in rubik.events) == 1


def test_pick_place_rejects_repeated_grip_changes(rubik):
    def unstable():
        if len(rubik.moves) == 2:
            set_jaw_gaps(rubik, 22. if len(rubik._plan_client.requests) % 2 else 20., 20.)

    rubik._plan_client.finish_hook = unstable
    assert rubik.start_pick_place()[0]
    rubik._pick_place.join(4.)
    assert 'Grip shifted' in rubik._pick_place.status['message']
    assert len(rubik._plan_client.requests) == 5
    assert len(rubik.moves) == 2 and rubik.stops == ['stop']


@pytest.mark.parametrize('fault', ['contact', 'joint2', 'force'])
def test_pick_place_never_retries_lost_contact_or_arm_motion(rubik, fault):
    def release():
        if len(rubik.moves) == 2:
            set_jaw_gaps(rubik, 23., 20.)
            if fault == 'contact':
                rubik.cube.update(grip_ready=False, pad_contact=[True, False])
            elif fault == 'force':
                rubik.cube.update(grip_ready=False, target_force_n=None)
            else:
                rubik.store.update_joints(JointState(name=['joint2'], position=[0.]))

    rubik._plan_client.finish_hook = release
    assert rubik.start_pick_place()[0]
    rubik._pick_place.join(4.)
    assert len(rubik._plan_client.requests) == 3
    assert len(rubik.moves) == 2 and rubik.stops == ['stop']
    assert fault in rubik._pick_place.status['message']


def test_manual_plan_still_checks_each_jaw(rubik):
    set_jaw_gaps(rubik, 20., 20.)
    result = rubik.plan(dict.fromkeys(rubik.joint_limits, 0.))
    assert result[0]
    set_jaw_gaps(rubik, 19.8, 20.2)
    ok, detail = rubik.execute(result[2])
    assert not ok and 'gripper_left_joint moved' in detail and not rubik.moves


def test_pick_place_reserves_motion_and_stop_prevents_late_plan_execution(rubik):
    planning, resume = threading.Event(), threading.Event()

    def pause():
        planning.set()
        resume.wait(3.)

    rubik._plan_client.finish_hook = pause
    assert rubik.start_pick_place()[0]
    assert planning.wait(2.)
    try:
        assert not rubik.start_pick_place()[0]
        assert not rubik.jog({'joint1': 1.})[0]
        assert not rubik.tcp_jog({})[0]
        assert not rubik.move_gripper(50.)[0]
        assert not rubik.grip_force(4.)[0]
        assert not rubik.reset_episode('center')[0]
        assert rubik.stop()[0]
    finally:
        resume.set()
    rubik._pick_place.join(2.)
    assert rubik._pick_place.status['state'] == 'stopped'
    assert not rubik.moves and rubik.stops == ['stop']
    assert not rubik._pick_place_blocked()


def test_pick_place_stops_on_slip_before_platform_travel(rubik):
    def slip():
        if len(rubik.moves) == 4:
            rubik.cube.update(holding=False)

    rubik._plan_client.finish_hook = slip
    assert rubik.start_pick_place()[0]
    rubik._pick_place.join(3.)
    assert rubik._pick_place.status['state'] == 'failed'
    assert len(rubik.moves) == 4 and rubik.stops == ['stop']
    assert not rubik._plan_record


def test_pick_place_cancels_active_transfer_on_lost_feedback(rubik):
    execute = rubik._execute_client.send_goal_async
    cancelled = threading.Event()

    def interrupt(goal):
        if len(rubik.moves) != 4:
            return execute(goal)
        rubik.cube['ready'] = False
        return future(SimpleNamespace(accepted=True, get_result_async=Future,
                                      cancel_goal_async=cancelled.set))

    rubik._execute_client.send_goal_async = interrupt
    assert rubik.start_pick_place()[0]
    rubik._pick_place.join(3.)
    assert cancelled.is_set() and rubik.stops == ['stop']
    assert rubik._pick_place.status['state'] == 'failed'
    assert not rubik._execution_pending


def test_pick_place_requires_simulated_rubik_scene_and_clear_pads(rubik):
    rubik.simulation = False
    assert not rubik.start_pick_place()[0]
    rubik.simulation = True
    rubik.cube['pad_contact'][1] = True
    assert not rubik.start_pick_place()[0]
    rubik.cube = {'ready': False}
    assert not rubik.start_pick_place()[0]
    assert not rubik.events


def test_pick_place_does_not_lift_without_grip_confirmation(rubik):
    rubik.grip_force = lambda _: (False, 'Only one pad made contact.')
    assert rubik.start_pick_place()[0]
    rubik._pick_place.join(3.)
    assert len(rubik.moves) == 2 and rubik.stops == ['stop']
    assert 'Only one pad' in rubik._pick_place.status['message']


def test_pick_place_checks_actual_cube_before_opening(rubik):
    from arm_web.pick_place import ready_to_release
    for xyz, allowed in [([493., 101., 124.], True), ([520., 135., 124.], False),
                         ([520., 100., 156.], False), ([520., 100., 20.], False)]:
        assert ready_to_release({**rubik.cube, 'cube_center_mm': xyz}) is allowed
