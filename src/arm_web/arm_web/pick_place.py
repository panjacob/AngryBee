"""One physical Rubik transfer for the four-axis Lapa arm in Gazebo."""

import math
import secrets
import threading
import time

import numpy as np

from arm_web.tcp_planning import quaternion_matrix


OPEN_MM = 62.
# The pad tips extend past tool0. At pickup pitch they reach ~28 mm below it.
PICK_OFFSET_MM = 14.
RELEASE_CLEARANCE_MM = 8.
MIN_CORNER_CLEARANCE_MM = 4.
BUSY = 'Pick & Place is running. Use STOP before sending another command.'
MAX_GRASP_PLANS = 3


class GraspShift(RuntimeError):
    """A loaded gripper changed geometry before the arm trajectory was sent."""


def check_loaded_jaws(current, planned, cube):
    """Check the gap and the lateral motion of a force-controlled Lapa grip."""
    from arm_gazebo.linkage import half_gap

    if not cube or not cube.get('ready') or not cube.get('target_force_n'):
        raise ValueError('Lost grip force or jaw feedback.')
    if cube.get('pad_contact') != [True, True]:
        raise ValueError('Lost two-pad contact before moving the arm.')
    if len(planned) != 2 or any(current.get(k) is None or not math.isfinite(current[k])
                                for k in planned):
        raise ValueError('Missing jaw positions.')
    left, right = [1000 * half_gap(current[k]) for k in planned]
    edge = cube['cube_edge_mm']
    if not edge - 2. <= left + right <= math.sqrt(2.) * edge + 2.:
        raise ValueError('Jaw opening is inconsistent with a held cube.')
    old_left, old_right = [1000 * half_gap(q) for q in planned.values()]
    # Opposite hinge movements can translate both pads together without
    # opening the grip. Bound that shift independently of the gap change.
    dl, dr = left - old_left, right - old_right
    gap, centre = abs(dl + dr), abs(dl - dr) / 2
    if gap > 1. or centre > 3.:
        raise GraspShift(f'Grip shifted during planning (gap {gap:.1f} mm, centre {centre:.1f} mm).')


def start_error(cube):
    if not cube or not cube.get('ready') or not cube.get('cube_center_mm'):
        return 'Waiting for the cube and gripper.'
    if cube['placed']:
        return 'Cube already placed. Reset the episode to run again.'
    if cube['holding'] or cube['scene_attached'] or any(cube['pad_contact']):
        return 'Release the cube and move the jaws clear before starting.'
    if abs(cube['cube_edge_mm'] - 40.) > .1:
        return 'Pick & Place requires the 40 mm Rubik cube.'
    if not cube.get('target_mm') or abs(cube['cube_center_mm'][2] - cube['table_top_mm'] - 20.) > 2.:
        return 'Wait for the cube to rest on the table or reset the episode.'
    return ''


def cube_bottom_mm(centre, rotation, edge):
    """Project the oriented box onto world Z, including its lowest corner."""
    return float(centre[2] - .5 * edge * np.abs(rotation[2]).sum())


def placement_goal(kin, current, nominal, cube, cancelled):
    """Keep both the measured cube and the MoveIt attachment clear of the platform."""
    attachment = cube.get('scene_attachment')
    if not attachment:
        raise RuntimeError('Missing MoveIt attachment pose.')
    # tool0 and gripper_tcp coincide on Lapa. Express the measured cube in
    # that frame too, then account for the changing tool pitch on descent.
    origin, rotation = kin.pose(current, np.zeros(3), np.eye(3))
    poses = [
        (rotation.T @ (np.array(cube['cube_center_mm']) - 1000 * origin),
         rotation.T @ quaternion_matrix(*cube['cube_orientation_xyzw'])),
        (np.array(attachment['position_mm']), quaternion_matrix(*attachment['orientation_xyzw'])),
    ]
    goal = nominal
    for _ in range(4):
        point, rotation = kin.pose(goal, np.zeros(3), np.eye(3))
        bottom = min(cube_bottom_mm(1000 * point + rotation @ offset, rotation @ axes,
                                    cube['cube_edge_mm']) for offset, axes in poses)
        clearance = bottom - cube['platform_top_mm']
        if clearance >= MIN_CORNER_CLEARANCE_MM:
            return goal
        # Raising the TCP also changes pitch, so verify the new pose by FK.
        point[2] += (MIN_CORNER_CLEARANCE_MM + 1. - clearance) / 1000
        if point[2] >= origin[2]:
            break
        solutions = kin.solve(point, [0.] * 3, goal, fixed_joints={'joint5': 0.},
                              max_solutions=1, cancelled=cancelled)
        if not solutions or solutions[0]['joint2'] * goal['joint2'] <= 0:
            break
        goal = solutions[0]
    raise RuntimeError('No placement pose clears the platform with this grip.')


def ready_to_release(cube):
    """Keep the centre at least 10 mm inside each edge, allowing some pad slip."""
    x, y, _ = cube['cube_center_mm']
    px, py, _ = cube['placement_target_mm']
    width, depth = cube['platform_size_mm']
    bottom = cube_bottom_mm(cube['cube_center_mm'], quaternion_matrix(*cube['cube_orientation_xyzw']),
                            cube['cube_edge_mm'])
    return (abs(x - px) < width / 2 - 10. and abs(y - py) < depth / 2 - 10.
            and -1.5 <= bottom - cube['platform_top_mm'] <= 16.)


def waypoints(kin, current, cube, cancelled):
    """Solve tool0 poses before moving. Keep the closing axis horizontal."""
    x, y, z = cube['cube_center_mm']
    px, py, pz = cube['placement_target_mm']
    clearance = max(cube['target_mm'][2], pz + 80.)
    targets = {
        'approach': cube['target_mm'],
        'pick': [x, y, z + PICK_OFFSET_MM],
        'lift': [x, y, z + PICK_OFFSET_MM + 40.],
        'raise': [x, y, clearance],
        'transfer': [px, py, clearance],
        'place': [px, py, pz + PICK_OFFSET_MM + RELEASE_CLEARANCE_MM],
    }
    goals = {}
    for name, point in targets.items():
        solutions = kin.solve([value / 1000 for value in point], [0.] * 3, current,
                              fixed_joints={'joint5': 0.}, max_solutions=2, cancelled=cancelled)
        if not solutions or (goals and solutions[0]['joint2'] * current['joint2'] <= 0):
            raise ValueError(f'No continuous Lapa solution for {name}.')
        current = goals[name] = solutions[0]
    return goals


class PickPlace(threading.Thread):
    """Own motion commands until the sequence finishes, including STOP cleanup."""

    def __init__(self, node):
        super().__init__(name='pick-place', daemon=True)
        self.node = node
        self.cancelled = threading.Event()
        self.status = {'state': 'running', 'message': 'Checking reach…'}
        self.grasp_phase = None
        self.keep_level = False

    @property
    def active(self):
        return self.status['state'] == 'running'

    def _stage(self, message):
        self._feedback()
        self.status = {'state': 'running', 'message': message}

    def _feedback(self):
        if self.cancelled.is_set():
            raise RuntimeError('Stopped.')
        cube = self.node._banana_state()
        if not cube or not cube.get('ready') or not cube.get('cube_center_mm'):
            raise RuntimeError('Lost cube, scene or gripper feedback.')
        if self.grasp_phase == 'carry' and (not cube['holding'] or not cube['scene_attached']):
            raise RuntimeError('Lost the cube during transfer.')
        return cube

    def _wait(self, condition, failure):
        deadline = time.monotonic() + 4.
        while time.monotonic() < deadline:
            cube = self._feedback()
            if condition(cube):
                return cube
            self.cancelled.wait(.04)
        raise RuntimeError(failure)

    def wait_motion(self, future, timeout):
        """Check feedback even while MoveIt is executing a long arm motion."""
        deadline = time.monotonic() + timeout
        while not future.done():
            self._feedback()
            if time.monotonic() >= deadline:
                return None
            self.cancelled.wait(.05)
        return future.result()

    def _joints(self):
        state = self.node.store.snapshot()
        if state['joints_age'] is None or state['joints_age'] > .5:
            raise RuntimeError('Waiting for fresh joints.')
        return {name: state['joints'][name]['position_rad'] for name in self.node.joint_limits}

    def _move(self, message, goal):
        self._stage(message)
        if all(abs(goal[k] - v) < .001 for k, v in self._joints().items()):
            return
        target = {k: math.degrees(v) for k, v in goal.items()}
        for attempt in range(MAX_GRASP_PLANS):
            if attempt:
                self._stage(f'{message} Replanning arm motion ({attempt + 1}/{MAX_GRASP_PLANS})…')
            result = self.node.plan(target)
            if not result[0]:
                raise RuntimeError(result[1])
            self._feedback()
            try:
                ok, detail = self.node.execute(result[2])
            except GraspShift:
                # Only a pre-dispatch rejection is safe to retry. Never
                # replay a trajectory that may already have started.
                if attempt + 1 == MAX_GRASP_PLANS:
                    raise
                self.cancelled.wait(.1)
                continue
            if not ok:
                raise RuntimeError(detail)
            break
        self._wait(lambda _: all(abs(goal[k] - v) < .006 for k, v in self._joints().items()),
                   'Arm did not reach the planned pose.')

    def _jaws(self, message, *, force=None):
        self._stage(message)
        # Preserve the same command pairs as manual demonstrations for episode replay.
        opening = force is None
        command = self.node.move_gripper if opening else self.node.grip_force
        value = OPEN_MM if opening else force
        request = {'request_id': secrets.token_hex(8),
                   'endpoint': '/api/gripper' if opening else '/api/grip_force'}
        self.node.recorder.action('web_request', {
            **request, 'body': {'opening_mm' if opening else 'force_n': value}})
        ok, detail = command(value)
        self.node.recorder.action('web_response', {**request, 'ok': ok, 'message': detail})
        if not ok:
            raise RuntimeError(detail)

    def _cycle(self):
        start = self._joints()
        cube = self._feedback()
        goals = waypoints(self.node._point_kinematics, start, cube, self.cancelled.is_set)
        self._jaws('Opening jaws…')
        self._move('Moving above the cube…', goals['approach'])
        if math.dist(cube['cube_center_mm'], self._feedback()['cube_center_mm']) > 3.:
            raise RuntimeError('Cube moved during approach. Start again.')
        self.keep_level = True
        self._move('Lowering to the cube…', goals['pick'])
        self._jaws('Gripping the cube…', force=cube['hold_force_n'])
        self._wait(lambda c: c['grip_ready'], 'Both pads must hold the cube before lifting.')
        self.grasp_phase = 'lift'
        self._move('Checking grip with a short lift…', goals['lift'])
        # The cube can settle deeper into the angled pads. Require at least
        # half the 40 mm test lift as well as both attachment signals.
        self._wait(lambda c: c['holding'] and c['scene_attached']
                   and c['cube_center_mm'][2] >= cube['cube_center_mm'][2] + 20.,
                   'Lift failed. Check the grip and MoveIt attachment.')
        self.grasp_phase = 'carry'
        self._move('Raising the cube…', goals['raise'])
        self._move('Moving over the platform…', goals['transfer'])
        self._stage('Checking cube clearance…')
        # Cube telemetry is slower than joint feedback. Discard the last
        # in-flight sample before reconstructing the cube pose at rest.
        stamp = self._feedback()['sim_time_s']
        held = self._wait(lambda c: c['sim_time_s'] > stamp, 'Waiting for a fresh cube pose.')
        place = placement_goal(self.node._point_kinematics, self._joints(), goals['place'],
                               held, self.cancelled.is_set)
        self._move('Lowering onto the platform…', place)
        self._wait(ready_to_release, 'Cube is outside the release area.')
        self.grasp_phase = None
        self._jaws('Releasing the cube…')
        self._stage('Checking placement…')
        self._wait(lambda c: c['placed'] and not c['scene_attached'],
                   'Cube did not settle on the platform.')
        self._move('Clearing the platform…', goals['transfer'])
        self.keep_level = False
        self._move('Returning to the starting pose…', start)
        if not self._feedback()['placed']:
            raise RuntimeError('Cube moved off the platform.')

    def run(self):
        try:
            self._cycle()
            result = {'state': 'completed', 'message': 'Cube placed. Arm back at the start.'}
        except Exception as exc:
            if self.cancelled.is_set():
                result = {'state': 'stopped', 'message': 'Pick & Place stopped.'}
            else:
                result = {'state': 'failed', 'message': f"{self.status['message']} {exc}"}
                self.node.get_logger().error(result['message'])
                try:
                    stopped, detail = self.node.stop()
                    if not stopped:
                        result['message'] += f' STOP failed. {detail}'
                except Exception as stop_error:
                    result['message'] += f' STOP failed. {stop_error}'
        self.status = result
