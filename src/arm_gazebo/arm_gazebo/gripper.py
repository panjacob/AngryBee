"""Drive Gazebo's jaws with bounded effort in opening and force modes."""

import math

from control_msgs.action import FollowJointTrajectory, GripperCommand
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.task import Future
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from arm_gazebo.linkage import half_gap, lever

JOINTS = ('gripper_left_joint', 'gripper_right_joint')
MIN_POSITION, MAX_POSITION = .008, .032
MAX_FORCE = 15.0
CONTROL_PERIOD = .01
# Leave room for the next command and a delayed joint-state sample before the
# URDF limits (8–32 mm and 25 mm/s) cut the motor effort abruptly.
END_CLEARANCE = .0007
SOFT_SPEED = .016
SLOWDOWN_TIME = .08
SPEED_TAPER = .008
POSITION_SPEED = .010
POSITION_DEADBAND = .00035
POSITION_EFFORT_BLEND = .2
GRIP_FORCE_RISE = 40.0  # N/s
CONTACT_SETTLE = .05
SEEK_FORCE = .65
SEEK_SPEED = .009
SEEK_SPEED_GAIN = 6.0
SINGLE_PAD_FORCE = .25
FORCE_CONTACT_GRACE = .08
FORCE_ACQUIRE_TIMEOUT = 7.0
CUBE_CENTER_GAIN = 400.0  # N/m of lateral drift between the jaws
CUBE_CENTER_MAX_FRACTION = .25
# DART's mimic joint keeps the pad parallel but does not transfer its reaction
# torque to the driven hinge. The loaded face is ~32 mm past the jaw pin.
CUBE_CONTACT_OFFSET = .032
HINGE_TORQUE_LIMIT = .75


def position_target(position):
    return max(MIN_POSITION + END_CLEARANCE, min(MAX_POSITION - END_CLEARANCE, position))


def effort_headroom(effort, position, velocity):
    closing = effort < 0.
    distance = position - MIN_POSITION if closing else MAX_POSITION - position
    if distance <= END_CLEARANCE:
        return 0.
    speed = -velocity if closing else velocity
    allowed = min(SOFT_SPEED, (distance - END_CLEARANCE) / SLOWDOWN_TIME)
    return max(0., allowed - speed)


def jaw_effort(position, velocity, target, force, contact, measured, minimum=MIN_POSITION,
               previous=0.):
    if not all(math.isfinite(value) for value in (position, velocity, target)):
        return 0.0
    if force is not None and not 0 < force <= MAX_FORCE:
        return 0.0
    if force is None:
        error = position_target(target) - position
        # Ignore small positional fluctuations while applying velocity damping.
        position_error = math.copysign(max(0., abs(error) - POSITION_DEADBAND), error)
        effort = 200 * position_error - 1.8 * velocity
    elif not contact:
        # Adjust the previous effort to track a slow closing speed. The jaw
        # may need positive (braking) effort when gravity aids closing.
        limit = min(force, SEEK_FORCE)
        distance = max(0., position - max(minimum, MIN_POSITION + END_CLEARANCE))
        speed = min(SEEK_SPEED, distance / SLOWDOWN_TIME)
        if abs(previous) > limit:
            previous = 0.
        effort = max(-limit, min(limit, previous - SEEK_SPEED_GAIN * (speed + velocity)))
        if effort < 0. and distance == 0.:
            return 0.
        return effort if effort_headroom(effort, position, velocity) > 0. else 0.
    else:
        # Use contact feedback when the engine provides a wrench.
        correction = .35 * (force - measured) if measured is not None and math.isfinite(measured) else 0.0
        effort = max(-force, min(0.0, -force - correction - 2.2 * velocity))
    scale = min(1., effort_headroom(effort, position, velocity) / SPEED_TAPER)
    if force is not None:
        scale = min(scale, max(0., (position - minimum) / .0005))
    return max(-MAX_FORCE, min(MAX_FORCE, effort)) * scale


class Gripper:
    hinged = False

    def __init__(self, node, hold_force, *, object_name='banana', hinged=False):
        self.hinged = hinged
        self._drive_lever = 0.
        self.node = node
        self.positions = None
        self.velocities = (0., 0.)
        self._stamp = -math.inf
        self.targets = (.026, .026)
        self.force = None
        self.hold_force = hold_force
        self.object_name = object_name
        self._force_minimums = (MIN_POSITION, MIN_POSITION)
        self._closing = False
        self.efforts = (0., 0.)
        self.contact = [(False, None), (False, None)]
        self._goal = None
        self._wait = None
        self._force_goal = None
        self._force_wait = None
        self._last_two_pad_contact = -math.inf
        self._reserved = False
        self._generation = 0
        self._reserved_generation = 0
        self._publisher = node.create_publisher(
            Float64MultiArray, '/gazebo_gripper_controller/commands', 1)
        node.create_subscription(JointState, 'joint_states', self._state, 10)
        self._position_server = ActionServer(
            node, FollowJointTrajectory, '/gazebo_gripper_controller/follow_joint_trajectory',
            execute_callback=self._move, goal_callback=self._accept_move,
            cancel_callback=lambda _: CancelResponse.ACCEPT)
        if hold_force is not None:
            self._force_server = ActionServer(
                node, GripperCommand, '~/grip_force',
                execute_callback=self._set_force, goal_callback=self._accept_force,
                cancel_callback=lambda _: CancelResponse.ACCEPT)
        node.create_timer(CONTROL_PERIOD, self._tick)

    def _now(self):
        return self.node.get_clock().now().nanoseconds / 1e9

    def _state(self, msg):
        positions = dict(zip(msg.name, msg.position))
        velocities = dict(zip(msg.name, msg.velocity))
        if not all(math.isfinite(values.get(name, math.nan))
                   for values in (positions, velocities) for name in JOINTS):
            self._stamp = -math.inf
            return
        self.positions = tuple(positions[name] for name in JOINTS)
        self.velocities = tuple(velocities[name] for name in JOINTS)
        if self.hinged:
            levers = tuple(map(lever, self.positions))
            self._drive_lever = levers[0]
            self.positions = tuple(map(half_gap, self.positions))
            self.velocities = tuple(v * r for v, r in zip(self.velocities, levers))
        self._stamp = self._now()

    def _accept(self, valid):
        if (not valid or self.positions is None or self._reserved
                or getattr(self.node, 'resetting_cube', False)
                or not 0 <= self._now() - self._stamp < .3):
            return GoalResponse.REJECT
        self._reserved = True
        self._reserved_generation = self._generation
        return GoalResponse.ACCEPT

    def _distances(self, point):
        return tuple(map(half_gap, point.positions)) if self.hinged else point.positions

    def _accept_move(self, goal):
        trajectory = goal.trajectory
        return self._accept(
            list(trajectory.joint_names) == list(JOINTS) and len(trajectory.points) == 1
            and len(trajectory.points[0].positions) == 2
            and (not self.hinged or math.isclose(*trajectory.points[0].positions, abs_tol=1e-9))
            and all(math.isfinite(q) and (not self.hinged or math.radians(-28) <= q <= math.radians(20))
                    for q in trajectory.points[0].positions)
            and all(MIN_POSITION - 1e-10 <= value <= MAX_POSITION + 1e-10
                    for value in self._distances(trajectory.points[0])))

    def _accept_force(self, goal):
        return self._accept(0 < goal.command.max_effort <= MAX_FORCE)

    async def _set_force(self, goal):
        try:
            if self._reserved_generation != self._generation or goal.is_cancel_requested:
                if goal.is_cancel_requested:
                    goal.canceled()
                else:
                    goal.abort()
                return GripperCommand.Result()
            self.force = goal.request.command.max_effort
            self._hold_force_limit = 0.
            self._hold_center = None
            self._force_minimums = (MIN_POSITION, MIN_POSITION)
            self._last_two_pad_contact = -math.inf
            self._force_deadline = self._now() + FORCE_ACQUIRE_TIMEOUT
            self._force_goal = goal
            self._force_wait = Future()
            load = await self._force_wait
            result = GripperCommand.Result(position=sum(self.positions))
            if goal.is_cancel_requested:
                goal.canceled()
            elif load is None or self._reserved_generation != self._generation:
                goal.abort()
            else:
                result.reached_goal = True
                result.effort = load
                goal.succeed()
            return result
        finally:
            self._force_goal = self._force_wait = None
            self._reserved = False

    def confirm_grip(self, load):
        if self._force_wait is not None and not self._force_wait.done():
            self._force_wait.set_result(load)

    async def _move(self, goal):
        result = FollowJointTrajectory.Result()
        try:
            if self._reserved_generation != self._generation or goal.is_cancel_requested:
                if goal.is_cancel_requested:
                    goal.canceled()
                else:
                    goal.abort()
                result.error_code = result.INVALID_GOAL
                return result
            self._goal = goal
            self.force = None
            self._publish_efforts((0., 0.))
            self._start = self._now()
            self._from = self.positions
            self._to = tuple(map(position_target, self._distances(goal.request.trajectory.points[0])))
            self._closing = (self.hold_force is not None
                             and sum(self._from) - sum(self._to) > POSITION_DEADBAND)
            self._contact_since = None
            t = goal.request.trajectory.points[0].time_from_start
            travel = max(abs(a-b) for a, b in zip(self._from, self._to))
            self._duration = max(.25, min(5., t.sec + t.nanosec / 1e9), travel / POSITION_SPEED)
            self._settled_since = None
            self._wait = Future()
            outcome = await self._wait
            if outcome in ('reached', 'gripped'):
                goal.succeed()
                if outcome == 'gripped':
                    result.error_string = (
                        f'{self.object_name.capitalize()} contacted at {1000 * sum(self.positions):.1f} mm. '
                        f'Holding with a {self.hold_force:g} N limit per jaw.')
            elif goal.is_cancel_requested:
                goal.canceled()
            else:
                goal.abort()
                result.error_code = result.GOAL_TOLERANCE_VIOLATED
                result.error_string = outcome
            return result
        finally:
            self._wait = self._goal = None
            self._reserved = False
            self._closing = False

    def stop(self):
        self._generation += 1
        self.force = None
        self._last_two_pad_contact = -math.inf
        self._closing = False
        if self.positions is not None:
            self.targets = self.positions
        if self._wait is not None and not self._wait.done():
            self._wait.set_result('Gripper stopped.')
        self.confirm_grip(None)
        self._publish_efforts((0., 0.))

    def _cube_loaded(self):
        return (self.hinged and getattr(self, 'object_name', None) == 'cube'
                and self.force is not None and all(touching for touching, _ in self.contact))

    def _publish_efforts(self, efforts):
        if self.hinged:
            # Only the left hinge takes torque. Both pads share the requested
            # force for load estimation when the contact sensor has no wrench.
            self.efforts = (efforts[0],) * 2
            offset = CUBE_CONTACT_OFFSET if self._cube_loaded() else 0.
            torque = efforts[0] * (self._drive_lever + offset)
            commands = [max(-HINGE_TORQUE_LIMIT, min(HINGE_TORQUE_LIMIT, torque))]
        else:
            self.efforts = tuple(efforts)
            commands = list(self.efforts)
        self._publisher.publish(Float64MultiArray(data=commands))

    def _hold_on_contact(self, now, bilateral):
        if (not self._closing or not bilateral
                or any(position <= minimum for position, minimum in zip(self.positions, self._to))):
            self._contact_since = None
            return False
        if self._contact_since is None:
            self._contact_since = now
            return False
        if now - self._contact_since < CONTACT_SETTLE:
            return False
        self.force = self.hold_force
        self._hold_force_limit = 0.
        self._hold_center = None
        self._last_two_pad_contact = -math.inf
        self._force_minimums = self._to
        self._wait.set_result('gripped')
        return True

    def _tick(self):
        now = self._now()
        if self.positions is None or not 0 <= now - self._stamp < .3:
            if self.force is not None or self._goal is not None:
                self.stop()
            else:
                self._publish_efforts((0., 0.))
            return
        contacts = [touching for touching, _ in self.contact]
        bilateral = all(contacts)
        if self._force_goal is not None and (
                self._force_goal.is_cancel_requested
                or (not self._force_wait.done() and now >= self._force_deadline)):
            self.stop()
            return
        if self._wait is not None and not self._wait.done():
            elapsed = now - self._start
            if self._goal.is_cancel_requested or elapsed < 0:
                self.stop()
                return
            ratio = min(1., elapsed / self._duration)
            self.targets = tuple(a + ratio * (b - a) for a, b in zip(self._from, self._to))
            settled = (ratio == 1.
                       and all(abs(a-b) < .001 for a, b in zip(self.positions, self._to))
                       and all(abs(velocity) < .003 for velocity in self.velocities))
            if not self._hold_on_contact(now, bilateral):
                if not settled:
                    self._settled_since = None
                elif self._settled_since is None:
                    self._settled_since = now
                elif now - self._settled_since >= .05:
                    self._wait.set_result('reached')
            if not self._wait.done() and elapsed > self._duration + 2.:
                self.targets = self.positions
                self._wait.set_result(
                    f'Only one pad touched the {self.object_name}. Centre it between the jaws.'
                    if self._closing and any(contacts)
                    else f'Jaw motion blocked or timed out without two-pad {self.object_name} contact.')
        minimums = self._force_minimums if self.force is not None else (MIN_POSITION, MIN_POSITION)
        feedback = self.contact
        if self.hinged:
            # One drive for both pads. Use the higher measured load to limit
            # its torque, but require both contacts above to establish a grip.
            load = max((v for touching, v in self.contact
                        if touching and v is not None and math.isfinite(v)), default=None)
            feedback = [(any(contacts), load)]
        forces = (self.force,) * len(feedback)
        gripping = False
        if self.force is not None:
            if bilateral:
                self._last_two_pad_contact = now
            gripping = 0 <= now - self._last_two_pad_contact < FORCE_CONTACT_GRACE
            if gripping:
                # Ramp from first contact. A speed cutout still takes effect immediately,
                # but it must not restart force acquisition on an established grasp.
                self._hold_force_limit = min(self.force, self._hold_force_limit
                                             + GRIP_FORCE_RISE * CONTROL_PERIOD)
            else:
                self._hold_force_limit = 0.
                self._hold_center = None
                forces = tuple(min(self.force, SEEK_FORCE) if touching else self.force
                               for touching, _ in feedback)
        efforts = [jaw_effort(p, v, t, force, gripping or touching, measured, minimum, previous)
                   for p, v, t, (touching, measured), minimum, force, previous in zip(
                       self.positions, self.velocities, self.targets, feedback, minimums,
                       forces, self.efforts)]
        if self.force is None:
            filtered = [previous + POSITION_EFFORT_BLEND * (effort - previous)
                        for effort, previous in zip(efforts, self.efforts)]
            # A previous command must not survive the filter into a travel or speed stop.
            efforts = [effort if effort_headroom(effort, position, velocity) else 0.
                       for effort, position, velocity in zip(
                           filtered, self.positions, self.velocities)]
            if self._closing and any(contacts):
                efforts = [max(-(SINGLE_PAD_FORCE if touching else SEEK_FORCE), effort)
                           for effort, (touching, _) in zip(efforts, feedback)]
        elif gripping:
            efforts = [max(effort, -self._hold_force_limit) for effort in efforts]
            if not self.hinged and self.object_name == 'cube':
                # Equal closing forces regulate the gap but let both jaws drift together.
                # Reduce the push on the side that moved inwards to restore the centre.
                center = (self.positions[0] - self.positions[1]) / 2
                if self._hold_center is None:
                    self._hold_center = center
                drift = center - self._hold_center
                jaw = 0 if drift < 0 else 1
                reduction = min(CUBE_CENTER_GAIN * abs(drift),
                                CUBE_CENTER_MAX_FRACTION * self._hold_force_limit)
                efforts[jaw] = min(0., efforts[jaw] + reduction)
        else:
            efforts = [max(effort, min(previous, 0.) - GRIP_FORCE_RISE * CONTROL_PERIOD)
                       for effort, previous in zip(efforts, self.efforts)]
        self._publish_efforts(efforts)
