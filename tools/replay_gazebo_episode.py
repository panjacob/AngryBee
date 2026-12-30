#!/usr/bin/env python3
"""Replay a recorded Rubik demonstration through the Gazebo motion bridge."""

import argparse
from bisect import bisect_left
from contextlib import suppress
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request


JOINTS = tuple(f'joint{i}' for i in range(1, 6))
LAPA_JOINTS = ('joint1', 'joint2', 'joint3', 'joint5')
GAZEBO_JOINT_ACTION = '/gazebo_arm_controller/follow_joint_trajectory'
ARM_ACTION = '/arm_controller/fjt'
GRIP, OPEN = '/api/grip_force', '/api/gripper'
SAMPLE_NS = 100_000_000
START_TOLERANCE_RAD = .02
CUBE_TOLERANCE_MM = 5.


@dataclass(frozen=True)
class Sample:
    recording_time: float
    simulation_ns: int
    joints: tuple
    opening_mm: float
    reference_joints: tuple | None = None


@dataclass(frozen=True)
class GripperEvent:
    start: float
    finish: float
    endpoint: str
    body: dict
    holds: bool


def arm_joints(config):
    return LAPA_JOINTS if config.get('robot_name') == 'lapa' else JOINTS


def read_samples(path, names=JOINTS):
    if names == LAPA_JOINTS:
        # Export also runs in a standalone training environment without ROS.
        try:
            from arm_gazebo.linkage import half_gap
        except ModuleNotFoundError:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/arm_gazebo'))
            from arm_gazebo.linkage import half_gap

    samples = []
    with path.open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if row['frame_index'] != index:
                raise ValueError('The recording has a missing or misordered observation.')
            joint_state = row['joints']
            positions = dict(zip(joint_state['names'], joint_state['positions_rad']))
            joints = tuple(positions[name] for name in names)
            fingers = (positions['gripper_left_joint'], positions['gripper_right_joint'])
            opening = 1000 * sum(map(half_gap, fingers) if names == LAPA_JOINTS else fingers)
            stamp = joint_state['source_stamp']
            sim_ns = stamp['sec'] * 10**9 + stamp['nanosec']
            received = row['time_s']
            if not all(map(math.isfinite, (*joints, opening, received))):
                raise ValueError('The recording contains non-finite joint data or time.')
            if samples and (sim_ns < samples[-1].simulation_ns
                            or received <= samples[-1].recording_time):
                raise ValueError('The recording clock went backwards.')
            reference = row.get('controller_reference')
            reference_joints = None
            if reference is not None:
                target = dict(zip(reference['names'], reference['positions_rad']))
                reference_joints = tuple(target[name] for name in names)
                if not all(map(math.isfinite, reference_joints)):
                    raise ValueError(f'Invalid controller reference at observation {index}.')
            samples.append(Sample(received, sim_ns, joints, opening, reference_joints))
    if len(samples) < 2:
        raise ValueError('The episode has too few joint samples.')
    return samples


def gripper_events(path):
    with path.open() as stream:
        actions = [json.loads(line) for line in stream]
    responses = {row['request_id']: row for row in actions
                 if row['kind'] == 'web_response'}
    events = []
    for row in actions:
        endpoint = row.get('endpoint')
        if row['kind'] != 'web_request' or endpoint not in (GRIP, OPEN):
            continue
        response = responses.get(row['request_id'])
        if response and response['ok']:
            # Set opening can close onto both pads and transition into force hold.
            holds = endpoint == GRIP or 'Holding with a' in response.get('message', '')
            events.append(GripperEvent(row['time_s'], response['time_s'], endpoint, row['body'], holds))
    if not any(event.holds for event in events) or events[-1].holds:
        raise ValueError('The episode needs a confirmed grasp and a final release.')
    return events


def trajectory(samples):
    start = samples[0].simulation_ns
    points = [(0, samples[0].joints)]
    for sample in samples[1:-1]:
        elapsed = sample.simulation_ns - start
        if elapsed - points[-1][0] >= SAMPLE_NS:
            points.append((elapsed, sample.joints))
    elapsed = samples[-1].simulation_ns - start
    if elapsed > points[-1][0]:
        points.append((elapsed, samples[-1].joints))
    return points


def make_replay(directory):
    metadata = json.loads((directory / 'metadata.json').read_text())
    config = metadata['configuration']
    if (metadata['status'] != 'complete' or not config['simulation']
            or not (config.get('banana') or {}).get('placement_target_mm')):
        raise ValueError('Choose a complete recording from the Gazebo Rubik scene.')
    samples = read_samples(directory / 'samples.jsonl', arm_joints(config))
    times = [sample.recording_time for sample in samples]
    stages = []
    cursor = 0
    starting_opening = None
    for event in gripper_events(directory / 'actions.jsonl'):
        index = bisect_left(times, event.start) - 1
        if not cursor <= index < len(samples) or event.finish < event.start:
            raise ValueError('Gripper commands overlap or fall outside the joint recording.')
        if event.holds and starting_opening is None:
            starting_opening = samples[index].opening_mm
        stages.append((trajectory(samples[cursor:index+1]), event.endpoint, event.body))
        # Resume at the command boundary so any arm motion during the gripper
        # request is retained. The replay waits for the gripper result first.
        cursor = index
    stages.append((trajectory(samples[cursor:]), None, None))
    return config, starting_opening, stages


class Panel:
    def __init__(self, port):
        self.url = f'http://127.0.0.1:{port}'
        self.opener = build_opener(ProxyHandler({}))

    def request(self, path, body=None):
        request = Request(self.url+path,
                          data=None if body is None else json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'})
        try:
            with self.opener.open(request, timeout=30 if body is not None else 3) as reply:
                data = json.load(reply)
        except HTTPError as exc:
            data = json.load(exc)
            raise RuntimeError(data.get('message', str(exc))) from exc
        if body is not None and not data.get('ok'):
            raise RuntimeError(data.get('message', f'{path} failed'))
        return data

    def check_start(self, recorded_config, start_joints):
        snapshot = self.request('/state')
        config = snapshot['config']
        cube = config.get('banana') or {}
        if not (config['simulation'] and config['scene_ready'] and cube.get('ready')
                and cube.get('placement_target_mm')):
            raise RuntimeError('Wait for a ready Gazebo Rubik scene on the selected panel port.')
        if (snapshot['joints_age'] is None or snapshot['joints_age'] > .5
                or config['jog_active']
                or snapshot['plan']['state'] in ('planning', 'executing')
                or snapshot['recording']['state'] in ('starting', 'recording', 'stopping')):
            raise RuntimeError('Wait for ongoing arm motion or recording to finish.')
        if arm_joints(config) != arm_joints(recorded_config):
            raise RuntimeError('The recording and the live Gazebo arm use different joint layouts.')
        for key in ('target_mm', 'placement_target_mm'):
            actual = cube.get(key)
            expected = recorded_config['banana'].get(key)
            if not actual or not expected or math.dist(actual, expected) > CUBE_TOLERANCE_MM:
                raise RuntimeError('Restart the scene to match the recorded cube and platform positions.')
        joints = tuple(snapshot['joints'][name]['position_rad'] for name in arm_joints(config))
        if any(abs(actual-expected) > START_TOLERANCE_RAD
               for actual, expected in zip(joints, start_joints)):
            raise RuntimeError('Restart the scene to return the arm to the recorded start position.')
        return config


def placement_result(cube):
    if not cube.get('pose_valid'):
        return 'No fresh cube pose from Gazebo.'
    offset = ''
    target, actual = cube.get('placement_target_mm'), cube.get('target_mm')
    if target and actual:
        dx, dy = actual[0]-target[0], actual[1]-target[1]
        offset = f' Cube offset from platform centre: X={dx:+.1f} mm, Y={dy:+.1f} mm.'
    return (f'Gazebo did not confirm placement. Outcome: {cube.get("outcome") or "unknown"}.'
            f'{offset} Pad contacts: {cube.get("pad_contact", "unknown")}.')


def execute(panel, config, opening, stages):
    import rclpy
    from action_msgs.msg import GoalStatus
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionClient
    from rclpy.signals import SignalHandlerOptions
    from trajectory_msgs.msg import JointTrajectoryPoint

    live = panel.check_start(config, stages[0][0][0][1])
    names = arm_joints(live)
    limits = tuple(tuple(map(math.radians, live['joint_limits_deg'][name])) for name in names)
    if any(not low-1e-4 <= q <= high+1e-4
           for points, _, _ in stages for _, joints in points
           for q, (low, high) in zip(joints, limits)):
        raise RuntimeError('The recording contains joint positions outside the Gazebo limits.')
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('replay_gazebo_episode')
    client = ActionClient(node, FollowJointTrajectory, ARM_ACTION)
    gazebo = ActionClient(node, FollowJointTrajectory, GAZEBO_JOINT_ACTION)
    handle = None
    pending = None
    try:
        if not gazebo.wait_for_server(5.) or not client.wait_for_server(5.):
            raise RuntimeError('Gazebo trajectory actions unavailable. Check ROS_DOMAIN_ID.')
        minimum, maximum = live['gripper']['min_mm'], live['gripper']['max_mm']
        if not minimum <= opening <= maximum:
            raise RuntimeError('The recorded starting opening exceeds the Gazebo gripper range.')
        if abs(live['gripper']['opening_mm']-opening) > 2.:
            panel.request(OPEN, {'opening_mm': opening})
        for index, (points, endpoint, body) in enumerate(stages, 1):
            elapsed = points[-1][0] / 1e9
            print(f'Stage {index}/{len(stages)}: {elapsed:.1f} simulated seconds', flush=True)
            if len(points) > 1:
                goal = FollowJointTrajectory.Goal()
                goal.trajectory.joint_names = list(names)
                for ns, joints in points:
                    seconds, nanos = divmod(ns, 10**9)
                    # ROS feedback can round a joint at its limit fractionally out of bounds.
                    positions = [max(low, min(high, q)) for q, (low, high) in zip(joints, limits)]
                    goal.trajectory.points.append(JointTrajectoryPoint(
                        positions=positions, time_from_start=Duration(sec=seconds, nanosec=nanos)))
                pending = client.send_goal_async(goal)
                rclpy.spin_until_future_complete(node, pending, timeout_sec=5.)
                if not pending.done():
                    raise RuntimeError('Gazebo did not acknowledge the trajectory.')
                handle = pending.result()
                pending = None
                if not handle.accepted:
                    raise RuntimeError('Gazebo rejected the trajectory.')
                result = handle.get_result_async()
                rclpy.spin_until_future_complete(node, result, timeout_sec=5*elapsed+15.)
                if not result.done():
                    raise RuntimeError('Timed out waiting for the trajectory to finish.')
                outcome = result.result()
                handle = None
                if (outcome.status != GoalStatus.STATUS_SUCCEEDED
                        or outcome.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL):
                    raise RuntimeError(outcome.result.error_string or 'Gazebo stopped the trajectory.')
            if endpoint:
                print(panel.request(endpoint, body)['message'], flush=True)
        deadline = time.monotonic() + 3.
        cube = {}
        while time.monotonic() < deadline:
            cube = panel.request('/state')['config']['banana'] or {}
            if cube.get('placed'):
                print('Placed on platform.')
                return
            time.sleep(.2)
        raise RuntimeError(placement_result(cube))
    finally:
        try:
            if handle and handle.accepted and rclpy.ok():
                rclpy.spin_until_future_complete(node, handle.cancel_goal_async(), timeout_sec=2.)
            elif pending is not None:
                # The server can receive a goal even if its acknowledgement is delayed.
                with suppress(OSError, RuntimeError):
                    panel.request('/api/stop', {})
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--execute', action='store_true', help='Move the arm in a fresh Rubik scene.')
    parser.add_argument('--web-port', type=int, default=8080)
    args = parser.parse_args()
    try:
        config, opening, stages = make_replay(args.episode)
        if args.execute:
            os.environ.setdefault('ROS_DOMAIN_ID', '42')
            execute(Panel(args.web_port), config, opening, stages)
        else:
            print(f'Initial opening: {opening:.1f} mm')
            for points, endpoint, body in stages:
                print(f'{points[-1][0]/1e9:5.1f} s, {len(points):4} points, {endpoint or "finish"}',
                      body or '')
        return 0
    except (OSError, KeyError, ValueError, RuntimeError, URLError, ImportError) as exc:
        print(f'Replay stopped: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
