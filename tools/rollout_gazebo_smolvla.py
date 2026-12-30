#!/usr/bin/env python3
"""Run a trained SmolVLA or Pi0.5 policy against live Rubik observations in Gazebo."""

import argparse
import base64
from contextlib import contextmanager, redirect_stdout, suppress
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import time

import numpy as np

from export_gazebo_lerobot import CAMERAS
from replay_gazebo_episode import (ARM_ACTION, GAZEBO_JOINT_ACTION, GRIP, JOINTS, LAPA_JOINTS,
                                   OPEN, Panel, arm_joints, placement_result)


TASK = 'Pick up the cube and place it on the platform.'
FPS = 15
CHUNK_STEPS = 8
MAX_SPEED_RAD_S = math.radians(20)
OPENING_MM = 62.
DEFAULT_CHECKPOINT = Path('Recordings/runs/rubik_v2/checkpoints/last/pretrained_model')


def load_policy(checkpoint, device):
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    weights = checkpoint / 'model.safetensors'
    if not weights.is_file():
        raise FileNotFoundError(f'No trained policy weights at {weights}.')
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.type not in ('smolvla', 'pi05'):
        raise ValueError(f'Unsupported Rubik policy type: {config.type}.')
    layouts = {(len(names) + 1,): names for names in (JOINTS, LAPA_JOINTS)}
    if (set(config.image_features) != set(CAMERAS.values())
            or config.robot_state_feature is None or tuple(config.robot_state_feature.shape) not in layouts
            or config.action_feature is None or config.action_feature.shape != config.robot_state_feature.shape):
        raise ValueError('Use a trained Rubik checkpoint with three cameras and matching state/action dimensions.')
    names = layouts[tuple(config.action_feature.shape)]
    config.device = device
    policy_class = get_policy_class(config.type)
    if config.type == 'pi05':
        from load_gazebo_pi05 import load_pi05

        if config.action_feature_names != [*names, 'gripper_hold'] or config.use_relative_actions:
            raise ValueError('Pi0.5 must use absolute joint targets followed by gripper_hold.')
        policy = load_pi05(policy_class, checkpoint, config)
    else:
        policy = policy_class.from_pretrained(checkpoint, config=config, local_files_only=True)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config, checkpoint,
        preprocessor_overrides={'device_processor': {'device': device}})
    return policy, pre, post


def model_worker(checkpoint):
    # ROS Lyrical and the LeRobot environment have different Python ABIs.
    from io import BytesIO

    import torch
    from PIL import Image

    reply = sys.stdout
    with redirect_stdout(sys.stderr), torch.inference_mode():
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.manual_seed(0)
        policy, pre, post = load_policy(checkpoint, device)
        print(json.dumps({'device': device, 'policy': policy.config.type,
                          'dimensions': policy.config.action_feature.shape[0]}), file=reply, flush=True)
        for line in sys.stdin:
            request = json.loads(line)
            observations = {'observation.state': torch.tensor(request['state'], dtype=torch.float32),
                            'task': TASK}
            for name, image_key in CAMERAS.items():
                encoded = BytesIO(base64.b64decode(request['images'][name]))
                with Image.open(encoded) as image:
                    pixels = np.array(image.convert('RGB'))
                observations[image_key] = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
            policy.reset()
            actions = post(policy.predict_action_chunk(pre(observations)))[0, :CHUNK_STEPS]
            print(json.dumps(actions.cpu().tolist(), allow_nan=False), file=reply, flush=True)


@contextmanager
def start_worker(python, checkpoint):
    env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1'}
    env.pop('PYTHONPATH', None)
    env.setdefault('OMP_NUM_THREADS', '5')
    worker = subprocess.Popen([str(python), str(Path(__file__).resolve()), str(checkpoint), '--worker'],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    try:
        yield worker
    finally:
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=3)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        worker.stdin.close()
        worker.stdout.close()


def worker_reply(worker, timeout):
    if not select.select([worker.stdout], [], [], timeout)[0]:
        raise RuntimeError('Timed out waiting for the policy worker.')
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError('The policy worker exited. See the model log above.')
    return json.loads(line)


def panel_state(panel):
    snapshot = panel.request('/state')
    config = snapshot['config']
    cube = config.get('banana') or {}
    if not (config['simulation'] and config['scene_ready'] and cube.get('ready')
            and cube.get('placement_target_mm')):
        raise RuntimeError('Wait for a ready Gazebo Rubik scene on the selected panel port.')
    if config['jog_active'] or snapshot['plan']['state'] in ('planning', 'executing', 'stopped'):
        raise RuntimeError('The panel is busy or stopped. Start from an idle preset.')
    if snapshot['joints_age'] is None or snapshot['joints_age'] > .5:
        raise RuntimeError('No fresh joint state from Gazebo.')
    opening = (config.get('gripper') or {}).get('opening_mm')
    joints = [snapshot['joints'][name]['position_rad'] for name in arm_joints(config)]
    if opening is None or not all(map(math.isfinite, (*joints, opening))):
        raise RuntimeError('No valid joint or gripper state from Gazebo.')
    return snapshot, cube, np.asarray([*joints, opening / 1000])


def observe(panel, snapshot, state):
    cameras = snapshot.get('cameras', [])
    if len(cameras) != len(CAMERAS) or not all(
            camera['available'] and camera['age_s'] <= .5 for camera in cameras):
        raise RuntimeError('Wait for fresh images from all three Rubik cameras.')
    images = {}
    for name in CAMERAS:
        with panel.opener.open(f'{panel.url}/{name}.jpg', timeout=2) as reply:
            images[name] = base64.b64encode(reply.read()).decode('ascii')
    return {'state': state.tolist(), 'images': images}


def plan_chunk(actions, state, limits, holding):
    actions = np.asarray(actions, dtype=float)
    if actions.shape != (CHUNK_STEPS, len(limits) + 1) or not np.isfinite(actions).all():
        raise RuntimeError('The policy returned an invalid action chunk.')
    grip = actions[:, -1] >= .5
    # Debounce the binary grip command and reobserve immediately after changing it.
    grip_at = next((i + 1 for i in range(2, len(grip)) if np.all(grip[i-2:i+1] != holding)), None)
    raw = actions[:, :-1]
    padded = np.pad(raw, ((1, 1), (0, 0)), mode='edge')
    smooth = np.median(np.stack([padded[:-2], raw, padded[2:]]), axis=0)
    low, high = limits.T
    current = np.clip(state[:-1], low, high)
    if np.max(np.abs(current - state[:-1])) > .002:
        raise RuntimeError('Measured Gazebo joints exceed their limits.')
    points = [current]
    step = MAX_SPEED_RAD_S / FPS
    for target in smooth[:grip_at]:
        points.append(np.clip(current + np.clip(target-current, -step, step), low, high))
        current = points[-1]
    return points, not holding if grip_at is not None else None


@contextmanager
def gazebo_client():
    import rclpy
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionClient
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('rollout_gazebo_smolvla')
    try:
        client = ActionClient(node, FollowJointTrajectory, ARM_ACTION)
        gazebo = ActionClient(node, FollowJointTrajectory, GAZEBO_JOINT_ACTION)
        if not gazebo.wait_for_server(5.) or not client.wait_for_server(5.):
            raise RuntimeError('Gazebo trajectory actions unavailable. Check ROS_DOMAIN_ID.')
        yield node, client
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def move(node, client, points, names):
    import rclpy
    from action_msgs.msg import GoalStatus
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint

    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = list(names)
    for i, joints in enumerate(points):
        sec, nanosec = divmod(round(i * 1e9 / FPS), 10**9)
        goal.trajectory.points.append(JointTrajectoryPoint(
            positions=joints.tolist(), time_from_start=Duration(sec=sec, nanosec=nanosec)))
    pending = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, pending, timeout_sec=4.)
    if not pending.done() or not pending.result().accepted:
        raise RuntimeError('Gazebo did not accept the arm trajectory.')
    result = pending.result().get_result_async()
    rclpy.spin_until_future_complete(node, result, timeout_sec=10.)
    if not result.done():
        raise RuntimeError('Timed out waiting for Gazebo to finish the arm trajectory.')
    response = result.result()
    if (response.status != GoalStatus.STATUS_SUCCEEDED
            or response.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL):
        raise RuntimeError(response.result.error_string or 'Gazebo stopped the arm trajectory.')


def rollout(panel, worker, max_chunks, motion=None):
    holding = False
    command_pending = False
    try:
        for i in range(max_chunks if motion else 1):
            snapshot, cube, state = panel_state(panel)
            if i == 0 and (cube['placed'] or cube['holding'] or abs(state[-1]*1000-OPENING_MM) > 3.):
                raise RuntimeError('Reset the episode and open the gripper to 62 mm before starting.')
            if cube['placed']:
                print('Placed on platform.', flush=True)
                return
            if holding and cube.get('outcome') in ('slipped', 'crushed'):
                raise RuntimeError(placement_result(cube))
            names = arm_joints(snapshot['config'])
            limits = np.radians([snapshot['config']['joint_limits_deg'][name] for name in names])
            request = observe(panel, snapshot, state)
            worker.stdin.write(json.dumps(request) + '\n')
            worker.stdin.flush()
            points, grip = plan_chunk(worker_reply(worker, 120), state, limits, holding)
            endpoint = np.degrees(points[-1] - points[0]).round(2).tolist()
            print(f'Chunk {i+1}: joint change {endpoint} deg; '
                  f'gripper {"unchanged" if grip is None else "hold" if grip else "open"}', flush=True)
            if motion is None:
                return
            _, cube_after, fresh = panel_state(panel)
            if cube_after['placed']:
                print('Placed on platform.', flush=True)
                return
            if np.max(np.abs(state[:-1] - fresh[:-1])) > .02 or abs(state[-1]-fresh[-1]) > .003:
                raise RuntimeError('The arm or jaws moved while the policy was predicting.')
            command_pending = True
            move(*motion, points, names)
            if grip is not None:
                panel_state(panel)
                body = {'force_n': 4.} if grip else {'opening_mm': OPENING_MM}
                print(panel.request(GRIP if grip else OPEN, body)['message'], flush=True)
                holding = grip
            command_pending = False
            if grip is False:
                deadline = time.monotonic() + 1.
                while time.monotonic() < deadline:
                    if panel_state(panel)[1]['placed']:
                        print('Placed on platform.', flush=True)
                        return
                    time.sleep(.1)
        cube = panel_state(panel)[1]
        if cube['placed']:
            print('Placed on platform.', flush=True)
            return
        raise RuntimeError(f'Reached {max_chunks} chunks. {placement_result(cube)}')
    finally:
        if command_pending:
            with suppress(OSError, RuntimeError):
                panel.request('/api/stop', {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, nargs='?', default=DEFAULT_CHECKPOINT)
    parser.add_argument('--model-python', type=Path, default=Path('~/.venvs/ros2-vla/bin/python'))
    parser.add_argument('--max-chunks', type=int, default=240)
    parser.add_argument('--web-port', type=int, default=8080)
    parser.add_argument('--execute', action='store_true', help='Move the arm in Gazebo.')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.max_chunks < 1:
        parser.error('--max-chunks must be positive')
    checkpoint = args.checkpoint.expanduser().resolve()
    if args.worker:
        model_worker(checkpoint)
        return 0
    try:
        os.environ.setdefault('ROS_DOMAIN_ID', '42')
        panel = Panel(args.web_port)
        _, _, state = panel_state(panel)
        with start_worker(args.model_python.expanduser(), checkpoint) as worker:
            ready = worker_reply(worker, 180)
            if ready['dimensions'] != len(state):
                raise RuntimeError('Checkpoint and Gazebo joints differ. For legacy recordings '
                                   'launch with model:=arm_concept.urdf.xacro.')
            print(f'{ready["policy"]} ready on {ready["device"]}.', flush=True)
            if args.execute:
                with gazebo_client() as motion:
                    rollout(panel, worker, args.max_chunks, motion)
            else:
                rollout(panel, worker, args.max_chunks)
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as exc:
        print(f'Rollout stopped: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
