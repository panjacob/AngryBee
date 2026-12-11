#!/usr/bin/env python3
"""Export real-hardware gripper demonstrations to a Pi0.5 LeRobot dataset."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np


JOINTS = tuple(f'joint{index}' for index in range(1, 6))
CAMERA = 'camera'
IMAGE_FEATURE = 'observation.images.wrist'


def read_episode(source, task):
    metadata = json.loads((source / 'metadata.json').read_text(encoding='utf-8'))
    if metadata['status'] != 'complete' or metadata.get('configuration', {}).get('simulation'):
        raise ValueError(f'{source.name}: choose a complete real-hardware episode')
    if metadata.get('purpose', 'training') != 'training':
        raise ValueError(f'{source.name}: diagnostics recordings are not training data')
    cameras = metadata.get('cameras', {})
    if CAMERA not in cameras:
        raise ValueError(f'{source.name}: wrist camera stream {CAMERA!r} is missing')
    samples = [json.loads(line) for line in (source / 'samples.jsonl').read_text().splitlines()]
    if len(samples) != metadata['counts']['samples'] or len(samples) < 2:
        raise ValueError(f'{source.name}: incomplete or too-short sample stream')
    states = np.empty((len(samples) - 1, len(JOINTS)), dtype=np.float32)
    actions = np.empty_like(states)
    for index, (current, following) in enumerate(zip(samples, samples[1:])):
        if current['frame_index'] != index or following['frame_index'] != index + 1:
            raise ValueError(f'{source.name}: sample frame indices are not contiguous')
        current_positions = dict(zip(current['joints']['names'], current['joints']['positions_rad']))
        next_positions = dict(zip(following['joints']['names'], following['joints']['positions_rad']))
        states[index] = [current_positions[joint] for joint in JOINTS]
        actions[index] = [next_positions[joint] for joint in JOINTS]
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError(f'{source.name}: joint observations are not finite')
    joint4 = JOINTS.index('joint4')
    if np.max(np.abs(actions[:, joint4] - states[:, joint4])) < math.radians(0.2):
        raise ValueError(f'{source.name}: no joint4 action movement; not usable for Pi0.5 grasp training')
    return source, metadata, range(len(states)), states, actions, task


def frames_from_av(container, indices, size):
    selected = iter(indices)
    wanted = next(selected, None)
    for index, frame in enumerate(container.decode(video=0)):
        if index == wanted:
            if (frame.width, frame.height) != size:
                raise ValueError('Camera resolution changed within the recording.')
            yield frame.to_ndarray(format='rgb24')
            wanted = next(selected, None)
            if wanted is None:
                return
    raise ValueError('Camera video ended before the final exported observation.')


def write_dataset(episodes, root, repo_id):
    try:
        import av
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError('Install LeRobot with its training and pi extras in the model environment.') from exc

    first = episodes[0][1]
    spec = first['cameras'][CAMERA]
    fps = first['fps']
    for source, metadata, *_ in episodes:
        if metadata['fps'] != fps or any(
                metadata['cameras'][CAMERA][key] != spec[key] for key in ('width', 'height')):
            raise ValueError(f'{source.name}: frame rate or wrist-camera resolution differs')
    features = {
        'observation.state': {'dtype': 'float32', 'shape': (len(JOINTS),), 'names': list(JOINTS)},
        'action': {'dtype': 'float32', 'shape': (len(JOINTS),), 'names': list(JOINTS)},
        IMAGE_FEATURE: {
            'dtype': 'video', 'shape': (spec['height'], spec['width'], 3),
            'names': ['height', 'width', 'channels'],
        },
    }
    root = root.resolve()
    if root.exists():
        raise FileExistsError(f'Choose a new dataset output directory: {root} exists.')
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.lerobot-hardware-', dir=root.parent) as temporary:
        target = Path(temporary) / 'dataset'
        dataset = LeRobotDataset.create(
            repo_id=repo_id, root=target, fps=int(fps), features=features,
            robot_type='angrybee_hardware_joint4', video_backend='pyav', encoder_threads=2,
            rgb_encoder=RGBEncoderConfig(vcodec='h264', crf=20, g=15),
            streaming_encoding=True, encoder_queue_maxsize=64)
        try:
            for source, metadata, indices, states, actions, task in episodes:
                with ExitStack() as stack:
                    stream = stack.enter_context(av.open(str(source / metadata['cameras'][CAMERA]['video'])))
                    frames = frames_from_av(
                        stream, indices, (spec['width'], spec['height']))
                    for state, action in zip(states, actions, strict=True):
                        dataset.add_frame({
                            IMAGE_FEATURE: next(frames),
                            'observation.state': state,
                            'action': action,
                            'task': task,
                        })
                dataset.save_episode(parallel_encoding=False)
        finally:
            dataset.finalize()
        expected = sum(len(episode[2]) for episode in episodes)
        saved = LeRobotDataset(repo_id, root=target, video_backend='pyav')
        if len(saved) != expected or saved.num_episodes != len(episodes):
            raise RuntimeError('Stored LeRobot dataset does not match the exported frames.')
        target.rename(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes', type=Path, nargs='+')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--repo-id', default='local/angrybee_joint4_grip')
    parser.add_argument('--task', default='Pick up the object between the gripper jaws.')
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()
    if not args.task.strip() or len(args.task) > 2048:
        parser.error('--task must contain 1 to 2048 characters')
    try:
        episodes = [read_episode(path, args.task.strip()) for path in args.episodes]
        for source, metadata, indices, states, actions, _ in episodes:
            joint4 = JOINTS.index('joint4')
            change = np.max(np.abs(states[:, joint4] - actions[:, joint4]))
            print(f'{source.name}: {len(indices)} observations at {metadata["fps"]:g} Hz, '
                  f'joint4 range {math.degrees(states[:, joint4].min()):.1f}..'
                  f'{math.degrees(states[:, joint4].max()):.1f} deg, '
                  f'max step {math.degrees(change):.2f} deg', flush=True)
        if not args.inspect:
            write_dataset(episodes, args.root, args.repo_id)
            print(f'LeRobot dataset ready at {args.root.resolve()}')
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f'Export stopped: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
