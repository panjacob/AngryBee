#!/usr/bin/env python3
"""Export complete Gazebo Rubik demonstrations as a local LeRobot dataset."""

import argparse
from bisect import bisect_left, bisect_right
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from replay_gazebo_episode import arm_joints, gripper_events, read_samples


CAMERAS = {f'camera_{n}': f'observation.images.camera{n}' for n in range(1, 4)}


def prepare_episode(source, start, end):
    metadata = json.loads((source / 'metadata.json').read_text())
    config = metadata['configuration']
    if (metadata['status'] != 'complete' or not config['simulation']
            or not (config.get('banana') or {}).get('placement_target_mm')):
        raise ValueError('Choose a complete Gazebo Rubik episode.')
    if set(metadata['cameras']) != set(CAMERAS):
        raise ValueError('The export requires the three Rubik camera streams.')
    fps = metadata['fps']
    if not math.isfinite(fps) or fps <= 0 or int(fps) != fps:
        raise ValueError('The recording needs a positive integer frame rate.')
    names = arm_joints(config)
    samples = read_samples(source / 'samples.jsonl', names)
    if len(samples) != metadata['counts']['samples']:
        raise ValueError('The sample count differs from the recording metadata.')
    times = [sample.recording_time for sample in samples]
    first = bisect_left(times, start)
    last = len(times) if end is None else bisect_right(times, end)
    # Each observation needs a subsequent target within the clip.
    indices = range(first, last-1)
    if not indices:
        raise ValueError('The requested interval contains fewer than two observations.')

    events = gripper_events(source / 'actions.jsonl')
    event_times = [event.start for event in events]
    states = np.empty((len(indices), len(names) + 1), dtype=np.float32)
    actions = np.empty_like(states)
    use_reference = 'controller_reference' in metadata['topics']
    for row, i in enumerate(indices):
        current, following = samples[i], samples[i+1]
        command = bisect_right(event_times, following.recording_time) - 1
        hold = command >= 0 and events[command].holds
        states[row] = (*current.joints, current.opening_mm / 1000)
        target = following.reference_joints if use_reference else following.joints
        if target is None:
            raise ValueError(f'{source.name}: missing fresh Gazebo joint target at frame {i+1}.')
        actions[row] = (*target, float(hold))
    closing = np.flatnonzero(np.diff(actions[:, -1]) == 1) + 1
    opening = np.flatnonzero(np.diff(actions[:, -1]) == -1) + 1
    if not len(closing) or not len(opening) or closing[0] > opening[-1]:
        raise ValueError('Choose an interval that includes both grasp and release.')
    return metadata, indices, states, actions


def frames_from_av(container, camera, indices, size):
    selected = iter(indices)
    wanted = next(selected, None)
    for i, frame in enumerate(container.decode(video=0)):
        if i == wanted:
            if (frame.width, frame.height) != size:
                raise ValueError(f'{camera} does not match the recorded resolution.')
            yield frame.to_ndarray(format='rgb24')
            wanted = next(selected, None)
            if wanted is None:
                return
    raise ValueError(f'{camera} ended before the last exported observation.')


def write_dataset(episodes, root, repo_id):
    try:
        import av
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError('Install LeRobot with its training extra in the model environment.') from exc

    first_metadata = episodes[0][1]
    names = arm_joints(first_metadata['configuration'])
    specs = first_metadata['cameras']
    fps = first_metadata['fps']
    for source, metadata, *_ in episodes:
        if arm_joints(metadata['configuration']) != names:
            raise ValueError('The dataset cannot mix different Gazebo arm joint layouts.')
        if metadata['fps'] != fps or any(
                metadata['cameras'][camera][dimension] != specs[camera][dimension]
                for camera in CAMERAS for dimension in ('width', 'height')):
            raise ValueError(f'{source.name}: recording FPS or camera resolution differs.')
    features = {
        'observation.state': {'dtype': 'float32', 'shape': (len(names) + 1,),
                              'names': [*names, 'gripper_opening_m']},
        'action': {'dtype': 'float32', 'shape': (len(names) + 1,),
                   'names': [*names, 'gripper_hold']},
    }
    for camera, key in CAMERAS.items():
        spec = specs[camera]
        features[key] = {'dtype': 'video', 'shape': (spec['height'], spec['width'], 3),
                         'names': ['height', 'width', 'channels']}

    if root.exists():
        raise FileExistsError(f'Choose a new output directory. {root} already exists.')
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.lerobot-', dir=root.parent) as temp:
        target = Path(temp) / 'dataset'
        dataset = LeRobotDataset.create(
            repo_id=repo_id, root=target, fps=int(fps), features=features,
            robot_type='ros2_rubik', video_backend='pyav', encoder_threads=2,
            rgb_encoder=RGBEncoderConfig(vcodec='h264', crf=20, g=15),
            streaming_encoding=True, encoder_queue_maxsize=64)
        try:
            for source, metadata, indices, states, actions in episodes:
                with ExitStack() as stack:
                    streams = {}
                    for camera, key in CAMERAS.items():
                        spec = metadata['cameras'][camera]
                        container = stack.enter_context(av.open(str(source / spec['video'])))
                        streams[key] = frames_from_av(
                            container, camera, indices, (spec['width'], spec['height']))
                    for state, action in zip(states, actions, strict=True):
                        frame = {key: next(stream) for key, stream in streams.items()}
                        dataset.add_frame({**frame, 'observation.state': state,
                                           'action': action, 'task': metadata['task']})
                dataset.save_episode(parallel_encoding=False)
        finally:
            dataset.finalize()

        provenance = [{
            'source_episode': source.name,
            'source_first_frame': indices.start,
            'source_last_observation_frame': indices.stop-1,
            'source_last_action_frame': indices.stop,
            'state': f'{len(names)} measured joint angles in radians and measured jaw opening in metres.',
            'action': (f'{len(names)} joint targets from the controller reference in radians, '
                       if 'controller_reference' in metadata['topics'] else
                       f'{len(names)} joint targets approximated by the next measured pose in radians, ')
                      + 'plus 0 for open or 1 for hold from confirmed gripper requests.',
        } for source, metadata, indices, *_ in episodes]
        if len(provenance) == 1:
            provenance = provenance[0]
        else:
            provenance = {'episodes': provenance}
        (target / 'meta' / 'ros2_export.json').write_text(json.dumps(provenance, indent=2) + '\n')
        saved = LeRobotDataset(repo_id, root=target, video_backend='pyav')
        frame_count = sum(len(e[2]) for e in episodes)
        if len(saved) != frame_count or saved.num_episodes != len(episodes):
            raise RuntimeError('The stored dataset does not match the exported episodes.')
        for key in CAMERAS.values():
            saved_frames = 0
            for path in (target / 'videos' / key).rglob('*.mp4'):
                with av.open(str(path)) as video:
                    track = video.streams.video[0]
                    saved_frames += track.frames or sum(1 for _ in video.decode(video=0))
            if saved_frames != frame_count:
                raise RuntimeError(f'{key}: expected {frame_count} video frames, got {saved_frames}.')
        offset = 0
        for _, _, indices, states, actions in episodes:
            for i in (0, len(indices)-1):
                frame = saved[offset+i]
                np.testing.assert_array_equal(frame['action'], actions[i])
                np.testing.assert_array_equal(frame['observation.state'], states[i])
                if not all(key in frame for key in CAMERAS.values()):
                    raise RuntimeError('The stored episode is missing a camera stream.')
            offset += len(indices)
        if root.exists():
            raise FileExistsError(f'{root} already exists.')
        target.rename(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes', type=Path, nargs='+')
    parser.add_argument('--root', type=Path, help='New local dataset directory.')
    parser.add_argument('--repo-id', default='local/rubik_pick_place_pilot')
    parser.add_argument('--start-s', type=float, default=0.)
    parser.add_argument('--end-s', type=float)
    parser.add_argument('--inspect', action='store_true', help='Check observations and actions without writing.')
    args = parser.parse_args()
    if not args.inspect and args.root is None:
        parser.error('--root is required unless --inspect is used')
    if not math.isfinite(args.start_s) or args.start_s < 0:
        parser.error('--start-s must be finite and nonnegative')
    if args.end_s is not None and (not math.isfinite(args.end_s) or args.end_s <= args.start_s):
        parser.error('--end-s must be finite and after --start-s')
    try:
        episodes = []
        for source in args.episodes:
            metadata, indices, states, actions = prepare_episode(source, args.start_s, args.end_s)
            action_source = ('Gazebo joint targets' if 'controller_reference' in metadata['topics']
                             else 'next measured joint positions')
            print(f'{source.name}: {len(indices)} observations at {metadata["fps"]:g} Hz, '
                  f'{int(actions[:, -1].sum())} hold targets. Arm actions: {action_source}.',
                  flush=True)
            episodes.append((source, metadata, indices, states, actions))
        if not args.inspect:
            write_dataset(episodes, args.root, args.repo_id)
            print(f'LeRobot dataset ready at {args.root}')
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f'Export stopped: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
