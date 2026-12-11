#!/usr/bin/env python3
"""Smoke-test a trained hardware Pi0.5 checkpoint against recorded observations."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset

sys.path.insert(0, str(Path(__file__).parents[1] / 'src' / 'arm_vision'))
from arm_vision.pi05_grip_worker import load_policy  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--repo-id', default='local/angrybee_joint4_grip')
    parser.add_argument('--episode', type=int, default=0)
    parser.add_argument('--times', type=float, nargs='+', default=(0.0, 2.0, 5.0))
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    dataset = LeRobotDataset(
        args.repo_id, root=args.dataset.expanduser().resolve(), episodes=[args.episode],
        video_backend='pyav')
    if not all(math.isfinite(value) and 0 <= value < len(dataset) / dataset.fps
               for value in args.times):
        parser.error('All --times must fall inside the selected episode.')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    policy, pre, post, config = load_policy(checkpoint, device)
    action_names = list(config.action_feature_names or dataset.meta.features['action']['names'])
    joint4 = action_names.index('joint4')
    comparisons = []
    with torch.inference_mode():
        for seconds in args.times:
            index = round(seconds * dataset.fps)
            frame = dataset[index]
            observations = {key: frame[key] for key in (*config.input_features, 'task')}
            policy.reset()
            prediction = post(policy.predict_action_chunk(pre(observations)))[0].cpu().numpy()
            count = min(1 * dataset.fps, len(prediction), len(dataset) - index)
            reference = np.asarray([
                dataset.get_raw_item(position)['action'] for position in range(index, index + count)
            ])
            error = float(np.degrees(np.mean(np.abs(
                prediction[:count, joint4] - reference[:, joint4]))))
            comparisons.append({
                'time_s': seconds,
                'joint4_mae_deg': error,
                'predicted_joint4_deg': np.degrees(prediction[:count, joint4]).tolist(),
                'reference_joint4_deg': np.degrees(reference[:, joint4]).tolist(),
            })
            print(f'{seconds:4.1f} s | joint4 MAE {error:6.2f} deg', flush=True)
    print(json.dumps({'device': config.device, 'comparisons': comparisons}, allow_nan=False))


if __name__ == '__main__':
    main()
