#!/usr/bin/env python3
"""Compare independent SmolVLA predictions against a recorded LeRobot episode."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--repo-id', default='local/rubik_pick_place_pilot')
    parser.add_argument('--episode', type=int,
                        help='Episode index when the dataset contains multiple episodes.')
    parser.add_argument('--times', type=float, nargs='+', required=True,
                        help='Times in seconds from the start of the exported episode.')
    parser.add_argument('--horizon', type=float, default=2.,
                        help='Number of seconds to compare after each observation.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.horizon) or args.horizon <= 0:
        parser.error('--horizon must be a positive, finite number')
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error('--output must be a new file in an existing directory')
    if args.episode is not None and args.episode < 0:
        parser.error('--episode must be non-negative')
    episodes = [args.episode] if args.episode is not None else None
    dataset = LeRobotDataset(args.repo_id, root=args.dataset.resolve(), episodes=episodes,
                             video_backend='pyav')
    if dataset.num_episodes != 1:
        parser.error('Select a single episode using --episode.')
    if any(not math.isfinite(t) or t < 0 or round(t*dataset.fps) >= len(dataset)
           for t in args.times):
        parser.error('--times must fall inside the exported episode.')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    checkpoint = args.checkpoint.resolve()
    policy = SmolVLAPolicy.from_pretrained(checkpoint, local_files_only=True)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config, checkpoint, preprocessor_overrides={'device_processor': {'device': device}})
    comparisons = []
    with torch.inference_mode():
        for seconds in args.times:
            i = round(seconds * dataset.fps)
            frame = dataset[i]
            policy.reset()
            observations = {key: frame[key] for key in (*policy.config.input_features, 'task')}
            prediction = post(policy.predict_action_chunk(pre(observations)))[0].cpu().numpy()
            count = min(max(1, round(args.horizon*dataset.fps)), len(prediction), len(dataset)-i)
            prediction = prediction[:count]
            reference = np.asarray([dataset.get_raw_item(j)['action'] for j in range(i, i+count)])
            if not np.isfinite(prediction).all():
                raise ValueError(f'Non-finite action prediction at frame {i}.')
            mae_deg = float(np.degrees(np.mean(np.abs(prediction[:, :-1]-reference[:, :-1]))))
            matching_grip = float(np.mean((prediction[:, -1] >= .5) == (reference[:, -1] >= .5)))
            comparisons.append({
                'frame_index': i, 'time_s': i/dataset.fps, 'joint_mae_deg': mae_deg,
                'grip_agreement': matching_grip, 'predicted': prediction.tolist(),
                'reference': reference.tolist(),
            })
            print(f'{i/dataset.fps:6.1f} s | joint MAE {mae_deg:5.1f} deg | '
                  f'gripper agreement {matching_grip:5.0%}', flush=True)

    with args.output.open('x') as output:
        json.dump({'fps': dataset.fps, 'device': device, 'seed': 0, 'comparisons': comparisons},
                  output, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
