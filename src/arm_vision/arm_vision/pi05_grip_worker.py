"""Pi0.5 model worker for real-hardware gripper-only control."""

import argparse
import base64
from contextlib import redirect_stdout
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np


def load_policy(checkpoint, device):
    from accelerate import init_empty_weights
    from accelerate.utils import retie_parameters
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.policies.utils import rename_legacy_vision_model_keys
    from safetensors import safe_open
    import torch

    weights = checkpoint / 'model.safetensors'
    if not weights.is_file():
        raise FileNotFoundError(f'No trained policy weights at {weights}.')
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.type != 'pi05':
        raise ValueError(f'Expected a Pi0.5 checkpoint, got {config.type}.')
    if config.use_relative_actions:
        raise ValueError('The hardware gripper worker requires absolute action targets.')
    action_names = list(config.action_feature_names or ())
    if 'joint4' not in action_names:
        raise ValueError('The Pi0.5 action feature names must include joint4.')

    policy_class = get_policy_class(config.type)
    original_device = config.device = device
    try:
        config.device = None
        with init_empty_weights(include_buffers=False):
            policy = policy_class(config)
    finally:
        config.device = original_device

    target = policy.state_dict()
    with safe_open(weights, framework='pt', device='cpu') as checkpoint_file:
        sources = {
            key if key.startswith('model.') else f'model.{key}': key
            for key in checkpoint_file.keys()
        }
        rename_legacy_vision_model_keys(policy, sources, '')
        metadata = checkpoint_file.metadata() or {}
        keys = set(sources.values())
        aliases = {
            alias if alias.startswith('model.') else f'model.{alias}': source
            for alias, source in metadata.items() if source in keys
        }
        rename_legacy_vision_model_keys(policy, aliases, '')
        missing = target.keys() - sources.keys() - aliases.keys()
        unexpected = (sources.keys() | aliases.keys()) - target.keys()
        if missing or unexpected:
            raise RuntimeError(f'Pi0.5 checkpoint keys differ: missing={sorted(missing)}, '
                               f'unexpected={sorted(unexpected)}')
        source_targets = {source: name for name, source in sources.items()}
        tensors = {}
        for name, source in (sources | aliases).items():
            if tuple(checkpoint_file.get_slice(source).get_shape()) != target[name].shape:
                raise RuntimeError(f'Pi0.5 checkpoint shape mismatch for {name}.')
            tensors[name] = checkpoint_file.get_tensor(source).to(
                device=device, dtype=target[name].dtype)
        tied = {}
        for alias, source in aliases.items():
            name = source_targets[source]
            tensors[alias] = tensors[name]
            tied.setdefault(name, [name]).append(alias)
        policy.load_state_dict(tensors, strict=True, assign=True)
        retie_parameters(policy, list(tied.values()))

    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        config, checkpoint,
        preprocessor_overrides={'device_processor': {'device': device}})
    return policy, pre, post, config


def run(checkpoint):
    import torch
    from PIL import Image

    reply = sys.stdout
    with redirect_stdout(sys.stderr), torch.inference_mode():
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.manual_seed(0)
        policy, pre, post, config = load_policy(checkpoint, device)
        image_names = sorted(config.image_features)
        action_names = list(config.action_feature_names)
        state_names = list(getattr(config, 'robot_state_feature_names', ()) or ())
        state_size = int(config.robot_state_feature.shape[0])
        if len(image_names) != 1:
            raise ValueError('The initial hardware grip worker requires exactly one camera input.')
        if state_names and len(state_names) != state_size:
            raise ValueError('Pi0.5 state feature names do not match the state shape.')
        print(json.dumps({
            'policy': config.type,
            'device': device,
            'image_features': image_names,
            'action_names': action_names,
            'joint4_index': action_names.index('joint4'),
            'state_names': state_names,
            'state_size': state_size,
        }), file=reply, flush=True)

        for line in sys.stdin:
            request = json.loads(line)
            state = np.asarray(request['state'], dtype=np.float32)
            if state.shape != (state_size,):
                raise ValueError(f'Expected observation.state shape {(state_size,)}, got {state.shape}.')
            observations = {
                'observation.state': torch.from_numpy(state),
                'task': request['task'],
            }
            with Image.open(BytesIO(base64.b64decode(request['image']))) as image:
                pixels = np.array(image.convert('RGB'), copy=True)
            observations[image_names[0]] = (
                torch.from_numpy(pixels).permute(2, 0, 1).float() / 255)
            actions = post(policy.predict_action_chunk(pre(observations)))[0]
            print(json.dumps(actions.cpu().tolist(), allow_nan=False), file=reply, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    try:
        run(args.checkpoint.expanduser().resolve())
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as exc:
        print(json.dumps({'error': str(exc)}), flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
