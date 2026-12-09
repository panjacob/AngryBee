"""Load a local Pi0.5 checkpoint with bounded CPU memory."""

import logging
from pathlib import Path

from accelerate import init_empty_weights
from accelerate.utils import retie_parameters
from lerobot.policies.utils import rename_legacy_vision_model_keys
from safetensors import safe_open


def load_pi05(policy_class, checkpoint, config, **kwargs):
    device = config.device
    try:
        # Pi0.5 calls model.to(config.device) during construction. A None device
        # leaves the empty parameters on meta and the initialized buffers on CPU.
        config.device = None
        with init_empty_weights(include_buffers=False):
            policy = policy_class(config, **kwargs)
    finally:
        config.device = device

    target = policy.state_dict()
    path = Path(checkpoint) / 'model.safetensors'
    with safe_open(path, framework='pt', device='cpu') as checkpoint_file:
        sources = {
            key if key.startswith('model.') else f'model.{key}': key
            for key in checkpoint_file.keys()
        }
        # OpenPI used nested SigLIP names. Use LeRobot's checkpoint migration.
        rename_legacy_vision_model_keys(policy, sources, '')
        keys = set(sources.values())
        aliases = {
            alias if alias.startswith('model.') else f'model.{alias}': source
            for alias, source in (checkpoint_file.metadata() or {}).items()
            if source in keys
        }
        rename_legacy_vision_model_keys(policy, aliases, '')
        missing = target.keys() - sources.keys() - aliases.keys()
        unexpected = (sources.keys() | aliases.keys()) - target.keys()
        if missing or unexpected:
            raise RuntimeError(f'Pi0.5 checkpoint keys differ: missing={sorted(missing)}, '
                               f'unexpected={sorted(unexpected)}')
        source_targets = {source: name for name, source in sources.items()}
        for name, source in (sources | aliases).items():
            if tuple(checkpoint_file.get_slice(source).get_shape()) != target[name].shape:
                raise RuntimeError(f'Pi0.5 checkpoint shape mismatch for {name}.')

        logging.info('Loading Pi0.5 weights from %s onto %s', path, device)
        tensors = {
            name: checkpoint_file.get_tensor(source).to(device=device, dtype=target[name].dtype)
            for name, source in sources.items()
        }
        tied = {}
        for alias, source in aliases.items():
            name = source_targets[source]
            tensors[alias] = tensors[name]
            tied.setdefault(name, [name]).append(alias)
        policy.load_state_dict(tensors, strict=True, assign=True)
        retie_parameters(policy, list(tied.values()))
    return policy.to(device).eval()


if __name__ == '__main__':
    from unittest.mock import patch

    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.scripts.lerobot_train import main

    def from_pretrained(cls, pretrained_name_or_path, *, config, revision=None, **kwargs):
        return load_pi05(cls, pretrained_name_or_path, config, **kwargs)

    with patch.object(PI05Policy, 'from_pretrained', classmethod(from_pretrained)):
        main()
