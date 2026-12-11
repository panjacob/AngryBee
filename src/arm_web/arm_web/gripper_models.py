"""Persistent model selection for the real-hardware gripper modes."""

import json
import os
from pathlib import Path
import tempfile
import threading


DEFAULT = {
    'segmentation_model': '',
    'object_model': 'FastSAM-s.pt',
    'detection_model': 'yolov8s-worldv2.pt',
    'detection_prompts': 'kiwi,kiwi fruit',
    'vla_model_python': '',
    'vla_checkpoint': '',
    'vla_close_speed_deg_s': 7.5,
    'vla_open_speed_deg_s': 10.0,
    'vla_max_step_deg': 1.5,
    'vla_smoothing_frames': 5,
    'vla_stop_on_contact': True,
    'segmentation_fast_speed_deg_s': 20.0,
    'segmentation_slow_speed_deg_s': 6.0,
}
FIELDS = tuple(DEFAULT)


def validate(value):
    if not isinstance(value, dict) or set(value) - set(FIELDS):
        raise ValueError('Gripper model settings contain unknown fields.')
    result = {}
    for name in FIELDS:
        field = value.get(name, DEFAULT[name])
        if isinstance(DEFAULT[name], str):
            if not isinstance(field, str) or len(field) > 4096 or '\x00' in field:
                raise ValueError(f'{name} must be a filesystem path or model name.')
            result[name] = field.strip()
        elif isinstance(DEFAULT[name], bool):
            if not isinstance(field, bool):
                raise ValueError(f'{name} must be true or false.')
            result[name] = field
        elif name == 'vla_smoothing_frames':
            if isinstance(field, bool) or not isinstance(field, int) or not 1 <= field <= 15:
                raise ValueError(f'{name} must be an integer from 1 to 15.')
            result[name] = field
        else:
            if (isinstance(field, bool) or not isinstance(field, (int, float))
                    or not 0.1 <= float(field) <= 360.0):
                raise ValueError(f'{name} must be from 0.1 to 360.')
            result[name] = float(field)
    return result


def candidate_files(paths, patterns):
    found = set()
    for root in paths:
        root = Path(root).expanduser()
        if not root.exists():
            continue
        if root.is_file():
            found.add(str(root.absolute()))
            continue
        for pattern in patterns:
            for path in root.rglob(pattern):
                if path.is_file():
                    found.add(str(path.absolute()))
    return sorted(found)


class GripperModels:
    def __init__(self, path, roots=()):
        self.path = Path(path).expanduser()
        self.roots = [Path(root).expanduser() for root in roots]
        self._lock = threading.Lock()
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding='utf-8'))
            if data.get('version') != 1:
                raise ValueError(f'Invalid gripper model settings: {self.path}')
            self._value = validate(data.get('models'))
            self._candidates = self._discover_candidates()
        else:
            self._candidates = self._discover_candidates()
            defaults = dict(DEFAULT)
            defaults['segmentation_model'] = self._first_candidate(
                self._candidates['segmentation_models'], 'gripper_seg.pt')
            defaults['object_model'] = self._first_candidate(
                self._candidates['object_models'], 'FastSAM-s.pt')
            defaults['detection_model'] = self._first_candidate(
                self._candidates['detection_models'], 'world',
                DEFAULT['detection_model'], allow_any=False)
            defaults['vla_model_python'] = self._first_candidate(
                self._candidates['vla_model_pythons'], '.venv-vla',
                '.venv-vla/Scripts/python.exe', allow_any=False)
            defaults['vla_checkpoint'] = self._first_candidate(
                self._candidates['vla_checkpoints'], 'hardware_pi05')
            self._value = validate(defaults)

    @staticmethod
    def _first_candidate(candidates, preferred_name, fallback='', allow_any=True):
        for candidate in candidates:
            if preferred_name.lower() in candidate.lower():
                return candidate
        return candidates[0] if candidates and allow_any else fallback

    def _discover_candidates(self):
        segmentation = candidate_files(self.roots, ('*.pt', '*.onnx'))
        checkpoints = set()
        for root in self.roots:
            if not root.exists():
                continue
            for config_path in root.rglob('config.json'):
                if not (config_path.parent / 'model.safetensors').is_file():
                    continue
                try:
                    config = json.loads(config_path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    continue
                images = [
                    feature for key, feature in config.get('input_features', {}).items()
                    if key.startswith('observation.images.') and feature.get('type') == 'VISUAL'
                ]
                if ('joint4' in (config.get('action_feature_names') or [])
                        and len(images) == 1 and config.get('type') == 'pi05'):
                    checkpoints.add(str(config_path.parent.absolute()))
        detectors = [path for path in segmentation
                     if 'world' in Path(path).name.lower()]
        return {
            'segmentation_models': segmentation,
            'object_models': segmentation,
            'detection_models': detectors,
            'vla_model_pythons': candidate_files(self.roots, ('python.exe', 'python3')),
            'vla_checkpoints': sorted(set(checkpoints)),
        }

    def snapshot(self):
        with self._lock:
            models = validate(self._value)
        return {'models': models, 'path': str(self.path), **self._candidates}

    @staticmethod
    def validate(value):
        return validate(value)

    def save(self, value):
        normalized = validate(value)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(
                        'w', encoding='utf-8', dir=self.path.parent, prefix='.gripper-models-',
                        suffix='.json', delete=False) as output:
                    temporary = Path(output.name)
                    json.dump({'version': 1, 'models': normalized}, output, indent=2)
                    output.write('\n')
                os.replace(temporary, self.path)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
            self._value = normalized
            return normalized
