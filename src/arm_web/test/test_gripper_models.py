import json

from arm_web.gripper_models import GripperModels


def test_gripper_models_persist_and_validate(tmp_path):
    path = tmp_path / 'gripper_models.json'
    settings = GripperModels(path, roots=(tmp_path,))
    selected = {
        'segmentation_model': 'jaw.pt',
        'object_model': 'sam.pt',
        'detection_model': 'world.pt',
        'detection_prompts': 'kiwi,apple',
        'vla_model_python': 'D:/models/python.exe',
        'vla_checkpoint': 'D:/models/pi05',
        'vla_close_speed_deg_s': 7.5,
        'vla_open_speed_deg_s': 10.0,
        'vla_max_step_deg': 1.5,
        'vla_smoothing_frames': 5,
        'vla_stop_on_contact': True,
        'segmentation_fast_speed_deg_s': 20.0,
        'segmentation_slow_speed_deg_s': 6.0,
    }

    assert settings.save(selected) == selected
    assert GripperModels(path).snapshot()['models'] == selected
    assert json.loads(path.read_text())['models'] == selected


def test_gripper_models_discover_checkpoints_and_weights(tmp_path):
    (tmp_path / 'jaw.pt').write_bytes(b'model')
    (tmp_path / 'yolov8s-worldv2.pt').write_bytes(b'detector')
    python = tmp_path / 'venv' / 'Scripts'
    python.mkdir(parents=True)
    (python / 'python.exe').write_bytes(b'python')
    checkpoint = tmp_path / 'run' / 'pretrained_model'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'config.json').write_text(json.dumps({
        'type': 'pi05',
        'action_feature_names': ['joint1', 'joint2', 'joint3', 'joint4', 'joint5'],
        'input_features': {'observation.images.wrist': {'type': 'VISUAL', 'shape': [3, 480, 640]}},
    }))
    (checkpoint / 'model.safetensors').write_bytes(b'weights')

    found = GripperModels(tmp_path / 'settings.json', roots=(tmp_path,)).snapshot()
    assert str((tmp_path / 'jaw.pt').resolve()) in found['segmentation_models']
    assert str((tmp_path / 'yolov8s-worldv2.pt').resolve()) in found['detection_models']
    assert str(checkpoint.resolve()) in found['vla_checkpoints']
    assert str((python / 'python.exe').resolve()) in found['vla_model_pythons']
