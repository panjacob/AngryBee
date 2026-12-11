"""Subprocess worker for GPU gripper segmentation outside the ROS Python DLL environment."""

import argparse
import base64
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--calibration', default='')
    parser.add_argument('--fastsam-model', default='')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--confidence', type=float, default=0.4)
    parser.add_argument('--fastsam-confidence', type=float, default=0.4)
    args = parser.parse_args()

    package_parent = Path(__file__).resolve().parent.parent
    if str(package_parent) not in sys.path:
        sys.path.insert(0, str(package_parent))
    from arm_vision.gripper_seg import GripperSegmenter
    from arm_vision.jaw_edges import load_calibration

    with redirect_stdout(sys.stderr):
        calibration = load_calibration(args.calibration or None)
        segmenter = GripperSegmenter(
            args.model, calibration, device=args.device, conf=args.confidence,
            fastsam_path=args.fastsam_model, fastsam_conf=args.fastsam_confidence)
    print(json.dumps({
        'ready': True,
        'fastsam_error': segmenter.fastsam_error,
    }, allow_nan=False), flush=True)

    for line in sys.stdin:
        try:
            request = json.loads(line)
            encoded = base64.b64decode(request['image'])
            image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('Cannot decode gripper camera image')
            with redirect_stdout(sys.stderr):
                measurement = segmenter.measure(image)
            print(json.dumps({'measurement': measurement.to_dict()}, allow_nan=False), flush=True)
        except Exception as exc:
            print(json.dumps({'error': f'{type(exc).__name__}: {exc}'}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
