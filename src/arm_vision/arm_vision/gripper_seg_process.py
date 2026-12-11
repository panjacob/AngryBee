"""Synchronous protocol client for the isolated gripper segmentation worker."""

import base64
from collections import deque
import json
from pathlib import Path
import queue
import subprocess
import threading
import time

import cv2

from .jaw_edges import JawMeasurement


class ProcessMeasurement:
    def __init__(self, data):
        self._data = data
        self.ok = bool(data['ok'])
        self.gap_px = data.get('gap_px')
        self.jaw_deg = data.get('jaw_deg')
        self.closed = bool(data.get('closed'))
        self.rows_valid = (data.get('rows') or [0, 0])[0]
        self.rows_total = (data.get('rows') or [0, 0])[1]
        self.edges = data.get('edges') or []
        self.image_size = tuple(data.get('image') or (0, 0))
        self.source = data.get('source', 'model')
        self.score = data.get('score')
        self.object = data.get('object')
        self.shape_ok = bool(data.get('shape_ok'))

    def to_dict(self, every=2, digits=1):
        return self._data


class ProcessSegmenter:
    def __init__(self, python, model, calibration, device, confidence,
                 fastsam_model, fastsam_confidence, timeout=180.0):
        worker_path = Path(__file__).with_name('gripper_seg_worker.py')
        args = [
            str(python), str(worker_path), '--model', str(model),
            '--calibration', str(calibration or ''), '--device', str(device),
            '--confidence', str(confidence), '--fastsam-model', str(fastsam_model or ''),
            '--fastsam-confidence', str(fastsam_confidence),
        ]
        self.process = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=None)
        self.replies = queue.Queue()
        self.logs = deque(maxlen=80)
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        ready = self.replies.get(timeout=timeout)
        if 'error' in ready:
            raise RuntimeError(ready['error'])
        if not ready.get('ready'):
            raise RuntimeError('Segmentation worker did not report ready state.')
        self.fastsam_error = ready.get('fastsam_error')
        self.fastsam = self.fastsam_error is None and bool(fastsam_model)

    def _read_stdout(self):
        for line in self.process.stdout:
            try:
                self.replies.put(json.loads(line))
            except ValueError:
                self.logs.append(line.rstrip())
        try:
            code = self.process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            code = self.process.poll()
        details = '\n'.join(list(self.logs)[-12:])
        self.replies.put({'error':
            f'Segmentation worker exited ({code}).' + (f'\n{details}' if details else '')})

    def _read_stderr(self):
        for line in self.process.stderr:
            text = line.rstrip()
            if text:
                self.logs.append(text)

    def measure(self, image, timeout=30.0):
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError('Cannot encode gripper image for Segmentation worker.')
        request = {'image': base64.b64encode(bytes(encoded)).decode('ascii')}
        self.process.stdin.write(json.dumps(request) + '\n')
        self.process.stdin.flush()
        response = self.replies.get(timeout=timeout)
        if 'error' in response:
            raise RuntimeError(response['error'])
        return ProcessMeasurement(response['measurement'])

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3.0)
