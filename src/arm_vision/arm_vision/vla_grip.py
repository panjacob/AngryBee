"""Real-hardware Pi0.5 gripper controller. Only joint4 is commanded."""

import base64
from collections import deque
from contextlib import suppress
import json
import math
import os
from pathlib import Path
import statistics
import queue
import subprocess
import sys
import threading
import time

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool, Trigger


def bounded_joint4_target(predicted_rad, current_deg, minimum_deg, maximum_deg, max_step_deg):
    if not all(map(math.isfinite, (predicted_rad, current_deg, minimum_deg,
                                  maximum_deg, max_step_deg))):
        raise ValueError('Pi0.5 action and limits must be finite')
    target = min(maximum_deg, max(minimum_deg, math.degrees(predicted_rad)))
    return current_deg + min(max_step_deg, max(-max_step_deg, target - current_deg))


class VlaGripper(Node):
    def __init__(self, **kwargs):
        super().__init__('vla_grip', **kwargs)
        param = self.declare_parameter
        self._image_topic = str(param('image_topic', 'camera/image_raw/compressed').value)
        self._checkpoint = Path(str(param(
            'checkpoint', 'Recordings/runs/rubik_pi05/checkpoints/last/pretrained_model').value))
        self._checkpoint = self._checkpoint.expanduser().absolute()
        model_python = str(param('model_python', '').value)
        self._model_python = (
            Path(os.path.expandvars(os.path.expanduser(model_python))) if model_python else None)
        self._task = str(param('task', 'Pick up the object between the gripper jaws.').value)
        self._bridge_ns = str(param('bridge_ns', '/nanobee_bridge').value).rstrip('/')
        self._joint = str(param('joint', 'joint4').value)
        self._min_deg = float(param('min_deg', 0.0).value)
        self._max_deg = float(param('max_deg', 100.0).value)
        self._max_step_deg = float(param('max_step_deg', 1.5).value)
        self._close_speed = float(param('close_speed_deg_s', 7.5).value)
        self._open_speed = float(param('open_speed_deg_s', 10.0).value)
        self._stop_on_contact = bool(param('stop_on_contact', True).value)
        self._rate = float(param('rate', 5.0).value)
        self._stale_s = float(param('stale_s', 2.5).value)
        if self._min_deg >= self._max_deg or self._max_step_deg <= 0.0 or self._rate <= 0.0:
            raise ValueError('invalid VLA gripper limits or rate')

        self._enabled = False
        self._testing = False
        self._state = 'off'
        self._message = 'VLA Pi0.5 is off'
        self._worker = None
        self._reader = None
        self._messages = queue.Queue()
        self._metadata = None
        self._request_pending = False
        self._events = deque(maxlen=80)
        self._predictions = deque(maxlen=5)
        self._close_votes = 0
        self._open_votes = 0
        self._grip_intent = 'idle'
        self._jaws = None
        self._jaws_stamp = 0.0
        self._image = None
        self._image_stamp = 0.0
        self._joints = {}
        self._joints_stamp = 0.0
        self._current_deg = None
        self._target_deg = None
        self._speed_deg_s = 0.0
        self._raw_prediction_deg = None
        self._smoothed_prediction_deg = None
        self._armed = None
        self._lock = threading.Lock()

        inputs = MutuallyExclusiveCallbackGroup()
        services = ReentrantCallbackGroup()
        self._status_pub = self.create_publisher(String, '~/status', 10)
        self._command_pub = self.create_publisher(JointState, '/joint_command', 10)
        self.create_subscription(
            CompressedImage, self._image_topic, self._on_image,
            qos_profile_sensor_data, callback_group=inputs)
        self.create_subscription(
            JointState, '/joint_states', self._on_joints, 10, callback_group=inputs)
        self.create_subscription(
            String, '/gripper_jaws/state', self._on_jaws, 10, callback_group=inputs)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            Bool, f'{self._bridge_ns}/armed', self._on_armed, latched, callback_group=inputs)
        self.create_service(SetBool, '~/enable', self._on_enable, callback_group=services)
        self.create_service(Trigger, '~/test', self._on_test, callback_group=services)
        self.create_subscription(
            String, '~/model_config', self._on_model_config, latched, callback_group=services)
        self.create_timer(1.0 / 5.0, self._publish, callback_group=services)
        self.create_timer(1.0 / self._rate, self._tick, callback_group=services)
        self.get_logger().info(
            f'VLA Pi0.5 gripper ready; model starts on enable, controls only {self._joint}')

    def _on_model_config(self, message):
        try:
            config = json.loads(message.data)
            if not isinstance(config, dict):
                return
            self._close_speed = float(config.get('close_speed_deg_s', self._close_speed))
            self._open_speed = float(config.get('open_speed_deg_s', self._open_speed))
            self._max_step_deg = float(config.get('max_step_deg', self._max_step_deg))
            smoothing = int(config.get('smoothing_frames', self._predictions.maxlen or 5))
            self._predictions = deque(maxlen=max(1, min(15, smoothing)))
            self._stop_on_contact = bool(config.get('stop_on_contact', self._stop_on_contact))
            if self._enabled:
                self.get_logger().info('VLA jaw motion settings updated live')
                return
            model_python = str(config.get('model_python', '')).strip()
            self._model_python = (
                Path(os.path.expandvars(os.path.expanduser(model_python)))
                if model_python else None)
            checkpoint = str(config.get('checkpoint', '')).strip()
            self._checkpoint = Path(checkpoint).expanduser().absolute() if checkpoint else self._checkpoint
            self._set_status('off', 'VLA model configuration updated')
        except (TypeError, ValueError, KeyError) as exc:
            self.get_logger().warning(f'Ignoring invalid model_config: {exc}')

    def _on_image(self, message):
        with self._lock:
            self._image = base64.b64encode(bytes(message.data)).decode('ascii')
            self._image_stamp = time.monotonic()

    def _on_joints(self, message):
        with self._lock:
            self._joints.update(zip(message.name, (math.degrees(q) for q in message.position)))
            self._joints_stamp = time.monotonic()
            if self._joint in self._joints:
                self._current_deg = self._joints[self._joint]

    def _on_jaws(self, message):
        try:
            state = json.loads(message.data)
            if isinstance(state, dict):
                self._jaws, self._jaws_stamp = state, time.monotonic()
        except (TypeError, ValueError):
            pass

    def _on_armed(self, message):
        self._armed = bool(message.data)
        if self._enabled and not message.data:
            self._stop('off', 'VLA stopped because motion was disabled')

    def _append_log(self, message):
        stamp = time.strftime('%H:%M:%S')
        line = f'[{stamp}] {message}'
        self._events.append(line)
        return line

    def _set_status(self, state, message):
        if state == self._state and message == self._message:
            return
        self._state, self._message = state, message
        line = self._append_log(f'{state}: {message}')
        self.get_logger().info(f'VLA {line}')

    def snapshot(self):
        return {
            'enabled': self._enabled,
            'testing': self._testing,
            'state': self._state,
            'message': self._message,
            'joint': self._joint,
            'checkpoint': str(self._checkpoint),
            'model_loaded': self._metadata is not None,
            'intent': self._grip_intent,
            'current_deg': self._current_deg,
            'target_deg': self._target_deg,
            'speed_deg_s': self._speed_deg_s,
            'raw_prediction_deg': self._raw_prediction_deg,
            'smoothed_prediction_deg': self._smoothed_prediction_deg,
            'log': list(self._events),
        }

    def _publish(self):
        self._status_pub.publish(String(data=json.dumps(self.snapshot())))

    def _on_enable(self, request, response):
        if not request.data:
            self._stop('off', 'VLA Pi0.5 is off')
            response.success, response.message = True, 'VLA Pi0.5 disabled'
            return response
        if self._armed is not True:
            response.success, response.message = False, 'motion disabled (STOP / not armed)'
            self._set_status('error', response.message)
            return response
        if self._joint not in self._joints:
            response.success, response.message = False, f'no position of {self._joint}'
            self._set_status('error', response.message)
            return response
        if self._model_python is None or not self._model_python.is_file():
            response.success, response.message = False, (
                'Set vla_model_python to the Python executable from the LeRobot Pi0.5 environment.')
            self._set_status('error', response.message)
            return response
        if not self._checkpoint.is_file() and not (self._checkpoint / 'config.json').is_file():
            response.success, response.message = False, f'Checkpoint not found: {self._checkpoint}'
            self._set_status('error', response.message)
            return response
        if not self._start_worker():
            response.success, response.message = False, self._message
            return response
        response.success, response.message = True, 'VLA Pi0.5 is loading'
        return response

    def _on_test(self, request, response):
        if self._enabled or self._testing:
            response.success, response.message = False, 'VLA mode is already active; turn it off first.'
            return response
        if self._model_python is None or not self._model_python.is_file():
            response.success, response.message = False, (
                'Set vla_model_python to the Python executable from the LeRobot Pi0.5 environment.')
            self._set_status('error', response.message)
            return response
        if not (self._checkpoint / 'config.json').is_file():
            response.success, response.message = False, f'Checkpoint not found: {self._checkpoint}'
            self._set_status('error', response.message)
            return response
        if not self._start_worker(test_only=True):
            response.success, response.message = False, self._message
            return response
        response.success, response.message = True, 'VLA dry test started; no motion will be commanded.'
        return response

    def _start_worker(self, test_only=False):
        if self._worker is not None and self._worker.poll() is None:
            self._enabled = not test_only
            self._testing = test_only
            return True
        worker_path = Path(__file__).with_name('pi05_grip_worker.py')
        env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1'}
        env.pop('PYTHONPATH', None)
        try:
            command = [str(self._model_python), str(worker_path),
                       str(self._checkpoint.expanduser().absolute())]
            self._append_log('starting: ' + ' '.join(command))
            self._worker = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, env=env)
        except OSError as exc:
            self._set_status('error', f'Cannot start Pi0.5 worker: {exc}')
            return False
        self._enabled = not test_only
        self._testing = test_only
        self._predictions.clear()
        self._close_votes = self._open_votes = 0
        self._grip_intent = 'idle'
        self._metadata = None
        self._request_pending = False
        self._messages = queue.Queue()
        self._reader = threading.Thread(target=self._read_worker, daemon=True)
        self._reader.start()
        threading.Thread(target=self._read_worker_stderr, daemon=True).start()
        self._set_status('loading', 'Loading Pi0.5 weights')
        return True

    def _read_worker(self):
        stream = self._worker.stdout
        while stream:
            line = stream.readline()
            if not line:
                break
            try:
                self._messages.put(json.loads(line))
            except ValueError:
                self.get_logger().error(f'Pi0.5 worker output is not JSON: {line.strip()}')
        self._messages.put({'worker_exit': True, 'returncode': self._worker.poll()})

    def _read_worker_stderr(self):
        for line in self._worker.stderr:
            text = line.rstrip()
            if text:
                self._append_log('worker: ' + text[-1200:])
                self.get_logger().warning('VLA worker: ' + text[-1200:])

    def _tick(self):
        if not self._enabled and not self._testing:
            return
        if self._worker is None or self._worker.poll() is not None:
            self._stop('error', 'Pi0.5 worker exited; check the model log')
            return
        while True:
            try:
                message = self._messages.get_nowait()
            except queue.Empty:
                break
            if isinstance(message, dict) and 'error' in message:
                self._stop('error', message['error'])
                return
            if isinstance(message, dict) and message.get('worker_exit'):
                self._stop('error', f'Pi0.5 worker exited with code {message.get("returncode")}. '
                           'See VLA log below.')
                return
            if isinstance(message, dict) and 'joint4_index' in message:
                self._metadata = message
                self._set_status('ready', f'Pi0.5 ready on {message["device"]}')
                continue
            self._request_pending = False
            self._apply_action(message)
        if self._metadata is None or self._request_pending:
            return
        self._request_action()

    def _request_action(self):
        now = time.monotonic()
        with self._lock:
            image, image_time = self._image, self._image_stamp
            joints, joints_time = dict(self._joints), self._joints_stamp
        if image is None or now - image_time > self._stale_s:
            self._set_status('waiting', 'Waiting for a fresh gripper camera frame')
            return
        if now - joints_time > self._stale_s or self._joint not in joints:
            self._set_status('waiting', f'Waiting for fresh {self._joint} feedback')
            return
        state_names = list(self._metadata['state_names'])
        if state_names:
            missing = [name for name in state_names if name not in joints]
            if missing:
                self._set_status('waiting', f'Missing policy state joints: {", ".join(missing)}')
                return
            state = [math.radians(joints[name]) for name in state_names]
        else:
            state = [math.radians(joints.get(f'joint{index}', 0.0)) for index in range(1, 6)]
            while len(state) < self._metadata['state_size']:
                state.append(0.0)
            state = state[:self._metadata['state_size']]
        request = {'task': self._task, 'state': state, 'image': image}
        try:
            self._worker.stdin.write(json.dumps(request) + '\n')
            self._worker.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            self._stop('error', f'Cannot send to Pi0.5 worker: {exc}')
            return
        self._request_pending = True
        self._set_status('running', 'Predicting joint4 from the gripper camera')

    def _apply_action(self, actions):
        if not isinstance(actions, list) or not actions:
            self._stop('error', 'Pi0.5 returned an invalid action chunk')
            return
        index = self._metadata['joint4_index']
        try:
            predicted = float(actions[0][index])
        except (IndexError, TypeError, ValueError) as exc:
            self._stop('error', f'Pi0.5 returned an invalid joint4 action: {exc}')
            return
        current = self._joints.get(self._joint)
        try:
            raw_target = math.degrees(predicted)
            self._predictions.append(raw_target)
            smoothed = statistics.median(self._predictions)
            self._raw_prediction_deg = raw_target
            self._smoothed_prediction_deg = smoothed
            delta = smoothed - current
            if delta <= -0.25:
                self._close_votes += 1
                self._open_votes = 0
            elif delta >= 0.25:
                self._open_votes += 1
                self._close_votes = 0
            else:
                self._close_votes = max(0, self._close_votes - 1)
                self._open_votes = max(0, self._open_votes - 1)
            if self._close_votes >= 2:
                self._grip_intent = 'close'
            elif self._open_votes >= 4:
                self._grip_intent = 'open'
            if self._grip_intent == 'close':
                target = current - self._max_step_deg
            else:
                target = bounded_joint4_target(
                    math.radians(smoothed), current,
                    self._min_deg, self._max_deg, self._max_step_deg)
            target = min(self._max_deg, max(self._min_deg, target))
            self._current_deg = current
            self._target_deg = target
        except (TypeError, ValueError) as exc:
            self._stop('error', str(exc))
            return
        if self._testing:
            message = (f'dry test passed: predicted {raw_target:.2f} deg, smoothed '
                       f'{smoothed:.2f} deg, intent {self._grip_intent}; '
                       f'bounded target {target:.2f} deg; no command sent')
            self._stop('tested', message)
            return
        if (self._stop_on_contact and self._grip_intent == 'close'
                and time.monotonic() - self._jaws_stamp < self._stale_s
                and self._jaws is not None
                and (self._jaws.get('closed') or (self._jaws.get('object') or {}).get('held'))):
            self._stop('holding', 'Jaw camera confirms contact; VLA holds current joint4 position.')
            return
        speed = self._close_speed if self._grip_intent == 'close' else self._open_speed
        self._speed_deg_s = speed
        self._command_pub.publish(JointState(
            name=[self._joint], position=[math.radians(target)],
            velocity=[math.radians(speed)]))
        self._set_status('running', f'{self._joint} {current:.2f} -> {target:.2f} deg; '
                         f'prediction {raw_target:.2f}, smoothed {smoothed:.2f}, '
                         f'intent {self._grip_intent}')

    def _stop(self, state, message):
        self._enabled = False
        self._testing = False
        self._predictions.clear()
        self._close_votes = self._open_votes = 0
        self._grip_intent = 'idle'
        self._request_pending = False
        self._metadata = None
        worker, self._worker = self._worker, None
        if worker is not None:
            with suppress(BrokenPipeError, OSError, AttributeError):
                worker.stdin.close()
            if worker.poll() is None:
                worker.terminate()
                with suppress(subprocess.TimeoutExpired):
                    worker.wait(timeout=3.0)
        self._set_status(state, message)

    def destroy_node(self):
        self._stop('off', 'VLA Pi0.5 node stopped')
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VlaGripper()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
