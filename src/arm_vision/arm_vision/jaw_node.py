"""gripper_jaws: wrist camera -> gripper jaw edges, jaw opening, camera homing of the gripper joint.

The calibration (config/gripper_jaws.yaml) is learned from a recording of the gripper opening and
closing: ``ros2 run arm_vision learn_gripper_jaws <recording dir>``. With seg_model the jaws are
found by a custom GPU model, and optional FastSAM weights segment an arbitrary object in the jaw
corridor (docs/10-train-gripper-1.md). If the jaw model cannot load, the classical tracker is used.

  sub  <image_topic>            sensor_msgs/CompressedImage  wrist camera (camera 1)
  sub  /joint_states            sensor_msgs/JointState       motor position of the gripper joint
  sub  <bridge_ns>/armed        std_msgs/Bool                motion allowed
  pub  ~/state                  std_msgs/String (JSON)       edges, gap, camera / motor degrees, homing,
                                                             grip object
  pub  <jog_topic> (/jog)       sensor_msgs/JointState       gripper velocity while Grip object moves it
  srv  ~/home                   std_srvs/Trigger             start camera homing (returns at once)
  srv  ~/abort                  std_srvs/Trigger             stop camera homing
  srv  ~/grip                   std_srvs/SetBool             Grip object on / off (see auto_grip.py)
  uses <bridge_ns>/set_position, /joint_command, <bridge_ns>/set_zero_<joint>
"""

import gc
import json
import math
import os
import threading
import time
from collections import deque
from contextlib import suppress
from pathlib import Path
import sys

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool, Trigger

from .auto_grip import AutoGrip
from .jaw_edges import JawTracker, default_calibration_path, load_calibration, load_templates
from .jaw_homing import CameraHoming, HomingAborted, wait_until


class GripperJaws(Node):
    def __init__(self, **kwargs):
        super().__init__('gripper_jaws', **kwargs)
        param = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self._image_topic = param('image_topic', 'camera/image_raw/compressed')
        self._cal_path = param('calibration_file', '')
        self._bridge_ns = param('bridge_ns', '/nanobee_bridge').rstrip('/')
        rate = float(param('rate', 10.0))
        self._speed = float(param('homing_speed_deg', 10.0))
        self._settle = float(param('settle_s', 0.4))
        self._frames = int(param('homing_frames', 5))
        self._cal = load_calibration(self._cal_path or None)
        try:
            self._templates = load_templates(self._cal, self._cal_path or None)
        except (OSError, ValueError, KeyError) as exc:
            self._templates = None
            self.get_logger().warning(f'jaw shape templates not loaded ({exc}): '
                                      'jaws are found only by the bright gap')
        self._joint = param('joint', self._cal.joint)
        self._homing_params = {
            'open_deg': float(param('open_deg', 30.0)),
            'approach_deg': float(param('approach_deg', 15.0)),
            'margin_deg': float(param('margin_deg', 2.0)),
            'press_deg': float(param('press_deg', 0.5)),
        }
        grip_params = {name: float(param(f'grip_{name}', getattr(AutoGrip, name))) for name in (
            'open_deg', 'closed_deg', 'fast', 'slow', 'slow_px', 'held_px', 'settle_s',
            'vanish_s', 'lost_s', 'stall_deg', 'stall_px', 'moved_px', 'backlash_deg')}
        self._grip = AutoGrip(self._cal.px_per_deg, self._cal.image_size[0], **grip_params)
        self._grip_enabled = False
        self._grip_zeros = 0                     # zero-velocity jog messages still to send
        self._grip_stale_s = float(param('grip_stale_s', 0.5))
        self._tracker = JawTracker(self._cal, self._templates)
        self._segment_params = (
            param('seg_model', ''), param('seg_device', 'cuda:0'), float(param('seg_conf', 0.4)),
            param('fastsam_model', ''), float(param('fastsam_conf', 0.4)))
        configured_python = str(param('seg_python', ''))
        local_python = Path.cwd() / '.venv-vision' / 'Scripts' / 'python.exe'
        self._segment_python = Path(configured_python).expanduser() if configured_python else (
            local_python if local_python.is_file() else Path(sys.executable))
        self._segmenter = None
        self._segmenter_error = None
        self._visual_segmentation = False

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._measurement = None
        self._stamp = 0.0
        self._recent = deque(maxlen=30)          # (monotonic time, measurement)
        self._motor_deg = None
        self._armed = None
        self._homing = {'state': 'idle', 'message': '', 'contact_deg': None, 'time': None}
        self._abort = threading.Event()
        self._thread = None

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        images = MutuallyExclusiveCallbackGroup()
        other = ReentrantCallbackGroup()
        grip = MutuallyExclusiveCallbackGroup()
        self._state_pub = self.create_publisher(String, '~/state', 10)
        self._set_position_pub = self.create_publisher(
            JointState, f'{self._bridge_ns}/set_position', 10)
        self._command_pub = self.create_publisher(JointState, '/joint_command', 10)
        self._jog_pub = self.create_publisher(JointState, param('jog_topic', '/jog'), 10)
        self.create_subscription(CompressedImage, self._image_topic, self._on_image,
                                 qos_profile_sensor_data, callback_group=images)
        self.create_subscription(JointState, '/joint_states', self._on_joint_states, 10,
                                 callback_group=other)
        self.create_subscription(Bool, f'{self._bridge_ns}/armed', self._on_armed, latched,
                                 callback_group=other)
        self._set_zero = self.create_client(
            Trigger, f'{self._bridge_ns}/set_zero_{self._joint}', callback_group=other)
        self.create_service(Trigger, '~/home', self._on_home, callback_group=other)
        self.create_service(Trigger, '~/abort', self._on_abort, callback_group=other)
        self.create_service(SetBool, '~/grip', self._on_grip, callback_group=grip)
        self.create_service(SetBool, '~/segmentation', self._on_segmentation, callback_group=grip)
        self.create_subscription(
            String, '~/model_config', self._on_model_config, latched, callback_group=other)
        self.create_timer(1.0 / rate, self._publish, callback_group=other)
        self.create_timer(1.0 / float(param('grip_rate', 20.0)), self._grip_tick,
                          callback_group=grip)
        self.get_logger().info(
            f'{self._joint} jaws from {self._image_topic}, {self._cal.px_per_deg:.3f} px/deg; '
            'segmentation model is loaded only while Grip mode is enabled')

    def _load_segmenter(self, path, device, conf, fastsam_path, fastsam_conf):
        """GripperSegmenter; relative model paths resolve next to the calibration."""
        if not path:
            return None
        config_dir = os.path.dirname(self._cal_path or default_calibration_path())
        if not os.path.isabs(path):
            path = os.path.join(config_dir, path)
        if fastsam_path and not os.path.isabs(fastsam_path):
            fastsam_path = os.path.join(config_dir, fastsam_path)
        try:
            from .gripper_seg_process import ProcessSegmenter  # noqa: PLC0415
            return ProcessSegmenter(
                self._segment_python, path,
                self._cal_path or default_calibration_path(), device, conf,
                fastsam_path, fastsam_conf)
        except Exception as exc:  # noqa: BLE001 - missing worker / torch / CUDA / file
            self._segmenter_error = str(exc)
            self.get_logger().error(f'segmentation model {path} not loaded: {exc}')
            return None

    def _enable_segmenter(self):
        if self._segmenter is not None:
            return True
        if not self._segment_params[0]:
            self._segmenter_error = 'Select a segmentation model in the Gripper Models section.'
            return False
        self._segmenter_error = None
        self._segmenter = self._load_segmenter(*self._segment_params)
        return self._segmenter is not None

    def _unload_segmenter(self):
        if self._grip_enabled or self._visual_segmentation:
            return
        if self._segmenter is not None:
            self._segmenter.close()
        self._segmenter = None
        gc.collect()
        with suppress(Exception):
            import torch  # noqa: PLC0415 - optional dependency
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------ inputs

    def _on_image(self, msg):
        image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return
        if self._segmenter is not None:
            try:
                result = self._segmenter.measure(image)
            except Exception as exc:  # noqa: BLE001 - surface worker failure and stop safely
                self._segmenter_error = str(exc)
                self.get_logger().error(f'Segmentation worker failed: {exc}')
                self._set_grip(False, f'off: Segmentation worker failed: {exc}')
                return
        else:
            result = self._tracker.update(image, self._motor_deg)
        now = time.monotonic()
        with self._cond:
            self._measurement, self._stamp = result, now
            self._recent.append((now, result))
            self._cond.notify_all()

    def _on_joint_states(self, msg):
        for name, value in zip(msg.name, msg.position):
            if name == self._joint:
                self._motor_deg = math.degrees(value)

    def _on_armed(self, msg):
        self._armed = msg.data

    def _on_model_config(self, message):
        try:
            config = json.loads(message.data)
            if not isinstance(config, dict):
                return
            self._grip.fast = float(config.get('fast_speed_deg_s', self._grip.fast))
            self._grip.slow = float(config.get('slow_speed_deg_s', self._grip.slow))
            if self._grip_enabled:
                self.get_logger().info('Segmentation speeds updated live')
                return
            self._segment_params = (
                str(config.get('seg_model', self._segment_params[0])),
                self._segment_params[1], self._segment_params[2],
                str(config.get('fastsam_model', self._segment_params[3])),
                self._segment_params[4])
            self._segmenter_error = None
        except (TypeError, ValueError, KeyError) as exc:
            self.get_logger().warning(f'Ignoring invalid model_config: {exc}')

    # ------------------------------------------------------------------ state

    def _homing_available(self):
        return (self._set_position_pub.get_subscription_count() > 0
                and self._set_zero.service_is_ready())

    def _publish(self):
        with self._lock:
            m, stamp = self._measurement, self._stamp
            homing = dict(self._homing)
            grip = {**self._grip.to_dict(), 'enabled': self._grip_enabled}
        data = m.to_dict() if m else {'ok': False}
        data.update({
            'age_s': round(time.monotonic() - stamp, 2) if m else None,
            'joint': self._joint,
            'motor_deg': None if self._motor_deg is None else round(self._motor_deg, 2),
            'image_topic': self._image_topic,
            'px_per_deg': self._cal.px_per_deg,
            'calibration_size': list(self._cal.image_size),
            'closing_deficit_deg': (self._cal.learned or {}).get('closing_deficit_deg'),
            'templates': self._templates is not None,
            'detector': 'model' if self._segmenter else 'classical',
            'object_detector': ('fastsam' if self._segmenter and self._segmenter.fastsam
                                else 'none'),
            'model_loaded': self._segmenter is not None,
            'model_error': self._segmenter_error,
            'visual_segmentation': self._visual_segmentation,
            'homing': {**homing, 'available': self._homing_available()},
            'grip': grip,
        })
        self._state_pub.publish(String(data=json.dumps(data)))

    def _set_homing(self, state, message, **extra):
        with self._lock:
            self._homing.update(state=state, message=message, time=time.time(), **extra)
        # rclpy forbids changing the severity at one call site: separate calls.
        if state == 'failed':
            self.get_logger().error(f'camera homing {state}: {message}')
        else:
            self.get_logger().info(f'camera homing {state}: {message}')

    # ------------------------------------------------------------------ services

    def _on_home(self, request, response):
        with self._lock:
            busy = self._thread is not None and self._thread.is_alive()
        if busy:
            response.success, response.message = False, 'camera homing already running'
        elif self._grip_enabled:
            response.success, response.message = False, 'Grip object is on: turn it off first'
        elif not self._homing_available():
            response.success, response.message = False, 'needs the hardware bridge (set_position)'
        elif self._armed is False:
            response.success, response.message = False, 'motion disabled (stopped / not armed)'
        elif self._measurement is None or time.monotonic() - self._stamp > 2.0:
            response.success, response.message = False, 'no camera image'
        elif self._measurement.object:
            response.success, response.message = False, (
                f'{self._measurement.object["label"]} between the jaws: empty the gripper first')
        else:
            self._abort.clear()
            self._set_homing('running', 'starting', contact_deg=None)
            self._thread = threading.Thread(target=self._run_homing, daemon=True)
            self._thread.start()
            response.success, response.message = True, 'camera homing started'
        return response

    def _on_abort(self, request, response):
        running = self._thread is not None and self._thread.is_alive()
        self._abort.set()
        response.success = True
        response.message = 'camera homing aborted' if running else 'camera homing not running'
        return response

    def _on_segmentation(self, request, response):
        if not request.data:
            self._visual_segmentation = False
            self._unload_segmenter()
            response.success, response.message = True, 'Jaws and object segmentation off'
            return response
        if not self._enable_segmenter():
            response.success, response.message = False, (
                f'Segmentation model failed to load: {self._segmenter_error}')
            return response
        self._visual_segmentation = True
        response.success, response.message = True, 'Jaws and object segmentation on'
        return response

    def _on_grip(self, request, response):
        if not request.data:
            self._set_grip(False, 'off')
            response.success, response.message = True, 'Grip object off'
            return response
        busy = self._thread is not None and self._thread.is_alive()
        if busy:
            response.success, response.message = False, 'camera homing is running'
        elif self._armed is False:
            response.success, response.message = False, 'motion disabled (stopped / not armed)'
        elif self._motor_deg is None:
            response.success, response.message = False, f'no position of {self._joint}'
        elif self._measurement is None or time.monotonic() - self._stamp > 2.0:
            response.success, response.message = False, 'no camera image'
        elif not self._enable_segmenter():
            response.success, response.message = False, (
                f'Segmentation model failed to load: {self._segmenter_error}')
        else:
            self._set_grip(True, 'waiting for an object')
            response.success, response.message = True, 'Segmentation grip mode on'
        return response

    # ------------------------------------------------------------------ grip object

    def _set_grip(self, enabled, message):
        with self._lock:
            was = self._grip_enabled
            self._grip.reset()
            self._grip.message = message
            self._grip_enabled = enabled
            self._grip_zeros = 3
        if not enabled:
            self._unload_segmenter()
        if was != enabled:
            self.get_logger().info(f'Grip object {"on" if enabled else "off"}: {message}')

    def _jog(self, deg_per_s):
        self._jog_pub.publish(JointState(name=[self._joint], velocity=[math.radians(deg_per_s)]))

    def _grip_tick(self):
        # Jog only while moving (then a few zero messages): the bridge stops on its own when the
        # messages stop, and other jog users (the dashboard) are not overridden while idle.
        if self._grip_enabled and self._armed is False:
            self._set_grip(False, 'off: motion disabled (STOP)')
        with self._lock:
            enabled, m, stamp = self._grip_enabled, self._measurement, self._stamp
        velocity = 0.0
        if enabled:
            now = time.monotonic()
            fresh = m if m is not None and now - stamp <= self._grip_stale_s else None
            with self._lock:
                velocity = self._grip.update(fresh, self._motor_deg, now)
        if velocity:
            self._jog(velocity)
            self._grip_zeros = 3
        elif self._grip_zeros > 0:
            self._jog(0.0)
            self._grip_zeros -= 1

    # ------------------------------------------------------------------ homing

    def _aborted(self):
        return self._abort.is_set() or self._armed is False or not rclpy.ok()

    def _move(self, deg):
        self._command_pub.publish(JointState(
            name=[self._joint], position=[math.radians(deg)],
            velocity=[math.radians(self._speed)]))
        start = self._motor_deg
        timeout = 3.0 + abs(deg - (start if start is not None else deg)) / self._speed * 2.0
        if not wait_until(lambda: self._motor_deg is not None and abs(self._motor_deg - deg) < 0.15,
                          timeout, aborted=self._aborted):
            raise RuntimeError(f'{self._joint} did not reach {deg:.1f} deg '
                               f'(at {self._motor_deg})')
        wait_until(lambda: False, self._settle, aborted=self._aborted)

    def _set_position(self, deg):
        self._set_position_pub.publish(JointState(name=[self._joint], position=[math.radians(deg)]))
        if not wait_until(lambda: self._motor_deg is not None and abs(self._motor_deg - deg) < 0.15,
                          2.0, aborted=self._aborted):
            raise RuntimeError(f'set_position {deg:.2f} deg not applied (see homing status)')

    def _set_zero_joint(self):
        future = self._set_zero.call_async(Trigger.Request())
        if not wait_until(future.done, 5.0) or not future.result().success:
            raise RuntimeError('set_zero failed: ' + (
                future.result().message if future.done() else 'no reply'))
        wait_until(lambda: self._motor_deg is not None and abs(self._motor_deg) < 0.15, 2.0)

    def _fresh_measure(self):
        since = time.monotonic()
        with self._cond:
            ok = self._cond.wait_for(
                lambda: sum(t > since for t, _ in self._recent) >= self._frames
                or self._abort.is_set(), timeout=5.0)
            frames = [m for t, m in self._recent if t > since]
        if self._abort.is_set():
            raise HomingAborted('aborted')
        if not ok:
            raise RuntimeError('no camera frames')
        good = [m for m in frames if m.ok]
        if len(good) < (len(frames) + 1) // 2:
            return None
        gap = float(np.median([m.gap_px for m in good]))
        closed = sum(m.closed for m in good) > len(good) / 2
        width = good[0].image_size[0] or self._cal.image_size[0]
        jaw_deg = gap / (self._cal.px_per_deg * width / self._cal.image_size[0])
        return gap, jaw_deg, closed

    def _run_homing(self):
        homing = CameraHoming(
            self._move, self._set_position, self._set_zero_joint,
            lambda: self._motor_deg, self._fresh_measure, aborted=self._aborted,
            log=lambda text: self._set_homing('running', text), **self._homing_params)
        try:
            contact, steps = homing.run()
            self._set_homing('done', f'jaws closed, new 0 set ({contact:+.2f} deg in the old '
                             f'zero, {steps} steps)', contact_deg=round(contact, 2))
        except HomingAborted:
            if self._motor_deg is not None and self._armed is not False:
                self._command_pub.publish(JointState(
                    name=[self._joint], position=[math.radians(self._motor_deg)]))
            self._set_homing('aborted', 'stopped by the user or motion disabled')
        except Exception as exc:  # noqa: BLE001 - reported on the dashboard
            self._set_homing('failed', str(exc))


def main(args=None):
    rclpy.init(args=args)
    node = GripperJaws()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node._abort.set()
        if node._grip_enabled:
            node._jog(0.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
