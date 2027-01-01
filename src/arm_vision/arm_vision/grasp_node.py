"""Automatic grasping from the wrist camera: find the jaws (OpenCV) and the object (YOLO-World),
servo the arm until the object sits between the jaws, close the gripper and lift.

Subscribes
  <image_topic>        sensor_msgs/Image (bgr8), default camera/image_raw (USB camera 1)
  joint_states         sensor_msgs/JointState
Publishes
  joint_command                 sensor_msgs/JointState  look-then-move steps (NanoBee bridge)
  vision/annotated/compressed   sensor_msgs/CompressedImage  jaws, grasp point, detections
  vision/status                 std_msgs/String (JSON)
Services (std_srvs/Trigger)
  ~/start_grasp  ~/abort  ~/open_gripper  ~/close_gripper
Web page (web_port, default 8090): annotated stream, status and the same buttons.

Sequence of ~/start_grasp
  1. measure the open jaws (grasp point, gap) and the gripper's closing direction (joint4)
  2. find the object, probe each servo joint (probe_deg) to measure the image Jacobian
  3. look-then-move until the object is centred on the grasp point and fill * gap wide
  4. close the gripper until the jaws stop moving in the image (or to gripper_closed_deg)
  5. lift: retrace the approach back to the start pose
Any step can be interrupted with ~/abort, which also holds the arm where it is.
"""

import gc
import json
import math
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from arm_vision.gripper_segmentation import JawParams, JawTracker, segment_jaws
from arm_vision.object_detector import pick_target
from arm_vision.visual_servo import (broyden_update, converged, features, goal_features,
                                     jacobian_from_probes, servo_step)


class Aborted(Exception):
    pass


class GraspFailed(Exception):
    pass


class Observation:
    __slots__ = ('frame_time', 'target', 'detections', 'jaws')

    def __init__(self, frame_time, target, detections, jaws):
        self.frame_time = frame_time
        self.target = target
        self.detections = detections
        self.jaws = jaws


def image_to_bgr(msg):
    if msg.encoding not in ('bgr8', 'rgb8'):
        raise ValueError(f'unsupported encoding {msg.encoding}')
    frame = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
    frame = frame[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else frame.copy()


def annotate(frame, obs, grasp_point, goal_width, state, message):
    vis = frame.copy()
    if obs is not None and obs.jaws is not None:
        mask = obs.jaws.mask > 0
        vis[mask] = (0.55 * vis[mask] + np.array([0, 0, 110])).astype(np.uint8)
        for y, x in obs.jaws.left_edge.items():
            vis[y, x] = (0, 255, 0)
        for y, x in obs.jaws.right_edge.items():
            vis[y, x] = (255, 128, 0)
    if obs is not None:
        for det in obs.detections:
            color = (0, 255, 255) if det is obs.target else (0, 140, 255)
            x1, y1, x2, y2 = (int(v) for v in det.box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
            cv2.putText(vis, f'{det.label} {det.score:.2f}', (x1, max(10, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    if grasp_point is not None:
        gx, gy = (int(round(v)) for v in grasp_point)
        cv2.drawMarker(vis, (gx, gy), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
        if goal_width:
            half = int(goal_width / 2)
            cv2.line(vis, (gx - half, gy + 9), (gx + half, gy + 9), (255, 0, 255), 1)
        if obs is not None and obs.target is not None:
            tx, ty = (int(v) for v in obs.target.center)
            cv2.line(vis, (gx, gy), (tx, ty), (255, 255, 0), 1)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 14), (0, 0, 0), -1)
    cv2.putText(vis, f'{state}: {message}'[:70], (3, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                (255, 255, 255), 1, cv2.LINE_AA)
    return vis


class GraspNode(Node):

    def __init__(self, detector=None, **node_kwargs):
        super().__init__('grasp', **node_kwargs)
        p = self.declare_parameter
        self.image_topic = p('image_topic', 'camera/image_raw').value
        self.prompts = list(p('prompts', ['kiwi', 'kiwi fruit']).value)
        self.model_path = p('model', 'yolov8s-worldv2.pt').value
        self.confidence = float(p('confidence', 0.15).value)
        self.device = p('device', 'cpu').value
        self.image_size = int(p('image_size', 320).value)
        self.jaw_params = JawParams(
            dark_threshold=int(p('dark_threshold', 100).value),
            grasp_depth=float(p('grasp_depth', 0.3).value),
            min_bottom_frac=float(p('jaw_min_bottom_frac', 0.6).value))
        self.servo_joints = list(p('servo_joints', ['joint1', 'joint2', 'joint3']).value)
        self.gripper_joint = p('gripper_joint', 'joint4').value
        self.fill = float(p('fill', 0.75).value)
        self.center_tol = float(p('center_tolerance_px', 8.0).value)
        self.width_tol = float(p('width_tolerance_px', 6.0).value)
        self.gain = float(p('gain', 0.6).value)
        self.damping = float(p('damping', 2.0).value)
        self.max_step = float(p('max_step_deg', 3.0).value)
        self.probe_deg = float(p('probe_deg', 3.0).value)
        self.max_travel = float(p('max_travel_deg', 60.0).value)
        self.max_iterations = int(p('max_iterations', 60).value)
        self.speed = float(p('servo_speed_deg_s', 15.0).value)
        self.lift_speed = float(p('lift_speed_deg_s', 10.0).value)
        self.settle = float(p('settle_s', 0.3).value)
        self.position_tol = float(p('position_tolerance_deg', 0.5).value)
        self.samples = int(p('samples', 3).value)
        self.gripper_speed = float(p('gripper_speed_deg_s', 30.0).value)
        self.gripper_open_deg = float(p('gripper_open_deg', float('nan')).value)
        self.gripper_closed_deg = float(p('gripper_closed_deg', float('nan')).value)
        self.close_direction = int(p('gripper_close_direction', 0).value)
        self.gripper_step = float(p('gripper_step_deg', 10.0).value)
        self.gripper_max_travel = float(p('gripper_max_travel_deg', 360.0).value)
        self.squeeze_deg = float(p('gripper_squeeze_deg', 5.0).value)
        self.web_host = p('web_host', '0.0.0.0').value
        self.web_port = int(p('web_port', 8090).value)
        self._enabled = bool(p('perception_enabled', True).value)

        self._detector = detector
        self._detector_state = 'off' if detector is None else 'ready'
        self._tracker = JawTracker(self.jaw_params)
        self._cond = threading.Condition()
        self._frame = None
        self._frame_time = 0.0
        self._obs = None
        self._jpeg = None
        self._jpeg_seq = 0
        self._joints = {}
        self._joints_time = 0.0
        self._abort = threading.Event()
        self._busy = threading.Lock()
        self._running = True
        self._state, self._message = 'idle', (
            'Ready.' if detector is not None else
            'Detector loads when segmentation is enabled.' if not self._enabled else
            'Loading detector...')
        self._status = {}
        self._grasp_point = None
        self._gap_open = None
        self._goal_width = None
        self._closing_dir = self.close_direction or None
        self._gripper_open_pos = None

        self._cmd_pub = self.create_publisher(JointState, 'joint_command', 10)
        self._jpeg_pub = self.create_publisher(
            CompressedImage, 'vision/annotated/compressed', qos_profile_sensor_data)
        self._status_pub = self.create_publisher(String, 'vision/status', 10)
        self.create_subscription(Image, self.image_topic, self._on_image, qos_profile_sensor_data)
        self.create_subscription(JointState, 'joint_states', self._on_joints, 10)
        for name, action in (('start_grasp', self.start_grasp), ('abort', self.abort),
                             ('open_gripper', self.open_gripper),
                             ('close_gripper', self.close_gripper)):
            self.create_service(Trigger, f'~/{name}',
                                lambda req, res, action=action: self._trigger(action, res))
        self.create_service(SetBool, '~/enable',
                            lambda req, res: self._trigger(lambda: self.set_enabled(req.data), res))
        self.create_service(SetBool, '~/grip_mode',
                            lambda req, res: self._trigger(
                                lambda: self.set_grip_mode(req.data), res))
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '~/model_config', self._on_model_config, latched)
        self.create_timer(0.5, self._publish_status)
        self._perception = threading.Thread(target=self._perception_loop, daemon=True)
        self._perception.start()
        self._server = None
        if self.web_port > 0:
            self._start_web()

    # ------------------------------------------------------------------ inputs

    def _on_image(self, msg):
        try:
            frame = image_to_bgr(msg)
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=10.0)
            return
        with self._cond:
            self._frame, self._frame_time = frame, time.monotonic()
            self._cond.notify_all()

    def _on_joints(self, msg):
        with self._cond:
            for name, pos in zip(msg.name, msg.position):
                self._joints[name] = math.degrees(pos)
            self._joints_time = time.monotonic()
            self._cond.notify_all()

    def _load_detector(self):
        """Load YOLO-World on first use (~15 s, ~1 GB RAM), in the perception thread."""
        self._detector_state = 'loading'
        self._set(self._state if self._busy.locked() else 'idle', 'Loading detector...')
        try:
            from arm_vision.object_detector import OpenVocabDetector
            self._detector = OpenVocabDetector(self.model_path, self.prompts, self.confidence,
                                               self.image_size, self.device)
            self._detector_state = 'ready'
            if not self._busy.locked():
                self._set('idle', f'Ready. Looking for {", ".join(self.prompts)}.')
        except Exception as exc:  # missing ultralytics, no network for the weights, ...
            self._detector_state = 'error'
            self.get_logger().error(f'Object detector unavailable: {exc}')
            self._set('error', f'Detector unavailable: {exc}')
        with self._cond:
            self._cond.notify_all()

    def _on_model_config(self, message):
        try:
            config = json.loads(message.data)
            if self._busy.locked() or self._enabled:
                self.get_logger().warning('Ignoring model_config while Object detection mode is active')
                return
            model = str(config.get('model', '')).strip()
            prompts = str(config.get('prompts', '')).strip()
            if model:
                self.model_path = model
            if prompts:
                self.prompts = [value.strip() for value in prompts.split(',') if value.strip()]
            self._detector = None
            self._detector_state = 'off'
            self._status = {}
        except (TypeError, ValueError, KeyError) as exc:
            self.get_logger().warning(f'Ignoring invalid model_config: {exc}')

    def set_grip_mode(self, enabled):
        if enabled:
            ok, message = self.set_enabled(True)
            if not ok:
                return ok, message
            if not self._busy.locked():
                ok, message = self.start_grasp()
            return ok, 'Object detection mode on; ' + message
        self.abort()
        with self._cond:
            self._enabled = False
            self._obs = None
            self._detector = None
            self._detector_state = 'off'
            self._cond.notify_all()
        gc.collect()
        with suppress(Exception):
            import torch  # noqa: PLC0415 - optional heavy dependency
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self._set('idle', 'Object detection mode off.')
        return True, 'Object detection mode off'

    def set_enabled(self, enabled):
        """Switch perception (detection, segmentation, annotated stream) on or off."""
        if not enabled and self._busy.locked():
            return False, 'A grasp/gripper operation needs the camera; abort it first.'
        with self._cond:
            if enabled and not self._enabled:
                self._tracker.reset()
            self._enabled = enabled
            if not enabled:
                self._obs = None
            self._cond.notify_all()
        if not self._busy.locked() and self._state != 'error':
            self._set('idle', 'Segmentation on.' if enabled else 'Segmentation off.')
        return True, f'Segmentation {"enabled" if enabled else "disabled"}.'

    def _perception_loop(self):
        seen = 0.0
        previous = None
        while self._running:
            with self._cond:
                self._cond.wait_for(lambda: (self._enabled and self._frame_time > seen)
                                    or not self._running, 1.0)
                if not self._running:
                    return
                if not self._enabled or self._frame_time <= seen:
                    continue
                frame, seen = self._frame, self._frame_time
            if self._detector is None and self._detector_state == 'off':
                self._load_detector()
                continue
            detections = self._detector.detect(frame) if self._detector else []
            target = pick_target(detections, previous)
            previous = target
            boxes = [d.box for d in detections]
            jaws = self._tracker.update(frame, exclude=boxes)
            obs = Observation(seen, target, detections, jaws)
            grasp = self._grasp_point or self._tracker.grasp_point
            vis = annotate(frame, obs, grasp, self._goal_width, self._state, self._message)
            ok, jpeg = cv2.imencode('.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self._cond:
                if not self._enabled:
                    continue
                self._obs = obs
                if ok:
                    self._jpeg, self._jpeg_seq = jpeg.tobytes(), self._jpeg_seq + 1
                self._cond.notify_all()
            if ok:
                try:
                    if self._jpeg_pub.get_subscription_count():
                        out = CompressedImage(format='jpeg', data=jpeg.tobytes())
                        out.header.stamp = self.get_clock().now().to_msg()
                        self._jpeg_pub.publish(out)
                except Exception:  # context shut down (Ctrl-C) while we were processing
                    if not self._running or not rclpy.ok():
                        return
                    raise

    # ------------------------------------------------------------------ status

    def _set(self, state, message, **extra):
        self._state, self._message = state, message
        self._status = {**self._status, **extra}
        # rclpy requires a fixed severity at each logging call site.
        if state == 'error':
            self.get_logger().error(f'[{state}] {message}')
        else:
            self.get_logger().info(f'[{state}] {message}')

    def status(self):
        obs = self._obs
        target = None
        if obs is not None and obs.target is not None:
            t = obs.target
            target = {'label': t.label, 'score': round(t.score, 3),
                      'box': [round(v, 1) for v in t.box]}
        grasp = self._grasp_point or self._tracker.grasp_point
        return {'state': self._state, 'message': self._message, 'busy': self._busy.locked(),
                'enabled': self._enabled, 'detector': self._detector_state,
                'target': target,
                'grasp_point': [round(v, 1) for v in grasp] if grasp else None,
                'jaw_gap_px': round(self._tracker.gap_px, 1) if self._tracker.gap_px else None,
                'goal_width_px': round(self._goal_width, 1) if self._goal_width else None,
                'prompts': self.prompts, **self._status}

    def _publish_status(self):
        self._status_pub.publish(String(data=json.dumps(self.status())))

    # ------------------------------------------------------------------ commands

    def _trigger(self, action, response):
        response.success, response.message = action()
        return response

    def _run_async(self, name, job):
        if name == 'grasp' and self._detector_state == 'error':
            return False, 'Object detector unavailable; see the node log.'
        if not self._busy.acquire(blocking=False):
            return False, 'Busy; abort the current operation first.'
        self._abort.clear()
        with self._cond:  # every operation watches the camera
            if not self._enabled:
                self._tracker.reset()
            self._enabled = True
            self._cond.notify_all()

        def run():
            try:
                job()
            except Aborted:
                self._hold()
                self._set('aborted', 'Aborted; arm holds its position.')
            except GraspFailed as exc:
                self._hold()
                self._set('error', str(exc))
            except Exception as exc:
                self._hold()
                self.get_logger().error(f'{name} failed: {exc!r}')
                self._set('error', f'{name} failed: {exc}')
            finally:
                self._busy.release()
        threading.Thread(target=run, daemon=True).start()
        return True, f'{name} started'

    def start_grasp(self):
        return self._run_async('grasp', self._grasp)

    def open_gripper(self):
        return self._run_async('gripper', self._open_gripper)

    def close_gripper(self):
        return self._run_async('gripper', lambda: self._close_gripper(None))

    def abort(self):
        if not self._busy.locked():
            return True, 'Nothing to abort.'
        self._abort.set()
        self._hold()
        return True, 'Abort requested.'

    # ------------------------------------------------------------------ motion

    def _check(self):
        if self._abort.is_set() or not self._running:
            raise Aborted()

    def _current(self, names=None, max_age=0.5):
        with self._cond:
            if time.monotonic() - self._joints_time > max_age:
                raise GraspFailed('No fresh joint_states; is the arm bridge running?')
            names = names or list(self._joints)
            missing = [n for n in names if n not in self._joints]
            if missing:
                raise GraspFailed(f'Joints {missing} missing from joint_states.')
            return {n: self._joints[n] for n in names}

    def _hold(self):
        try:
            current = self._current()
        except GraspFailed:
            return
        msg = JointState(name=list(current), position=[math.radians(v) for v in current.values()])
        msg.header.stamp = self.get_clock().now().to_msg()
        self._cmd_pub.publish(msg)

    def _move(self, targets, speed):
        """Move the given joints [deg] and wait until they are there and the image is fresh."""
        self._check()
        start = self._current(list(targets))
        msg = JointState(name=list(targets), position=[math.radians(v) for v in targets.values()],
                         velocity=[math.radians(speed)] * len(targets))
        msg.header.stamp = self.get_clock().now().to_msg()
        self._cmd_pub.publish(msg)
        distance = max(abs(targets[n] - start[n]) for n in targets)
        deadline = time.monotonic() + distance / speed * 2.0 + 3.0
        while True:
            self._check()
            current = self._current(list(targets))
            if all(abs(current[n] - targets[n]) <= self.position_tol for n in targets):
                break
            if time.monotonic() > deadline:
                raise GraspFailed('The arm did not reach the commanded position (stopped, at a '
                                  'limit or not homed?). Press START on the arm panel if stopped.')
            time.sleep(0.05)
        time.sleep(self.settle)
        return self._current(list(targets))

    def _observations(self, count, timeout=5.0):
        """count observations of frames taken after now."""
        after = time.monotonic()
        result = []
        deadline = after + timeout
        while len(result) < count:
            self._check()
            with self._cond:
                self._cond.wait_for(lambda: self._obs is not None and self._obs.frame_time > after,
                                    0.2)
                obs = self._obs
            if obs is not None and obs.frame_time > after:
                result.append(obs)
                after = obs.frame_time
            elif time.monotonic() > deadline:
                raise GraspFailed('No camera images; is the camera running?')
        return result

    def _measure_target(self):
        """Median feature vector of fresh frames, or None when the target is not visible."""
        feats, boxes = [], []
        for obs in self._observations(self.samples):
            if obs.target is not None:
                feats.append(features(obs.target.center, obs.target.width, self._grasp_point))
                boxes.append(obs.target.box)
        if len(feats) * 2 < self.samples:
            return None, None
        return np.median(feats, axis=0), tuple(np.median(boxes, axis=0))

    def _measure_jaws(self, exclude=None, count=None):
        points, gaps = [], []
        for obs in self._observations(count or self.samples):
            frame_jaws = obs.jaws
            if exclude is not None:
                with self._cond:
                    frame = self._frame
                frame_jaws = segment_jaws(frame, self.jaw_params, [exclude])
            if frame_jaws is not None and frame_jaws.found:
                points.append(frame_jaws.grasp_point)
                gaps.append(frame_jaws.gap_px)
        if len(points) * 2 < (count or self.samples):
            return None, None
        return tuple(np.median(points, axis=0)), float(np.median(gaps))

    # ------------------------------------------------------------------ gripper

    def _calibrate_gripper(self):
        """Closing direction of the gripper joint from the jaw gap in the image."""
        if self._closing_dir:
            return
        g = self.gripper_joint
        q = self._current([g])[g]
        _, gap0 = self._measure_jaws()
        if gap0 is None:
            raise GraspFailed('Jaws not visible; cannot find the closing direction.')
        self._set('calibrating', 'Finding the gripper closing direction...')
        travel, gap = 0.0, gap0
        while abs(gap - gap0) < 3.0 and travel < 4 * self.gripper_step:
            travel += self.gripper_step
            self._move({g: q + travel}, self.gripper_speed)
            _, gap = self._measure_jaws()
            if gap is None:
                break
        self._move({g: q}, self.gripper_speed)
        if gap is None or abs(gap - gap0) < 3.0:
            raise GraspFailed(f'Moving {g} did not change the jaw gap; set gripper_close_direction.')
        self._closing_dir = 1 if gap < gap0 else -1
        self.get_logger().info(f'{g}: closing direction {self._closing_dir:+d} '
                               f'({(gap - gap0) / travel:+.2f} px/deg)')

    def _open_gripper(self):
        g = self.gripper_joint
        if math.isfinite(self.gripper_open_deg):
            target = self.gripper_open_deg
        elif self._gripper_open_pos is not None:
            target = self._gripper_open_pos
        else:
            self._set('idle', 'Open position unknown: set gripper_open_deg or grasp once.')
            return
        self._set('gripper', 'Opening...')
        self._move({g: target}, self.gripper_speed)
        self._set('idle', 'Gripper open.')

    def _close_gripper(self, target_box):
        """Close until the jaws stop moving in the image (contact), then squeeze a little."""
        g = self.gripper_joint
        self._set('closing', 'Closing the gripper...')
        if math.isfinite(self.gripper_closed_deg):
            self._move({g: self.gripper_closed_deg}, self.gripper_speed / 2)
            self._set('closing', 'Gripper closed.')
            return
        if not self._closing_dir:
            raise GraspFailed('Closing direction unknown; set gripper_close_direction or '
                              'gripper_closed_deg, or run a grasp first.')
        q = self._current([g])[g]
        if self._gripper_open_pos is None:
            self._gripper_open_pos = q
        _, gap = self._measure_jaws(target_box)
        travel, stalled, step = 0.0, 0, self.gripper_step
        while travel < self.gripper_max_travel:
            travel += step
            self._move({g: q + self._closing_dir * travel}, self.gripper_speed / 2)
            _, new_gap = self._measure_jaws(target_box)
            if gap is not None and new_gap is not None and new_gap > gap - 1.0:
                stalled += 1
                if stalled >= 2:
                    break
            else:
                stalled = 0
            gap = new_gap if new_gap is not None else gap
            self._set('closing', f'Closing: travel {travel:.0f} deg, jaw gap '
                      f'{"?" if gap is None else f"{gap:.0f} px"}')
        self._move({g: q + self._closing_dir * (travel + self.squeeze_deg)}, self.gripper_speed / 4)

    # ------------------------------------------------------------------ grasp

    def _grasp(self):
        self._status = {}
        self._grasp_point = self._goal_width = None
        deadline = time.monotonic() + 180.0
        if self._detector is None:
            self._set('checking', 'Waiting for the detector to load...')
        while self._detector is None:
            self._check()
            if self._detector_state == 'error' or time.monotonic() > deadline:
                raise GraspFailed('Object detector unavailable; see the node log.')
            time.sleep(0.5)
        joints = self.servo_joints
        self._set('checking', 'Measuring the jaws...')
        start = self._current(joints + [self.gripper_joint])
        if math.isfinite(self.gripper_open_deg):
            self._open_gripper()
        self._gripper_open_pos = self._current([self.gripper_joint])[self.gripper_joint]
        self._calibrate_gripper()
        grasp_point, gap = self._measure_jaws(count=max(5, self.samples))
        if grasp_point is None:
            raise GraspFailed('Gripper jaws not found in the image (check dark_threshold).')
        self._grasp_point, self._gap_open = grasp_point, gap
        self._goal_width = self.fill * gap
        goal = goal_features(gap, self.fill)

        f0, _ = self._measure_target()
        if f0 is None:
            raise GraspFailed(f'No {self.prompts[0]} visible in camera 1.')
        self._set('calibrating', 'Probing joints for the image Jacobian...')
        q0 = {n: start[n] for n in joints}
        probes = []
        for n in joints:
            for sign in (1, -1):
                dq = sign * self.probe_deg
                self._move({**q0, n: q0[n] + dq}, self.speed)
                f, _ = self._measure_target()
                if f is not None:
                    break
            self._move(q0, self.speed)
            if f is None:
                raise GraspFailed(f'Lost the target while probing {n}; lower probe_deg.')
            probes.append((dq, f))
        f0, box = self._measure_target()
        if f0 is None:
            raise GraspFailed('Lost the target after probing.')
        jac = jacobian_from_probes(f0, probes)
        self.get_logger().info('Image Jacobian [px/deg]:\n' + np.array2string(jac, precision=2))

        history = [dict(q0)]
        q, f, lost = dict(q0), f0, 0
        last_error = f0 - goal
        for iteration in range(1, self.max_iterations + 1):
            self._check()
            if f is None:
                lost += 1
                near = converged(last_error, 2 * self.center_tol, 2 * self.width_tol)
                if lost >= 3 or near:
                    if near:
                        break
                    raise GraspFailed('Target lost during the approach.')
                f, box = self._measure_target()
                continue
            lost = 0
            error = f - goal
            last_error = error
            self._set('approaching', f'step {iteration}: error x {error[0]:+.0f} y {error[1]:+.0f}'
                      f' width {error[2]:+.0f} px', error_px=[round(float(e), 1) for e in error],
                      iteration=iteration)
            if converged(error, self.center_tol, self.width_tol):
                break
            dq = servo_step(jac, error, self.gain, self.damping, self.max_step)
            target = {n: float(np.clip(q[n] + d, q0[n] - self.max_travel, q0[n] + self.max_travel))
                      for n, d in zip(joints, dq)}
            reached = self._move(target, self.speed)
            moved = np.array([reached[n] - q[n] for n in joints])
            q = reached
            history.append(dict(q))
            f_new, new_box = self._measure_target()
            if f_new is not None:
                jac = broyden_update(jac, moved, f_new - f)
                box = new_box
            f = f_new
        else:
            raise GraspFailed('Did not converge within max_iterations; arm holds its position.')

        self._close_gripper(box)
        self._set('lifting', 'Lifting...')
        for waypoint in reversed(history[:-1]):
            self._move(waypoint, self.lift_speed)
        self._set('done', 'Grasp complete.')

    # ------------------------------------------------------------------ web

    def _start_web(self):
        try:
            self._server = ThreadingHTTPServer((self.web_host, self.web_port), make_handler(self))
        except OSError as exc:
            self.get_logger().error(f'Web page on port {self.web_port} unavailable: {exc}')
            return
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.get_logger().info(f'Grasp page at http://localhost:{self.web_port}')

    def wait_jpeg(self, seq, timeout):
        with self._cond:
            self._cond.wait_for(lambda: self._jpeg_seq != seq or not self._running, timeout)
            return self._jpeg_seq, self._jpeg

    def destroy_node(self):
        self._running = False
        self._abort.set()
        with self._cond:
            self._cond.notify_all()
        if self._server is not None:
            self._server.shutdown()
        if self._perception is not threading.current_thread():
            self._perception.join(timeout=5.0)
        super().destroy_node()


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Auto grasp</title>
<style>body{font-family:sans-serif;background:#16181c;color:#ddd;margin:16px}
img{width:640px;max-width:100%;image-rendering:pixelated;border:1px solid #444}
button{font-size:16px;margin:4px;padding:8px 14px}#abort{background:#c33;color:#fff}
pre{background:#222;padding:8px;max-width:640px;white-space:pre-wrap}</style></head><body>
<h2>Auto grasp &mdash; camera 1</h2><img src="annotated.mjpg"><div>
<button onclick="cmd('start_grasp')">Start grasp</button>
<button id="abort" onclick="cmd('abort')">Abort</button>
<button onclick="cmd('open_gripper')">Open gripper</button>
<button onclick="cmd('close_gripper')">Close gripper</button>
<button onclick="cmd('enable_segmentation')">Segmentation on</button>
<button onclick="cmd('disable_segmentation')">Segmentation off</button></div>
<div id="reply"></div><pre id="status"></pre>
<script>
async function cmd(n){const r=await fetch(n,{method:'POST'});
document.getElementById('reply').textContent=(await r.json()).message}
setInterval(async()=>{try{const r=await fetch('status');
document.getElementById('status').textContent=JSON.stringify(await r.json(),null,1)}catch(e){}},500)
</script></body></html>"""


def make_handler(node):
    actions = {'/start_grasp': node.start_grasp, '/abort': node.abort,
               '/open_gripper': node.open_gripper, '/close_gripper': node.close_gripper,
               '/enable_segmentation': lambda: node.set_enabled(True),
               '/disable_segmentation': lambda: node.set_enabled(False)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, kind='application/json'):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split('?')[0]
            if path == '/':
                self._send(200, PAGE, 'text/html; charset=utf-8')
            elif path == '/status':
                self._send(200, json.dumps(node.status()))
            elif path == '/annotated.jpg':
                _, jpeg = node.wait_jpeg(-1, 0)
                if jpeg is None:
                    self._send(503, '{"error": "no frame yet"}')
                else:
                    self._send(200, jpeg, 'image/jpeg')
            elif path == '/annotated.mjpg':
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                seq = -1
                try:
                    while node._running:
                        new_seq, jpeg = node.wait_jpeg(seq, 2.0)
                        if new_seq == seq or jpeg is None:
                            continue
                        seq = new_seq
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                         + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
            else:
                self._send(404, '{"error": "not found"}')

        def do_POST(self):
            action = actions.get(self.path.split('?')[0])
            if action is None:
                self._send(404, '{"error": "not found"}')
                return
            ok, message = action()
            self._send(200 if ok else 409, json.dumps({'success': ok, 'message': message}))

    return Handler


def main(args=None):
    rclpy.init(args=args)
    node = GraspNode()
    executor = MultiThreadedExecutor()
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
