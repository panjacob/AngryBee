"""Synchronize the MoveIt world and host Gazebo motion and STOP."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import math
import time

import rclpy
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import Point, Pose, Quaternion
from moveit_msgs.msg import (AllowedCollisionEntry, CollisionObject, ObjectColor,
                             PlanningScene, PlanningSceneComponents)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.task import Future
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from arm_gazebo.banana import CARRY_LINK, GraspObject, PAD_LINKS, grasp_collision_object
from arm_gazebo.gripper import Gripper
from arm_gazebo.scene import (DEFAULT_SUN, RUBIK_CUBE_START_Y, approach_target, collision_shapes,
                              load_scene, rubik_scene, scene_object, textured_banana)
from arm_gazebo.motion_bridge import MotionBridge


def planning_scene(scene):
    result = PlanningScene(is_diff=True)
    objects = defaultdict(list)
    for name, kind, dimensions, position in collision_shapes(scene):
        if name == 'banana' and scene['banana'].get('dynamic'):
            continue
        objects[name].append((kind, dimensions, position))
    for name, shapes in objects.items():
        obj = CollisionObject(id=name, operation=CollisionObject.ADD)
        obj.header.frame_id = 'world'
        obj.pose.orientation.w = 1.0
        for kind, dimensions, position in shapes:
            obj.primitives.append(SolidPrimitive(
                type=SolidPrimitive.BOX if kind == 'box' else SolidPrimitive.SPHERE,
                dimensions=[float(v) for v in dimensions]))
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = map(float, position)
            pose.orientation.w = 1.0
            obj.primitive_poses.append(pose)
        result.world.collision_objects.append(obj)
        color = ObjectColor(id=name)
        color.color.r, color.color.g, color.color.b, color.color.a = {
            'table': (0.46, 0.29, 0.14, 1.0), 'floor': (0.55, 0.58, 0.62, 1.0),
            'stand': (0.20, 0.31, 0.36, 1.0),
            'banana': (0.98, 0.78, 0.05, 1.0), 'platform': (0.17, 0.63, 0.66, 1.0)}[name]
        result.object_colors.append(color)
    if textured_banana(scene) and not scene['banana'].get('dynamic'):
        pose = Pose()
        pose.orientation.w = 1.
        pose.position.x, pose.position.y, pose.position.z = scene['banana']['position']
        result.world.collision_objects.append(grasp_collision_object(scene, pose))
    return result


def _matrix_entries(matrix, names):
    for name in names:
        if name not in matrix.entry_names:
            matrix.entry_names.append(name)
            for row in matrix.entry_values:
                row.enabled.append(False)
            matrix.entry_values.append(AllowedCollisionEntry(
                enabled=[False] * len(matrix.entry_names)))
def allow_mount_contact(matrix, support, dynamic=False, object_id='banana'):
    """Preserve SRDF rules and add support and target contact pairs."""
    matrix = deepcopy(matrix)
    pairs = [('base_link', 'table', support == 'table')]
    if support == 'stand':
        pairs.append(('base_link', 'stand', True))
    if dynamic:
        pairs.extend((object_id, link, True) for link in PAD_LINKS)
    _matrix_entries(matrix, dict.fromkeys(name for a, b, _ in pairs for name in (a, b)))
    for first, second, allowed in pairs:
        a, b = (matrix.entry_names.index(name) for name in (first, second))
        matrix.entry_values[a].enabled[b] = allowed
        matrix.entry_values[b].enabled[a] = allowed
    return matrix


class SceneManager(Node):
    def __init__(self):
        super().__init__('arm_gazebo')
        scene_path = self.declare_parameter('scene_config', '').value
        cube_start = self.declare_parameter('rubik_cube_start', 'center').value
        seed = self.declare_parameter('rubik_seed', -1).value
        scene = load_scene(scene_path, cube_start=cube_start, rubik_seed=seed)
        self._scene = planning_scene(scene)
        self._support = 'stand' if 'stand' in scene else 'table'
        group = ReentrantCallbackGroup()
        self._apply = self.create_client(ApplyPlanningScene, 'apply_planning_scene')
        self._get = self.create_client(GetPlanningScene, 'get_planning_scene')
        self._cancel = self.create_client(
            CancelGoal, '/arm_controller/fjt/_action/cancel_goal',
            callback_group=group)
        self._gripper_cancel = self.create_client(
            CancelGoal, '/gazebo_gripper_controller/follow_joint_trajectory/_action/cancel_goal',
            callback_group=group)
        self.create_service(Trigger, '~/stop', self._stop, callback_group=group)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._ready = self.create_publisher(Bool, '~/scene_ready', latched)
        self._status = self.create_publisher(String, '~/machine_state', latched)
        self._homing = self.create_publisher(String, '~/homing_status', latched)
        self._homing.publish(String(data='Gazebo: no homing required'))
        self._ready.publish(Bool(data=False))
        self._pending = None
        # Wall clock also works while simulation is paused or before /clock starts.
        self._wall_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self._motion = MotionBridge(self)
        self._object_id = scene_object(scene)
        settings = scene[self._object_id]
        dynamic = settings.get('dynamic', False)
        self._gripper = Gripper(self, settings.get('hold_force_n') if dynamic else None,
                                object_name=self._object_id,
                                hinged=self.declare_parameter('hinged_gripper', False).value)
        self._banana = GraspObject(self, scene, self._gripper) if dynamic else None
        self._banana_synced = None
        self._installed = False
        self.resetting_cube = False
        self._reset_failed = False
        if self._object_id == 'cube':
            self._sun_worker = ThreadPoolExecutor(max_workers=1)
            self._base_scene = load_scene(scene_path)
            self._last_seed = scene.get('rubik_seed')
            if self._last_seed is not None:
                self.get_logger().info(f'Rubik scene seed: {self._last_seed}')
            self._platform_position = None
            self.create_subscription(Pose, '/model/platform/pose', self._platform_pose,
                                     qos_profile_sensor_data)
            self._set_pose = self.create_client(
                SetEntityPose, '/world/tabletop/set_pose', callback_group=group)
            for name in (*RUBIK_CUBE_START_Y, 'random', 'repeat'):
                self.create_service(Trigger, f'~/reset_cube_{name}',
                                    self._cube_reset_callback(name), callback_group=group)
        self.create_timer(2.0, self._sync, clock=self._wall_clock)
        if dynamic:
            self.create_timer(.1, self._refresh_banana)
        self.get_logger().info(
            f'{self._object_id.capitalize()} approach target in world [mm]: ' +
            ', '.join(f'{v*1000:.1f}' for v in approach_target(scene)))

    def _sync(self):
        if self._pending is not None and not self._pending.done():
            return
        if not self._apply.service_is_ready() or not self._get.service_is_ready():
            self._installed = False
            self._banana_synced = None
            self._ready.publish(Bool(data=False))
            self._status.publish(String(data='Waiting for MoveIt planning scene'))
            return
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        self._pending = self._get.call_async(request)
        self._pending.add_done_callback(self._got_matrix)

    def _got_matrix(self, future):
        try:
            diff = deepcopy(self._scene)
            diff.allowed_collision_matrix = allow_mount_contact(
                future.result().scene.allowed_collision_matrix, self._support,
                dynamic=self._banana is not None, object_id=self._object_id)
            self._apply_scene(diff)
        except Exception as exc:
            self.get_logger().error(f'Cannot retrieve collision rules: {exc}')
            self._ready.publish(Bool(data=False))

    def _refresh_banana(self):
        if self._installed and self._apply.service_is_ready() and (
                self._pending is None or self._pending.done()):
            if not self._banana.pose_ready:
                self._ready.publish(Bool(data=False))
                return
            self._apply_scene(PlanningScene(is_diff=True), incremental=True)

    def _apply_scene(self, diff, incremental=False):
        key = self._banana_synced
        if self._banana is not None:
            key = self._banana.collision_update(diff, key)
        if incremental and key == self._banana_synced:
            self._ready.publish(Bool(data=not self.resetting_cube and not self._reset_failed))
            return
        self._pending = self._apply.call_async(ApplyPlanningScene.Request(scene=diff))
        # A platform reset can replace the world while this request is in flight.
        source = self._scene
        self._pending.add_done_callback(
            lambda future: self._applied(future, key) if source is self._scene else None)

    def _applied(self, future, key):
        try:
            success = future.result().success
        except Exception as exc:
            self.get_logger().error(f'Cannot apply tabletop scene: {exc}')
            success = False
        self._installed = success
        if success:
            self._banana_synced = key
            if self._banana is not None:
                # Publish the exact transform accepted by MoveIt. The physical
                # cube can settle in the jaws after this transform is latched.
                self._banana.scene_attachment = (
                    {'position_mm': [1000 * v for v in key[2]], 'orientation_xyzw': key[3]}
                    if key and key[1] == CARRY_LINK else None)
        ready = success and (self._banana is None or (key is not None and self._banana.pose_ready))
        ready = ready and not self.resetting_cube and not self._reset_failed
        self._ready.publish(Bool(data=ready))
        self._status.publish(String(data='Gazebo tabletop ready' if ready else 'Waiting for scene pose'))

    def _cube_reset_callback(self, name):
        async def reset(_request, response):
            return await self._reset_cube(name, response)
        return reset

    async def _wait_until(self, predicate, timeout):
        ready = Future()
        deadline = time.monotonic() + timeout

        def check():
            if not ready.done():
                if predicate():
                    ready.set_result(True)
                elif time.monotonic() >= deadline:
                    ready.set_result(False)

        timer = self.create_timer(.05, check, clock=self._wall_clock)
        try:
            return await ready
        finally:
            self.destroy_timer(timer)

    def _cube_reset_synced(self, target, request_time):
        cube = self._banana
        key = self._banana_synced
        if (not self._installed or not cube.pose_ready or cube.pose_time <= request_time
                or not key or key[:2] != ('cube', 'world')):
            return False
        position = (cube.pose.position.x, cube.pose.position.y, cube.pose.position.z)
        return (math.dist(position, target) < .003 and math.dist(position, key[2]) < .0015
                and abs(cube.pose.orientation.w) > .999 and abs(key[3][3]) > .999)

    def _platform_pose(self, msg):
        p = msg.position
        self._platform_position = (p.x, p.y, p.z)

    async def _move_model(self, name, target):
        request = SetEntityPose.Request(
            entity=Entity(name=name, type=Entity.MODEL),
            pose=Pose(position=Point(x=target[0], y=target[1], z=target[2]),
                      orientation=Quaternion(w=1.)))
        pending = self._set_pose.call_async(request)
        if not await self._wait_until(pending.done, 3.):
            raise TimeoutError(f'Gazebo did not respond to the {name} reset.')
        if not pending.result().success:
            raise RuntimeError(f'Gazebo declined the {name} reset.')

    @staticmethod
    def _configure_sun(sun):
        # The ROS bridge has no Light service. Use this launch's GZ_PARTITION.
        from gz.msgs.boolean_pb2 import Boolean
        from gz.msgs.light_pb2 import Light
        from gz.transport import Node as TransportNode

        light = Light(name='sun', type=Light.DIRECTIONAL, intensity=sun['intensity'],
                      cast_shadows=True, range=10., attenuation_constant=1.,
                      attenuation_linear=1., visualize_visual=True)
        light.pose.position.z = 4.
        light.pose.orientation.w = 1.
        light.direction.x, light.direction.y, light.direction.z = sun['direction']
        for color, value in ((light.diffuse, .9), (light.specular, .1)):
            color.r = color.g = color.b = value
            color.a = 1.
        ok, reply = TransportNode().request('/world/tabletop/light_config', light,
                                            Light, Boolean, 2000)
        if not ok or not reply.data:
            raise RuntimeError('Gazebo did not accept the sun settings.')

    async def _update_environment(self, layout):
        current = self._banana.scene
        target = layout['platform']['center']
        move_platform = self._reset_failed or target != current['platform']['center']
        if move_platform:
            self._platform_position = None
            await self._move_model('platform', target)
            if not await self._wait_until(lambda: self._platform_position is not None
                                          and math.dist(self._platform_position, target) < .001, 2.):
                raise TimeoutError('No matching platform pose from Gazebo.')
        if self._reset_failed or current.get('sun') != layout.get('sun'):
            # Keep ROS callbacks running while waiting for Gazebo transport.
            job = self._sun_worker.submit(self._configure_sun, layout.get('sun', DEFAULT_SUN))
            if not await self._wait_until(job.done, 3.):
                raise TimeoutError('Timed out updating the sun in Gazebo.')
            job.result()
        if move_platform:
            self._scene = planning_scene(layout)
            self._installed = False

    async def _reset_cube(self, name, response):
        jog = self._motion.jog
        if (self.resetting_cube or self._motion.reserved or (jog and jog.busy(time.monotonic()))
                or self._gripper._reserved):
            response.message = 'Wait for arm and gripper motion to finish.'
            return response
        if any(touching for touching, _ in self._gripper.contact):
            response.message = 'Open the gripper and move it clear of the cube before resetting.'
            return response
        if not self._set_pose.service_is_ready() or not self._installed:
            response.message = 'Wait for Gazebo and MoveIt before resetting the episode.'
            return response
        if name == 'repeat' and self._last_seed is None:
            response.message = 'Generate a random scene before repeating it.'
            return response
        try:
            layout = (rubik_scene(self._base_scene, 'random', self._last_seed)
                      if name == 'repeat' else rubik_scene(self._base_scene, name))
        except ValueError as exc:
            response.message = str(exc)
            return response
        self.resetting_cube = True
        self._ready.publish(Bool(data=False))
        target = layout['cube']['position']
        request_time = self._banana._now()
        try:
            # Remove the cube from its previous support before moving the platform.
            await self._move_model('cube', target)
            self._gripper.stop()
            self._banana.clear_grasp_state()
            await self._update_environment(layout)
            if not await self._wait_until(lambda: self._cube_reset_synced(target, request_time), 5.):
                raise TimeoutError('Waiting for the cube and MoveIt collision scene timed out.')
            self._banana.start_cube_episode(layout)
            if 'rubik_seed' in layout:
                self._last_seed = layout['rubik_seed']
                response.message = f'Rubik scene ready (seed {self._last_seed}).'
            else:
                response.message = f'Cube reset to {name}. Choose an arm start preset.'
            response.success = True
        except Exception as exc:
            response.message = f'Episode reset failed: {exc}'
        finally:
            self._reset_failed = not response.success
            self.resetting_cube = False
            if response.success:
                self._ready.publish(Bool(data=True))
                self._status.publish(String(data='Gazebo tabletop ready'))
        return response

    async def _stop(self, _request, response):
        if hasattr(self, '_motion'):
            self._motion.stop()
        if hasattr(self, '_gripper'):
            self._gripper.stop()
        clients = {'Arm': self._cancel}
        if hasattr(self, '_gripper_cancel'):
            clients['Gripper'] = self._gripper_cancel
        # A zero goal id and timestamp cancel all goals. The controller then holds position.
        requests = {}
        errors = []
        for name, client in clients.items():
            if client.service_is_ready():
                requests[name] = client.call_async(CancelGoal.Request())
            else:
                errors.append(f'{name} cancellation service unavailable')
        if not requests:
            response.message = '. '.join(errors)
            return response
        completed = Future()

        def finish():
            if not completed.done():
                completed.set_result(None)

        def request_finished(_future):
            if all(request.done() for request in requests.values()):
                finish()

        timer = self.create_timer(2.0, finish, clock=self._wall_clock,
                                  callback_group=ReentrantCallbackGroup())
        for request in requests.values():
            request.add_done_callback(request_finished)
        try:
            await completed
            for name, request in requests.items():
                if not request.done():
                    errors.append(f'Timed out waiting for {name.lower()} cancellation')
                    continue
                try:
                    if request.result().return_code not in (
                            CancelGoal.Response.ERROR_NONE,
                            CancelGoal.Response.ERROR_UNKNOWN_GOAL_ID,
                            CancelGoal.Response.ERROR_GOAL_TERMINATED):
                        errors.append(f'{name} controller rejected cancellation')
                except Exception as exc:
                    errors.append(f'{name} cancellation failed: {exc}')
        finally:
            self.destroy_timer(timer)
        response.success = not errors
        response.message = '. '.join(errors) if errors else 'Gazebo trajectory cancellation accepted'
        return response


def main(args=None):
    rclpy.init(args=args)
    node = SceneManager()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
