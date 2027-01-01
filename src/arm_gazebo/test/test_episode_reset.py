"""Reset returns success only after observing the new cube in Gazebo and MoveIt."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from geometry_msgs.msg import Point, Pose, Quaternion
from ros_gz_interfaces.srv import SetEntityPose
from std_srvs.srv import Trigger

from arm_gazebo.banana import GraspObject
from arm_gazebo.scene import DEFAULT_SUN, load_scene, rubik_scene
from arm_gazebo.scene_manager import SceneManager


@pytest.fixture
def manager():
    node = object.__new__(SceneManager)
    node._base_scene = load_scene(Path(__file__).resolve().parents[1] / 'config/scene_rubik.yaml')
    node._last_seed = None
    node._reset_failed = False
    node._installed = True
    node.resetting_cube = False
    node._motion = SimpleNamespace(jog=None, reserved=False)
    node._gripper = SimpleNamespace(_reserved=False, contact=[], stop=lambda: None)
    pose = Pose(position=Point(x=.26, y=.1, z=.12), orientation=Quaternion(w=1.))
    node._banana = SimpleNamespace(scene=node._base_scene, pose=pose, pose_ready=True, pose_time=1.,
                                   _now=lambda: 1., clear_grasp_state=lambda: None, _tick=lambda: None)
    node._banana.start_cube_episode = lambda scene: GraspObject.start_cube_episode(node._banana, scene)
    states, requests = [], []
    node._ready = SimpleNamespace(publish=lambda msg: states.append(msg.data))
    node._status = SimpleNamespace(publish=lambda _: None)
    node._set_pose = SimpleNamespace(
        service_is_ready=lambda: True, call_async=lambda req: (
            requests.append(req), SimpleNamespace(
                done=lambda: True, result=lambda: SetEntityPose.Response(success=True)))[1])

    async def wait_until(predicate, timeout):
        assert node.resetting_cube
        if timeout == 3.:
            for _ in range(100):
                if predicate():
                    return True
                await asyncio.sleep(.001)
            return False
        if timeout == 2.:
            assert not predicate()
            node._platform_pose(requests[-1].pose)
            return predicate()
        node._banana_synced = ('cube', 'world', (.26, .1, .12), (0., 0., 0., 1.))
        assert not predicate()
        p = next(req.pose.position for req in reversed(requests) if req.entity.name == 'cube')
        node._banana.pose.position = p
        target = (p.x, p.y, p.z)
        node._banana.pose_time = 1.1
        assert not predicate()
        node._banana_synced = ('cube', 'world', target, (0., 0., 0., 1.))
        if not node._installed:
            assert not predicate()
            node._installed = True
        return predicate()

    node._wait_until = wait_until
    with ThreadPoolExecutor(max_workers=1) as node._sun_worker:
        yield node, states, requests


def test_reset_waits_for_matching_cube_pose_and_collision_scene(manager):
    node, states, requests = manager
    response = asyncio.run(node._reset_cube('right', Trigger.Response()))
    assert response.success
    assert requests[0].entity.name == 'cube'
    assert requests[0].pose.position.y == -.125
    assert states == [False, True]
    assert not node.resetting_cube

    node._gripper.contact = [(True, None)]
    response = asyncio.run(node._reset_cube('right', Trigger.Response()))
    assert not response.success
    assert len(requests) == 1


def test_random_reset_repeat_and_return_to_fixed_scene(manager, monkeypatch):
    node, states, requests = manager
    monkeypatch.setattr('arm_gazebo.scene.secrets.randbits', lambda _: 0)
    lights = []
    node._configure_sun = lights.append

    def reset(name):
        return asyncio.run(node._reset_cube(name, Trigger.Response()))

    assert not reset('repeat').success
    assert not requests
    expected = rubik_scene(node._base_scene, 'random', 0)
    response = reset('random')
    assert response.success and 'seed 0' in response.message
    assert [r.entity.name for r in requests] == ['cube', 'platform']
    assert node._banana.scene == expected
    assert lights == [expected['sun']]
    platform = next(obj for obj in node._scene.world.collision_objects if obj.id == 'platform')
    assert platform.primitive_poses[0] == requests[1].pose
    assert reset('repeat').success
    assert requests[2] == requests[0]
    assert reset('center').success
    assert node._banana.scene == node._base_scene
    assert lights[-1] == DEFAULT_SUN
    assert reset('repeat').success
    assert requests[-2:] == requests[:2]
    assert node._banana.scene == expected
    assert lights[-1] == expected['sun']
    assert states == [False, True] * 4


def test_failed_light_update_keeps_scene_unready_until_retry(manager, monkeypatch):
    from gz import transport
    from gz.msgs.boolean_pb2 import Boolean

    node, states, requests = manager
    lights = []

    def request(service, msg, request_type, response_type, timeout):
        assert service == '/world/tabletop/light_config'
        lights.append(msg)
        return True, Boolean(data=len(lights) > 1)

    monkeypatch.setattr(transport, 'Node', lambda: SimpleNamespace(request=request))
    monkeypatch.setattr('arm_gazebo.scene.secrets.randbits', lambda _: 42)
    response = asyncio.run(node._reset_cube('random', Trigger.Response()))
    assert not response.success and 'sun' in response.message
    assert states == [False] and node._reset_failed and node._last_seed is None
    sun = rubik_scene(node._base_scene, 'random', 42)['sun']
    assert lights[0].intensity == pytest.approx(sun['intensity'])
    direction = lights[0].direction
    assert [direction.x, direction.y, direction.z] == sun['direction']
    assert asyncio.run(node._reset_cube('center', Trigger.Response())).success
    assert requests[-1].entity.name == 'platform'
    assert lights[-1].intensity == DEFAULT_SUN['intensity']
    assert states[-1] and not node._reset_failed
