"""Reset returns success only after observing the new cube in Gazebo and MoveIt."""

import asyncio
from types import SimpleNamespace

from geometry_msgs.msg import Point, Pose, Quaternion
from ros_gz_interfaces.srv import SetEntityPose
from std_srvs.srv import Trigger

from arm_gazebo.scene_manager import SceneManager


def test_reset_waits_for_matching_cube_pose_and_collision_scene():
    node = object.__new__(SceneManager)
    target = (.2615, -.125, .0205)
    node._cube_starts = {'right': target}
    node._installed = True
    node.resetting_cube = False
    node._motion = SimpleNamespace(jog=None, reserved=False)
    node._gripper = SimpleNamespace(_reserved=False, contact=[], stop=lambda: None)
    pose = Pose(position=Point(x=.26, y=.1, z=.12), orientation=Quaternion(w=1.))
    node._banana = SimpleNamespace(pose=pose, pose_ready=True, pose_time=1.,
                                   _now=lambda: 1., clear_grasp_state=lambda: None)
    states, requests = [], []
    node._ready = SimpleNamespace(publish=lambda msg: states.append(msg.data))
    node._status = SimpleNamespace(publish=lambda _: None)
    node._set_cube_pose = SimpleNamespace(
        service_is_ready=lambda: True, call_async=lambda req: (
            requests.append(req), SimpleNamespace(
                done=lambda: True, result=lambda: SetEntityPose.Response(success=True)))[1])

    async def wait_until(predicate, timeout):
        assert node.resetting_cube
        if timeout == 3.:
            return predicate()
        node._banana_synced = ('cube', 'world', (.26, .1, .12), (0., 0., 0., 1.))
        assert not predicate()
        node._banana.pose.position = requests[0].pose.position
        node._banana.pose_time = 1.1
        assert not predicate()
        node._banana_synced = ('cube', 'world', target, (0., 0., 0., 1.))
        return predicate()

    node._wait_until = wait_until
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
