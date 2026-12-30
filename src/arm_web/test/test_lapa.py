"""Integration checks for the Lapa CAD, controllers and tabletop presets."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import xacro
import yaml

from arm_gazebo.gripper import JOINTS
from arm_gazebo.jog import JointJog
from arm_gazebo.linkage import half_gap, hinge_angle, lever
from arm_gazebo.scene import add_robot_cameras, approach_target, load_scene, write_gripper_sdf
from arm_sim.motion import joints_from_urdf
from arm_web.joint_planning import joint_limits_from_urdf
from arm_web.tcp_planning import PointKinematics


SRC = Path(__file__).resolve().parents[2]
DESCRIPTION = SRC / 'arm_description'
CONFIG = SRC / 'arm_gazebo/config'
CHAIN = ['joint1', 'joint2', 'joint3', 'joint5']


def expand(gazebo=False, flat_pads=False):
    args = {'gazebo': str(gazebo).lower(), 'joint1_max_deg': '180',
            'gazebo_flat_pads': str(flat_pads).lower(),
            'joint2_max_deg': '85', 'joint3_min_deg': '-90', 'joint3_max_deg': '90',
            'joint4_max_deg': '100', 'joint5_max_deg': '185'}
    return xacro.process_file(str(DESCRIPTION / 'urdf/lapa.urdf.xacro'), mappings=args).toxml()


def test_motor_layout_limits_and_coupling():
    description = expand()
    model = ET.fromstring(description)
    assert model.find('ros2_control') is None
    name, limits = joint_limits_from_urdf(description)
    assert name == 'lapa'
    assert list(limits) == list(joints_from_urdf(description)) == [f'joint{i}' for i in range(1, 6)]
    assert [math.degrees(high) for _, high in limits.values()] == pytest.approx([170, 85, 90, 100, 180])
    assert limits.pop('joint4')[0] == 0
    kin = PointKinematics(description, limits)
    assert kin.names == CHAIN
    q = dict.fromkeys(CHAIN, 0.)
    assert kin.point(q, [0.]*3) == pytest.approx([0., .002, .8105])
    q['joint2'] = -math.pi / 2
    assert kin.point(q, [0.]*3) == pytest.approx([0., .637727, .170773])
    followers = model.findall('joint/mimic')
    assert len(followers) == 6
    for mimic in followers:
        assert mimic.get('joint') == 'joint4'
        assert float(mimic.get('multiplier')) == pytest.approx(1/3)
        assert math.degrees(float(mimic.get('offset'))) == pytest.approx(-28)
    meshes = model.findall('.//mesh')
    assert len(meshes) == 65
    for mesh in meshes:
        filename = mesh.get('filename')
        assert filename.startswith('package://arm_description/')
        assert (DESCRIPTION / filename.removeprefix('package://arm_description/')).is_file()


@pytest.mark.parametrize('scene_file', ['lapa_scene.yaml', 'lapa_scene_rubik.yaml'])
def test_lapa_gazebo_scene(scene_file, tmp_path):
    scene = load_scene(CONFIG / scene_file)
    description = add_robot_cameras(expand(True, scene.get('gripper_flat_pads', False)), scene['cameras'])
    jog = JointJog(description, exclude=JOINTS)
    assert jog.names == CHAIN
    controllers = yaml.safe_load((CONFIG / 'lapa_controllers.yaml').read_text())
    assert controllers['gazebo_arm_controller']['ros__parameters']['joints'] == CHAIN
    assert controllers['gazebo_gripper_controller']['ros__parameters']['joints'] == list(JOINTS)
    control = ET.fromstring(description).find('ros2_control')
    commands = {j.get('name'): j.find('command_interface').get('name')
                for j in control.findall('joint') if j.find('command_interface') is not None}
    assert commands == {**dict.fromkeys(CHAIN, 'position'), **dict.fromkeys(JOINTS, 'effort')}
    urdf = tmp_path / 'lapa.urdf'
    urdf.write_text(description)
    sdf = ET.parse(write_gripper_sdf(urdf, tmp_path / 'arm.sdf'))
    assert sdf.find(".//link[@name='link5']/sensor[@name='camera_1']") is not None
    for side in ('left', 'right'):
        jaw = sdf.find(f".//link[@name='gripper_{side}_jaw']")
        assert jaw.findtext('collision/surface/friction/ode/mu') == '1.2'
        if 'cube' in scene:
            pad = next(c for c in jaw.findall('collision') if 'pad_' in c.get('name'))
            x = abs(float(pad.findtext('pose').split()[0]))
            thickness = float(pad.findtext('geometry/box/size').split()[0])
            assert x + thickness / 2 == pytest.approx(.00698)
        else:
            assert jaw.find('collision/geometry/mesh') is not None
    kin = PointKinematics(description, jog.limits)
    assert kin.solve(approach_target(scene), [0.] * 3, dict.fromkeys(CHAIN, 0.), max_solutions=1)


@pytest.mark.parametrize('opening_mm', [16, 40, 52, 64])
def test_jaw_position_and_force_conversion(opening_mm):
    q = hinge_angle(opening_mm / 2000)
    assert math.radians(-28) < q < math.radians(20)
    assert 2000 * half_gap(q) == pytest.approx(opening_mm)
    assert lever(q) == pytest.approx((half_gap(q + 1e-6) - half_gap(q - 1e-6)) / 2e-6)


def test_hinged_gripper_keeps_pad_feedback_in_linear_units():
    from types import SimpleNamespace
    from sensor_msgs.msg import JointState
    from arm_gazebo.gripper import Gripper

    gripper = object.__new__(Gripper)
    gripper.hinged = True
    gripper._now = lambda: 1.
    messages = []
    gripper._publisher = SimpleNamespace(publish=messages.append)
    angles = [hinge_angle(.020), hinge_angle(.025)]
    gripper._state(JointState(name=list(JOINTS), position=angles, velocity=[.1, -.2]))
    assert gripper.positions == pytest.approx((.020, .025))
    assert gripper.velocities == pytest.approx((.1 * lever(angles[0]), -.2 * lever(angles[1])))
    gripper._publish_efforts((-4., -4.))
    assert gripper.efforts == (-4., -4.)
    assert list(messages[-1].data) == pytest.approx([-4 * lever(q) for q in angles])
    gripper.object_name = 'cube'
    gripper.force = 4.
    gripper.contact = [(True, 4.)] * 2
    gripper._publish_efforts((-4., -4.))
    assert list(messages[-1].data) == pytest.approx([-4 * (lever(q) + .032) for q in angles])
    gripper._publish_efforts((-15., -15.))
    assert list(messages[-1].data) == pytest.approx([-.75, -.75])
