"""Verify the physical and planning worlds use identical geometry."""

from pathlib import Path
import math
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

import pytest

from geometry_msgs.msg import Point, Pose, Quaternion
from arm_gazebo.banana import cube_on_platform, grasp_collision_object
from arm_gazebo.scene import (approach_target, banana_local_shapes, collision_mesh_data,
                              collision_shapes, load_scene, rubik_scene, write_world)
from arm_gazebo.scene_manager import allow_mount_contact, planning_scene


CONFIG = Path(__file__).resolve().parents[1] / 'config/scene.yaml'


def test_rubik_preset_has_a_dynamic_cube_and_shared_platform_geometry(tmp_path):
    scene = load_scene(CONFIG.with_name('scene_rubik.yaml'))
    world = ET.parse(write_world(scene, tmp_path / 'rubik.sdf')).find('world')
    assert world.find("model[@name='banana']") is None
    cube = world.find("model[@name='cube']")
    assert cube.findtext('static') == 'false'
    visuals = cube.findall('link/visual')
    assert len(visuals) == 55
    assert len({visual.findtext('material/diffuse') for visual in visuals[1:]}) == 6
    assert len(cube.findall('link/collision')) == 1
    assert cube.findtext('link/sensor/topic') == '/model/cube/contact/section_0'
    assert cube.findtext('link/sensor/contact/topic') == '/model/cube/contact/section_0'
    cube_x, cube_y, _ = map(float, cube.findtext('pose').split()[:3])
    platform = world.find("model[@name='platform']")
    assert platform.findtext('plugin/topic') == '/model/platform/pose'
    assert list(map(float, platform.findtext('link/collision/pose').split())) == [0.] * 6
    size = list(map(float, platform.findtext('link/collision/geometry/box/size').split()))
    x, y, centre_z = map(float, platform.findtext('pose').split()[:3])
    assert size == [.0825, .0825, .100]
    assert x == cube_x and y > 0 > cube_y
    assert math.hypot(cube_x, cube_y) == pytest.approx(.28, abs=.0001)
    assert centre_z - size[2] / 2 == pytest.approx(0.)
    planned = next(obj for obj in planning_scene(scene).world.collision_objects
                   if obj.id == 'platform')
    assert list(planned.primitives[0].dimensions) == size
    planned_position = planned.primitive_poses[0].position
    assert [planned_position.x, planned_position.y, planned_position.z] == [x, y, centre_z]
    cube_collision = grasp_collision_object(scene, Pose(orientation=Quaternion(w=1.)))
    assert cube_collision.id == 'cube'
    assert list(cube_collision.primitives[0].dimensions) == [.04] * 3


def test_rubik_placement_allows_overhang_if_the_cube_is_supported():
    scene = load_scene(CONFIG.with_name('scene_rubik.yaml'))
    cx, cy, _ = scene['platform']['center']
    pose = Pose(position=Point(x=cx, y=cy, z=.12), orientation=Quaternion(w=1.))
    assert cube_on_platform(scene, pose)
    pose.position.z += .005
    assert not cube_on_platform(scene, pose)
    pose.position.z = .12
    pose.position.y += .025
    assert cube_on_platform(scene, pose)
    pose.position.y = cy + .045
    assert not cube_on_platform(scene, pose)
    pose.position.y = cy + .025
    pose.orientation = Quaternion(z=math.sin(math.pi / 8), w=math.cos(math.pi / 8))
    assert cube_on_platform(scene, pose)


@pytest.mark.parametrize(('preset', 'y'), [('center', -.100), ('left', -.075), ('right', -.125)])
def test_rubik_start_position_drives_spawn_and_approach(tmp_path, preset, y):
    scene = load_scene(CONFIG.with_name('scene_rubik.yaml'), cube_start=preset)
    cube = ET.parse(write_world(scene, tmp_path / 'rubik.sdf')).find("world/model[@name='cube']")
    assert list(map(float, cube.findtext('pose').split()[:3])) == pytest.approx([.2615, y, .0205])
    assert approach_target(scene) == pytest.approx([.2615, y, .1405])
    assert scene['platform']['center'] == [.2615, .10, .05]


def test_gazebo_and_moveit_collision_geometry_match(tmp_path):
    scene = load_scene(CONFIG)
    scene['banana']['dynamic'] = False
    world = ET.parse(write_world(scene, tmp_path / 'world.sdf')).getroot().find('world')
    moveit = planning_scene(scene)
    planned = {obj.id: obj for obj in moveit.world.collision_objects}
    indexes = {name: 0 for name in planned}
    for name, kind, dimensions, position in collision_shapes(scene):
        collision = world.find(f"model[@name='{name}']/link/collision[{indexes[name]+1}]")
        assert collision is not None
        assert list(map(float, collision.findtext('pose').split()[:3])) == position
        value = collision.findtext(f'geometry/{kind}/' + ('size' if kind == 'box' else 'radius'))
        assert list(map(float, value.split())) == dimensions
        obj, index = planned[name], indexes[name]
        assert obj.header.frame_id == 'world'
        assert obj.pose.orientation.w == 1
        assert list(obj.primitives[index].dimensions) == dimensions
        pose = obj.primitive_poses[index]
        assert [pose.position.x, pose.position.y, pose.position.z] == position
        assert pose.orientation.w == 1
        indexes[name] += 1
    assert {model.get('name') for model in world.findall('model')} == set(planned)
    assert all(model.findtext('static') == 'true' for model in world.findall('model'))
    mesh_uris = world.findall("model[@name='banana']/link/collision/geometry/mesh/uri")
    sections = list(banana_local_shapes(scene))
    assert len(mesh_uris) == len(planned['banana'].meshes) == len(sections)
    for uri, (_, (path, _), _) in zip(mesh_uris, sections):
        assert uri.text == path.as_uri()
    camera = list(map(float, world.findtext('gui/plugin/camera_pose').split()))
    assert sum(v*v for v in camera[:3]) < 5


def test_banana_visual_uses_packaged_mesh_and_texture(tmp_path):
    scene = load_scene(CONFIG)
    scene['banana']['position'] = [0.32, 0.07, 0.021]
    world = ET.parse(write_world(scene, tmp_path / 'world.sdf'))
    visual, = world.findall(".//model[@name='banana']/link/visual")
    assert list(map(float, visual.findtext('pose').split()[:3])) == [0., 0., 0.]
    assert list(map(float, world.findtext(".//model[@name='banana']/pose").split()[:3])) == (
        scene['banana']['position'])
    uri = urlsplit(visual.findtext('geometry/mesh/uri'))
    assert uri.scheme == 'file'
    assert Path(unquote(uri.path)).is_file()
    assert Path(visual.findtext('material/pbr/metal/albedo_map')).is_file()


def test_custom_banana_dimensions_keep_parametric_visuals(tmp_path):
    scene = load_scene(CONFIG)
    scene['banana']['radius'] *= 2
    world = ET.parse(write_world(scene, tmp_path / 'world.sdf'))
    visuals = world.findall(".//model[@name='banana']/link/visual")
    assert len(visuals) == scene['banana']['segments']
    assert not world.findall('.//mesh')


def test_approach_has_ten_centimetres_clearance():
    scene = load_scene(CONFIG)
    target = approach_target(scene)
    top = scene['banana']['position'][2] + max(
        v[2] for _, mesh, _ in banana_local_shapes(scene) for v in collision_mesh_data(*mesh)[0])
    assert target[2] - top == pytest.approx(0.10)
    assert target[:2] == pytest.approx([0.28, 0.035])
    assert scene['table']['center'][2] + scene['table']['size'][2]/2 == 0


def test_stand_supports_the_base_and_is_separate_from_the_table():
    scene = load_scene(CONFIG)
    shapes = list(collision_shapes(scene))
    plate, *legs = [(size, center) for name, _, size, center in shapes if name == 'stand']
    size, center = plate
    assert center == [0.0, 0.0, -size[2] / 2]
    table = scene['table']
    assert table['center'][0] - table['size'][0] / 2 - size[0] / 2 == pytest.approx(0.04)
    assert len(legs) == 4
    floor_size, floor_center = next((s, c) for n, _, s, c in shapes if n == 'floor')
    for leg_size, leg_center in legs:
        assert leg_center[2] - leg_size[2] / 2 == pytest.approx(
            floor_center[2] + floor_size[2] / 2)
        assert leg_center[2] + leg_size[2] / 2 == pytest.approx(-size[2])


@pytest.mark.parametrize('enabled', [True, False])
def test_table_camera(tmp_path, enabled):
    scene = load_scene(CONFIG)
    world = ET.parse(write_world(scene, tmp_path / 'world.sdf', camera=enabled))
    sensors = {sensor.findtext('topic'): sensor for sensor in
               world.findall(".//model[@name='table']/link/sensor[@type='camera']")}
    renderer = world.find(".//world/plugin[@name='gz::sim::systems::Sensors']")
    assert (renderer is not None) == enabled
    assert set(sensors) == ({'/camera_2/image_raw', '/camera_3/image_raw'} if enabled else set())
    if enabled:
        assert all(s.findtext('camera/image/format') == 'R8G8B8' for s in sensors.values())
        pose = list(map(float, sensors['/camera_3/image_raw'].findtext('pose').split()))
        assert pose[:2] == pytest.approx(scene['table']['center'][:2])
        assert pose[2:] == pytest.approx([1.15, 0, math.pi/2, math.pi/2])


def test_mount_contact_preserves_self_collision_rules():
    from moveit_msgs.msg import AllowedCollisionEntry, AllowedCollisionMatrix
    matrix = AllowedCollisionMatrix(
        entry_names=['base_link', 'link1'],
        entry_values=[AllowedCollisionEntry(enabled=[False, True]),
                      AllowedCollisionEntry(enabled=[True, False])])
    legacy = allow_mount_contact(matrix, 'table')
    assert list(legacy.entry_names) == ['base_link', 'link1', 'table']
    assert [list(row.enabled) for row in legacy.entry_values] == [
        [False, True, True], [True, False, False], [True, False, False]]
    updated = allow_mount_contact(legacy, 'stand')
    assert list(updated.entry_names) == ['base_link', 'link1', 'table', 'stand']
    assert [list(row.enabled) for row in updated.entry_values] == [
        [False, True, False, True], [True, False, False, False],
        [False, False, False, False], [True, False, False, False]]
    assert len(matrix.entry_names) == 2
    assert allow_mount_contact(updated, 'stand') == updated


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf')])
def test_reject_invalid_clearance(tmp_path, value):
    import yaml
    scene = load_scene(CONFIG)
    scene['approach']['clearance'] = value
    config = tmp_path / 'scene.yaml'
    config.write_text(yaml.safe_dump(scene))
    with pytest.raises(ValueError):
        load_scene(config)


@pytest.mark.parametrize('preset', ['scene_rubik.yaml', 'lapa_scene_rubik.yaml'])
def test_seed_reproduces_rubik_world_and_moveit_target(tmp_path, preset, monkeypatch):
    path = CONFIG.with_name(preset)
    monkeypatch.setattr('arm_gazebo.scene.secrets.randbits', lambda bits: 0)
    scene = load_scene(path, cube_start='random')
    assert scene['rubik_seed'] == 0
    assert scene == load_scene(path, cube_start='random', rubik_seed=0)
    other = load_scene(path, cube_start='random', rubik_seed=1)
    assert scene['cube']['position'] != other['cube']['position']
    assert scene['platform']['center'] != other['platform']['center']
    assert scene['sun'] != other['sun']
    world = ET.parse(write_world(scene, tmp_path / 'random.sdf')).find('world')
    for model, key in [('cube', 'position'), ('platform', 'center')]:
        pose = world.findtext(f"model[@name='{model}']/pose")
        assert list(map(float, pose.split()[:3])) == pytest.approx(scene[model][key])
    assert float(world.findtext('light/intensity')) == scene['sun']['intensity']
    assert list(map(float, world.findtext('light/direction').split())) == scene['sun']['direction']
    planned = next(obj for obj in planning_scene(scene).world.collision_objects
                   if obj.id == 'platform').primitive_poses[0].position
    assert [planned.x, planned.y, planned.z] == scene['platform']['center']


@pytest.mark.parametrize('preset', ['scene_rubik.yaml', 'lapa_scene_rubik.yaml'])
def test_rubik_randomization_preserves_reach_and_height(preset):
    base = load_scene(CONFIG.with_name(preset))
    for seed in range(200):
        scene = rubik_scene(base, 'random', seed)
        for obj, key in [('cube', 'position'), ('platform', 'center')]:
            x, y, z = scene[obj][key]
            x0, y0, z0 = base[obj][key]
            assert z == z0
            assert abs(x - x0) <= .015001 and abs(y - y0) <= .025001
            assert abs(math.hypot(x, y) - math.hypot(x0, y0)) <= .005
        assert .75 <= scene['sun']['intensity'] <= 1.25
        assert scene['sun']['direction'][2] == -1.
    assert base == load_scene(CONFIG.with_name(preset))


def test_random_scene_rejects_invalid_seed_or_unsupported_scene():
    path = CONFIG.with_name('scene_rubik.yaml')
    for seed in (-2, 2**31):
        with pytest.raises(ValueError, match='rubik_seed'):
            load_scene(path, cube_start='random', rubik_seed=seed)
    with pytest.raises(ValueError, match='rubik_seed'):
        load_scene(path, rubik_seed=42)
    with pytest.raises(ValueError, match='Rubik scene'):
        load_scene(CONFIG, cube_start='random')
    base = load_scene(path)
    base['table']['size'][0] = .01
    with pytest.raises(ValueError, match='No room'):
        rubik_scene(base, 'random', 42)
