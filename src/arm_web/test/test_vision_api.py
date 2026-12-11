"""Gripper segmentation overlay: /vision.* frames, /state vision block, /api/vision toggle."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace

import pytest
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from arm_web.recording import EpisodeRecorder
from arm_web.web_viewer import CameraFrames, StateStore, WebViewer, make_handler


class FakeClient:
    srv_name = '/grasp/enable'

    def __init__(self, ready=True):
        self.ready = ready
        self.requests = []

    def service_is_ready(self):
        return self.ready

    def call_async(self, request):
        self.requests.append(request.data)
        return SetBool.Response(success=True, message=f'enabled={request.data}')


class JawsClient:
    srv_name = '/gripper_jaws/home'

    def __init__(self):
        self.ready, self.calls = True, 0

    def service_is_ready(self):
        return self.ready

    def call_async(self, request):
        self.calls += 1
        return Trigger.Response(success=True, message='camera homing started')


def make_node(tmp_path, client):
    node = SimpleNamespace(
        recorder=EpisodeRecorder(tmp_path, ['joint1'], {}, lambda _: None),
        config=lambda: {'simulation': True}, store=StateStore(), numbered_cameras=False,
        cameras={'camera': CameraFrames()}, vision=CameraFrames(),
        gamepad_settings=SimpleNamespace(snapshot=lambda: {}),
        plan_snapshot=lambda: {'state': 'none'},
        _vision_status={}, _vision_status_stamp=None, _vision_enable_client=client,
        _jaws_state={}, _jaws_stamp=None, _jaws_clients={'home': JawsClient(), 'abort': JawsClient()},
        _jaws_grip_client=FakeClient(),
        _vla_grip_status={}, _vla_grip_stamp=None, _vla_grip_client=FakeClient(),
        _vision_mode_client=FakeClient(),
        stopped=lambda: False, _invalidate_plan=lambda: None,
        _wait_future=lambda future, timeout: future)
    for name in ('vision_snapshot', 'set_vision', '_on_vision_status',
                 'jaws_snapshot', 'jaws_call', 'jaws_grip', '_on_jaws_state',
                 '_on_vla_grip_status', 'vla_grip_snapshot', '_set_vla_grip',
                 '_set_object_detection', 'set_gripper_mode'):
        setattr(node, name, getattr(WebViewer, name).__get__(node))
    return node


@pytest.fixture
def api(tmp_path):
    client = FakeClient()
    node = make_node(tmp_path, client)
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(node, 'unused'))
    thread = threading.Thread(target=server.serve_forever)
    thread.start()

    def request(path, body=None):
        connection = HTTPConnection('127.0.0.1', server.server_port, timeout=5)
        try:
            connection.request(
                'GET' if body is None else 'POST', path,
                body=None if body is None else json.dumps(body),
                headers={} if body is None else {'Content-Type': 'application/json'})
            response = connection.getresponse()
            return response.status, response.getheader('Content-Type'), response.read()
        finally:
            connection.close()

    yield request, node, client
    node.recorder.close()
    server.shutdown()
    server.server_close()
    thread.join()


def test_state_reports_missing_grasp_node(api):
    request, _, _ = api
    code, _, body = request('/state')
    assert code == 200
    state = json.loads(body)
    assert state['vision'] == {'available': False, 'age_s': None, 'node': False}
    assert state['vla_grip'] == {'node': False}
    assert request('/vision.jpg')[0] == 503


def test_overlay_frames_and_status(api):
    request, node, _ = api
    node._on_vision_status(String(data=json.dumps(
        {'enabled': True, 'detector': 'ready', 'state': 'idle', 'message': 'Ready.',
         'busy': False, 'target': None, 'jaw_gap_px': 85.8, 'grasp_point': [149, 133]})))
    node.vision.update(CompressedImage(format='jpeg', data=b'\xff\xd8overlay'))
    code, kind, body = request('/vision.jpg')
    assert code == 200 and kind == 'image/jpeg' and body == b'\xff\xd8overlay'
    vision = json.loads(request('/state')[2])['vision']
    assert vision['available'] and vision['node'] and vision['enabled']
    assert vision['jaw_gap_px'] == 85.8 and 'grasp_point' not in vision
    node._on_vision_status(String(data='not json'))
    assert json.loads(request('/state')[2])['vision']['enabled']


def test_toggle_calls_the_grasp_node(api):
    request, _, client = api
    code, _, body = request('/api/vision', {'enable': True})
    assert code == 200 and json.loads(body) == {'ok': True, 'message': 'enabled=True'}
    assert request('/api/vision', {'enable': False})[0] == 200
    assert request('/api/vision', {'enable': 'yes'})[0] == 400
    assert client.requests == [True, False]


def test_toggle_without_grasp_node(tmp_path):
    node = make_node(tmp_path, FakeClient(ready=False))
    ok, message = node.set_vision({'enable': True})
    assert not ok and 'grasp:=true' in message
    node.recorder.close()


def test_jaws_state_and_homing(api):
    request, node, _ = api
    assert json.loads(request('/state')[2])['jaws'] == {'node': False}
    node._on_jaws_state(String(data=json.dumps(
        {'ok': True, 'gap_px': 5.3, 'jaw_deg': 3.5, 'motor_deg': 0.1,
         'edges': [[100, 130.2, 135.5]], 'homing': {'state': 'idle', 'available': True}})))
    jaws = json.loads(request('/state')[2])['jaws']
    assert jaws['node'] and jaws['jaw_deg'] == 3.5 and jaws['edges'] == [[100, 130.2, 135.5]]
    code, _, body = request('/api/jaws/home', {})
    assert code == 200 and json.loads(body)['message'] == 'camera homing started'
    assert request('/api/jaws/abort', {})[0] == 200
    assert node._jaws_clients['home'].calls == 1 and node._jaws_clients['abort'].calls == 1
    node.stopped = lambda: True
    assert request('/api/jaws/home', {})[0] == 400
    node._jaws_clients['abort'].ready = False
    assert 'not running' in json.loads(request('/api/jaws/abort', {})[2])['message']


def test_grip_object_toggle(api):
    request, node, _ = api
    grip = node._jaws_grip_client
    code, _, body = request('/api/jaws/grip', {'enable': True})
    assert code == 200 and json.loads(body)['message'] == 'enabled=True'
    assert request('/api/jaws/grip', {'enable': 1})[0] == 400
    node.stopped = lambda: True
    code, _, body = request('/api/jaws/grip', {'enable': True})
    assert code == 400 and 'stopped' in json.loads(body)['message']
    assert request('/api/jaws/grip', {'enable': False})[0] == 200     # turning off always works
    assert grip.requests == [True, False]
    grip.ready = False
    assert 'not running' in json.loads(request('/api/jaws/grip', {'enable': False})[2])['message']


def test_gripper_modes_are_mutually_exclusive(api):
    request, node, _ = api
    code, _, body = request('/api/gripper/mode', {'mode': 'object_detection', 'enable': True})
    assert code == 200 and json.loads(body)['message'] == 'enabled=True'
    assert node._vision_mode_client.requests == [True]

    node._on_vision_status(String(data=json.dumps({'enabled': True, 'state': 'approaching'})))
    code, _, body = request('/api/gripper/mode', {'mode': 'vla_pi05', 'enable': True})
    assert code == 200 and json.loads(body)['message'] == 'enabled=True'
    assert node._vision_mode_client.requests == [True, False]
    assert node._vla_grip_client.requests == [True]

    node._on_vla_grip_status(String(data=json.dumps({'enabled': True, 'state': 'running'})))
    code, _, body = request('/api/gripper/mode', {'mode': 'segmentation', 'enable': True})
    assert code == 200 and json.loads(body)['message'] == 'enabled=True'
    assert node._vla_grip_client.requests == [True, False]
    assert node._jaws_grip_client.requests == [True]
    assert request('/api/gripper/mode', {'mode': 'unknown', 'enable': True})[0] == 400
