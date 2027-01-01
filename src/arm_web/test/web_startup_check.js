// Startup regression: getElementById must return null before a row exists.
// This runs the actual page script with a bounded DOM, not a rendering engine.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../web/index.html'), 'utf8');
const markup = html.slice(0, html.indexOf('<script>'));
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const headings = [...markup.matchAll(/<h2(?:\s[^>]*)?>([^<]+)<\/h2>/g)].map(match => match[1]);
assert.deepEqual(headings, ['Motion', 'Cameras', 'Gamepad']);
assert.match(markup, /id="boardConfigStatus"[\s\S]*?Wi-Fi changes take effect after a board reboot[\s\S]*?Changed joint limits[\s\S]*?id="boardConfigText"/);
assert.match(markup, /label">Link<\/span>[\s\S]*?label">Board<\/span>[\s\S]*?label">Gamepad<\/span>/);
assert.doesNotMatch(markup, /class="(?:primary|direct-move)"/);
assert.doesNotMatch(markup, /<h3>Gamepad mapping<\/h3>|Editing pauses gamepad motion/);
assert.match(markup, /id="motionPanel"[\s\S]*?id="jointsTab" role="tab"[\s\S]*?id="tcpTab" role="tab"[\s\S]*?id="jointsView" role="tabpanel"[\s\S]*?id="tcpView" role="tabpanel"/);
const cameraViews = markup.match(/<div id="cameraViews"[\s\S]*?<div id="cameras" class="cameras" hidden><\/div>/)[0];
assert.doesNotMatch(cameraViews, /recording-controls|recordingTask|recordingToggle/);
assert.match(markup, /id="camerasPanel"[\s\S]*?id="cameraViews"[\s\S]*?id="recordingTask"[\s\S]*?id="recordingToggle"/);
const helpDescriptions = [...markup.matchAll(/class="help-button"[^>]+aria-describedby="([^"]+)"/g)];
assert.ok(helpDescriptions.length > 0);
for (const [, ids] of helpDescriptions) {
  for (const id of ids.split(' ')) assert.ok(markup.includes(`id="${id}" hidden`), `Missing help text for ${id}`);
}
const elements = new Map();

function makeElement(id = '') {
  const element = {
    id, _value: '', _html: '', descendants: [], style: {setProperty(key, value) { this[key] = value; }}, textContent: '',
    disabled: false, hidden: false, validity: {badInput: false},
    get value() { return this._value; }, set value(value) { this._value = String(value); },
    get innerHTML() { return this._html; },
    set innerHTML(value) {
      for (const child of this.descendants) elements.delete(child);
      this.descendants = [];
      this._html = value;
      for (const match of value.matchAll(/\bid="([^"]+)"/g)) {
        this.descendants.push(match[1]);
        elements.set(match[1], makeElement(match[1]));
      }
    },
    setAttribute(key, value) { this[key] = value; }, removeAttribute(key) { delete this[key]; },
    replaceChildren() {}, append() {}, focus() {}, contains(other) { return other === this; },
    insertBefore(child) { child.parentElement = this; }, querySelectorAll() { return []; },
  };
  return element;
}

for (const match of markup.matchAll(/\bid="([^"]+)"/g))
  elements.set(match[1], makeElement(match[1]));
elements.get('speed').value = '30';
const element = id => elements.get(id) || null;
assert.equal(element('jogPlus_joint1'), null);

const state = {
  config: {
    home_joints: [], max_jog_speed: 120, simulation: true, execution_available: true,
    direct_motion_available: false, jog_available: true, jog_active: false,
    scene_ready: false, demo_target_mm: [280, 35, 139], velocity_scaling: .3,
    reference_frame: 'world', selected_tcp: 'tool0', tcp_frame: 'tool0', endstops: [],
    joint_limits_deg: Object.fromEntries([1,2,3,4,5].map(i => ['joint' + i, [-90, 90]])),
    tcps: [{name: 'tool0', frame: 'tool0', xyz_m: [0,0,0], rpy_deg: [0,0,0]}],
  },
  joints: {}, joints_age: null, tcp: null, tcp_error: 'Waiting for TF', status: {},
  plan: {state: 'none', message: 'No plan yet.'},
  gamepad_settings: {revision: 'initial', settings: {joints: [
    {control: 'left_x', invert: false, deadzone: .1}, {control: 'left_y', invert: true, deadzone: .1},
    {control: 'right_y', invert: true, deadzone: .1}, {control: 'right_x', invert: false, deadzone: .1},
    {control: 'lb_rb', invert: false, deadzone: .1},
  ]}},
  cameras: Array.from({length: 8}, () => ({available: false, age_s: null})),
};
let unavailable = false;
let boardConfigFailure = false;
const requests = [];
const storage = new Map();
const context = vm.createContext({
  console, document: {getElementById: element, createElement: () => makeElement(), hasFocus: () => false},
  window: {addEventListener() {}, localStorage: {getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value)}},
  navigator: {}, Date, confirm: () => true,
  setInterval: () => 1, clearInterval() {},
  fetch: async (url, options) => {
    if (options) {
      requests.push({url, body: JSON.parse(options.body)});
      if (url === '/api/gamepad_settings') {
        state.gamepad_settings = {settings: JSON.parse(options.body).settings, revision: 'saved'};
        return {ok: true, json: async () => ({ok: true, ...state.gamepad_settings})};
      }
      if (url === '/api/gripper/models') {
        const models = JSON.parse(options.body).models;
        return {ok: true, json: async () => ({ok: true, message: 'Gripper models saved.', models})};
      }
      if (url === '/api/board_config')
        return {ok: !boardConfigFailure, json: async () => ({
          ok: !boardConfigFailure, message: boardConfigFailure ? 'Board rejected config' : 'Saved /home/panjacob/ROS2/NanoBee/NanoBeeDriver/config.yaml. More details',
        })};
      if (url === '/api/recording/start') {
        state.recording = {state: 'recording', cameras: ['camera2'], elapsed_s: 0,
                           path: '/workspace/Recordings/test', ready: true};
        return {ok: true, json: async () => ({ok: true, recording: state.recording})};
      }
      if (url === '/api/recording/stop') {
        state.recording.state = 'completed';
        return {ok: true, json: async () => ({ok: true, recording: state.recording})};
      }
      if (url === '/api/episode/reset') {
        return {ok: true, json: async () => ({ok: true, message: 'Cube reset to left.'})};
      }
      return {ok: true, json: async () => ({ok: true})};
    }
    if (unavailable) throw new Error('fixture server unavailable');
    return {ok: true, json: async () => JSON.parse(JSON.stringify(state))};
  },
});
vm.runInContext(script.replace(/setInterval\(poll, 200\);\r?\npoll\(\);/,
  'setInterval(poll, 200);\nglobalThis.startupPoll = poll();'), context);
const run = code => vm.runInContext(code, context);

async function main() {
  await context.startupPoll;
  run('renderWorkspace()');
  assert.equal(element('jointsView').hidden, false);
  assert.equal(element('tcpView').hidden, true);
  assert.equal(element('gamepadPanel').hidden, true);
  assert.equal(element('camerasPanel').parentElement, element('rightDock'));
  run("dockPanel('cameras', 'left')");
  assert.equal(element('camerasPanel').parentElement, element('leftDock'));
  assert.equal(element('dockDivider').hidden, true);
  run("dockPanel('cameras', 'right')");
  assert.equal(element('dockDivider').hidden, false);
  run("resizeWorkspace({dataset: {resize: 'width'}, setAttribute() {}}, 57); saveWorkspace()");
  assert.equal(element('workspace').style['--left-share'], '57fr');
  run("workspace.width = null; initWorkspace()");
  assert.equal(element('workspace').style['--left-share'], '57fr');
  assert.equal(element('conn').textContent, 'connected');
  assert.equal(element('age').textContent, 'not connected');
  assert.equal(element('age').className, 'bad');
  assert.ok(element('target_joint1'));
  assert.equal(element('jogPlus_joint1').disabled, true);
  assert.equal(element('planButton').disabled, true);
  assert.equal(element('planStatus').textContent, '');
  assert.equal(element('demoTargetStatus').hidden, false);
  assert.equal(element('motorsToggle').hidden, true);
  assert.equal(element('endstopHeading').hidden, true);
  assert.equal(element('runToggle').textContent, 'STOP');
  assert.equal(element('motorHeading').hidden, true);
  assert.equal(element('motor_joint1'), null);
  assert.equal(element('directButton').hidden, true);
  assert.equal(requests.length, 0);
  assert.equal(element('recordingToggle').disabled, true);
  assert.match(element('recordingStatus').textContent, /Waiting for recorder status/);
  assert.match(markup, /img\.camera \{[^}]*height: var\(--preview-height\); width: auto;/);
  assert.doesNotMatch(markup, /img\.camera \{[^}]*width: 100%|object-fit: cover/);
  element('cam').naturalWidth = 640; element('cam').naturalHeight = 480;
  element('cam2').naturalWidth = 480; element('cam2').naturalHeight = 640;
  for (const width of [900, 200]) {
    element('cameraViews').clientWidth = width;
    run('sizeCameraPreviews()');
    const height = parseFloat(element('cameraViews').style['--preview-height']);
    assert.ok(height <= 300);
    if (width === 900) assert.equal(height, 300);
    assert.ok((height - 2) * 640 / 480 + 2 <= width + .001);
    assert.ok((height - 2) * 480 / 640 + 2 <= width + .001);
  }
  element('cameraViews').clientWidth = 0;
  assert.equal(element('cameras').hidden, false);
  assert.match(element('cameras').innerHTML, /<h3>Camera 8<\/h3>/);
  assert.equal(element('camera_9'), null);
  assert.match(element('cameraStatus_1').textContent, /Waiting for frames/);
  assert.equal(requests.length, 0);
  assert.equal(element('gripperCard').hidden, true);

  state.config.scene_ready = true;
  state.cameras[0] = {available: true, age_s: 0};
  state.cameras[7] = {available: true, age_s: 0};
  state.joints = Object.fromEntries(Object.keys(state.config.joint_limits_deg)
    .map(name => [name, {position_deg: 0, position_rad: 0, velocity: 0}]));
  state.joints_age = 0;
  state.tcp_error = null;
  state.tcp = {frame: 'tool0', age: 0, position_m: {x: 0, y: 0, z: .6}, rpy_deg: [0,0,0]};
  await run('poll()');
  assert.equal(element('conn').textContent, 'connected');
  assert.equal(element('jogPlus_joint1').disabled, false);
  assert.equal(element('tcpPlanButton').disabled, false);
  assert.equal(element('demoTargetStatus').hidden, true);
  assert.match(element('demoTargetHint').textContent, /280\.0, 35\.0, 139\.0/);
  state.config.tcp_jog_available = true;
  state.config.tcp_jog_speeds = {translate: 100, rotate: 40};
  await run('poll()');
  assert.match(element('tcpMoveHint').textContent, /Hold an axis button/);
  assert.equal(element('tcpReadoutFrame').textContent, 'world');
  assert.equal(element('tcpReferenceFrame').textContent, 'world');
  assert.equal(element('cameraStatus_1').textContent, 'Live');
  run('loadNextCameraFrame(); loadNextCameraFrame()');
  assert.equal(element('camera_8').src, undefined);
  element('camera_1').onload();
  assert.equal(element('camera_1').hidden, false);
  assert.match(element('camera_1').src, /^\/camera_1\.jpg\?/);
  run('loadNextCameraFrame()');
  assert.match(element('camera_8').src, /^\/camera_8\.jpg\?/);
  element('camera_8').onload();
  state.cameras = [];
  await run('poll()');
  assert.equal(element('cameras').innerHTML, '');
  assert.equal(element('camera_1'), null);
  assert.equal(element('directButton').disabled, true);
  assert.match(markup, /id="speed" type="range" min="1" max="100"/);
  assert.equal(element('age').textContent, '0.00 s');
  state.config.joint_limits_deg.joint1 = [-30, 90];
  state.joints.joint1.position_deg = 0;
  await run('poll()');
  assert.equal(element('dot_joint1').style.left, '25%');
  assert.equal(element('scale_joint1').textContent, '-30.00°');
  assert.equal(element('scaleZero_joint1').textContent, '30.00°');
  assert.equal(element('scaleMax_joint1').textContent, '90.00°');
  state.joints.joint1.position_deg = 100;
  await run('poll()');
  assert.equal(element('dot_joint1').className, 'dot out');
  assert.equal(element('dot_joint1').style.left, '100%');
  state.joints.joint1.position_deg = 0;
  state.config.joint_limits_deg.joint1 = [-90, 90];
  delete state.cameras;
  state.camera2 = {available: true, age_s: 0};
  await run('poll()');
  assert.match(element('cam2Status').textContent, /phone connection unknown/);
  run("togglePanel('cameras')");
  assert.equal(element('cam2').src, undefined, 'hiding closes the preview stream');
  await run('poll()');
  assert.equal(element('cam2').src, undefined, 'polling stays preview-free when hidden');
  run("togglePanel('cameras')");
  await run('poll()');
  assert.match(element('cam2').src, /^\/camera2\.mjpg\?/);
  state.camera2 = {available: false, age_s: 3};
  await run('poll()');
  assert.equal(element('cam2').hidden, true);
  assert.match(element('cam2Status').textContent, /no new frames/);
  await run('startJog("joint1", 1)');
  assert.deepEqual(requests.pop(), {url: '/api/jog', body: {joint1: 36}}); // 30 % of 120 °/s
  element('target_joint1').value = '12.5';
  run("setMotionTab('tcp')");
  await run('jogBarrier');
  assert.deepEqual(requests.pop(), {url: '/api/jog', body: {joint1: 0}});
  assert.equal(element('jointsView').hidden, true);
  assert.equal(element('tcpView').hidden, false);
  run("setMotionTab('joints')");
  assert.equal(element('target_joint1').value, '12.5');

  // A model change also updates controls before every new row exists.
  state.config.joint_limits_deg.joint6 = [-90, 90];
  state.joints.joint6 = {position_deg: 0, position_rad: 0, velocity: 0};
  assert.equal(element('jogPlus_joint6'), null);
  await run('poll()');
  assert.equal(element('conn').textContent, 'connected');
  assert.equal(element('jogPlus_joint6').disabled, false);

  unavailable = true;
  await run('poll()');
  assert.equal(element('conn').textContent, 'disconnected');
  assert.equal(element('age').textContent, 'not connected');
  assert.equal(element('age').className, 'bad');
  assert.equal(element('jogPlus_joint1').disabled, true);
  unavailable = false;
  await run('poll()');
  assert.equal(element('conn').textContent, 'connected');
  assert.equal(element('jogPlus_joint1').disabled, false);
  assert.equal(requests.length, 0);
  state.config.gripper = {ready: true, min_mm: 16, max_mm: 64, opening_mm: 52.1};
  await run('poll()');
  assert.equal(element('gripperCard').hidden, false);
  assert.equal(element('gripperActual').textContent, '52.1');
  await run('moveGripper(16)');
  assert.deepEqual(requests.at(-1), {url: '/api/gripper', body: {opening_mm: 16}});
  await run('moveGripper(65)');
  assert.equal(requests.length, 1);
  state.config.banana = {ready: true, state: 'whole', force_n: 4, force_source: 'motor_estimate'};
  await run('poll()');
  assert.equal(element('gripperForcePanel').hidden, false);
  assert.equal(element('gripperForceActual').textContent, '≈4.0');
  element('gripperForceTarget').reportValidity = () => true;
  element('gripperForceTarget').valueAsNumber = 7;
  await run('setGripForce()');
  assert.deepEqual(requests.at(-1), {url: '/api/grip_force', body: {force_n: 7}});
  requests.length = 0;

  // One live camera suffices. Recording never sends a motion command.
  state.recording = {state: 'idle', ready: true, available_cameras: ['camera2']};
  await run('poll()');
  assert.equal(element('recordingToggle').disabled, true, 'task description is required');
  assert.match(element('recordingStatus').textContent, /Enter a task description/);
  element('recordingTask').value = 'Reach the target';
  state.recording = {state: 'idle', ready: false, joints_ready: false, available_cameras: ['camera2']};
  await run('poll()');
  assert.equal(element('recordingStatus').textContent, 'Waiting for fresh, complete joint positions.');
  state.recording = {state: 'idle', ready: false, joints_ready: true, available_cameras: []};
  await run('poll()');
  assert.equal(element('recordingStatus').textContent, 'Waiting for a live camera.');
  state.recording = {state: 'idle', ready: true, joints_ready: true, available_cameras: ['camera2']};
  await run('poll()');
  run('renderRecording()');
  assert.equal(element('recordingToggle').disabled, false);
  const prior = requests.length;
  const startRecording = run('toggleRecording()');
  await run('toggleRecording()');
  await startRecording;
  assert.equal(requests.length, prior + 1, 'double click must not start twice');
  assert.deepEqual(requests.pop(), {url: '/api/recording/start', body: {
    task: 'Reach the target', purpose: 'training'}});
  assert.equal(element('recordingToggle').textContent, 'Stop recording');
  assert.equal(element('recordingTop').hidden, false);
  assert.equal(element('recordingTask').disabled, true);
  state.config.rubik_reset_available = true;
  run('recording = null');
  await run('poll()');
  assert.equal(element('recordingToggle').textContent, 'Stop recording', 'refresh recovers backend state');
  assert.equal(element('episodeReset').disabled, true);
  run("togglePanel('cameras')");
  assert.equal(element('recordingTop').disabled, false);
  await run('toggleRecording()');
  assert.deepEqual(requests.pop(), {url: '/api/recording/stop', body: {}});
  assert.equal(element('recordingTop').hidden, true);
  run("togglePanel('cameras')");
  assert.match(element('recordingStatus').textContent, /Saved episode.*Recordings/);
  assert.equal(element('recordingTask').disabled, false);
  assert.equal(element('episodeResetControls').hidden, false);
  assert.equal(element('episodeReset').disabled, false);
  assert.equal(element('rubikSceneInfo').hidden, true);
  const oldObject = state.config.banana;
  state.config.banana = {rubik_seed: 0, cube_start_mm: [520, -95, 20.5],
    placement_target_mm: [521, 100, 122], sun: {intensity: 0.8}};
  await run('poll()');
  assert.equal(element('rubikSceneInfo').hidden, false);
  assert.match(element('rubikSceneInfo').textContent, /Seed 0.*520, -95.*521, 100.*80%/);
  state.config.banana = oldObject;
  element('episodeCubeStart').value = 'left';
  await run('resetEpisode()');
  assert.deepEqual(requests.pop(), {url: '/api/episode/reset', body: {position: 'left'}});
  assert.equal(element('episodeResetStatus').textContent, 'Cube reset to left.');
  state.recording = {state: 'error', ready: false, error: 'camera2 stream became stale',
                     path: '/workspace/Recordings/test'};
  await run('poll()');
  assert.match(element('recordingStatus').textContent, /Incomplete episode.*stale/);
  assert.equal(element('recordingToggle').disabled, true);
  unavailable = true;
  await run('poll()');
  assert.match(element('recordingStatus').textContent, /backend recording status unknown/);
  unavailable = false;
  await run('poll()');

  // Real bridge: motor status column, Enable/Disable buttons and Move all to targets.
  state.config.simulation = false;
  state.config.direct_motion_available = true;
  state.config.motors_control_available = true;
  state.status = {motors_enabled: {value: true, age: 0}, motors_powered: {value: 'joint1,joint3', age: 0}};
  state.config.gripper_models = {
    models: {segmentation_model: 'gripper_seg.pt', object_model: 'FastSAM-s.pt',
             detection_model: 'yolov8s-worldv2.pt', detection_prompts: 'kiwi,kiwi fruit',
             vla_model_python: '', vla_checkpoint: '', vla_close_speed_deg_s: 7.5,
    vla_open_speed_deg_s: 10, vla_max_step_deg: 1.5, vla_smoothing_frames: 5,
    vla_stop_on_contact: true, segmentation_fast_speed_deg_s: 20,
    segmentation_slow_speed_deg_s: 6},
    detection_models: ['D:/models/yolov8s-worldv2.pt'],
    segmentation_models: ['D:/models/gripper_seg.pt'], object_models: ['D:/models/FastSAM-s.pt'],
    vla_model_pythons: ['D:/venv/python.exe'],
    vla_checkpoints: ['D:/models/pi05/pretrained_model'], path: 'D:/settings/gripper_models.json',
  };
  await run('poll()');
  assert.equal(element('gripperModelsPanel').hidden, false);
  element('gripperVlaPython').value = 'D:/venv/python.exe';
  element('gripperVlaCheckpoint').value = 'D:/models/pi05/pretrained_model';
  await run('saveGripperModels()');
  assert.deepEqual(requests.at(-1), {url: '/api/gripper/models', body: {models: {
    segmentation_model: 'gripper_seg.pt', object_model: 'FastSAM-s.pt',
    detection_model: 'yolov8s-worldv2.pt', detection_prompts: 'kiwi,kiwi fruit',
    vla_model_python: 'D:/venv/python.exe',
    vla_checkpoint: 'D:/models/pi05/pretrained_model', vla_close_speed_deg_s: 7.5,
    vla_open_speed_deg_s: 10, vla_max_step_deg: 1.5, vla_smoothing_frames: 5,
    vla_stop_on_contact: true, segmentation_fast_speed_deg_s: 20,
    segmentation_slow_speed_deg_s: 6}}});
  assert.equal(element('motorsToggle').hidden, false);
  assert.equal(element('motorHeading').hidden, false);
  assert.ok(element('motorsToggle').innerHTML.includes('Disable motors'));
  assert.equal(element('motor_joint1').textContent, 'ON');
  assert.equal(element('motor_joint2').textContent, 'sleep');
  assert.equal(element('motorsToggle').disabled, false);
  assert.equal(element('directButton').hidden, false);
  assert.equal(element('directButton').disabled, false);
  element('target_joint1').value = '10';
  await run('moveDirectly()');
  assert.equal(requests.at(-1).url, '/api/goto');
  assert.equal(Object.keys(requests.at(-1).body.positions).length, 6);
  assert.equal(requests.at(-1).body.positions.joint1, 10);
  assert.equal(requests.at(-1).body.speed_percent, 30);
  await run('toggleMotors()');
  assert.deepEqual(requests.at(-1), {url: '/api/motors', body: {enable: false}});
  state.status.motors_enabled.value = false;
  state.status.motors_powered.value = '';
  await run('poll()');
  assert.ok(element('motorsToggle').innerHTML.includes('Enable motors'));
  assert.equal(element('motor_joint1').textContent, 'OFF');
  assert.equal(element('motorsToggle').className, 'big motors-off');
  assert.equal(element('directButton').disabled, true);
  await run('toggleMotors()');
  assert.deepEqual(requests.at(-1), {url: '/api/motors', body: {enable: true}});
  state.status.motors_enabled.age = 5;
  await run('poll()');
  assert.ok(element('motorsToggle').innerHTML.includes('Motors unknown'));
  assert.equal(element('motorsToggle').disabled, true);
  assert.equal(element('motor_joint1').textContent, '–');

  // Endstops live in the joint table; STOP latches until START (bridge ~/armed).
  state.config.endstops = ['joint1', 'joint2'];
  state.status = {motors_enabled: {value: true, age: 0}, motors_powered: {value: '', age: 0},
                  limit_switches: {value: 'joint2', age: 0}, armed: {value: true, age: 0}};
  await run('poll()');
  assert.equal(element('endstopHeading').hidden, false);
  assert.equal(element('endstop_joint1').textContent, 'released');
  assert.equal(element('endstop_joint2').textContent, 'PRESSED');
  assert.equal(element('endstop_joint2').className, 'lamp on');
  assert.equal(element('endstop_joint3'), null);
  // Per-joint homing status lives in the joint table (bridge ~/homed + ~/homing_status).
  assert.equal(element('homingHeading').hidden, false);
  state.status.homed = {value: 'joint1', age: 0};
  state.status.homing_status = {value: 'joint2: homing failed: no switch', age: 1};
  await run('poll()');
  assert.equal(element('homed_joint1').textContent, 'homed');
  assert.equal(element('homed_joint2').textContent, 'failed');
  assert.equal(element('homed_joint3').textContent, 'not homed');
  delete state.status.homed;
  delete state.status.homing_status;
  assert.equal(element('runToggle').textContent, 'STOP');
  assert.equal(element('jogPlus_joint1').disabled, false);
  await run('toggleRun()');
  assert.equal(requests.at(-1).url, '/api/stop');
  assert.equal(element('runToggle').textContent, 'START');
  assert.equal(element('runToggle').disabled, true, 'a double click on STOP must not START');
  state.status.armed = {value: false, age: 3};
  run('startGuardUntil = 0');
  await run('poll()');
  assert.equal(element('runToggle').textContent, 'START');
  assert.equal(element('runToggle').className, 'big run-start');
  assert.equal(element('runToggle').disabled, false);
  assert.equal(element('jogPlus_joint1').disabled, true);
  assert.equal(element('directButton').disabled, true);
  const before = requests.length;
  await run("startJog('joint1', 1)");
  await run('moveDirectly()');
  assert.equal(requests.length, before, 'no motion request while stopped');
  await run('toggleRun()');
  assert.equal(requests.at(-1).url, '/api/unlock');
  state.status.armed = {value: true, age: 0};
  await run('poll()');
  assert.equal(element('runToggle').textContent, 'STOP');
  assert.equal(element('jogPlus_joint1').disabled, false);
  context.document.hasFocus = () => true;
  const pad = {id: 'test pad', mapping: 'standard', axes: [0, 0, 0, 0],
               buttons: Array.from({length: 8}, () => ({pressed: false, value: 0}))};
  context.navigator.getGamepads = () => [pad];
  run('padLoop()');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(element('padStatus').textContent, 'active');
  assert.equal(element('padStatus').className, 'ok');
  assert.equal(element('padinfo').hidden, true);
  assert.equal(element('padinfo').textContent, '');
  pad.axes[0] = .05; pad.axes[1] = .55; pad.buttons[5] = {pressed: true, value: 1};
  run('padLoop()');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requests.at(-1).body.mapped, true);
  assert.equal(requests.at(-1).body.axes[0], 0);
  assert.ok(Math.abs(requests.at(-1).body.axes[1] + .5) < 1e-10);
  assert.equal(requests.at(-1).body.axes[4], 1);
  for (const [i, control] of ['right_x', 'left_y', 'right_y', 'right_x', 'lt_rt'].entries()) {
    element('padControl' + i).value = control;
    element('padInvert' + i).checked = i === 0 || i === 1 || i === 2;
    element('padDeadzone' + i).value = i === 4 ? '.4' : '.2';
  }
  run('padSettingsEdited(); padLoop()');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(element('padStatus').textContent, 'mapping paused');
  assert.match(element('padinfo').textContent, /mapping paused/);
  assert.deepEqual(requests.at(-1).body.axes, [0, 0, 0, 0, 0]);
  await run('savePadSettings()');
  assert.equal(state.gamepad_settings.settings.joints[0].control, 'right_x');
  assert.equal(state.gamepad_settings.settings.joints[4].control, 'lt_rt');
  assert.equal(state.gamepad_settings.settings.joints[0].deadzone, .2);
  assert.equal(state.gamepad_settings.settings.joints[4].deadzone, .4);
  assert.equal(run("validPadSettings({joints: padSettings.joints.map((j, i) => ({...j, deadzone: i === 1 ? 1 : j.deadzone}))})"), false);
  run('padLoop()');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(element('padStatus').textContent, 'release controls');
  assert.match(element('padinfo').textContent, /release controls/);
  pad.axes = [0, 0, 0, 0]; pad.buttons[5] = {pressed: false, value: 0};
  pad.buttons[6] = {pressed: false, value: .3};
  pad.buttons[7] = {pressed: false, value: .3};
  assert.equal(run('padButtonsNeutral(navigator.getGamepads()[0])'), true);
  pad.buttons[6] = {pressed: false, value: .45};
  pad.buttons[7] = {pressed: false, value: .45};
  assert.equal(run('padButtonsNeutral(navigator.getGamepads()[0])'), false);
  pad.buttons[6] = {pressed: false, value: 0};
  pad.buttons[7] = {pressed: false, value: 0};
  run('padLoop()');
  await new Promise(resolve => setImmediate(resolve));
  pad.axes[2] = .6;
  pad.buttons[7] = {pressed: true, value: .6};
  run('padLoop()');
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(Math.abs(requests.at(-1).body.axes[0] + .5) < 1e-10);
  assert.ok(Math.abs(requests.at(-1).body.axes[4] - (1 / 3)) < 1e-10);
  run('padSettingsEdited()');
  pad.buttons[1] = {pressed: true, value: 1};
  run('padLoop()');
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(requests.at(-1).body.axes, [0, 0, 0, 0, 0]);
  assert.equal(requests.at(-1).body.buttons[1], 1);
  context.navigator.getGamepads = () => [];
  run('padLoop()');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(element('padStatus').textContent, 'not connected');
  assert.equal(element('padStatus').className, 'bad');
  assert.equal(element('padinfo').hidden, true);
  assert.deepEqual(requests.at(-1).body.axes, [0, 0, 0, 0, 0]);

  run("config.board_config_available = true; boardConfigText = 'motion: true\\n'; $('boardConfigText').value = boardConfigText");
  await run('sendBoardConfig()');
  assert.equal(element('boardConfigStatus').textContent, 'Saved');
  assert.equal(element('msg').textContent, 'Saved');
  assert.equal(requests.at(-1).url, '/api/board_config');
  boardConfigFailure = true;
  await run('sendBoardConfig()');
  assert.equal(element('boardConfigStatus').textContent, 'Board rejected config');
  assert.equal(element('boardConfigStatus').className, 'bad');
  assert.equal(element('msg').textContent, 'Board rejected config');

  // Gripper jaws from arm_vision gripper_jaws: gauge ring, readout, camera overlay, camera homing.
  state.jaws = {node: true, ok: true, joint: 'joint4', gap_px: 5.3, jaw_deg: 3.5, closed: false,
                image: [320, 240], edges: [[100, 133.2, 138.5], [110, 133.4, 138.7]], age_s: 0.05,
                homing: {state: 'idle', message: '', available: true},
                grip: {enabled: false, state: 'waiting', message: 'waiting for an object'}};
  state.vla_grip = {node: true, enabled: false, state: 'off', message: 'VLA Pi0.5 is off'};
  state.joints = {joint4: {position_deg: 0.1}};
  element('cam').hidden = false;
  await run('poll()');
  assert.ok(element('camdot_joint4') && !element('camdot_joint1'));
  assert.equal(element('camdot_joint4').className, 'dot cam');
  assert.match(element('jawsReadout_joint4').innerHTML, /camera 3\.50°[\s\S]*Δ −3\.40°[\s\S]*gap 5\.3 px/);
  assert.equal(element('jawsHome_joint4').disabled, false);
  assert.match(element('cam_jawsLabels').innerHTML, /JAWS 3\.50°[\s\S]*5\.3 px/);
  assert.match(element('cam_jaws').innerHTML, /polyline class="edge left" points="133.2,100 133.4,110"/);
  assert.equal(element('cam_jaws').style.display, 'block');
  assert.equal(element('jawsToggle').hidden, false);
  assert.equal(element('gripperCard').hidden, false);
  assert.equal(element('objectDetectionMode').textContent.trim(), 'Object detection: off');
  assert.equal(element('segmentationMode').textContent.trim(), 'Segmentation: off');
  assert.equal(element('vlaMode').textContent.trim(), 'VLA Pi0.5: off');
  await run("toggleGripMode('object_detection')");
  assert.deepEqual(requests.at(-1), {url: '/api/gripper/mode',
                                     body: {mode: 'object_detection', enable: true}});
  await run("toggleGripMode('segmentation')");
  assert.deepEqual(requests.at(-1), {url: '/api/gripper/mode',
                                     body: {mode: 'segmentation', enable: true}});
  await run("toggleGripMode('vla_pi05')");
  assert.deepEqual(requests.at(-1), {url: '/api/gripper/mode',
                                     body: {mode: 'vla_pi05', enable: true}});
  await run('jawsHome()');
  assert.equal(requests.at(-1).url, '/api/jaws/home');
  state.jaws = {...state.jaws, closed: true, gap_px: 0, jaw_deg: 0, homing: {state: 'running', message: 'step 2', available: true}};
  await run('poll()');
  assert.equal(element('camdot_joint4').className, 'dot cam closed');
  assert.equal(element('jawsHome_joint4').textContent, 'Abort camera homing');
  assert.match(element('cam_jawsLabels').innerHTML, /CAMERA HOMING/);
  await run('jawsHome()');
  assert.equal(requests.at(-1).url, '/api/jaws/abort');
  // A gripped object hides the gap: jaws located by their shape, object box and chip, no Δ.
  state.jaws = {...state.jaws, closed: false, gap_px: 110, jaw_deg: 72.4, source: 'template',
                object: {label: 'object', box: [90, 78, 193, 205], area: 0.57, held: true},
                homing: {state: 'idle', available: true}};
  await run('poll()');
  assert.match(element('cam_jaws').innerHTML, /<rect class="object held" x="90" y="78" width="103" height="127"/);
  assert.match(element('cam_jawsLabels').innerHTML, /object · held[\s\S]*by jaw shape/);
  assert.match(element('jawsReadout_joint4').innerHTML, /object held/);
  assert.doesNotMatch(element('jawsReadout_joint4').innerHTML, /Δ/);
  // Segmentation: jaws red, object green, both under the edges; the outline replaces the box.
  state.jaws = {...state.jaws, segments: {jaws: [[0, 90, 80, 90, 80, 205, 0, 205], [1, 2]],
                                          object: [[95, 80, 190, 80, 190, 200, 95, 200]]}};
  await run('poll()');
  const overlay = element('cam_jaws').innerHTML;
  assert.match(overlay, /^<polygon class="seg jaws" points="0,90 80,90 80,205 0,205"\/><polygon class="seg object" points="95,80 190,80 190,200 95,200"\/>/);
  assert.equal((overlay.match(/class="seg /g) || []).length, 2);   // the 1-point jaw polygon is dropped
  assert.doesNotMatch(overlay, /<rect class="object/);
  assert.ok(overlay.indexOf('class="seg object"') < overlay.indexOf('class="edge left"'));
  run('toggleJawsOverlay()');
  assert.equal(element('cam_jaws').style.display, 'none');
  delete state.jaws;
  await run('poll()');
  assert.equal(element('camdot_joint4'), null);
  checkHelpHover();
  console.log('PASS: initial empty DOM, delayed ROS state, new rows and HTTP reconnect');
}

function checkHelpHover() {
  const handlers = {};
  const tooltip = element('helpTooltip');
  let onLeave;
  let overTooltip = false;
  Object.assign(tooltip, {offsetWidth: 250, offsetHeight: 40, matches: () => overTooltip});
  const button = {
    closest() { return this; },
    getAttribute: () => 'executionHint',
    getBoundingClientRect: () => ({left: 80, right: 104, top: 100, bottom: 124}),
    matches: () => false,
  };
  context.MutationObserver = class { observe() {} disconnect() {} };
  context.document.documentElement = {clientWidth: 390, clientHeight: 844};
  context.document.addEventListener = (name, handler) => { handlers[name] = handler; };
  context.setTimeout = callback => { onLeave = callback; };
  context.clearTimeout = () => { onLeave = null; };
  run('initHelp()');
  handlers.pointerover({target: button, pointerType: 'mouse'});
  assert.equal(tooltip.hidden, false);
  assert.equal(tooltip.textContent, element('executionHint').textContent);
  overTooltip = true;
  handlers.pointerout({target: button, pointerType: 'mouse'});
  onLeave();
  assert.equal(tooltip.hidden, false, 'help stays open while hovering the tooltip');
  overTooltip = false;
  handlers.pointerout({target: tooltip, pointerType: 'mouse'});
  onLeave();
  assert.equal(tooltip.hidden, true);
}

main().catch(error => { console.error(error); process.exitCode = 1; });
