"""AutoGrip (Grip object) against a simulated gripper: jaws stop on the object, never squeeze it."""

from arm_vision.auto_grip import AutoGrip
from arm_vision.jaw_edges import JawMeasurement

PPD = 1.5          # px of gap per joint degree
DT = 0.05


class Gripper:
    """Joint angle -> gap; a rigid object of width_px between the jaws stops them.

    backlash: degrees the motor turns after reversing before the jaws follow (the jaws start
    fully on the opening side, as after opening the gripper).
    """

    def __init__(self, motor=75.0, width_px=None, seen_width=None, reports_held=True, backlash=0.0):
        self.motor, self.width, self.reports_held = motor, width_px, reports_held
        self.backlash, self.jaw = backlash, motor
        self.seen_width = width_px if seen_width is None else seen_width
        self.visible = width_px is not None
        self.min_motor = motor

    @property
    def gap(self):
        free = self.jaw * PPD
        return max(free, self.width) if self.width is not None else free

    def measure(self, camera=True):
        if not camera:
            return None
        obj = None
        if self.visible:
            touching = self.width is not None and self.gap <= self.width + 0.5
            obj = {'label': 'object', 'held': touching and self.reports_held,
                   'width_px': self.seen_width}
        source = 'template' if obj else 'gap'
        return JawMeasurement(True, self.gap, self.gap / PPD, self.gap < 1, 10, 10, [],
                              (320, 240), source, object=obj, shape_ok=True)

    def run(self, grip, seconds, now=0.0, camera=True):
        for _ in range(int(seconds / DT)):
            v = grip.update(self.measure(camera), self.motor, now)
            self.motor = max(-5.0, self.motor + v * DT)
            self.jaw = min(max(self.jaw, self.motor), self.motor + self.backlash)
            self.min_motor = min(self.min_motor, self.motor)
            now += DT
        return now


def contact_deg(width):
    return width / PPD


def test_closes_and_stops_at_contact():
    sim, grip = Gripper(width_px=50.0), AutoGrip(PPD)
    sim.run(grip, 10)
    assert grip.state == 'holding', grip.message
    assert 'contact' in grip.message
    assert sim.gap <= 50.5
    assert contact_deg(50) - sim.motor < 1.0          # stopped right at the object


def test_stall_stops_when_width_is_underestimated():
    # The camera sees only part of the object (and never reports it touching both jaws).
    sim = Gripper(width_px=50.0, seen_width=30.0, reports_held=False)
    grip = AutoGrip(PPD)
    sim.run(grip, 15)
    assert grip.state == 'holding', grip.message
    assert 'stopped' in grip.message
    assert contact_deg(50) - sim.motor <= grip.stall_deg + 1.0


def test_opens_when_empty():
    sim, grip = Gripper(motor=20.0), AutoGrip(PPD)
    sim.run(grip, 1.5)
    assert grip.state == 'opening'
    sim.run(grip, 10, now=1.5)
    assert grip.state == 'waiting'
    assert abs(sim.motor - grip.open_deg) < 1.5


def test_miss_opens_and_waits_for_empty_gripper():
    sim = Gripper(width_px=None)
    sim.visible, sim.seen_width = True, 20.0      # "seen" but nothing physical to stop on
    grip = AutoGrip(PPD)
    now = sim.run(grip, 12)
    assert sim.min_motor <= 2.0                   # jaws closed (seen by the camera)
    assert not grip.armed
    now = sim.run(grip, 8, now)
    assert grip.state == 'waiting' and sim.motor >= grip.open_deg - 1.5
    assert 'remove' in grip.message                # no new attempt while it is still seen
    sim.visible = False
    now = sim.run(grip, 1.5, now)
    assert grip.armed


def test_opens_when_held_object_is_removed():
    sim, grip = Gripper(width_px=50.0), AutoGrip(PPD)
    now = sim.run(grip, 10)
    assert grip.state == 'holding'
    sim.width, sim.visible = None, False           # taken out of the jaws
    now = sim.run(grip, 0.5, now)
    assert grip.state == 'holding'                 # not before vanish_s
    sim.run(grip, 6, now)
    assert grip.state in ('opening', 'waiting')
    assert sim.motor > contact_deg(50) + 10


def test_holding_does_not_open_when_jaws_are_hidden():
    # Held object over a dark background: no bright gap, nothing seen -> keep holding.
    sim, grip = Gripper(width_px=50.0), AutoGrip(PPD)
    now = sim.run(grip, 10)
    m = JawMeasurement(True, 50.0, 33.0, False, 10, 10, [], (320, 240), 'template', shape_ok=True)
    for _ in range(100):
        assert grip.update(m, sim.motor, now) == 0.0
        now += DT
    assert grip.state == 'holding'


def test_lost_camera_near_object_stops():
    sim, grip = Gripper(motor=45.0, width_px=50.0), AutoGrip(PPD)
    now = sim.run(grip, 1.0)
    assert grip.state == 'closing'
    before = sim.motor
    sim.run(grip, 3, now, camera=False)
    assert grip.state == 'waiting' and 'not visible' in grip.message
    assert before - sim.motor < 0.5


def test_no_motion_without_motor_position():
    grip = AutoGrip(PPD)
    assert grip.update(Gripper(width_px=50).measure(), None, 0.0) == 0.0


def test_scaled_image():
    sim, grip = Gripper(width_px=50.0), AutoGrip(PPD)
    original = sim.measure

    def doubled(camera=True):
        m = original(camera)
        if m is None:
            return None
        m.gap_px *= 2
        m.image_size = (640, 480)
        if m.object:
            m.object['width_px'] *= 2
        return m
    sim.measure = doubled
    sim.run(grip, 10)
    assert grip.state == 'holding' and contact_deg(50) - sim.motor < 1.0


def test_backlash_is_not_a_stall():
    sim, grip = Gripper(width_px=50.0, backlash=30.0), AutoGrip(PPD)
    sim.run(grip, 15)
    assert grip.state == 'holding' and 'contact' in grip.message
    assert sim.gap <= 50.5


def test_closing_limit_with_object_holds():
    # Backlash so large that the motor reaches its limit before the jaws stall on the object.
    sim = Gripper(width_px=50.0, seen_width=30.0, reports_held=False, backlash=33.0)
    grip = AutoGrip(PPD)
    sim.run(grip, 20)
    assert grip.state == 'holding' and 'limit' in grip.message
    assert sim.motor >= -0.5


def test_stall_after_backlash():
    sim = Gripper(width_px=50.0, seen_width=30.0, reports_held=False, backlash=20.0)
    grip = AutoGrip(PPD)
    sim.run(grip, 20)
    assert grip.state == 'holding' and 'stopped' in grip.message
    assert contact_deg(50) - (sim.motor + sim.backlash) <= grip.stall_deg + 1.0
