"""Grip object: close the gripper on an object seen between the jaws, open it when there is none.

Pure logic (no ROS), driven by the gripper_jaws node at a fixed rate:
``velocity = grip.update(measurement, motor_deg, now)`` returns the gripper joint velocity [deg/s]
to jog with (0 = stand still).

The object is never squeezed on purpose: the jaws close until they touch it and the motor stops
there (it keeps its position, so the object stays held without closing further). Contact is seen
in two ways, whichever comes first:
  - camera: the object reaches from jaw to jaw ('held') and the gap is about its width
    (median of the widths seen before contact, plus held_px),
  - stall: the motor keeps closing but the gap no longer shrinks (stall_deg of motor travel and
    stall_s after the jaws were seen following the motor).
Closing is fast while the jaws are far from the object and slow (slow deg/s) near it; without
a reliable camera measurement it only continues while the jaws are certainly still far from it.

States:
  waiting  nothing to do; an object seen for settle_s starts closing, no object for vanish_s
           opens the gripper (to open_deg)
  opening  opening to open_deg
  closing  closing on the object
  holding  stopped on the object; when the object is gone (bright gap between the jaws again)
           for vanish_s the gripper opens
After a miss (the jaws closed without finding the object) or a lost camera, no new attempt is
made until the gripper has been seen empty.
"""

import statistics
from collections import deque


class AutoGrip:
    open_deg = 75.0        # opening target [deg of the joint]
    closed_deg = 0.0       # closing limit of the motor (with backlash the jaws may still be open)
    fast = 20.0            # deg/s far from the object
    slow = 6.0             # deg/s near the object
    slow_px = 30.0         # slow down when the gap is less than 1.4 x the object width + this
    #                        (the seen width is often too small: lit or shadowed parts are missed)
    held_px = 5.0          # contact when the object touches both jaws and gap <= width + this
    settle_s = 0.5         # object seen this long before closing
    vanish_s = 1.0         # object gone this long before opening
    lost_s = 0.6           # no usable camera measurement this long while closing: give up
    stall_deg = 3.0        # motor travel without the gap shrinking: the jaws are on the object
    stall_s = 0.4          # ... and at least this long (camera frames lag behind the motor)
    stall_px = 1.5         # gap change below this is "not shrinking"
    moved_px = 3.0         # jaws must have moved this much before a stall counts (backlash)
    backlash_deg = 35.0    # motor travel that may not move the jaws after reversing
    close_sign = -1.0      # joint direction of closing (0 deg = jaws touch, opening is +)

    def __init__(self, px_per_deg, image_width=320, **params):
        for name, value in params.items():
            if not hasattr(type(self), name) or name.startswith('_'):
                raise TypeError(f'unknown AutoGrip parameter {name}')
            setattr(self, name, float(value))
        self.px_per_deg = float(px_per_deg)
        self.image_width = image_width
        self.reset()

    def reset(self):
        self.state = 'waiting'
        self.message = 'waiting for an object'
        self.armed = True               # a new grip may start (False after a miss)
        self._widths = deque(maxlen=15)
        self._seen_since = None
        self._empty_since = None
        self._gone_since = None
        self._last_good = None
        self._start_motor = None
        self._start_gap = None
        self._best = None               # (gap, motor, time) where the gap last shrank
        self._following = False         # jaws seen following the motor while closing
        self._good_motor = None         # motor angle at the last usable measurement
        self._progress = None           # (motor, time) of the last opening progress

    @property
    def width_px(self):
        """Estimated object width [px at the calibration image width] or None."""
        return statistics.median(self._widths) if self._widths else None

    def to_dict(self):
        width = self.width_px
        return {'state': self.state, 'message': self.message, 'armed': self.armed,
                'width_px': None if width is None else round(width, 1)}

    # ---------------------------------------------------------------- update

    def update(self, m, motor_deg, now):
        """Velocity [deg/s] of the gripper joint. m: latest JawMeasurement (None if stale)."""
        if motor_deg is None:
            return self._stop('waiting', 'gripper position unknown')
        scale = (m.image_size[0] / self.image_width) if m is not None and m.image_size[0] else 1.0
        ok = m is not None and m.ok
        gap = m.gap_px / scale if ok else None
        obj = m.object if ok else None
        seen = obj is not None and obj.get('label') == 'object'
        held = seen and bool(obj.get('held'))
        width = obj.get('width_px') if seen else None
        if width is not None and not held:
            self._widths.append(width / scale)
        empty = ok and obj is None
        # The gripper is certainly empty only with the bright gap visible between open jaws: a
        # held object can also hide in a dark background. The segmentation model sees objects
        # on any background.
        gone = empty and m.source in ('gap', 'model') and not m.closed
        self._seen_since = (self._seen_since or now) if seen else None
        self._empty_since = (self._empty_since or now) if empty else None
        self._gone_since = (self._gone_since or now) if gone else None
        if self._empty_since is not None and now - self._empty_since >= self.vanish_s:
            self.armed = True

        if self.state == 'opening':
            if motor_deg >= self.open_deg - 0.5:
                return self._stop('waiting', 'open, waiting for an object')
            if self._progress is None or motor_deg > self._progress[0] + 0.2:
                self._progress = (motor_deg, now)
            elif now - self._progress[1] > 2.0:
                return self._stop('waiting', f'opening stopped at {motor_deg:.0f} deg (limit?)')
            return -self.close_sign * max(self.slow, min(self.fast, 2.0 * (self.open_deg - motor_deg)))

        if self.state == 'holding':
            if self._gone_since is not None and now - self._gone_since >= self.vanish_s:
                return self._open('object removed')
            return 0.0

        if self.state == 'closing':
            return self._closing(ok, gap, seen, held, motor_deg, now)

        # waiting
        if seen and self.armed and now - self._seen_since >= self.settle_s:
            self.state, self.message = 'closing', 'closing on the object'
            self._start_motor, self._start_gap, self._best = motor_deg, None, None
            self._following, self._good_motor = False, motor_deg
            self._last_good = now
            return self._closing(ok, gap, seen, held, motor_deg, now)
        if (self._empty_since is not None and now - self._empty_since >= self.vanish_s
                and motor_deg < self.open_deg - 1.0):
            self._widths.clear()
            return self._open('no object: opening')
        if seen and not self.armed:
            self.message = 'remove the object (missed it) to try again'
        return 0.0

    def _closing(self, ok, gap, seen, held, motor_deg, now):
        if ok and gap <= 2.0:
            self.armed = False
            return self._open('closed without finding the object: opening')
        if motor_deg <= self.closed_deg + 0.5:
            # The motor can not close further; with backlash the jaws may still be on the object.
            if seen:
                return self._stop('holding', 'holding the object (closing limit reached)')
            self.armed = False
            return self._open('closing limit reached without the object: opening')
        if self._gone_since is not None and now - self._gone_since >= self.vanish_s:
            return self._open('object gone: opening')
        width = self.width_px
        if not ok:
            # Blind: continue only while the jaws are certainly far from the object (the motor
            # angle underestimates the opening after reversing, which is on the safe side).
            if width is not None and motor_deg * self.px_per_deg > max(2.0 * width, width + 60.0):
                return self.close_sign * self.fast
            if now - self._last_good >= self.lost_s:
                self.armed = False
                return self._stop('waiting', 'jaws not visible while closing: stopped')
            return 0.0
        self._last_good = now
        if self._start_gap is None or self._good_motor - motor_deg > self.stall_deg:
            # First view, or seen again after closing blind: the jaws may have moved unseen.
            self._start_gap, self._start_motor = gap, motor_deg
            self._best, self._following = None, False
        self._good_motor = motor_deg
        if self._best is None:
            self._best = (gap, motor_deg, now)
        elif gap < self._best[0] - self.stall_px:
            # The jaws follow the motor (not just moved while unseen, or sitting in backlash).
            shrink, travel = self._best[0] - gap, self._best[1] - motor_deg
            self._following = self._following or (
                self._start_gap - gap >= self.moved_px
                and travel <= 2.0 * shrink / self.px_per_deg + self.stall_deg)
            self._best = (gap, motor_deg, now)
        if held and width is not None and gap <= width + self.held_px:
            return self._stop('holding', f'holding the object (contact, gap {gap:.0f} px)')
        travel = self._best[1] - motor_deg
        if (self._following and travel >= self.stall_deg and now - self._best[2] >= self.stall_s) or (
                not self._following
                and self._start_motor - motor_deg >= self.backlash_deg + self.stall_deg):
            return self._stop('holding', f'holding the object (jaws stopped, gap {gap:.0f} px)')
        near = width is None or gap < 1.4 * width + self.slow_px
        return self.close_sign * (self.slow if near else self.fast)

    def _open(self, message):
        self.state, self.message = 'opening', message
        self._progress = None
        return -self.close_sign * self.slow

    def _stop(self, state, message):
        self.state, self.message = state, message
        return 0.0
