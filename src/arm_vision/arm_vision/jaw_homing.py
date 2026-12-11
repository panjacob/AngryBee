"""Camera homing of the gripper: close until the wrist camera sees the jaws touch, call that 0.

The commanded 0 does not close the jaws (the "Full move 0 to 100" recording leaves a ~5 px /
~3.5 deg gap after closing back to 0), so the joint's zero is found optically:

1. open to ``open_deg`` and close to ``approach_deg``: every later move is a closing move, so the
   transmission slack is already taken up in the closing direction;
2. measure the gap -> remaining jaw degrees ``d``; re-label the current position as
   ``margin + d`` (firmware Z, no motion) so the estimated contact is at ``margin`` (> 0, inside
   the soft limits even when the joint is referenced);
3. close most of the way (``margin + share * d``), or to the contact estimate when ``d`` is small,
   measure again, repeat until the jaws touch; press ``press_deg`` further (a sub-pixel gap still
   reads as closed);
4. set the joint's zero there.

ROS-free: the node passes callables, the tests pass a simulated gripper.
"""

import time


class HomingAborted(Exception):
    pass


class CameraHoming:
    def __init__(self, move, set_position, set_zero, position, measure, aborted=lambda: False,
                 log=lambda text: None, open_deg=30.0, approach_deg=15.0, margin_deg=2.0,
                 share=0.8, fine_deg=1.0, press_deg=0.5, max_steps=12, max_resets=3):
        """move(deg), set_position(deg), set_zero(): block until done, raise RuntimeError on failure.
        position() -> motor deg. measure() -> (gap_px, jaw_deg, closed) of fresh frames, or None."""
        self.move, self.set_position, self.set_zero = move, set_position, set_zero
        self.position, self.measure, self.aborted, self.log = position, measure, aborted, log
        self.open_deg, self.approach_deg, self.margin_deg = open_deg, approach_deg, margin_deg
        self.share, self.fine_deg, self.press_deg = share, fine_deg, press_deg
        self.max_steps, self.max_resets = max_steps, max_resets
        self.shift = 0.0      # new coordinate - old coordinate, summed over the re-labels

    def _check(self):
        if self.aborted():
            raise HomingAborted('aborted')

    def _relabel(self, deg):
        self.shift += deg - self.position()
        self.set_position(deg)

    def _measure(self):
        self._check()
        result = self.measure()
        if result is None:
            raise RuntimeError('jaw edges not visible in the camera')
        return result

    def run(self):
        """Home; returns (old-coordinate deg where the jaws touch, steps). Raises on failure."""
        start = self.position()
        for _ in range(self.max_resets + 1):
            self._check()
            self.log(f'opening to {self.open_deg:.0f} deg, closing to {self.approach_deg:.0f} deg')
            self.move(self.open_deg)
            self._check()
            self.move(self.approach_deg)
            _, jaw_deg, closed = self._measure()
            if not closed:
                break
            # Touching already at approach_deg: the contact lies above it. Lower the coordinates
            # so the next open/approach cycle ends (open - approach) deg further open, and retry.
            self.log(f'jaws already closed at {self.approach_deg:.0f} deg, shifting the zero')
            self._relabel(self.position() - (self.open_deg - self.approach_deg))
        else:
            raise RuntimeError('jaws stay closed: check the camera calibration')

        for step in range(1, self.max_steps + 1):
            self._relabel(self.margin_deg + jaw_deg)
            fine = jaw_deg < self.fine_deg
            target = self.margin_deg + (0.0 if fine else (1.0 - self.share) * jaw_deg)
            self.log(f'step {step}: jaws {jaw_deg:.2f} deg open, closing to {target:.2f}')
            self._check()
            self.move(target)
            _, jaw_deg, closed = self._measure()
            if closed:
                # "Closed" allows a sub-pixel gap: press a little more so 0 really is shut.
                self.move(self.position() - self.press_deg)
                contact_old = self.position() - self.shift
                self.set_zero()
                self.shift = -contact_old
                self.log(f'jaws touch: new 0 (was {contact_old:+.2f} deg, '
                         f'started at {start:.2f})')
                return contact_old, step
        raise RuntimeError(f'jaws not closed after {self.max_steps} steps')


def wait_until(predicate, timeout, period=0.02, aborted=lambda: False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if aborted():
            raise HomingAborted('aborted')
        if predicate():
            return True
        time.sleep(period)
    return False
