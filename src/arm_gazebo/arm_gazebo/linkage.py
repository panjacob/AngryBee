"""Lapa finger geometry. The hinge angle increases towards open on both sides."""

import math

# Pivot offset minus the inward extent of the STL pad, and pivot-to-jaw vector [m].
BASE = .0226 - .00698
X, Z = .00868, .04924


def half_gap(angle):
    return BASE + X * math.cos(angle) + Z * math.sin(angle)


def lever(angle):
    """d(half gap)/d(angle) converts angular velocity to m/s and N to Nm."""
    return Z * math.cos(angle) - X * math.sin(angle)


def hinge_angle(distance):
    return math.asin((distance - BASE) / math.hypot(X, Z)) - math.atan2(X, Z)
