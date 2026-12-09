"""Image-based visual servoing for an eye-in-hand camera, without a camera/kinematic model.

Features f = (u, v, w) in pixels: target centre minus the gripper grasp point (u right, v down)
and the target's width. The goal is f* = (0, 0, fill * jaw gap): the target sits between the jaws
and is as wide as a chosen fraction of the open jaw gap, i.e. it is at jaw depth.

The image Jacobian J = df/dq (3 x joints, px per degree) is measured by small probe moves of each
joint, then refined after every step with Broyden's rank-one update. Each step solves a damped
least squares problem and is limited per joint (look-then-move: move, settle, look again).
"""

import numpy as np


def features(target_center, target_width, grasp_point):
    return np.array([target_center[0] - grasp_point[0], target_center[1] - grasp_point[1],
                     float(target_width)])


def goal_features(jaw_gap_px, fill):
    return np.array([0.0, 0.0, fill * jaw_gap_px])


def jacobian_from_probes(f0, probes):
    """probes: list of (dq_deg, f_after) per joint, in joint order -> J [px/deg]."""
    columns = [(np.asarray(f) - f0) / dq for dq, f in probes]
    return np.stack(columns, axis=1)


def broyden_update(jacobian, dq, df, min_norm=1e-3):
    dq = np.asarray(dq, float)
    denom = float(dq @ dq)
    if denom < min_norm:
        return jacobian
    return jacobian + np.outer(np.asarray(df, float) - jacobian @ dq, dq) / denom


def servo_step(jacobian, error, gain=0.5, damping=2.0, max_step_deg=3.0, weights=(1.0, 1.0, 1.0)):
    """Joint step [deg] that reduces error = f - f*; damped least squares, scaled so no joint moves
    more than max_step_deg."""
    w = np.diag(weights)
    jw = w @ jacobian
    ew = w @ np.asarray(error, float)
    n = jacobian.shape[1]
    dq = -gain * np.linalg.solve(jw.T @ jw + damping ** 2 * np.eye(n), jw.T @ ew)
    peak = float(np.max(np.abs(dq))) if n else 0.0
    if peak > max_step_deg:
        dq *= max_step_deg / peak
    return dq


def converged(error, center_tol_px, width_tol_px):
    return (abs(error[0]) <= center_tol_px and abs(error[1]) <= center_tol_px
            and error[2] >= -width_tol_px)
