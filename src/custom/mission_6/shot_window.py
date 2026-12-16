"""Opt-in Mission 6 shot selection. Inputs are local ROS observations only."""
import math
import time
import numpy as np


def window(gap, lateral, width):
    """Stop advancing once a shot is feasible, even off the centreline."""
    if not all(map(math.isfinite, (gap, lateral, width))) or not 4.55 < width < 5.45:
        return 'invalid_goal_geometry'
    if gap > 1.85:
        return 'advance'
    if gap < 1.12:
        return 'too_close_to_keeper'
    # Reserve space by both posts and avoid a steep turn into the ball.
    if abs(lateral) > min(width / 2 - .80, (gap + .5) * math.tan(math.radians(40))):
        return 'outside_shot_angle'
    return 'shoot'


def fit_motion(rows, goal, now):
    """Fit visible keeper positions, allowing gaps when it leaves the FOV."""
    rows = [row for row in rows if 0 <= now - row['t'] < 18.]
    if len(rows) < 10 or now - rows[-1]['t'] > 1.8 or rows[-1]['t'] - rows[0]['t'] < 6.:
        return None
    ts = np.array([row['t'] for row in rows]) - now
    points = np.array([row['center'][:2] for row in rows])
    x = (points - goal['center']) @ goal['axis']
    # Batch least squares so time used to fit does not shift the shot phase.
    frequencies = 2 * np.pi / np.linspace(2., 5., 601)
    phases = frequencies[:, None] * ts
    design = np.stack([np.sin(phases), np.cos(phases), np.ones_like(phases)], axis=2)
    coefficients = np.linalg.pinv(design) @ x
    residual = np.einsum('ijk,ik->ij', design, coefficients) - x
    errors = np.sqrt(np.mean(residual**2, axis=1))
    k = int(errors.argmin())
    amp = float(np.linalg.norm(coefficients[k, :2]))
    if errors[k] > .12 or not .85 < amp < goal['width'] * .60:
        return None
    return frequencies[k], coefficients[k], float(errors[k])


def opening(fit, lane):
    omega, coef, error = fit
    # Prior ROS measurements: foot contact near 7.97 s, keeper entry near 8.26 s.
    dt = np.linspace(8.12, 8.72, 16)
    path = np.sin(omega * dt) * coef[0] + np.cos(omega * dt) * coef[1] + coef[2]
    clearance = float(np.min(np.abs(path - lane)))
    return dict(period_estimate_s=float(2*np.pi/omega), rmse_m=error, lane_m=lane,
                predicted_min_separation_m=clearance, predicted_start_m=float(path[0]),
                predicted_end_m=float(path[-1]), delay_s=[8.12, 8.72])


def wait_for_opening(visual, node, max_seconds):
    start, _, _ = visual.root()
    deadline = time.monotonic() + 180
    visual.emit('observe_keeper_and_wait_for_opening')
    while time.monotonic() < deadline:
        node.stop()
        now, _, _ = visual.root()
        if now - start > max_seconds:
            break
        status = visual.status
        goal = status.get('goal')
        rows = status.get('keeper', [])
        fit = fit_motion(rows, goal, now) if goal else None
        if fit is not None:
            # Project the ball-to-aim line onto the keeper plane in camera-derived coordinates.
            gap, lateral = node._shot_geometry
            lane = lateral * 1.1 / (gap + .5)
            result = opening(fit, lane)
            if result['predicted_min_separation_m'] >= 1.10:
                return dict(source='RGB-D trajectory', observation_stamp=rows[-1]['t'],
                            decision_time=now, **result)
        visual.wait(.05)
    raise TimeoutError('No observed keeper opening across the crossing interval')


def placement(node, goal, *, strike=False):
    """Measure the settled pose immediately before kicking, after the keeper wait."""
    t, root, ball, yaw = node._prepare_alignment().snapshot(strike=strike)
    c, s = math.cos(yaw), math.sin(yaw)
    delta = ball['p'][:2] - root['p'][:2]
    relative = np.array([[c,s],[-s,c]]) @ delta
    aim = np.asarray(goal) - ball['p'][:2]
    error = yaw - math.atan2(aim[1], aim[0]) - math.radians(4.2)
    return dict(t=t, front_m=float(relative[0]), left_m=float(relative[1]),
                yaw_error_deg=math.degrees(math.atan2(math.sin(error), math.cos(error))),
                stance=node._sensor_behaviour.status.get('tap_stance'),
                ball_age_s=node._sensor_behaviour.status.get('ball_age'))
