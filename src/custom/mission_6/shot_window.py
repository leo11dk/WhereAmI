"""Opt-in Mission 6 shot selection. Inputs are local ROS observations only."""
import math
import time
import numpy as np


def window(gap, lateral, width, *, min_gap=1.12, max_gap=1.85):
    """Stop advancing once a shot is feasible, even off the centreline."""
    if not all(map(math.isfinite, (gap, lateral, width))) or not 4.55 < width < 5.45:
        return 'invalid_goal_geometry'
    if gap > max_gap:
        return 'advance'
    if gap < min_gap:
        return 'too_close_to_keeper'
    # Reserve space by both posts and avoid a steep turn into the ball.
    if abs(lateral) > min(width / 2 - .80, (gap + .5) * math.tan(math.radians(40))):
        return 'outside_shot_angle'
    return 'shoot'


def fit_motion(rows, goal, now, *, min_samples=10, min_span=6.):
    """Fit visible keeper positions, allowing gaps when it leaves the FOV."""
    rows = [row for row in rows if 0 <= now - row['t'] < 18.]
    if len(rows) < min_samples or now - rows[-1]['t'] > 1.8 or rows[-1]['t'] - rows[0]['t'] < min_span:
        return None
    ts = np.array([row['t'] for row in rows]) - now
    points = np.array([row['center'][:2] for row in rows])
    x = (points - goal['center']) @ goal['axis']
    x = np.array([row.get('lateral', value) for row, value in zip(rows, x)])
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


def opening(fit, lane, delay=(8.12, 8.72), *, offset=0.):
    omega, coef, error = fit
    # Prior ROS measurements: foot contact near 7.97 s, keeper entry near 8.26 s.
    dt = np.linspace(*delay, 25) + offset
    path = np.sin(omega * dt) * coef[0] + np.cos(omega * dt) * coef[1] + coef[2]
    clearance = float(np.min(np.abs(path - lane)))
    return dict(period_estimate_s=float(2*np.pi/omega), rmse_m=error, lane_m=lane,
                predicted_min_separation_m=clearance, predicted_start_m=float(path[0]),
                predicted_end_m=float(path[-1]), delay_s=list(delay))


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
    if strike and node.params.get('follow_registered_goal'):
        goal = node._sensor_behaviour.registered_goal(t, goal)
    aim = np.asarray(goal) - ball['p'][:2]
    error = yaw - math.atan2(aim[1], aim[0]) - math.radians(4.2)
    return dict(t=t, front_m=float(relative[0]), left_m=float(relative[1]),
                yaw_error_deg=math.degrees(math.atan2(math.sin(error), math.cos(error))),
                stance=node._sensor_behaviour.status.get('tap_stance'),
                ball_age_s=node._sensor_behaviour.status.get('ball_age'))


def sample_planted_shot(node, visual, stance_bounds):
    """Tie the checked strike placement to fresh proprioception in its ROS epoch."""
    from .tap_stance import stance_ok

    visual.check_epoch()
    support = node._kick_controller.planted_shot_joints()
    status = visual.status
    epoch = status.get('odom', {}).get('epoch')
    if (support is None or not epoch or epoch != visual.epoch or not status.get('root_ready')
            or status.get('needs_reacquire') is not False):
        return None
    now = support['t']
    stance = max((s for s in (visual.tap_stance, status.get('tap_stance')) if s),
                 key=lambda s: s['time'], default=None)
    if (not stance_ok(stance, stance_bounds or (.14, .36))
            or not -.03 <= now - stance['time'] <= .30
            or stance['sole_height_difference_m'] > .018):
        return None
    seen = status.get('ball_observed_at')
    ball = status.get('ball_position')
    yaw = status.get('root_yaw')
    if (seen is None or ball is None or yaw is None
            or not -.03 <= now - status.get('t', -math.inf) <= .50 or seen > now + .03):
        return None
    return dict(**support, epoch=epoch, observed_at=seen, ball_xy=tuple(ball[:2]), yaw=yaw)


def check_planted_shot(before, after):
    """Keep the checked pose through a bounded stationary wait unless sensors show a change."""
    if before is None or after is None:
        return dict(accepted=False, reason='planted_support_unavailable')
    elapsed = after['t'] - before['t']
    if (before['epoch'] != after['epoch'] or not 0. <= elapsed <= 35.
            or not -.03 <= before['t'] - before['observed_at'] <= 18.
            or after['observed_at'] < before['observed_at']):
        return dict(accepted=False, reason='planted_shot_observation_expired', elapsed_sim_sec=elapsed)
    joint_delta = float(np.max(np.abs(np.subtract(before['joints_rad'], after['joints_rad']))))
    yaw_delta = abs(math.remainder(after['yaw'] - before['yaw'], 2.*math.pi))
    newer_frame = after['observed_at'] > before['observed_at']
    ball_delta = math.dist(before['ball_xy'], after['ball_xy']) if newer_frame else None
    report = dict(elapsed_sim_sec=elapsed, max_joint_change_rad=joint_delta,
                  yaw_change_deg=math.degrees(yaw_delta), ball_change_m=ball_delta,
                  observed_at=after['observed_at'])
    if joint_delta > .055 or yaw_delta > math.radians(6.):
        return dict(accepted=False, reason='planted_pose_changed', **report)
    if ball_delta is not None and ball_delta > .025:
        return dict(accepted=False, reason='ball_position_changed', **report)
    return dict(accepted=True, reason='planted_pose_held', **report)


def uncertain_strike_track(status, now):
    """A fresh scan can still be registered to an old image with large drift."""
    if not status:
        return False
    observed_at = status.get('ball_observed_at')
    if observed_at is None:
        return True
    age = now - observed_at
    if not -.05 <= age <= 26.:
        return True
    if age <= 18.:
        return False

    scan = status.get('strike_scan') or {}
    registration = scan.get('result')
    return (not -.05 <= now - scan.get('t', -math.inf) <= .85
            or abs(scan.get('observed_at', -math.inf) - observed_at) > .25
            or not isinstance(registration, dict)
            or math.hypot(*registration['correction_m']) >= .17)


def rolling_time(distance, speed, deceleration=.60):
    """Seconds to cover distance with constant rolling deceleration."""
    if distance <= 0:
        return 0.
    discriminant = speed * speed - 2 * deceleration * distance
    if discriminant <= 0:
        return None
    return 2 * distance / (speed + math.sqrt(discriminant))


def crossing(goal, keeper_rows, ball_xy, now, *, close=False, lower_speed_mps=None):
    """Infer the swing-to-crossing interval and shot lane from RGB-D geometry."""
    center = np.asarray(goal['center'])
    normal = np.asarray(goal['normal'])
    axis = np.asarray(goal['axis'])
    delta = np.asarray(ball_xy) - center
    gap = float(delta @ normal)
    lateral = float(delta @ axis)
    recent = [row for row in keeper_rows if 0 <= now - row['t'] < 12.]
    if len(recent) < 4:
        return None
    offsets = (np.asarray([r['center'][:2] for r in recent]) - center) @ normal
    offsets = np.array([row.get('ahead', value) for row, value in zip(recent, offsets)])
    plane = float(np.median(offsets))
    if not 0. <= plane <= .95 or gap <= plane + .25:
        return None

    # The control aims half a metre beyond the RGB-D goal plane. Account for
    # the direction of travel and the front/back depth of the collision area.
    run = gap - plane
    projection = (gap + .5) / math.hypot(gap + .5, lateral)
    lane = lateral * (plane + .5) / (gap + .5)
    near_edge, far_edge, lower_speed = (.33, .26, 1.46) if close else (.23, .23, 1.78)
    entry = rolling_time((run - near_edge) / projection, 2.08)
    if lower_speed_mps is not None:
        lower_speed = lower_speed_mps
    exit = rolling_time((run + far_edge) / projection, lower_speed)
    if entry is None or exit is None:
        return None
    return lane, [7.94 + entry, 8.04 + exit], gap, plane


def capture_keeper(visual, *, max_seconds=5.5):
    """Observe motion before moving into the narrow near-goal camera view."""
    start, _, _ = visual.root()
    deadline = time.monotonic() + 75.
    while time.monotonic() < deadline:
        visual.node.stop()
        now, _, _ = visual.root()
        if now - start > max_seconds:
            break
        status = visual.status
        rows, goal = status.get('keeper', []), status.get('goal')
        anchor = keeper_anchor(rows, goal, now) if goal else None
        if anchor is not None and now - start >= .55:
            tested = remembered_forecast(anchor, now + 25.)
            if tested is not None:
                visual.emit('remember_keeper_trajectory', sim_time=now, samples=len(rows),
                            forecast_disagreement_m=tested[2])
                return anchor
        visual.wait(.05)
    return None


def keeper_anchor(rows, goal, now):
    rows = [row for row in rows if 0 <= now - row['t'] < 18.]
    if len(rows) < 14 or now - rows[-1]['t'] > 1.8:
        return None
    reference = rows[-1]['t']
    middle = fit_motion(rows, goal, reference)
    odd = fit_motion(rows[1::2], goal, reference, min_samples=6, min_span=5.)
    even = fit_motion(rows[::2], goal, reference, min_samples=6, min_span=5.)
    if any(fit is None or fit[2] > .11 for fit in (middle, odd, even)):
        return None
    return reference, (middle, odd, even), rows


def remembered_forecast(anchor, now):
    if anchor is None:
        return None
    reference, (middle, odd, even), rows = anchor
    age = now - reference
    if not 0 <= age <= 33.:
        return None
    future = age + np.linspace(8., 10.2, 23)
    predictions = [
        coef[0] * np.sin(omega * future) + coef[1] * np.cos(omega * future) + coef[2]
        for omega, coef, _ in (odd, even)
    ]
    disagreement = float(np.max(np.abs(predictions[0] - predictions[1])))
    if disagreement > .27:
        return None
    return middle, reference, disagreement, rows


def latest_keeper_anchor(history, now, current=None):
    """Find a still-valid camera fit from before the keeper left the view."""
    current_time = current[0] if current is not None else -math.inf
    for stamp, goal, rows in reversed(history):
        if not 0 <= now - stamp <= 33. or rows[-1]['t'] <= current_time:
            continue
        anchor = keeper_anchor(rows, goal, stamp)
        if (remembered_forecast(anchor, stamp + 25.) is not None
                and remembered_forecast(anchor, now) is not None):
            return anchor
    return current


class KeeperOpeningTimeout(TimeoutError):
    """The observed keeper sweep did not leave a clear shot window."""


def wait_for_calibrated_opening(visual, node, max_seconds):
    start, _, _ = visual.root()
    deadline = time.monotonic() + 235
    visual.emit('observe_keeper_and_wait_for_opening')
    last_logged = start - 2.
    last_slow_recheck = start - 2.
    close = node.params.get('close_shots', False)
    remember = node.params.get('keeper_memory', False)
    anchor = getattr(visual, 'keeper_anchor', None) if remember else None
    if remember:
        previous = latest_keeper_anchor(visual.keeper_observations(), start, anchor)
        if previous is not None and previous is not anchor:
            visual.emit('restore_keeper_trajectory_from_approach',
                        sim_time=start, observation_age_s=start-previous[0])
            anchor = previous
    while time.monotonic() < deadline:
        node.stop()
        now, _, _ = visual.root()
        if now - start > max_seconds:
            break
        status = visual.status
        goal = status.get('goal')
        ball = status.get('ball_position')
        rows = status.get('keeper', [])
        fit = fit_motion(rows, goal, now) if goal else None
        if remember and goal is not None:
            recent_anchor = keeper_anchor(rows, goal, now)
            if remembered_forecast(recent_anchor, now + 8.) is not None:
                anchor = recent_anchor
        lidar_rows = status.get('lidar_keeper', []) if node.params.get('lidar_keeper_timing') else []
        lidar_fit = fit_motion(lidar_rows, goal, now) if lidar_rows and goal else None
        if lidar_fit is None:
            forecast = (fit, now, 0., rows) if fit is not None else remembered_forecast(anchor, now)
            source = 'RGB-D trajectory and measured flight distance'
        else:
            forecast = lidar_fit, now, 0., lidar_rows
            source = 'LiDAR trajectory and measured flight distance'
        if forecast is not None and ball is not None and goal is not None:
            fit, reference, disagreement, geometry_rows = forecast
            geometry = crossing(
                goal, geometry_rows, ball[:2], reference, close=close
            )
            if geometry is not None:
                lane, delay, gap, plane = geometry
                result = opening(fit, lane, delay, offset=now-reference)
                result['forecast_age_s'] = now - reference
                result['forecast_disagreement_m'] = disagreement
                if now - last_logged >= 1.:
                    visual.emit('shot_timing_candidate', sim_time=now, gap_m=gap,
                                keeper_plane_m=plane, source=source, **result)
                    last_logged = now
                margin = .95 if lidar_fit is not None else (.90 if now == reference else 1.02 + disagreement)
                uncertain = close and uncertain_strike_track(status, now)
                if uncertain:
                    # The fitted keeper path is relative to an uncertain ball position.
                    margin += .07
                clearance = result['predicted_min_separation_m']
                accepted = clearance >= margin
                if lidar_fit is not None and close and clearance >= .95:
                    # Recheck every would-be approval, including high nominal clearances.
                    slow_geometry = crossing(
                        goal, geometry_rows, ball[:2], reference, close=True, lower_speed_mps=1.40,
                    )
                    slow_delay = slow_geometry[1] if slow_geometry is not None else None
                    slow_clearance = None
                    if slow_delay is not None:
                        slow = opening(fit, lane, slow_delay, offset=now-reference)
                        slow_clearance = slow['predicted_min_separation_m']
                    accepted = slow_clearance is not None and slow_clearance >= margin
                    result.update(slow_clearance_m=slow_clearance, slow_delay_s=slow_delay,
                                  strike_track_uncertain=uncertain)
                    if accepted or now - last_slow_recheck >= 1.:
                        visual.emit('slow_shot_recheck', sim_time=now, clearance_m=clearance,
                                    required_clearance_m=margin, accepted=accepted,
                                    slow_clearance_m=slow_clearance, slow_delay_s=slow_delay)
                        last_slow_recheck = now
                if accepted:
                    return dict(source=source,
                                observation_stamp=geometry_rows[-1]['t'], decision_time=now,
                                gap_m=gap, keeper_plane_m=plane, **result)
        visual.wait(.05)
    raise KeeperOpeningTimeout('No observed keeper opening across the distance-adjusted crossing interval')
