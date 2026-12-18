"""Mission 6 observe/align/tap/recover transport over real ROS interfaces.

Pose sources publish Odometry on /mission6/{root,ball}_state. Practice may
explicitly provide truth there; the motor policy itself uses IMU/encoders only.
No simulator handles, reset calls or true state reads exist in this controller.
"""
from dataclasses import asdict
import math
from pathlib import Path
import threading
import time
import numpy as np
from scipy.spatial.transform import Rotation
from .kick_alignment import StrikeObservationUnavailable, kick_pose, wrap
from . import tap_stance
from .kick_client import stamp_seconds


class BallEstimates:
    def __init__(self,node):
        from nav_msgs.msg import Odometry
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Empty
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from rclpy.qos import qos_profile_sensor_data
        self.cv=threading.Condition();self.clock=None;self.respawns=0;self.root=self.ball=self.joints=self.strike=None
        self.group=MutuallyExclusiveCallbackGroup()
        self.subscriptions=[node.create_subscription(kind,topic,callback,qos_profile_sensor_data if kind!=Empty else 10,callback_group=self.group)
            for kind,topic,callback in [(Clock,'/clock',self.on_clock),(Odometry,'/mission6/root_state',self.on_root),
                (Odometry,'/mission6/ball_state',self.on_ball),(Odometry,'/mission6/strike_ball_state',self.on_strike),(JointState,'/joint_states',self.on_joints),(Empty,'/g1/respawned',self.on_reset)]]
    @staticmethod
    def odometry(message):
        p=message.pose.pose.position;q=message.pose.pose.orientation;v=message.twist.twist.linear;w=message.twist.twist.angular
        a=np.array([p.x,p.y,p.z,q.x,q.y,q.z,q.w,v.x,v.y,v.z,w.x,w.y,w.z])
        if not np.isfinite(a).all() or abs(np.linalg.norm(a[3:7])-1)>.01:return None
        return dict(t=stamp_seconds(message.header.stamp),wall=time.monotonic(),p=a[:3],q=a[3:7],v=a[7:10],w=a[10:13],frame=message.header.frame_id,child=message.child_frame_id)
    def on_clock(self,m):
        with self.cv:self.clock=stamp_seconds(m.clock);self.cv.notify_all()
    def on_root(self,m):
        r=self.odometry(m)
        if r is not None:
            rotation=Rotation.from_quat(r['q']);r['v']=rotation.apply(r['v']);r['w']=rotation.apply(r['w'])
            with self.cv:self.root=r;self.cv.notify_all()
    def on_ball(self,m):
        r=self.odometry(m)
        if r is not None and r['frame'] and r['frame']==r['child']:
            with self.cv:self.ball=r;self.cv.notify_all()
    def on_strike(self,m):
        r=self.odometry(m)
        if r is not None and r['frame'] and r['frame']==r['child']:
            with self.cv:self.strike=r;self.cv.notify_all()
    def on_joints(self,m):
        with self.cv:self.joints=dict(t=stamp_seconds(m.header.stamp),wall=time.monotonic(),names=[n.rsplit('/',1)[-1] for n in m.name],q=list(m.position),qd=list(m.velocity));self.cv.notify_all()
    def on_reset(self,_):
        with self.cv:self.respawns+=1;self.root=self.ball=self.joints=self.strike=None;self.cv.notify_all()
    def ready(self):
        rows=[self.root,self.ball,self.joints]
        return (self.clock is not None and all(r is not None for r in rows)
            and all(time.monotonic()-r['wall']<.5 and -.03<=self.clock-r['t']<.10 for r in rows)
            and self.root['frame']==self.ball['frame'])
    def wait_ready(self,timeout=20.):
        deadline=time.monotonic()+timeout
        with self.cv:
            while not self.ready():
                if time.monotonic()>deadline:raise TimeoutError('No fresh Mission6 estimates: '+str(dict(clock=self.clock,ages={name:None if row is None else dict(wall_s=time.monotonic()-row['wall'],sim_s=None if self.clock is None else self.clock-row['t']) for name,row in [('root',self.root),('ball',self.ball),('joints',self.joints)]})))
                self.cv.wait(.05)
        return self


def close_tap_target(ball, normal, axis, gap, lateral):
    """Use sideward motion to limit the final sync60 tap's goalward advance."""
    direction = -np.asarray(normal)
    expected_advance = .62
    goalward = np.clip((gap - 1.24) / expected_advance, .42, 1.)
    sideways = math.sqrt(1. - goalward * goalward)
    steer_infield = -1. if lateral >= 0. else 1.
    return np.asarray(ball) + 2. * (goalward * direction + steer_infield * sideways * np.asarray(axis))


def tap_attempts(report):
    """Count motions that may have moved the ball, including interrupted taps."""
    sent = sum(event['tap'].get('commands_sent', 1) > 0
               for event in report.get('stages', []) if 'tap' in event)
    return max(report.get('touches', 0), sent)


def tap_pose_errors(visual, snapshot, options):
    now, root, ball, yaw = snapshot
    goal = options['goal_xy']
    if options['strike'] and options['follow_goal'] and visual.node.params.get('follow_registered_goal'):
        goal = visual.registered_goal(now, goal)
    target, heading = kick_pose(ball['p'][:2], goal, options['front_m'], options['left_m'],
                                options['heading_bias_deg'])
    dx, dy = root['p'][:2] - target
    return dict(position_error_m=math.hypot(dx, dy),
                lateral_error_m=-math.sin(heading) * dx + math.cos(heading) * dy,
                yaw_error_deg=math.degrees(wrap(heading - yaw)))


def within_tap_alignment(errors, position_m, yaw_deg):
    return errors['position_error_m'] <= position_m and abs(errors['yaw_error_deg']) <= yaw_deg


def within_tap_correction(errors, limits, allow_wider_pose, front_m):
    if within_tap_alignment(errors, *limits):
        return True
    if not allow_wider_pose:
        return False
    # Yaw and lateral displacement can push the ball in the same direction.
    lateral = abs(errors['lateral_error_m']) + front_m * abs(math.sin(math.radians(errors['yaw_error_deg'])))
    return within_tap_alignment(errors, max(limits[0], .03), max(limits[1], 3.)) and lateral <= .023


def correct_tap_stance(node, visual, alignment, options, bounds, event, emit, stop_requested,
                       *, allow_wider_pose=False):
    before = alignment.snapshot(strike=options['strike'])
    limits = options['position_tolerance_m'], options['yaw_tolerance_deg']
    before_errors = tap_pose_errors(visual, before, options)
    if not within_tap_correction(before_errors, limits, allow_wider_pose, options['front_m']):
        emit('tap_stance_correction_skipped', reason='tap_pose_outside_tolerance', **before_errors)
        return None
    _, root, ball, yaw = before
    dx, dy = ball['p'][:2] - root['p'][:2]
    ball_left = math.cos(yaw) * dy - math.sin(yaw) * dx
    emit('try_local_tap_stance_correction', **before_errors)
    travel_limit = .045 if allow_wider_pose else min(.012, limits[0] / 2.)
    if not tap_stance.widen_stance(visual, bounds, ball_left_m=ball_left, travel_limit_m=travel_limit,
                                   full_step=allow_wider_pose, stop_requested=stop_requested):
        emit('tap_stance_correction_skipped', reason='no_safe_lateral_motion')
        return None

    for check in range(2):
        if stop_requested and stop_requested():
            return None
        pause = node.hold_still(seconds=1., max_seconds=3.)
        event['stance_correction_pause'] = pause
        if not pause['succeeded']:
            emit('tap_stance_correction_result', accepted=False, reason='not_stationary')
            return None
        observation = tap_stance.measure_stance(visual, pause['end_sim_sec'])
        after = alignment.snapshot(strike=options['strike'])
        stance_accepted = tap_stance.stance_ok(observation, bounds)
        errors = tap_pose_errors(visual, after, options)
        ball_displacement = math.dist(ball['p'][:2], after[2]['p'][:2])
        ball_unchanged = ball_displacement <= .015
        pose_accepted = within_tap_correction(errors, limits, allow_wider_pose, options['front_m']) and ball_unchanged
        accepted = stance_accepted and pose_accepted
        result = dict(observation=observation, stance_accepted=stance_accepted, pose_accepted=pose_accepted,
                      accepted=accepted, ball_displacement_m=ball_displacement, **errors)
        event['stance_correction'] = result
        emit('tap_stance_correction_result', check=check + 1, **result)
        if accepted:
            event['pause'] = pause
            return after
        if (check or not allow_wider_pose or not stance_accepted or not ball_unchanged
                or not within_tap_alignment(errors, .045, 4.5)):
            return None

        # A widened stance may need only a small re-centering, with no retreat.
        emit('recenter_after_tap_stance_correction', **errors)
        local = dict(options, position_tolerance_m=.024, yaw_tolerance_deg=2.)
        re_centered = node.align_for_kick(**local, max_seconds=2.5, fine_pulses=True)
        if not re_centered.succeeded:
            emit('tap_stance_recenter_failed', reason=re_centered.reason)
            return None
    return None


def transport(node,*,target_xy,goal_xy,max_touches=45,max_seconds=1500.,
              front_m=.155,left_m=-.10,heading_bias_deg=15.,position_tolerance_m=.006,
              progress=None,stop_requested=None,fine_pulses=False,shot_retry=False):
    """Repeat real walking alignment -> stationary -> tap -> release/reobserve.

    A tap count is not success: measured ball arrival and recovery are required.
    All repositions use /cmd_vel. Single reset is the practice caller's job.
    """
    estimates=node.prepare_ball_estimates().wait_ready();target=np.asarray(target_xy,float);goal=np.asarray(goal_xy,float)
    start=float(estimates.clock);rows=[];deadline=time.monotonic()+max_seconds*12+60
    stages=[];node._transport_trace=stages;reason='touch_limit';succeeded=False;stagnant=0
    def emit(stage,**values):
        if progress:progress(dict(stage=stage,touches=len(rows),sim_time=float(estimates.clock),**values))
    visual = getattr(node, '_sensor_behaviour', None)
    close_shots = visual is not None and node.params.get('close_shots', False)
    check_after_last_tap = shot_retry or bool(visual and node.params.get('stage_recovery'))
    last_tap_end = None
    for index in range(max_touches + int(check_after_last_tap)):
        if stop_requested and stop_requested():reason='stop_requested';break
        if time.monotonic()>deadline or estimates.clock-start>max_seconds:reason='transport_timeout';break
        if visual is not None:
            observation_after = -1. if last_tap_end is None else last_tap_end
            observed_at = (None if last_tap_end is None else
                           visual.fresh_post_tap_observation(float(estimates.clock), observation_after))
            if observed_at is None:
                visual.ensure_ball(after=observation_after)
            else:
                emit('reuse_post_tap_observation', observed_at=observed_at)
            # Re-observed goal geometry shares the current ball/odometry frame.
            # Refresh both arrays in place so score_goal's final shot also uses
            # the newer observation instead of accumulating a stale map target.
            observed=visual.status.get('goal')
            fresh_goal = observed and -.05 <= float(estimates.clock)-observed.get('registered_at', observed['observed_at']) < 8.
            if shot_retry and not fresh_goal:
                reason = 'shot_retry_goal_not_observed'
                break
            if fresh_goal:
                new_goal,new_target=visual.goal_geometry()
                if np.linalg.norm(new_goal-goal)>.1:emit('refresh_observed_goal_geometry',goal_xy=new_goal.tolist())
                goal[:]=new_goal;target[:]=new_target
            if not close_shots:
                visual.prepare_approach(goal)
        _,root,ball,yaw=node._prepare_alignment().snapshot()
        p=ball['p'][:2].copy();direction=goal-target;direction/=np.linalg.norm(direction)
        remaining=float((target-p)@direction)
        cross=float(np.linalg.norm((p-target)-((p-target)@direction)*direction))
        tap_goal = goal
        # The repeat study uses a visually measured 1.5 m staging plane.
        # A second 60 cm touch when already in range risks hitting the keeper.
        # Practice-only short sequence. It never counts as reaching the shot region.
        probe_taps = getattr(node,'params',{}).get('balance_probe_taps')
        if probe_taps:
            if len(rows) >= probe_taps:
                succeeded=True
                reason='balance_probe_ready'
                emit(reason,estimated_gap_m=1.5+remaining)
                break
        elif visual is not None and (
            node.params.get('use_shot_window') or node.params.get('shot_front_m') is not None
        ):
            from .shot_window import window
            g = visual.status.get('goal') or {}
            lateral = float((p-target) @ np.array([direction[1],-direction[0]]))
            gap = 1.5 + remaining
            limits = dict(min_gap=1.02, max_gap=1.52) if close_shots else {}
            width = g.get('width', 0.)
            action = window(gap, lateral, width, **limits)
            if shot_retry and index == 0 and max_touches > 0:
                # At this distance the oblique sync60 tap can leave room for a shot.
                if window(gap, lateral, width, min_gap=1.44, max_gap=1.92) == 'shoot':
                    action = 'advance'
                elif action != 'shoot':
                    reason = 'no_room_for_retry_tap'
                    emit(reason, estimated_gap_m=gap, lateral_m=lateral)
                    break
                else:
                    emit('retry_shot_from_current_ball_position', estimated_gap_m=gap)
            emit('shot_window',estimated_gap_m=gap,lateral_m=lateral,decision=action)
            if action == 'shoot':
                node._shot_geometry = gap, lateral
                succeeded=True
                reason='pre_shot_region_reached'
                emit(reason,estimated_gap_m=gap,cross_m=cross)
                break
            if action != 'advance':
                reason=action
                break
            if close_shots and gap < 1.94:
                tap_goal = close_tap_target(p, g['normal'], g['axis'], gap, lateral)
                emit('shorten_goalward_advance', gap_m=gap, lateral_m=lateral,
                     tap_target_xy=tap_goal.tolist())
        elif getattr(node,'params',{}).get('tap_shot_band',False):
            if remaining < -.2:
                reason='overshot_pre_shot_region'
                break
            if remaining <= .4 and cross < .45:
                succeeded=True
                reason='pre_shot_region_reached'
                emit(reason,estimated_gap_m=1.5+remaining,cross_m=cross)
                break
        elif remaining<=.10 and cross<.45:
            succeeded=True
            reason='pre_shot_region_reached'
            break
        if index == max_touches:
            break
        if close_shots:
            visual.prepare_approach(tap_goal)
        if shot_retry:
            observed_after, _, _ = visual.root()
            emit('reobserve_retry_tap_after_approach', after=observed_after)
            visual.ensure_ball(after=observed_after, retreat_m=.75, face_retreat_ball=True, timeout_sim=35.)
            observed = visual.status.get('goal')
            now, _, ball, _ = node._prepare_alignment().snapshot()
            if not observed or not -.05 <= now-observed.get('registered_at', observed['observed_at']) < 8.:
                reason = 'shot_retry_goal_not_observed'
                break
            goal[:], target[:] = visual.goal_geometry()
            p = ball['p'][:2].copy()
            relative = p - np.asarray(observed['center'])
            gap = float(relative @ np.asarray(observed['normal']))
            lateral = float(relative @ np.asarray(observed['axis']))
            if window(gap, lateral, observed['width'], min_gap=1.44, max_gap=1.92) != 'shoot':
                succeeded = window(gap, lateral, observed['width'], min_gap=1.02, max_gap=1.52) == 'shoot'
                reason = 'pre_shot_region_reached' if succeeded else 'no_room_for_retry_tap'
                if succeeded:
                    node._shot_geometry = gap, lateral
                emit('rechecked_retry_tap_geometry', estimated_gap_m=gap, decision=reason)
                break
            remaining = gap - 1.5
            tap_goal = close_tap_target(p, observed['normal'], observed['axis'], gap, lateral)
        bounds=getattr(node,'params',{}).get('tap_stance_bounds')
        if bounds and not getattr(node,'_sensor_behaviour',None):
            reason='missing_stance_sensors'
            break
        event=dict(index=index,ball_before=p.tolist(),stance_checks=[])
        stages.append(event)
        track_strike = bool(visual and node.params.get('scan_tap_alignment') and remaining < 1.7)
        alignment = node._prepare_alignment()
        alignment_options = dict(goal_xy=tap_goal, front_m=front_m, left_m=left_m,
                                 heading_bias_deg=heading_bias_deg, position_tolerance_m=position_tolerance_m,
                                 yaw_tolerance_deg=1., strike=track_strike, follow_goal=tap_goal is goal)
        correction_available = (node.params.get('correct_tap_stance', False)
                                and not getattr(node, '_tap_stance_correction_used', False))
        for attempt in range(4):
            emit('align_for_tap', remaining_m=remaining, attempt=attempt, scan_tracking=track_strike)
            try:
                a = node.align_for_kick(**alignment_options, max_seconds=35., fine_pulses=fine_pulses)
                event['alignment'] = asdict(a)
                if not a.succeeded:
                    reason = 'tap_alignment:' + a.reason
                    break
                emit('hold_before_tap')
                h = node.hold_still(seconds=1.)
                event['pause'] = h
                if not h['succeeded']:
                    reason = 'tap_pause_failed'
                    break
                if bounds:
                    observation = tap_stance.measure_stance(visual, h['end_sim_sec'])
                    accepted = tap_stance.stance_ok(observation, bounds)
                    event['stance_checks'].append(dict(observation=observation, accepted=accepted))
                    emit('tap_stance_check', observation=observation, accepted=accepted, attempt=attempt)
                    if not accepted:
                        if observation is None:
                            reason = 'no_fresh_ankle_tf'
                            break
                        width = observation['width_m']
                        if correction_available and bounds[0] - .035 <= width < bounds[0]:
                            # Keep this attempt spent across transport recovery until a tap completes.
                            correction_available = False
                            node._tap_stance_correction_used = True
                            corrected = correct_tap_stance(
                                node, visual, alignment, alignment_options, bounds, event, emit, stop_requested,
                                allow_wider_pose=close_shots and remaining >= 1.7)
                            if stop_requested and stop_requested():
                                reason = 'stop_requested'
                                break
                            if corrected is not None:
                                t, r, b, y = corrected
                                reason = 'touch_limit'
                                break
                        if attempt == 3:
                            reason = 'tap_stance_retry_limit'
                            break
                        emit('step_back_for_stance', attempt=attempt)
                        if not tap_stance.step_back(visual, attempt):
                            reason = 'stance_step_blocked'
                            break
                        continue
                # Reacquisition requires a new alignment and stance hold before any tap.
                t, r, b, y = alignment.snapshot(strike=track_strike)
                reason = 'touch_limit'
                break
            except StrikeObservationUnavailable:
                reason = 'tap_alignment:strike_track_requires_observation'
                emit('retry_tap_observation', attempt=attempt)
                if attempt == 3 or not track_strike:
                    break
                budget = max_seconds - (float(estimates.clock) - start)
                if budget <= 0. or time.monotonic() >= deadline:
                    reason = 'transport_timeout'
                    break
                visual.ensure_ball(after=float(estimates.clock), timeout_sim=min(25., budget))
                visual.prepare_approach(tap_goal)
        if reason != 'touch_limit':
            break
        c, s = math.cos(y), math.sin(y)
        if shot_retry:
            seen = visual.status.get('ball_observed_at')
            if seen is None or not -.05 <= t-seen <= 25.:
                reason = 'shot_retry_ball_track_stale'
                emit(reason, observed_at=seen)
                break
        event['actual_strike_front_left_m']=(np.array([[c,s],[-s,c]])@(b['p'][:2]-r['p'][:2])).tolist()
        before = alignment.snapshot()[2]['p'][:2].copy() if track_strike else b['p'][:2].copy()
        event['ball_at_call']=before.tolist()
        # Archive real pre-tap stance for transfer training; not policy inputs.
        with estimates.cv:j=estimates.joints.copy()
        names=list(node._kick_controller.policy.names);lookup={n:i for i,n in enumerate(j['names'])}
        canonical=Rotation.from_euler('z',-y)
        event['start_state']=dict(joint_names=names,q=[j['q'][lookup[n]] for n in names],qd=[j['qd'][lookup[n]] for n in names],
            root_z=float(r['p'][2]),root_rpy=Rotation.from_quat(r['q']).as_euler('xyz').tolist(),
            linear_velocity=canonical.apply(r['v']).tolist(),angular_velocity=canonical.apply(r['w']).tolist(),
            ball_front_left=event['actual_strike_front_left_m'])
        emit('start_state_recorded')

        if visual is not None and node.params.get('recover_interrupted_tap_with_walk'):
            event['pre_tap_rear_sector'] = visual.tap_recovery_clearance(float(estimates.clock))
        respawns_before=estimates.respawns
        emit('tap')
        k=node.tap(wall_timeout=240.);event['tap']=asdict(k)
        if not k.succeeded:reason='tap_execution:'+k.reason;break
        node._tap_stance_correction_used = False
        emit('settle_after_release')
        event['release_recovery']=node._tap_controller.wait_standing()
        if estimates.respawns!=respawns_before:raise RuntimeError('robot_respawned_after_tap')
        if not event['release_recovery']['succeeded']:reason='post_tap_standing_timeout';break
        emit('recover_and_reobserve')
        if getattr(node,'_sensor_behaviour',None):node._sensor_behaviour.ensure_ball(after=k.end_sim_sec)
        h=node.hold_still(seconds=1.);event['recovery']=h
        if not h['succeeded']:reason='tap_recovery_failed';break
        _,r,b,y=node._prepare_alignment().snapshot();after=b['p'][:2].copy();advance=float((after-before)@direction)
        event.update(ball_after=after.tolist(),advance_m=advance);rows.append(event)
        last_tap_end = k.end_sim_sec
        emit('tap_complete',advance_m=advance,ball_position=after.tolist())
        stagnant=stagnant+1 if advance<.03 else 0
        if stagnant>=2:reason='two_touches_without_progress';break
    node.stop()
    return dict(succeeded=succeeded,reason=reason,start_sim_sec=start,end_sim_sec=float(estimates.clock),
        touches=len(rows),stages=stages,final_ball_position=estimates.ball['p'].tolist(),target_xy=target.tolist())
