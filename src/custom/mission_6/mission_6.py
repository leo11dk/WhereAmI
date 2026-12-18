#!/usr/bin/env python3

from __future__ import annotations

import sys
import threading
from math import dist, pi
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.common.walking.mission import WalkingMission as Mission
from mission_api import FAIL, MissionResult, run_standalone  # noqa: E402


def shot_pose_failed(outcome, stages):
    reason = outcome.get('reason')
    return reason in {
        'shot_observation_interrupted', 'shot_retry_sensor_unavailable',
        'shot_stance_unstable', 'unstable_shot_alignment', 'shot_alignment_timeout',
        'shot_pause_failed',
    } or (reason is None and (
        stages.get('alignment', {}).get('reason') == 'alignment_timeout'
        or stages.get('pause', {}).get('succeeded') is False
    ))


class Mission6(Mission):
    MISSION = 6

    def __init__(self) -> None:
        super().__init__()
        from custom.mission_6.kick_client import KickController
        self._kick_controller = KickController(self, self.policies.get('kick'))
        self._dribble_controller = None
        self._tap_controller = None
        self._ball_estimates = None
        self._motion_lock = threading.Lock()

    def kick(self, **kwargs):
        """Execute the learned kick via normal ROS sensors and joint topics."""
        if not self._motion_lock.acquire(False):
            raise RuntimeError('Another Mission6 joint motion is running')
        try:
            return self._kick_controller.kick(**kwargs)
        finally:
            self._motion_lock.release()

    def prepare_ball_estimates(self):
        if self._ball_estimates is None:
            from custom.mission_6.tap_transport import BallEstimates
            self._ball_estimates=BallEstimates(self)
        return self._ball_estimates

    def tap(self, **kwargs):
        if not self._motion_lock.acquire(False):raise RuntimeError('Another Mission6 motion is running')
        try:
            if self._tap_controller is None:
                from custom.mission_6.kick_client import KickController
                directory=self.policies.get('tap',Path(__file__).parent/'models/tap_transfer_v3')
                self._tap_controller=KickController(self,directory)
            kwargs.setdefault('hold_seconds',2.08)
            return self._tap_controller.kick(**kwargs)
        finally:self._motion_lock.release()

    def advance_ball(self, **kwargs):
        from custom.mission_6.tap_transport import transport
        return transport(self, **kwargs)

    def prepare_dribble(self):
        """Create estimate subscriptions before starting the blocking motion."""
        if self._dribble_controller is None:
            from custom.mission_6.dribble_client import DribbleController
            self._dribble_controller = DribbleController(self, self.policies.get('dribble'))
        return self._dribble_controller

    def dribble(self, **kwargs):
        """Move/settle the ball before the goal through ROS joint commands."""
        if not self._motion_lock.acquire(False):
            raise RuntimeError('Another Mission6 joint motion is running')
        try:
            return self.prepare_dribble().dribble(**kwargs)
        finally:
            self._motion_lock.release()

    def _prepare_alignment(self):
        if not hasattr(self, '_alignment_controller'):
            from custom.mission_6.kick_alignment import KickAlignmentController
            self._alignment_controller = KickAlignmentController(self, self.prepare_ball_estimates().wait_ready())
        return self._alignment_controller

    def align_for_kick(self, **kwargs):
        """Use normal walking to set ball-relative position and goal-facing yaw."""
        if not self._motion_lock.acquire(False):
            raise RuntimeError('Another Mission6 joint motion is running')
        try:
            return self._prepare_alignment().align(**kwargs)
        finally:
            self._motion_lock.release()

    def hold_still(self, **kwargs):
        """Command zero walking velocity until at least1s of stillness is observed."""
        if not self._motion_lock.acquire(False):
            raise RuntimeError('Another Mission6 joint motion is running')
        try:
            return self._prepare_alignment().hold_still(**kwargs)
        finally:
            self._motion_lock.release()

    def score_goal(self, *, goal_xy, pre_shot_xy, progress=None, shoot_when=None, **transport_options):
        """Repeated taps, normal walking alignment, 1s stationary, then shot.

        Localization/perception own estimate topics. An optional shoot_when
        callback can wait for an observed keeper opening without moving the ball.
        The returned stages report execution; result()/referee determines scoring.
        """
        from .kick_client import STABLE_KICK_SHA, motion_interrupted
        from .perception.behaviour import ApproachBlocked, ObservationTimeout
        from .shot_window import KeeperOpeningTimeout

        stages = {}
        visual = getattr(self, '_sensor_behaviour', None)
        recover_stages = visual is not None and self.params.get('stage_recovery', False)
        self._tap_stance_correction_used = False
        started = None
        if recover_stages:
            try:
                started = visual.root()[0]
            except ObservationTimeout:
                started = visual.wait_root(timeout=35.)[0]

        ordinary = self._attempt_transport(goal_xy, pre_shot_xy, progress, transport_options, started)
        stages['transport'] = ordinary
        if not ordinary['succeeded']:
            if not recover_stages:
                return dict(succeeded=False, reason=ordinary['reason'], stages=stages)
            recovered = self._recover_transport(ordinary, goal_xy, pre_shot_xy, visual,
                                                progress, transport_options)
            if recovered is not None:
                stages['transport_recovery'] = recovered
            result = ordinary if recovered is None else recovered
            if (recovered is not None and self.params.get('recover_repeated_tap_gap')
                    and not result['succeeded']
                    and result['reason'].startswith('tap_execution:sensor_command_gap:')):
                # Keep the original transport time and tap budgets through the second release.
                from .tap_transport import tap_attempts
                prior_time = result['start_sim_sec'] - ordinary['start_sim_sec']
                remaining = dict(transport_options,
                                 max_seconds=transport_options.get('max_seconds', 1500.) - prior_time,
                                 max_touches=max(0, transport_options.get('max_touches', 45)
                                                 - tap_attempts(ordinary)))
                if remaining['max_seconds'] > 0.:
                    second = self._recover_transport(result, goal_xy, pre_shot_xy, visual, progress, remaining)
                    if second is not None:
                        stages['transport_second_recovery'] = second
                        result = second
            if not result['succeeded']:
                failed_while_positioning = result['reason'] in {
                    'touch_limit', 'tap_alignment:alignment_timeout',
                    'tap_alignment:strike_track_requires_observation', 'tap_pause_failed',
                    'tap_stance_retry_limit', 'no_fresh_ankle_tf', 'stance_step_blocked',
                    'two_touches_without_progress', 'transport_observation_interrupted',
                    'transport_recovery_unavailable', 'tap_recovery_failed',
                    'too_close_to_keeper', 'outside_shot_angle',
                }
                if (failed_while_positioning and self.params.get('use_shot_window')
                        and self.params.get('close_shots')):
                    deadline = ordinary['start_sim_sec'] + transport_options.get('max_seconds', 1500.)
                    confirmed = self._confirm_shot_region(
                        goal_xy, pre_shot_xy, visual, progress, transport_options, deadline,
                        'confirm_shot_region_after_transport_failure',
                    )
                    stages['shot_region_after_transport_failure'] = confirmed
                    if confirmed['succeeded']:
                        result = confirmed
                if not result['succeeded']:
                    return dict(succeeded=False, reason=result['reason'], stages=stages)

        try:
            outcome = self.finish_shot(
                goal_xy=goal_xy, progress=progress, shoot_when=shoot_when, stages=stages,
            )
        except KeeperOpeningTimeout as error:
            if visual is None or not self.params.get('retry_shot_with_tap') or not self.params.get('close_shots'):
                raise
            stages['shot_retry'] = {'reason': str(error)}
            outcome = self._retry_shot(goal_xy, pre_shot_xy, visual, stages, progress, shoot_when, transport_options)
        except (TimeoutError, ApproachBlocked) as error:
            if not recover_stages or 'kick' in stages:
                raise
            outcome = dict(succeeded=False, reason='shot_observation_interrupted', stages=stages)
            stages['shot_recovery_error'] = str(error)

        retryable = shot_pose_failed(outcome, stages)
        kick = stages.get('kick')
        kick_interrupted = (
            kick is not None and not kick.get('succeeded') and motion_interrupted(kick['reason'])
        )
        kick_never_started = kick_interrupted and kick['commands_sent'] == 0
        controller = getattr(self, '_kick_controller', None)
        # The bundled shot strikes near 8 s. Require verified release well before
        # that point and compare fresh camera observations before repeating it.
        kick_released_before_contact = (
            kick_interrupted and kick['commands_sent'] > 0 and controller is not None
            and controller.policy.metadata.get('policy_sha256') == STABLE_KICK_SHA
            and kick.get('start_sim_sec') is not None and kick.get('release_sim_sec') is not None
            and 0. <= kick['release_sim_sec'] - kick['start_sim_sec'] < 7.
            and stages.get('ball_position_before_kick') is not None
        )
        can_recover_pose = (retryable and kick is None) or kick_never_started or kick_released_before_contact
        if recover_stages and not outcome['succeeded'] and can_recover_pose:
            if transport_options.get('stop_requested') and transport_options['stop_requested']():
                return dict(succeeded=False, reason='stop_requested', stages=stages)
            try:
                if kick_released_before_contact:
                    visual.check_epoch()
                    standing = controller.wait_standing(wall_timeout=35., require_upright=True)
                    stages['interrupted_kick_standing'] = standing
                    if not standing['succeeded']:
                        return dict(succeeded=False, reason='shot_recovery_not_standing', stages=stages)
                    visual.check_epoch()
                self._refresh_scoring_view(visual, progress, 'recover_shot_pose')
                if transport_options.get('stop_requested') and transport_options['stop_requested']():
                    return dict(succeeded=False, reason='stop_requested', stages=stages)
                if kick_released_before_contact:
                    before = stages['ball_position_before_kick']
                    observed = visual.status.get('ball_position')
                    if observed is None or not dist(before[:2], observed[:2]) <= .06:
                        return dict(succeeded=False, reason='ball_changed_after_interrupted_kick', stages=stages)
                if kick is not None:
                    stages['kick_before_pose_recovery'] = stages.pop('kick')
                outcome = self.finish_shot(
                    goal_xy=goal_xy, progress=progress, shoot_when=shoot_when, stages=stages,
                )
            except KeeperOpeningTimeout as error:
                if 'shot_retry' in stages:
                    stages['shot_retry']['pose_recovery_wait_error'] = str(error)
                    deadline = ordinary['start_sim_sec'] + transport_options.get('max_seconds', 1500.)
                    return self._shoot_without_keeper_forecast(
                        goal_xy, pre_shot_xy, visual, stages, progress, transport_options, deadline)
                if self.params.get('retry_shot_with_tap') and self.params.get('close_shots'):
                    stages['shot_retry'] = {'reason': str(error)}
                    return self._retry_shot(goal_xy, pre_shot_xy, visual, stages, progress, shoot_when, transport_options)
                raise
            except (TimeoutError, ApproachBlocked) as error:
                stages['shot_recovery_error'] = str(error)
                outcome = dict(succeeded=False, reason='shot_observation_interrupted', stages=stages)
        if (recover_stages and not outcome['succeeded'] and 'kick' not in stages
                and 'shot_retry' not in stages and shot_pose_failed(outcome, stages)
                and self.params.get('retry_shot_with_tap') and self.params.get('close_shots')):
            reason = outcome.get('reason') or stages.get('alignment', {}).get('reason')
            stages['shot_retry'] = dict(reason=reason or 'shot_pose_recovery_failed', trigger='shot_pose')
            if progress:
                progress(dict(stage='retry_shot_after_pose_failure', **stages['shot_retry']))
            return self._retry_shot(goal_xy, pre_shot_xy, visual, stages, progress, shoot_when, transport_options)
        return outcome

    def _attempt_transport(self, goal_xy, pre_shot_xy, progress, options, started):
        from .perception.behaviour import ApproachBlocked

        self._transport_trace = []
        try:
            return self.advance_ball(target_xy=pre_shot_xy, goal_xy=goal_xy, progress=progress, **options)
        except (TimeoutError, ApproachBlocked) as error:
            if started is None:
                raise
            events = self._transport_trace
            return dict(succeeded=False, reason='transport_observation_interrupted', error=str(error),
                        start_sim_sec=started, stages=events,
                        touches=sum('ball_after' in event for event in events))

    def _recover_transport(self, failed, goal_xy, pre_shot_xy, visual, progress, options):
        from .kick_client import motion_interrupted
        from .perception.behaviour import ApproachBlocked
        from .tap_transport import tap_attempts

        reason = failed['reason']
        interrupted = reason.startswith('tap_execution:') and motion_interrupted(reason.split(':', 1)[1])
        needs_standing = interrupted or reason == 'post_tap_standing_timeout'
        needs_goal = reason in {'invalid_goal_geometry', 'shot_retry_goal_not_observed'}
        recoverable = {
            'transport_observation_interrupted', 'tap_alignment:alignment_timeout',
            'tap_alignment:strike_track_requires_observation', 'tap_pause_failed',
            'tap_stance_retry_limit', 'no_fresh_ankle_tf', 'stance_step_blocked',
            'tap_recovery_failed', 'two_touches_without_progress', 'shot_retry_ball_track_stale',
            'too_close_to_keeper', 'outside_shot_angle', 'no_room_for_retry_tap',
        }
        if not (needs_standing or needs_goal or reason in recoverable):
            return None

        if options.get('stop_requested') and options['stop_requested']():
            return dict(succeeded=False, reason='stop_requested')
        remaining = max(0, options.get('max_touches', 45) - tap_attempts(failed))
        start = failed['start_sim_sec']
        try:
            if needs_standing:
                visual.check_epoch()
                if progress:
                    progress(dict(stage='recover_tap_standing', reason=reason))
                controller = getattr(self, '_tap_controller', None)
                if controller is None:
                    return dict(succeeded=False, reason='transport_recovery_not_standing', error=reason)
                if self.params.get('recover_interrupted_tap_with_walk') and reason.startswith('tap_execution:sensor_command_gap:'):
                    last = next((event for event in reversed(failed.get('stages', []))
                                 if 'tap' in event), {})
                    tap = last.get('tap', {})
                    kicked_at, released = tap.get('start_sim_sec'), tap.get('release_sim_sec')
                    if (kicked_at is not None and released is not None
                            and 0. < released - kicked_at < 2.3):
                        activation = controller.activate_walk_after_interrupted_tap(
                            last.get('pre_tap_rear_sector'), released, visual.check_epoch,
                            stop_requested=options.get('stop_requested'))
                        last['walk_activation'] = activation
                        if progress:
                            progress(dict(stage='settled_lean_walk_activation', **activation))
                        if activation['reason'] == 'stop_requested':
                            return dict(succeeded=False, reason='stop_requested')
                if not controller.wait_standing(wall_timeout=35., require_upright=True)['succeeded']:
                    return dict(succeeded=False, reason='transport_recovery_not_standing', error=reason)
                visual.check_epoch()
            if needs_goal:
                stamp = visual.root()[0]
                visual.survey(timeout_sim=25., after_goal=stamp)
            now = self._refresh_scoring_view(visual, progress, 'recover_transport_observation')
            seconds = options.get('max_seconds', 1500.) - (now-start)
            if seconds <= 0.:
                return dict(succeeded=False, reason='transport_retry_budget_exhausted')
            return self._attempt_transport(goal_xy, pre_shot_xy, progress,
                                           dict(options, max_touches=remaining, max_seconds=seconds), now)
        except (TimeoutError, ApproachBlocked) as error:
            return dict(succeeded=False, reason='transport_recovery_unavailable', error=str(error))

    def _refresh_scoring_view(self, visual, progress, stage, *, timeout=35.):
        from .perception.behaviour import ObservationTimeout

        try:
            now = visual.root()[0]
        except ObservationTimeout:
            # A tap can pause local pose estimates past the command release.
            now = visual.wait_root(timeout=35.)[0]
        if progress:
            progress(dict(stage=stage, sim_time=now))
        visual.ensure_ball(after=now, retreat_m=1., timeout_sim=timeout)
        return visual.root()[0]

    def _retry_shot(self, goal_xy, pre_shot_xy, visual, stages, progress, shoot_when, transport_options):
        from .perception.behaviour import ApproachBlocked
        from .shot_window import KeeperOpeningTimeout
        from .tap_transport import tap_attempts

        ordinary = stages['transport']
        attempts = sum(tap_attempts(stages.get(stage, {})) for stage in
                       ('transport', 'transport_recovery', 'transport_second_recovery'))
        if transport_options.get('stop_requested') and transport_options['stop_requested']():
            return dict(succeeded=False, reason='stop_requested', stages=stages)
        recover = self.params.get('stage_recovery', False)
        try:
            now, _, _ = visual.root()
            end = ordinary.get('start_sim_sec', now) + transport_options.get('max_seconds', 1500.)
            if end <= now:
                return dict(succeeded=False, reason='shot_retry_budget_exhausted', stages=stages)
            observed_at = self._refresh_scoring_view(
                visual, progress, 'reobserve_for_shot_retry', timeout=min(35., end-now))
            if end <= observed_at:
                return dict(succeeded=False, reason='shot_retry_budget_exhausted', stages=stages)
            taps_left = max(0, transport_options.get('max_touches', 45) - attempts)
            options = dict(transport_options, shot_retry=True, max_touches=min(1, taps_left),
                           max_seconds=end-observed_at)
            retry_transport = self._attempt_transport(goal_xy, pre_shot_xy, progress, options,
                                                      observed_at if recover else None)
        except (TimeoutError, ApproachBlocked) as error:
            stages['shot_retry']['reobservation_error'] = str(error)
            return dict(succeeded=False, reason='shot_retry_reobservation_unavailable', stages=stages)

        stages['retry_transport'] = retry_transport
        if not retry_transport['succeeded'] and recover:
            recovered = self._recover_transport(retry_transport, goal_xy, pre_shot_xy, visual, progress, options)
            if recovered is not None:
                stages['retry_transport_recovery'] = recovered
                retry_transport = recovered
        if not retry_transport['succeeded']:
            return dict(succeeded=False, reason=retry_transport['reason'], stages=stages)
        try:
            if (stages['shot_retry'].get('trigger') == 'shot_pose'
                    and not tap_attempts(stages['retry_transport'])
                    and not tap_attempts(stages.get('retry_transport_recovery', {}))):
                if progress:
                    progress(dict(stage='reapproach_ball_for_shot'))
                visual.prepare_approach(goal_xy)
            return self.finish_shot(goal_xy=goal_xy, progress=progress, shoot_when=shoot_when, stages=stages)
        except KeeperOpeningTimeout as error:
            stages['shot_retry']['second_wait_error'] = str(error)
            if not recover or 'kick' in stages:
                return dict(succeeded=False, reason='shot_retry_no_keeper_opening', stages=stages)
            return self._shoot_without_keeper_forecast(
                goal_xy, pre_shot_xy, visual, stages, progress, transport_options, end)
        except (TimeoutError, ApproachBlocked) as error:
            stages['shot_retry']['second_shot_error'] = str(error)
            return dict(succeeded=False, reason='shot_retry_sensor_unavailable', stages=stages)

    def _confirm_shot_region(self, goal_xy, pre_shot_xy, visual, progress, options, deadline, stage):
        from .perception.behaviour import ApproachBlocked

        if options.get('stop_requested') and options['stop_requested']():
            return dict(succeeded=False, reason='stop_requested')
        try:
            remaining = deadline - visual.root()[0]
            if remaining <= 0.:
                return dict(succeeded=False, reason='shot_retry_budget_exhausted')
            observed_at = self._refresh_scoring_view(visual, progress, stage, timeout=min(35., remaining))
            remaining = deadline - observed_at
            if remaining <= 0.:
                return dict(succeeded=False, reason='shot_retry_budget_exhausted')
            options = dict(options, max_touches=0, max_seconds=remaining, shot_retry=True)
            return self._attempt_transport(goal_xy, pre_shot_xy, progress, options, observed_at)
        except (TimeoutError, ApproachBlocked) as error:
            return dict(succeeded=False, reason='shot_retry_sensor_unavailable', error=str(error))

    def _shoot_without_keeper_forecast(self, goal_xy, pre_shot_xy, visual, stages,
                                       progress, transport_options, deadline):
        from .perception.behaviour import ApproachBlocked

        if 'kick' in stages:
            return dict(succeeded=False, reason='shot_already_attempted', stages=stages)
        retry = stages['shot_retry']
        if retry.get('untimed_fallback_attempted'):
            return dict(succeeded=False, reason='shot_retry_no_keeper_opening', stages=stages)
        retry['untimed_fallback_attempted'] = True
        geometry = self._confirm_shot_region(
            goal_xy, pre_shot_xy, visual, progress, transport_options, deadline,
            'reobserve_for_shot_without_forecast',
        )
        stages['shot_without_forecast_geometry'] = geometry
        if not geometry['succeeded']:
            return dict(succeeded=False, reason=geometry['reason'], stages=stages)
        if progress:
            progress(dict(stage='prepare_shot_without_keeper_forecast'))
        try:
            return self.finish_shot(goal_xy=goal_xy, progress=progress, stages=stages)
        except (TimeoutError, ApproachBlocked) as error:
            stages['shot_retry']['untimed_shot_error'] = str(error)
            return dict(succeeded=False, reason='shot_retry_sensor_unavailable', stages=stages)

    def finish_shot(self, *, goal_xy, progress=None, shoot_when=None, stages=None):
        from dataclasses import asdict
        from .kick_alignment import StrikeObservationUnavailable
        from .shot_window import (
            KeeperOpeningTimeout, capture_keeper, check_planted_shot, placement,
            sample_planted_shot, uncertain_strike_track,
        )
        from .tap_stance import measure_stance, stance_ok, step_back

        stages = {} if stages is None else stages
        visual = getattr(self, '_sensor_behaviour', None)
        front = self.params.get('shot_front_m')
        left = self.params.get('shot_left_m', -.15)
        tolerance = self.params.get('shot_settled_tolerance_m', .022)
        stance_bounds = self.params.get('shot_stance_bounds')
        options = {} if front is None else dict(front_m=front, position_tolerance_m=.015)
        if 'shot_left_m' in self.params:
            options['left_m'] = left
        def emit(stage, **details):
            if progress:
                progress(dict(stage=stage, **details))

        def in_shot_pose(check, position_limit):
            return (
                abs(check['front_m'] - (.30 if front is None else front)) <= position_limit
                and abs(check['left_m'] - left) <= position_limit
                and abs(check['yaw_error_deg']) <= 3.
            )

        def settled_placement():
            check = placement(self, goal_xy, strike=True)
            check['accepted'] = in_shot_pose(check, tolerance)
            if stance_bounds:
                check['stance_accepted'] = stance_ok(check['stance'], stance_bounds)
                check['accepted'] = check['accepted'] and check['stance_accepted']
            return check

        wait_for_keeper = shoot_when is not None and not self.params.get('balance_probe_taps')
        refresh_observation = visual is not None
        retried_uncertain_track = False
        for attempt in range(3 if visual is not None or front is not None else 1):
            if refresh_observation:
                now, _, _ = visual.root()
                visual.ensure_ball(after=now-1., maximum_age=1.)
                if self.params.get('keeper_memory'):
                    visual.keeper_anchor = capture_keeper(visual)
                refresh_observation = False
            emit('align_for_shot')
            try:
                alignment=self.align_for_kick(goal_xy=goal_xy,strike=visual is not None,**options)
            except StrikeObservationUnavailable:
                refresh_observation = True
                emit('retry_shot_observation', attempt=attempt)
                continue
            stages['alignment']=asdict(alignment)
            if not alignment.succeeded:
                if alignment.reason == 'strike_track_requires_observation' and visual is not None:
                    refresh_observation = True
                    emit('retry_shot_observation', attempt=attempt)
                    continue
                near_shot_pose = (
                    visual is not None and self.params.get('stage_recovery')
                    and alignment.reason == 'alignment_timeout'
                    and alignment.final_position_error_m <= 2. * tolerance
                    and abs(alignment.final_yaw_error_deg) <= 3.
                )
                if not near_shot_pose:
                    reason = 'shot_alignment_timeout' if alignment.reason == 'alignment_timeout' else alignment.reason
                    return dict(succeeded=False, reason=reason, stages=stages)
                # The controller's finer convergence goal may expire while the
                # settled pose is still eligible for the original release check.
                emit('recheck_settled_pose_after_alignment_timeout', attempt=attempt)
            emit('one_second_pause');stages['pause']=self.hold_still(seconds=1.)
            if not stages['pause']['succeeded']:
                return dict(succeeded=False, reason='shot_pause_failed', stages=stages)
            if visual is not None and stance_bounds:
                stance = measure_stance(visual, stages['pause']['end_sim_sec'])
                accepted = stance_ok(stance, stance_bounds)
                emit('shot_stance_check', observation=stance, accepted=accepted, attempt=attempt)
                if not accepted:
                    if stance is None or attempt == 2 or not step_back(visual, attempt):
                        return dict(succeeded=False, reason='shot_stance_unstable', stages=stages)
                    continue
            if (visual is not None and self.params.get('close_shots') and not retried_uncertain_track
                    and attempt < 2):
                now, _, _ = visual.root()
                if uncertain_strike_track(visual.status, now):
                    retried_uncertain_track = True
                    emit('refresh_uncertain_shot_track', attempt=attempt, sim_time=now)
                    visual.ensure_ball(after=now, retreat_m=.85, timeout_sim=25.)
                    if self.params.get('keeper_memory'):
                        visual.keeper_anchor = capture_keeper(visual)
                    continue
            if visual is None:
                if wait_for_keeper:
                    emit('wait_for_shot')
                    stages['shot_wait'] = shoot_when(self)
                break
            shot_wait = None
            try:
                check = settled_placement()
                if wait_for_keeper:
                    # A borderline precheck must not consume every shot attempt
                    # before timing is evaluated. The final release gate is exact.
                    within_precheck_margin = (
                        in_shot_pose(check, 2. * tolerance) and check.get('stance_accepted') is not False
                    )
                    emit('shot_precheck', attempt=attempt, wait_eligible=within_precheck_margin, **check)
                    if within_precheck_margin:
                        keep_pose = self.params.get('fallback_from_planted_shot', False) and check['accepted']
                        before_wait = sample_planted_shot(self, visual, stance_bounds) if keep_pose else None
                        emit('wait_for_shot')
                        try:
                            shot_wait = shoot_when(self)
                        except KeeperOpeningTimeout as error:
                            if not keep_pose:
                                raise
                            self.stop()
                            after_wait = sample_planted_shot(self, visual, stance_bounds)
                            held = check_planted_shot(before_wait, after_wait)
                            fallback = dict(held, timing_error=str(error))
                            stages['planted_shot_fallback'] = fallback
                            emit('planted_shot_fallback', attempt=attempt, **fallback)
                            if not held['accepted']:
                                raise
                            stages.setdefault('shot_checks', []).append(check)
                            break
                        stages['shot_wait'] = shot_wait
                        check = settled_placement()
            except StrikeObservationUnavailable:
                refresh_observation = True
                emit('retry_shot_observation', attempt=attempt)
                continue
            if not wait_for_keeper or shot_wait is not None:
                stages.setdefault('shot_checks', []).append(check)
                emit('shot_check', attempt=attempt, **check, **(shot_wait or {}))
            if check['accepted']:break
            if stance_bounds and not check['stance_accepted'] and attempt < 2:
                if not step_back(visual, attempt):
                    return dict(succeeded=False, reason='shot_stance_unstable', stages=stages)
            elif attempt < 2:
                # The old 15 mm alignment radius could accept a pose rejected by
                # the 14 mm per-axis settled check without walking at all.
                tighter = min(options.get('position_tolerance_m', .02), tolerance / 2.)
                options.update(position_tolerance_m=tighter, yaw_tolerance_deg=1., fine_pulses=True)
                emit('refine_shot_alignment', attempt=attempt, tolerance_m=tighter)
        else:
            return dict(succeeded=False,reason='unstable_shot_alignment',stages=stages)
        if visual is not None:
            stages['ball_position_before_kick'] = visual.status.get('ball_position')
        emit('shoot');kick=self.kick(wall_timeout=360.);stages['kick']=asdict(kick)
        if kick.succeeded and self.params.get('balance_recovery'):
            emit('settle_after_shot')
            recovery=self._kick_controller.wait_after_kick(seconds=2.)
            stages['kick_recovery']=recovery
            if progress:progress(dict(stage='shot_recovery_result',**recovery))
            return dict(succeeded=bool(recovery['succeeded']),stages=stages)
        return dict(succeeded=kick.succeeded,stages=stages)

    def run(self) -> MissionResult:
        from dataclasses import asdict

        sync60 = Path(__file__).resolve().parent / 'models' / 'sync60'
        tap = self.policies.setdefault('tap', sync60)
        self.params.setdefault('calibrated_keeper_timing', True)
        self.params.setdefault('follow_registered_goal', True)
        if Path(tap).resolve() == sync60.resolve():
            defaults = {
                'balance_recovery': True,
                'shot_balance_handoff': True,
                'tap_stance_bounds': (0.18, 0.245),
                'correct_tap_stance': True,
                'use_shot_window': True,
                'scan_tap_alignment': True,
                'close_shots': True,
                'keeper_memory': True,
                'lidar_keeper_timing': True,
                'retry_shot_with_tap': True,
                'fallback_from_planted_shot': True,
                'stage_recovery': True,
                'use_epoch_goal_hint': True,
                'recover_repeated_tap_gap': True,
                'recover_interrupted_tap_with_walk': True,
                'shot_front_m': .282,
                'shot_left_m': -.17,
                'shot_settled_tolerance_m': .014,
                'shot_stance_bounds': (0.18, 0.245),
            }
            for name, value in defaults.items():
                self.params.setdefault(name, value)

        self.begin_mission(6)
        from custom.mission_6.perception.session import PerceptionSession
        from custom.mission_6.perception.behaviour import VisualBehaviour, LocalizationEpochChanged
        import json
        with PerceptionSession(self, self.params.get('perception_output')) as sensors:
            def progress(row):
                sensors.record(row)
                self.log(json.dumps(row))
            entry_distance = 1.4
            navigation = None
            if not self.params.get('practice_start_at_field_entrance'):
                from custom.common.landmarks import LandmarkId
                from custom.common.navigation_client import NavigationClient

                landmark = LandmarkId.SOCCER_FIELD_ENTRANCE
                progress(dict(stage='navigate_to_field_entrance', landmark=landmark.value))
                navigator = NavigationClient(self)
                try:
                    arrival = navigator.go_to_landmark(landmark, yaw=pi)
                    # A changed localization session invalidates the previous
                    # route. Replan once from a fresh pose before entering.
                    if arrival.state != 'CANCELED' and (
                        arrival.reason in {
                            'LANDMARK_ROUTE_LOCALIZATION_CHANGED',
                            'LANDMARK_ROUTE_POSITION_OR_SESSION_CHANGED',
                        }
                        or arrival.reason.startswith(('ROUTE_POSITION_UNAVAILABLE:', 'navigation not ready:'))
                    ):
                        progress(dict(stage='replan_field_route', reason=arrival.reason))
                        arrival = navigator.go_to_landmark(landmark, yaw=pi)
                finally:
                    self.stop()
                navigation = asdict(arrival)
                progress(dict(stage='field_entrance_navigation_result', **navigation))
                if not arrival.succeeded:
                    return MissionResult(self.MISSION, FAIL, arrival.reason, data=dict(
                        action_chain=dict(succeeded=False, reason='field_entrance_navigation_failed'),
                        navigation=navigation, sensor_log=str(sensors.output),
                    ))
                # The landmark is at the doorway threshold. From there, stop
                # 0.65 m inside, as in the entrance benchmark.
                entry_distance = .65

            recoveries=[]
            for attempt in range(9):
                behaviour = VisualBehaviour(self, progress=progress)
                try:
                    behaviour.wait_initial_pose()
                    sensors.audit()
                    outcome = behaviour.execute(
                        max_touches=int(self.params.get('max_touches', 90)),
                        enter_field=attempt == 0,
                        entry_distance=entry_distance,
                    )
                    break
                except LocalizationEpochChanged as error:
                    if error.respawn:raise RuntimeError('robot_respawned: trial cannot qualify without falls') from error
                    recoveries.append(dict(reason=str(error),transport=getattr(self,'_transport_trace',[])))
                    progress(dict(stage='odometry_frame_changed_resurvey_required',reason=str(error),recovery=len(recoveries)))
                    if attempt==8:raise RuntimeError('Too many localization resets') from error
                finally:
                    self.stop();self._sensor_behaviour=None;behaviour.close()
            outcome['localization_recoveries']=recoveries
            sensors.record(dict(stage='action_chain_finished', outcome=outcome))
            return self.result(action_chain=outcome, navigation=navigation, sensor_log=str(sensors.output))



if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission6))
