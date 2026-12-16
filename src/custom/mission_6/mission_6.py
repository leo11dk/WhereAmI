#!/usr/bin/env python3

from __future__ import annotations

import sys
import threading
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mission_api import Mission, MissionResult, run_standalone  # noqa: E402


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
        stages={}
        stages['transport']=self.advance_ball(target_xy=pre_shot_xy,goal_xy=goal_xy,progress=progress,**transport_options)
        if not stages['transport']['succeeded']:return dict(succeeded=False,stages=stages)
        return self.finish_shot(goal_xy=goal_xy, progress=progress, shoot_when=shoot_when, stages=stages)

    def finish_shot(self, *, goal_xy, progress=None, shoot_when=None, stages=None):
        from dataclasses import asdict
        from .shot_window import placement, capture_keeper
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

        refresh_observation = visual is not None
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
            except RuntimeError as error:
                if str(error) != 'strike_track_requires_observation' or visual is None:
                    raise
                refresh_observation = True
                emit('retry_shot_observation', attempt=attempt)
                continue
            stages['alignment']=asdict(alignment)
            if not alignment.succeeded:
                if alignment.reason == 'strike_track_requires_observation' and visual is not None:
                    refresh_observation = True
                    emit('retry_shot_observation', attempt=attempt)
                    continue
                return dict(succeeded=False,stages=stages)
            emit('one_second_pause');stages['pause']=self.hold_still(seconds=1.)
            if not stages['pause']['succeeded']:return dict(succeeded=False,stages=stages)
            if visual is not None and stance_bounds:
                stance = measure_stance(visual, stages['pause']['end_sim_sec'])
                accepted = stance_ok(stance, stance_bounds)
                emit('shot_stance_check', observation=stance, accepted=accepted, attempt=attempt)
                if not accepted:
                    if stance is None or attempt == 2 or not step_back(visual, attempt):
                        return dict(succeeded=False, reason='shot_stance_unstable', stages=stages)
                    continue
            if shoot_when and not self.params.get('balance_probe_taps'):
                emit('wait_for_shot');stages['shot_wait']=shoot_when(self)
            if visual is None:
                break
            try:
                check=placement(self,goal_xy,strike=True)
            except RuntimeError as error:
                if str(error) != 'strike_track_requires_observation':
                    raise
                refresh_observation = True
                emit('retry_shot_observation', attempt=attempt)
                continue
            check['accepted']=(abs(check['front_m']-(.30 if front is None else front))<=tolerance and
                               abs(check['left_m']-left)<=tolerance and abs(check['yaw_error_deg'])<=3.)
            if stance_bounds:
                check['stance_accepted'] = stance_ok(check['stance'], stance_bounds)
                check['accepted'] = check['accepted'] and check['stance_accepted']
            stages.setdefault('shot_checks',[]).append(check)
            if progress:progress(dict(stage='shot_check',attempt=attempt,**check,**stages.get('shot_wait',{})))
            if check['accepted']:break
            if stance_bounds and not check['stance_accepted'] and attempt < 2:
                if not step_back(visual, attempt):
                    return dict(succeeded=False, reason='shot_stance_unstable', stages=stages)
        else:
            return dict(succeeded=False,reason='unstable_shot_alignment',stages=stages)
        emit('shoot');kick=self.kick(wall_timeout=360.);stages['kick']=asdict(kick)
        if kick.succeeded and self.params.get('balance_recovery'):
            emit('settle_after_shot')
            recovery=self._kick_controller.wait_after_kick(seconds=2.)
            stages['kick_recovery']=recovery
            if progress:progress(dict(stage='shot_recovery_result',**recovery))
            return dict(succeeded=bool(recovery['succeeded']),stages=stages)
        return dict(succeeded=kick.succeeded,stages=stages)

    def run(self) -> MissionResult:
        sync60 = Path(__file__).resolve().parent / 'models' / 'sync60'
        tap = self.policies.setdefault('tap', sync60)
        self.params.setdefault('calibrated_keeper_timing', True)
        self.params.setdefault('follow_registered_goal', True)
        if Path(tap).resolve() == sync60.resolve():
            defaults = {
                'balance_recovery': True,
                'tap_stance_bounds': (0.18, 0.245),
                'use_shot_window': True,
                'scan_tap_alignment': True,
                'close_shots': True,
                'keeper_memory': True,
                'lidar_keeper_timing': True,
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
            recoveries=[]
            for attempt in range(9):
                behaviour = VisualBehaviour(self, progress=progress)
                try:
                    behaviour.wait_root()
                    sensors.audit()
                    outcome = behaviour.execute(max_touches=int(self.params.get('max_touches', 90)),enter_field=attempt==0)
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
            return self.result(action_chain=outcome, sensor_log=str(sensors.output))



if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission6))
