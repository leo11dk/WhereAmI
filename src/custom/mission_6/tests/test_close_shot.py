from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from custom.mission_6.mission_6 import Mission6
from custom.mission_6.perception.behaviour import ObservationTimeout, VisualBehaviour
from custom.mission_6.shot_window import (
    KeeperOpeningTimeout, crossing, keeper_anchor, latest_keeper_anchor, remembered_forecast,
)
from custom.mission_6.tap_transport import close_tap_target, transport
from custom.mission_6.perception.keeper_scan import keeper_cluster


class CloseShotTests(unittest.TestCase):
    def setUp(self):
        self.goal = {
            'center': [0., 0.], 'axis': [1., 0.],
            'normal': [0., 1.], 'width': 4.9,
        }
        self.observations = [
            {'t': float(t), 'center': [2.2 * np.sin(2 * np.pi * t / 3), .45, 1.]}
            for t in np.arange(0., 16., .25)
        ]

    def test_near_tap_steers_back_toward_the_goal_center(self):
        ball = np.array([.8, 1.68])
        target = close_tap_target(ball, [0., 1.], [1., 0.], 1.68, .8)
        self.assertLess(target[0], ball[0])
        self.assertGreater(target[1], ball[1] - 2.)
        self.assertLess(target[1], ball[1])
        self.assertAlmostEqual(np.linalg.norm(target - ball), 2.)

    def test_close_shot_covers_the_slower_crossing(self):
        ordinary = crossing(self.goal, self.observations, [.5, 1.22], 16.)
        close = crossing(self.goal, self.observations, [.5, 1.22], 16., close=True)
        self.assertIsNotNone(ordinary)
        self.assertIsNotNone(close)
        self.assertLess(close[1][0], ordinary[1][0])
        self.assertGreater(close[1][1], ordinary[1][1])

    def test_recorded_motion_expires_after_the_supported_occlusion(self):
        anchor = keeper_anchor(self.observations, self.goal, 16.)
        self.assertIsNotNone(anchor)
        estimate = remembered_forecast(anchor, 35.)
        self.assertIsNotNone(estimate)
        self.assertLess(estimate[2], .02)
        self.assertIsNone(remembered_forecast(anchor, 55.))

    def test_approach_observations_recover_fit_after_occlusion(self):
        history = [(16., self.goal, self.observations),
                   (17., self.goal, self.observations[-4:])]
        recovered = latest_keeper_anchor(history, 31.)
        self.assertIsNotNone(recovered)
        self.assertEqual(recovered[0], self.observations[-1]['t'])
        self.assertIsNone(latest_keeper_anchor(history, 51.))

    def test_lidar_keeper_excludes_returns_behind_goal(self):
        lateral = np.r_[np.linspace(-2., 2., 30), np.linspace(.5, .8, 11)]
        ahead = np.r_[np.full(30, -.4), np.linspace(.3, .55, 11)]
        center, depth, count = keeper_cluster(lateral, ahead, self.goal['width'])
        self.assertAlmostEqual(center, .65)
        self.assertAlmostEqual(depth, .425)
        self.assertEqual(count, 11)

    def test_keeper_timeout_reobserves_then_allows_one_extra_tap(self):
        initial = dict(succeeded=True, start_sim_sec=1., touches=7)
        extra = dict(succeeded=True, touches=1)
        visual = SimpleNamespace(root=Mock(side_effect=[(30., None, None), (30., None, None), (39., None, None)]),
                                 ensure_ball=Mock())
        mission = SimpleNamespace(
            _sensor_behaviour=visual,
            params={'retry_shot_with_tap': True, 'close_shots': True},
            advance_ball=Mock(side_effect=[initial, extra]),
            finish_shot=Mock(side_effect=[
                KeeperOpeningTimeout('first shot unavailable'),
                KeeperOpeningTimeout('second shot unavailable'),
            ]),
        )
        mission._retry_shot = Mission6._retry_shot.__get__(mission)
        mission._refresh_scoring_view = Mission6._refresh_scoring_view.__get__(mission)
        result = Mission6.score_goal(mission, goal_xy=[0., -.5], pre_shot_xy=[0., 1.5],
                                    max_touches=10, max_seconds=100.)
        self.assertEqual(result['reason'], 'shot_retry_no_keeper_opening')
        visual.ensure_ball.assert_called_once_with(after=30., retreat_m=1., timeout_sim=35.)
        self.assertEqual(mission.advance_ball.call_count, 2)
        retry = mission.advance_ball.call_args.kwargs
        self.assertTrue(retry['shot_retry'])
        self.assertEqual(retry['max_touches'], 1)
        self.assertEqual(retry['max_seconds'], 62.)

    def test_retry_keep_ball_in_place_when_fresh_observation_is_too_close(self):
        estimates = SimpleNamespace(clock=12., wait_ready=lambda: estimates, ball={'p': np.array([.2, 1.32, .11])})
        visual = SimpleNamespace(
            status={'goal': dict(self.goal, observed_at=11.5)},
            ensure_ball=Mock(),
            goal_geometry=lambda: (np.array([0., -.5]), np.array([0., 1.5])),
            prepare_approach=Mock(),
        )
        node = SimpleNamespace(
            _sensor_behaviour=visual,
            stop=Mock(),
            params={'close_shots': True, 'use_shot_window': True},
            prepare_ball_estimates=lambda: estimates,
            _prepare_alignment=lambda: SimpleNamespace(
                snapshot=lambda: (12., {}, {'p': np.array([.2, 1.32, .11])}, 0.),
            ),
        )
        result = transport(node, goal_xy=[0., -.5], target_xy=[0., 1.5],
                           shot_retry=True, max_touches=1)
        self.assertTrue(result['succeeded'])
        self.assertEqual(result['touches'], 0)
        visual.prepare_approach.assert_not_called()

    def test_transport_recovers_from_fresh_view_without_repeating_a_tap(self):
        initial = dict(succeeded=False, reason='tap_recovery_failed',
                       touches=0, start_sim_sec=5., stages=[{'tap': {}}])
        recovered = dict(succeeded=True, reason='pre_shot_region_reached', touches=1)
        visual = SimpleNamespace(root=Mock(side_effect=[(5., None, None), (25., None, None), (34., None, None)]),
                                 ensure_ball=Mock())
        mission = SimpleNamespace(
            _sensor_behaviour=visual, params={'stage_recovery': True},
            advance_ball=Mock(side_effect=[initial, recovered]), finish_shot=Mock(return_value={'succeeded': True}),
        )
        mission._refresh_scoring_view = Mission6._refresh_scoring_view.__get__(mission)
        outcome = Mission6.score_goal(mission, goal_xy=[0., -.5], pre_shot_xy=[0., 1.5],
                                      max_touches=2, max_seconds=70.)
        self.assertTrue(outcome['succeeded'])
        visual.ensure_ball.assert_called_once_with(after=25., retreat_m=1., timeout_sim=35.)
        options = mission.advance_ball.call_args.kwargs
        self.assertEqual(options['max_touches'], 1)
        self.assertEqual(options['max_seconds'], 41.)

    def test_visual_search_uses_a_wider_view_after_timeout(self):
        visual = SimpleNamespace(
            node=SimpleNamespace(stop=Mock(), params={'stage_recovery': True}), emit=Mock(),
            _survey=Mock(side_effect=[ObservationTimeout('first view'), self.goal]), _widen_view=Mock(),
        )
        result = VisualBehaviour.survey(visual)
        self.assertIs(result, self.goal)
        visual._widen_view.assert_called_once_with()
        self.assertEqual(visual._survey.call_args.kwargs, {'turn_direction': -1.})

    def test_pose_recovery_does_not_repeat_a_kick_that_sent_joint_commands(self):
        visual = SimpleNamespace(root=lambda: (15., None, None), ensure_ball=Mock())
        def failed_kick(*, stages, **options):
            stages['kick'] = dict(commands_sent=25, reason='sensor_command_gap')
            return dict(succeeded=False, reason='unstable_shot_alignment', stages=stages)

        mission = SimpleNamespace(
            _sensor_behaviour=visual, params={'stage_recovery': True},
            advance_ball=Mock(return_value={'succeeded': True, 'reason': 'pre_shot_region_reached'}),
            finish_shot=Mock(side_effect=failed_kick),
        )
        result = Mission6.score_goal(mission, goal_xy=[0., -.5], pre_shot_xy=[0., 1.5])
        self.assertFalse(result['succeeded'])
        mission.finish_shot.assert_called_once()
        visual.ensure_ball.assert_not_called()

    def test_late_initial_pose_gets_one_bounded_second_wait(self):
        pose = (11., None, None)
        visual = SimpleNamespace(
            node=SimpleNamespace(params={'stage_recovery': True}), emit=Mock(),
            wait_root=Mock(side_effect=[ObservationTimeout('first sensor wait'), pose]),
        )
        self.assertIs(VisualBehaviour.wait_initial_pose(visual), pose)
        self.assertEqual(visual.wait_root.call_count, 2)
        visual.wait_root.assert_called_with(timeout=35)


if __name__ == '__main__':
    unittest.main()
