"""Late controller replies, pose changes and bounded turn waits."""
import unittest

import test_m2_completion as protocol


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.fixture = protocol.CompletionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.server(.1)
        self.reply = dict(self.fixture.packet)
        self.reply.pop('settled_pivot_xy')

    def drive(self, alter=None, prepare=None, **kwargs):
        def setup(c):
            self.c = c
            tick = c._wait_tick

            def receive():
                tick()
                if alter is not None:
                    alter(c, round(self.fixture.h.clock.t, 2), c.states['navigation'])

            c._wait_tick = receive
            if prepare is not None:
                prepare(c)

        return self.fixture.drive(self.reply, .1, before=setup, **kwargs)

    def test_cancel_replay_cannot_take_over_or_refresh_old_heartbeat(self):
        for state, forever, expected in (
            ('SUCCEEDED', False, True), ('CANCELED', False, True),
            ('ACTIVE', False, False), ('FAILED', True, False),
        ):
            def inject(c, now, nav):
                if now == 1.2 or (forever and now > 1.2):
                    nav.update(id='previous', state=state)
                elif c.goals:
                    nav.update(id=c.goals[0]['id'])
                    if now < 4.:
                        nav.update(state='ACTIVE')

            with self.subTest(state=state):
                self.assertEqual(self.drive(inject).succeeded, expected)

    def test_session_change_before_send(self):
        def apply(c):
            def swap(msg):
                if 'world goal' in msg:
                    for name in ('localization', 'alignment'):
                        c.states[name]['map_id'] = 'different'
            c.node.log = swap
        r = self.drive(prepare=apply)
        self.assertFalse(r.succeeded)
        self.assertEqual(self.c.goals, [])

    def test_session_or_target_invalid(self):
        for key, value in (('epoch', 'session:2'), ('map_id', 'different'),
                           ('goal_xy', [4., 5.]), ('goal_xy', [None, 2.])):
            with self.subTest(key=key):
                r = self.drive(lambda c, t, nav: nav.update({key: value}) if t >= 4 else None)
                self.assertEqual(r.state, 'FAILED')
        r = self.drive(lambda c, t, nav: c.states['odometry'].pop('epoch', None))
        self.assertEqual(r.state, 'FAILED')

    def test_late_event_during_final_pose_read(self):
        for event in ('epoch', 'cancel', 'respawn', 'other_active'):
            def mutate(c):
                original = c.node.pose
                def pose(**kw):
                    if self.fixture.h.clock.t >= 4.3:
                        if event == 'epoch':
                            c.states['odometry']['epoch'] = 'session:5'
                        elif event == 'cancel':
                            c._cancel_event.set()
                        elif event == 'other_active':
                            c.states['navigation'].update(id='other',state='ACTIVE')
                        else:
                            c.count = 1
                    return original(**kw)
                c.node.pose = pose
            with self.subTest(event=event):
                result = self.drive(prepare=mutate)
                self.assertFalse(result.succeeded)

    def test_stop_window_restarts_after_motion_or_unhealthy_pose(self):
        def active_again(c, now, nav):
            if 4.0 < now < 10.0:
                nav.update(state='ACTIVE')
        self.assertTrue(self.drive(active_again).succeeded)
        self.assertGreaterEqual(self.fixture.h.clock.t, 10.3 - 1e-8)

    def test_moving_turn_and_nonprogressing_turn(self):
        for advancing in (True, False):
            def turn(c, now, nav):
                if not advancing or now < 23:
                    nav.update(state='ACTIVE', yaw_error_rad=max(0, 3.14-.14*now) if advancing else .4,
                               reason='FOLLOWING_PATH' if now in (11.,22.) else 'ALIGNING_AT_GOAL')
            with self.subTest(progress=advancing):
                result = self.drive(turn)
                self.assertEqual(result.succeeded, advancing)
                if not advancing:
                    self.assertIn('arrival stalled', result.reason)
                    self.assertLess(self.fixture.h.clock.t, 23.)

    def test_wrong_final_camera_heading_does_not_start_observation(self):
        f = protocol.TurnRecoveryTests()
        f.setUp()
        f.pose.yaw = -.8
        f.calls.append(None)
        with self.assertRaisesRegex(RuntimeError, 'heading unconfirmed'):
            f.turn()
        self.assertEqual(len(f.calls), 3)
        self.assertFalse(self.drive(actual_yaw=-.8).succeeded)
