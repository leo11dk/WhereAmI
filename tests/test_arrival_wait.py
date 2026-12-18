"""Behavior of the common client across ordinary missions and mission boundaries."""
from math import cos, sin, radians
import unittest
from unittest.mock import patch
import test_m2_completion as protocol


class SharedArrivalTests(unittest.TestCase):
    def setUp(self):
        self.fixture = protocol.CompletionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.server(.1)
        self.status = dict(self.fixture.packet)
        self.status.pop('settled_pivot_xy')

    def test_boundary_is_inclusive_for_all_travel_goals(self):
        for mission in range(1,7):
            for angle in range(0,360,15):
                dx,dy=cos(radians(angle)),sin(radians(angle))
                for radius,expected in ((.25,True),(.250001,False)):
                    with self.subTest(mission=mission,angle=angle,radius=radius):
                        r = self.fixture.drive(self.status,radius*dx,radius*dy,
                                               yaw=None,mission=mission)
                        self.assertEqual(r.succeeded,expected)
                        self.assertLess(self.fixture.h.clock.t,11. if mission == 2 or expected else 31.)

    def test_non_camera_goals_never_use_shifted_center(self):
        self.fixture.server(.29)
        for mission in (1,3,4,5,6):
            r = self.fixture.drive(self.fixture.packet,.29,mission=mission)
            self.assertFalse(r.succeeded)
            self.assertIn('navigation exceeded its timeout',r.reason)

    def test_ordinary_goal_can_settle_slowly_but_cannot_wait_forever(self):
        for mission in (1,3,4,5,6):
            for turn_end in (29.,46.,float('inf')):
                t = self.fixture.h
                t.clock.t=0.
                c = t.driving_client(bad_until=0.)
                c.node.MISSION = mission
                tick = c._wait_tick
                def active():
                    tick()
                    if t.clock.t < turn_end:
                        c.states['navigation'].update(state='ACTIVE',reason='ALIGNING_AT_GOAL')
                c._wait_tick = active
                with patch.dict(c._drive.__globals__,time=t.clock):
                    r=c.go_to(16.,12.,timeout=55.)
                self.assertEqual(r.succeeded,turn_end<55.)
                self.assertLess(t.clock.t,56.)
                if not r.succeeded:
                    self.assertIn('navigation exceeded its timeout',r.reason)
                    self.assertTrue(c.cancelled)
                    self.assertTrue(c.stops)

    def test_stop_confirmation_must_be_continuous_for_ordinary_travel(self):
        def burst(c):
            tick = c._wait_tick
            def interrupted():
                tick()
                if 4.01 < self.fixture.h.clock.t < 4.99:
                    c.states['navigation']['state']='ACTIVE'
            c._wait_tick=interrupted
        for mission in (1,3,4,5,6):
            r=self.fixture.drive(self.status,.13,yaw=None,mission=mission,before=burst)
            self.assertTrue(r.succeeded)
            self.assertGreaterEqual(self.fixture.h.clock.t,5.3-1e-8)
