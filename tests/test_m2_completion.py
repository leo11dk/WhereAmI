"""Test both ends of a stopped camera turn, including the caller's own TF check."""
import json
import math
import runpy
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from mission2_matrix import COMMON, Navigator, proto
import test_m2_transitions as transitions

fixtures = runpy.run_path(str(COMMON / 'tests/test_navigation_client.py'))


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.h = fixtures['MissionProtocolTests']()
        self.h.setUp()
        self.addCleanup(self.h.doCleanups)
        self.enterContext(patch.dict(proto['namespace'], String=NS))

    def server(self, dx, dy=0., yaw=1.57):
        test = transitions.TransitionTests()
        test.setUp()
        test.accept(yaw=yaw)
        n = test.node
        n.last_pose = np.array([15.5, 22.2, 1.1])
        n.observed_floor = n.floor_map_z = n.floor_stamp = None
        n.status_pub = NS(publish=lambda msg: setattr(self, 'packet', json.loads(msg.data)))
        n.publish_status = Navigator.publish_status.__get__(n)
        n.finish = Navigator.finish.__get__(n)
        n._settle_at_goal(0., 0.)
        n.last_pose += np.array([dx, dy, .47])
        for now in (1., 1.4, 2.5):
            if n.state == 'ACTIVE':
                n._settle_at_goal(math.hypot(dx, dy), now)
        self.assertNotEqual(n.state, 'ACTIVE')
        return n

    def drive(self, packet, dx, dy=0., yaw=1.57, mission=2, actual_yaw=1.57, before=None):
        self.h.clock.t = 0.
        c = self.h.driving_client(bad_until=0.)
        c.node.MISSION = mission
        c._wait_ready = lambda *a: ((15.5,22.2), 'session:1')
        c.states['localization'].update(epoch='session:1', map_id='current-map')
        c.states['alignment'].update(map_id='current-map')
        c.states['odometry'].update(epoch='session:1')
        c._ros_time = lambda: None
        c.node._tf = lambda: NS(lookup_transform=lambda *a: NS(
            transform=NS(rotation=NS(w=1., x=0., y=0., z=0.))))
        c.node.pose = lambda **kw: (15.5+dx, 22.2+dy, actual_yaw)
        tick = c._wait_tick
        def deliver():
            tick()
            if self.h.clock.t >= 4.:
                c.states['navigation'].update(dict(packet, id=c.goals[0]['id']))
        c._wait_tick = deliver
        if before:
            before(c)
        with patch.dict(c._drive.__globals__, time=self.h.clock):
            return c.go_to(15.5, 22.2, yaw=yaw, timeout=30., observation_session=('session:1','current-map'))

    def test_client_confirms_actual_braked_pivot(self):
        for distance in (.0, .249, .251, .29, .32, .4, .49):
            with self.subTest(distance=distance):
                self.server(distance)
                self.assertEqual(self.packet['state'], 'SUCCEEDED')
                result = self.drive(self.packet,distance)
                self.assertTrue(result.succeeded, result.reason)
                self.assertTrue(4.3 <= self.h.clock.t < 5.)

    def test_same_pivot_result_survives_duplicate_request(self):
        n = self.server(.3)
        n.last_pose = np.array([15.8,22.7,1.57])
        n.accept_goal(dict(id='go'))
        self.assertTrue(self.drive(self.packet,.3).succeeded)

    def test_drift_over_half_metre_is_never_accepted(self):
        self.server(.51)
        self.assertEqual(self.packet['state'], 'FAILED')
        self.assertFalse(self.drive(self.packet,.51).succeeded)

    def test_no_pivot_bypass_for_travel_other_missions_or_wrong_session(self):
        self.server(.29)
        msg = self.packet
        for key, value in [('goal_xy',[16.,22.2]),('epoch','session:2'),('map_id','new'),
                           ('settled_pivot_xy',[math.nan,22.2]),('settled_pivot_xy',None),
                           ('settled_pivot_xy',[16.02,22.2]),('reason','wrong')]:
            with self.subTest(key=key):
                self.assertFalse(self.drive(dict(msg, **{key:value}),.29).succeeded)
        for m in (1,3,4,5,6):
            self.assertFalse(self.drive(msg,.29,mission=m).succeeded)
        self.assertFalse(self.drive(msg,.29,yaw=None).succeeded)
        self.assertFalse(self.drive(msg,.51).succeeded)
        self.assertFalse(self.drive(msg,.29,actual_yaw=1.1).succeeded)

    def test_terminal_disagreement_bounded_and_logged(self):
        self.server(.29)
        r = self.drive(self.packet, .59)
        self.assertFalse(r.succeeded)
        self.assertIn('settled pose',r.reason)
        self.assertLess(self.h.clock.t,9.)

    def test_invalid_pose_does_not_count(self):
        self.server(.12)
        for v in (None, (float('nan'),22.2,1.57)):
            self.assertFalse(self.drive(self.packet, .12, before=lambda c:setattr(
                c.node, 'pose', lambda **kw:v)).succeeded)

    def test_brief_delay_in_transform_can_recover(self):
        self.server(.30)
        r = self.drive(self.packet, .30, before=lambda c:setattr(c.node,'pose',
            lambda **kw: None if self.h.clock.t < 4.9 else (15.8,22.2,1.57)))
        self.assertTrue(r.succeeded)
        self.assertGreater(self.h.clock.t,5.1)
