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
        self.assertLess(self.h.clock.t,11.)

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

    def test_stalled_arrival_states_time_out_before_full_route_deadline(self):
        for reason in ('ALIGNING_AT_GOAL','BRAKING_AT_PIVOT','SETTLING_AT_GOAL'):
            result = self.drive(dict(state='ACTIVE',reason=reason),.0)
            self.assertIn('arrival stalled',result.reason)
            self.assertTrue(24 <= self.h.clock.t < 26.)
        ordinary = self.drive(dict(state='ACTIVE',reason='FOLLOWING_PATH'),.0)
        self.assertGreaterEqual(self.h.clock.t,30.)
        self.assertNotIn('arrival stalled',ordinary.reason)

    def test_active_message_resets_stop_confirmation(self):
        self.server(.29)
        def interrupt(c):
            tick = c._wait_tick
            def delayed():
                tick()
                if 4.01 < self.h.clock.t < 4.99:
                    c.states['navigation']['state'] = 'ACTIVE'
            c._wait_tick = delayed
        r = self.drive(self.packet,.29,before=interrupt)
        self.assertTrue(r.succeeded)
        self.assertGreaterEqual(self.h.clock.t,5.3-1e-8)

    def test_tiny_distance_roundoff_at_exact_boundary(self):
        for d in (.25,.50):
            for deg in range(0,360,15):
                dx,dy=d*math.cos(math.radians(deg)),d*math.sin(math.radians(deg))
                self.server(dx,dy)
                self.assertTrue(self.drive(self.packet,dx,dy).succeeded)

    def test_unstable_speed_resets_controller_stop_gate(self):
        for offset in (.0,.4):
            t = transitions.TransitionTests()
            t.setUp()
            t.accept()
            n = t.node
            n.last_pose = np.array([15.5,22.2,1.1])
            n._settle_at_goal(0.,0.)
            n.last_pose = np.array([15.5+offset,22.2,1.57])
            speed = n.inputs['odom'][0].twist.twist.linear
            for i in range(1,601):
                speed.x = .031 if i%5==0 else .0
                n._settle_at_goal(offset,i*.05)
            self.assertFalse(any(k=='done' for k,v in t.events))
            speed.x = 0.
            for i in range(1,41):
                n._settle_at_goal(offset,30+i*.05)
            self.assertIn(('done',('SUCCEEDED','POSITION_AND_STOP_CONFIRMED')),t.events)


class TurnRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.session=('one:0','map')
        self.m=transitions.mission
        self.robot=object.__new__(self.m.Mission2)
        self.pose=NS(valid=True,epoch=self.session[0],map_id='map',x=15.55,y=22.22,yaw=1.57)
        self.robot.log=lambda msg: None
        self.robot.navigation=NS(get_position=lambda:self.pose, go_to=self.go)
        self.failure='arrival stalled: SETTLING_AT_GOAL'
        self.persistent=False

    def go(self,x,y,**kw):
        self.calls.append((x,y,kw))
        ok=len(self.calls)>1 and not self.persistent
        return NS(succeeded=ok,epoch=self.session[0],map_id='map',
                  state='SUCCEEDED' if ok else 'TIMED_OUT',reason='' if ok else self.failure)

    def turn(self):
        return self.robot._turn_at((15.5,22.2),1.57,self.m.Region.CONE_ROOM.value,
            (15.5,22.2),.50,self.session,self.m.monotonic()+55.)

    def test_stall_and_delayed_stop_use_measured_origin_once(self):
        for self.failure in ('arrival stalled: ALIGNING_AT_GOAL','settled pose not confirmed: late'):
            self.calls.clear()
            self.assertIs(self.turn(),self.pose)
            self.assertEqual(len(self.calls),2)
            self.assertEqual(self.calls[1][:2],(15.55,22.22))
            for _,_,k in self.calls:
                self.assertEqual(k['observation_session'],self.session)
                self.assertLessEqual(k['timeout'],32.)

    def test_never_retry_an_unsafe_or_uncalibrated_turn(self):
        for key,value in [('map_id','changed'),('epoch','two:0'),('x',16.01),('y',20.1)]:
            self.calls.clear()
            with patch.object(self.pose,key,value),self.assertRaises(RuntimeError):
                self.turn()
            self.assertEqual(len(self.calls),1)
        self.calls.clear()
        self.failure='navigation FAILED: OBSTACLE_DID_NOT_CLEAR'
        with self.assertRaises(RuntimeError):
            self.turn()
        self.assertEqual(len(self.calls),1)

    def test_persistent_stall_is_not_success(self):
        self.persistent=True
        with self.assertRaisesRegex(RuntimeError,'arrival stalled'):
            self.turn()
        self.assertEqual(len(self.calls),2)

    def test_camera_pan_cannot_finish_outside_the_view_area(self):
        self.calls.append(None)
        self.pose.x=16.06
        with self.assertRaisesRegex(RuntimeError,'alignment area'):
            self.robot._pivot(NS(x=15.9,y=22.2), (15.5,22.2), self.session,1.57)
