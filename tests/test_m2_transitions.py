"""Transition invariants. Uses real navigation methods with synthetic ROS messages."""
import math
import runpy
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch

import numpy as np

from mission2_matrix import COMMON, Navigator, mission, params, planning, proto


class TransitionTests(unittest.TestCase):
    def setUp(self):
        h = proto['NavigationProtocolTests']()
        h.setUp()
        self.node = n = h.node
        n.p = params.get
        n.geom = planning.GridGeometry(.10, 12.95, 18.95, 0.)
        n.occupancy = np.full((81, 61), 5, dtype=np.int8)
        n.observations = {key: (np.array([[16., 22.2]]),) for key in ('cloud','scan')}
        n.pose = lambda: np.array([15.5, 22.2, 1.57])
        n.publish_path = lambda: None
        proto['namespace']['ArrivalGate'] = planning.ArrivalGate
        self.events = []
        n.command = lambda *args: self.events.append(('command',args))
        n._send_motion = lambda desired,*args: self.events.append(('turn',desired))
        n.finish = lambda *args: self.events.append(('done',args))
        n.inputs['odom'] = (Obj(twist=Obj(twist=Obj(linear=Obj(x=0.,y=0.),angular=Obj(z=0.)))),)

    def accept(self, cone=True, yaw=1.57, dx=0):
        n = self.node
        x,y,_ = n.pose()
        n.accept_goal(dict(id='go',frame='map',cone_mission=cone,x=float(x+dx),y=float(y),yaw=yaw))
        self.assertEqual(n.state,'ACTIVE',n.responses)

    def test_margin_only_with_mission_opt_in(self):
        n = self.node
        self.assertAlmostEqual(n._clearance(n.pose(),False), .5)
        self.assertAlmostEqual(n._clearance(n.pose(),True), .38)
        n.observations['cloud']=(np.array([[15.9,22.2]]),)
        self.assertAlmostEqual(n._clearance(n.pose(),True), .5)

    def test_close_wall_needs_both_live_and_grid_clearance(self):
        n = self.node
        p = n.pose()
        for gap, radius in ((.38, .50), (.3849, .50), (.3851, .38), (.440, .38),
                            (.455, .38), (.571, .38), (.58, .50)):
            with self.subTest(gap=gap):
                rays = np.array([[p[0]+gap, p[1]]])
                n.observations = {k: (rays, 1., 1., None, rays) for k in ('scan', 'cloud')}
                self.assertAlmostEqual(n._clearance(p, True), radius)
                self.assertAlmostEqual(n._clearance(p, False), .50)
        n.observations['scan'] = (np.array([[p[0]+.42, p[1]]]),)
        for value in (100, 36, -1):
            n.occupancy[32, 29] = value
            self.assertAlmostEqual(n._clearance(p, True), .50)

    def test_close_live_point_blocks_motion_toward_wall_only(self):
        n = self.node
        n.reason = ''
        n.blocked_since = None
        n.cone_mission = True
        p = n.pose()
        rays = np.array([[p[0]+.43, p[1]]])
        n.observations = {k: (rays, 1., 1., None, rays) for k in ('cloud','scan')}
        n._checked_motion((.1, 0.), (*p[:2], 0.), 1.)
        self.assertEqual(self.events[-1], ('command', (0.,0.)))
        self.assertEqual(n.reason, 'LIVE_OBSTACLE_STOP')
        n._checked_motion((.1, 0.), (*p[:2], math.pi), 1.1)
        self.assertEqual(self.events[-1], ('command', (.1,0.)))
        n.cone_mission = False
        n._checked_motion((.1, 0.), (*p[:2], math.pi), 1.2)
        self.assertEqual(self.events[-1], ('command', (0.,0.)))

    def test_second_live_source_can_veto_narrow_departure(self):
        n = self.node
        p = n.pose()
        for gap in (.399, .35, .2, math.nan):
            n.observations['cloud'] = (np.array([[p[0]+gap, p[1]]]),)
            self.assertAlmostEqual(n._clearance(p, True), .50)

    def test_point_removed_by_thinning_can_block_departure(self):
        n = self.node
        p = n.pose()
        sparse = np.array([[p[0]+.395, p[1]]])
        dense = np.vstack([sparse, [p[0]+.36, p[1]]])
        n.observations['scan'] = (sparse, 1., 1., None, dense)
        self.assertAlmostEqual(n._clearance(p, True), .5)
        self.assertIs(n._collision_sample('scan', False)[0], sparse)
        self.assertIs(n._collision_sample('scan', True)[0], dense)
        n.observations['scan'] = (sparse, 2., 2., None, sparse)
        self.assertAlmostEqual(n._clearance(p, True), .38)
        n.observations['scan'] = (sparse, 3., 3., None)
        self.assertAlmostEqual(n._clearance(p, True), .50)
        self.assertAlmostEqual(n._collision_sample('scan', True)[1], .075)

    def test_translate_before_rotation_must_gain_room_on_all_sides(self):
        n = self.node
        n.cone_mission = True
        n.plan_clearance = .38
        n.free = np.ones_like(n.occupancy, dtype=bool)
        p = n.pose()
        delta = np.array([-1., 0.])
        self.assertTrue(n._leaving_wall(p, delta))
        self.assertFalse(n._leaving_wall(p, -delta))
        self.assertFalse(n._leaving_wall(p, np.array([0., 1.])))
        self.assertFalse(n._leaving_wall(p, delta * .2))
        n.cone_mission = False
        self.assertFalse(n._leaving_wall(p, delta))
        n.cone_mission = True
        n.free[32,24] = False
        self.assertFalse(n._leaving_wall(p, delta))
        n.free[32,24] = True
        n.observations['cloud'] = (np.array([[15.05,22.2]]),)
        self.assertFalse(n._leaving_wall(p, delta))

    def test_shared_door_guard_is_limited_to_the_requested_opening(self):
        from haic_navigation.public_map import DOOR_GEOMETRY, Region, get_landmark
        n = self.node
        for d in DOOR_GEOMETRY:
            ref = get_landmark(d.landmark)
            middle = np.array(ref.xy)
            nx, ny = d.normal
            for sign in (-1., 1.):
                p = middle + .2 * sign * np.array([nx, ny])
                self.assertEqual(n._near_door_goal(p, middle), ref.region != Region.CLIFF_COURSE)
                self.assertFalse(n._near_door_goal(p, middle + [1., 1.]))
                self.assertFalse(n._near_door_goal(p + np.array([ny,-nx]), middle))
        self.assertFalse(n._near_door_goal(n.pose(), None))

    def test_shared_door_uses_sensor_and_known_floor(self):
        from haic_navigation.public_map import Region, get_entrance
        n = self.node
        door = get_entrance(Region.SOCCER_FIELD).xy
        p = np.array([*door, math.pi])
        n.geom = planning.GridGeometry(.10, door[0]-3.05, door[1]-3.05, 0.)
        rays = np.array([[p[0], p[1]+.47]])
        n.observations = {k:(rays, 1., 1., None, rays) for k in ('scan','cloud')}
        self.assertAlmostEqual(n._clearance(p, False, door), .38)
        self.assertAlmostEqual(n._clearance(p, False, p[:2]+[1.,0.]), .50)
        n.occupancy[30, 33] = -1
        self.assertAlmostEqual(n._clearance(p, False, door), .50)

    def test_short_corner_is_kept_until_line_of_sight_opens(self):
        n = self.node
        n.geom = planning.GridGeometry(.1, 0., 0., 0.)
        n.free = np.ones((12, 12), dtype=bool)
        n.free[5, 5] = False
        p = np.array([.45, .45, 0.])
        # A vertical first leg followed by a diagonal clearing the blocked cell.
        corner = np.array([.45, .59])
        goal = np.array([.72, .99])
        self.assertTrue(planning.segment_free(n.free, n.geom, p[:2], corner))
        self.assertTrue(planning.segment_free(n.free, n.geom, corner, goal))
        self.assertFalse(planning.segment_free(n.free, n.geom, p[:2], goal))
        n.path = [p[:2].copy(), corner, goal]
        n.goal = goal
        n.last_progress, n.best_distance = 0., 1.
        n.path_index = 0
        n.waypoint_best = None
        self.assertIs(n._advance_waypoint(p, .6, 1.), corner)
        self.assertIs(n._advance_waypoint(np.array([*corner, 0.]), .48, 2.), goal)
        self.assertEqual(len(n.path_recovery.invalidations), 0)

    def test_replanning_same_start_is_not_motion(self):
        n = self.node
        p = n.pose()
        n.free = np.ones_like(n.occupancy, dtype=bool)
        n.last_progress, n.best_distance = 0., 1.
        n.goal = p[:2] + [1., 0.]
        for now in (1., 8., params['stall_timeout_sec']+.1):
            n.path = [p[:2].copy(), n.goal.copy()]
            n.path_index = 0
            n.waypoint_best = None
            n._advance_waypoint(p, 1., now)
        self.assertIn(('done', ('FAILED', 'NO_PROGRESS')), self.events)

    def test_missing_rays_do_not_relax_margin(self):
        n=self.node
        n.occupancy[32,30]=100
        n.observations={k:(np.empty((0,2)),) for k in n.observations}
        self.assertAlmostEqual(n._clearance(n.pose(),True), .5)

    def test_unobserved_cliff_and_uncertain_occupancy(self):
        n=self.node
        for v in (-1,48,100):
            n.occupancy[32,27]=v
            self.assertAlmostEqual(n._clearance(n.pose(),True),.5)
        self.assertEqual(n._clearance(np.array([12.9,19.8,0.]),True),.5)

    def test_only_camera_pivot_allows_one_step(self):
        self.accept()
        self.assertEqual(self.node.arrival_radius,.32)
        self.node.last_pose=self.node.pose()
        self.assertTrue(self.node._settle_at_goal(.26,1.))
        self.assertFalse(self.node._settle_at_goal(.33,1.1))
        self.assertNotIn('done',[e[0] for e in self.events])

    def test_next_goal_restores_default_radius_and_yaw_gate(self):
        self.accept()
        self.node.state='IDLE'
        self.node.goal_id=None
        self.accept(cone=False)
        self.assertEqual(self.node.arrival_radius,params['goal_tolerance_m'])
        self.assertFalse(self.node.cone_mission)
        self.assertEqual(self.node.heading_ok_at,-math.inf)

    def test_travel_never_uses_camera_pan_tolerance(self):
        self.accept(dx=.4)
        self.assertAlmostEqual(self.node.arrival_radius,.2)

    def test_heading_jitter_does_not_start_turn_or_create_success(self):
        self.accept()
        n=self.node
        for now,error in [(1.,.09),(1.10,.11),(1.15,.09),(1.25,.115)]:
            n.last_pose=np.array([15.5,22.2,1.57-error])
            n._settle_at_goal(.1,now)
        self.assertTrue(all(k=='command' and v==(0.,0.) for k,v in self.events))
        self.assertIsNone(n.arrival.since)
        n._settle_at_goal(.1,1.50)
        self.assertEqual(self.events[-1][0],'turn')

    def test_motion_and_sensor_loss_reset_stationary_timer(self):
        self.accept(yaw=None)
        n=self.node
        n.last_pose=n.pose()
        n._settle_at_goal(.12,0.)
        n._stop_for_wait('WAIT_FRESH_POSE_TF')
        n._settle_at_goal(.12,.75)
        n.inputs['odom'][0].twist.twist.linear.x=.09
        n._settle_at_goal(.12,2.)
        self.assertIsNone(n.arrival.since)
        n.inputs['odom'][0].twist.twist.linear.x=0.
        n._settle_at_goal(.12,2.1)
        self.assertNotIn('done',[k for k,v in self.events])
        n._settle_at_goal(.12,3.2)
        self.assertEqual(self.events[-1][0],'done')

    def test_transport_marks_only_mission_two(self):
        client_tests=runpy.run_path(str(COMMON/'tests/test_navigation_client.py'))
        for m in range(1,7):
            with self.subTest(m=m):
                t=client_tests['MissionProtocolTests']('test_world_to_map_transform_direction')
                t.setUp()
                try:
                    c=t.driving_client()
                    c.node.MISSION=m
                    with patch.dict(c._drive.__globals__, time=t.clock):
                        result = c.go_to(16, 12, timeout=10)
                    self.assertTrue(result.succeeded, result.reason)
                    self.assertEqual(c.goals[0].get('cone_mission',False),m==2)
                finally:
                    t.doCleanups()

    def test_camera_timeout_outlier_and_reacquisition(self):
        task=object.__new__(mission.Mission2)
        task.log=lambda msg:None
        task.context=Obj(ok=lambda:True)
        for missing,expected in [(0,True),(5,True),(100,False)]:
            now=[0.]
            calls=[0]
            pose=Obj(valid=True,epoch='e',map_id='m')
            task.navigation=Obj(get_position=lambda:pose)
            def sample(color,stamp,counts,session):
                calls[0]+=1
                if calls[0]<=missing:
                    return None
                counts['valid_frames']+=1
                return stamp+1,np.array([20.,20.] if calls[0]==missing+1 else [15.5,24.8])
            task._camera_observation=sample
            with patch.object(mission,'monotonic',lambda:now[0]),patch.object(mission,'sleep',lambda dt:now.__setitem__(0,now[0]+dt)):
                result=task._observe('blue',0,('e','m'),timeout=.5)
            self.assertEqual(result is not None,expected)
            if expected:
                np.testing.assert_allclose(result,[15.5,24.8])
            self.assertLess(now[0],1.57)

    def test_braking_does_not_report_success_and_resets_at_handoff(self):
        self.accept()
        n=self.node
        for now,error in [(1.,.09),(1.3,.18),(1.4,.09),(1.8,.18)]:
            n.last_pose=np.array([15.5,22.2,1.57-error])
            n._settle_at_goal(.11,now)
        self.assertEqual(self.events[-1],('command',(0.,0.)))
        self.assertIsNone(n.arrival.since)
        n._settle_at_goal(.11,2.2)
        self.assertEqual(self.events[-1][0],'turn')
        self.assertNotIn('done',[k for k,v in self.events])
        n.state='IDLE'
        n.goal_id=None
        self.accept(cone=False)
        self.assertEqual((n.heading_restarts,n.turn_brake_until,n.last_vy),(0,-math.inf,0.))

    def test_side_step_sweeps_in_the_direction_of_translation(self):
        self.accept()
        n=self.node
        n.command=lambda *args:self.events.append(('command',args))
        n.last_pose=n.pose()
        for which in ('scan','cloud'):
            with self.subTest(which=which):
                n.observations={key:(np.array([[15.5,22.2+(.49 if key==which else 1.2)]]),)
                                for key in ('scan','cloud')}
                n._checked_motion((.10,0.),(15.5,22.2,math.pi/2),2.,vector=(0.,.10))
                self.assertEqual(n.reason,'LIVE_OBSTACLE_STOP')
                self.assertEqual(self.events[-1],('command',(0.,0.)))

    def test_side_step_requires_continuous_free_floor(self):
        self.accept()
        n=self.node
        n.free=np.zeros_like(n.occupancy,dtype=bool)
        n.last_tick=1.
        n._request_replan=lambda *args:self.events.append(('replan',args))
        n._cross_tight(n.pose(),.5,1.1)
        self.assertEqual(self.events[-1][0],'replan')
        self.assertEqual(self.events[-1][1][0],'PATH_SEGMENT_BLOCKED')

    def test_shifted_pivot_brakes_and_rechecks_before_resuming(self):
        self.accept()
        n=self.node
        n.last_pose=np.array([15.5,22.2,1.1])
        n._settle_at_goal(.0,0.)
        self.assertTrue(n.pivot_active)
        n.last_pose=np.array([15.9,22.2,1.3])
        n.inputs['odom'][0].twist.twist.linear.x=.12
        self.assertTrue(n._settle_at_goal(.4,1.))
        self.assertEqual(n.reason,'BRAKING_AT_PIVOT')
        np.testing.assert_allclose(n.pivot_anchor,[15.5,22.2])
        n.inputs['odom'][0].twist.twist.linear.x=0.
        n._settle_at_goal(.4,1.1)
        n._stop_for_wait('WAIT_FRESH_POSE_TF')
        n._settle_at_goal(.4,1.5)
        self.assertTrue(n.pivot_braking)
        n._settle_at_goal(.4,1.85)
        self.assertFalse(n.pivot_braking)
        np.testing.assert_allclose(n.pivot_anchor,n.last_pose[:2])
        self.assertEqual(self.events[-1][0],'turn')
        self.assertNotIn('done',[k for k,v in self.events])
        n.last_pose=np.array([16.02,22.2,1.57])
        n._settle_at_goal(.52,2.0)
        self.assertEqual(self.events[-1],('done',('FAILED','PIVOT_OUTSIDE_OBSERVATION_AREA')))

    def test_only_in_place_views_may_change_rotation_center(self):
        for cone,delta in [(True,.45),(False,.0)]:
            self.node.goal_id=None
            self.node.state='IDLE'
            self.accept(cone=cone,dx=delta)
            n=self.node
            n.last_pose=n.pose()
            n.last_pose[2]=.1
            n._settle_at_goal(.12,1.)
            self.assertFalse(n.pivot_active)
            self.assertFalse(n._settle_at_goal(.4,1.3))
