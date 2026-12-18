"""The extra departure step is only for a measured, flat, single-wall start."""
import math
import unittest
from types import SimpleNamespace as Obj

import numpy as np
from mission2_matrix import Navigator, params, planning


def fixture(heading=0., axis=0., wall_range=.393, wall_cell=4, center=(15.5, 8.)):
    node = object.__new__(Navigator)
    node.p = params.get
    node.cone_mission = True
    node.path_recovery = Obj(active=False)
    node.last_command, node.last_vy = (.115,0.),0.
    node.last_tick, node.started = 1.9,1.
    node.pose_start = np.array([*center, heading])
    rot = np.array([[math.cos(axis),-math.sin(axis)],[math.sin(axis),math.cos(axis)]])
    node.geom = planning.GridGeometry(.10, *(np.asarray(center) - rot@np.array([2.05,2.05])), axis)
    node.occupancy = np.zeros((41,41),dtype=np.int8)
    node.occupancy[:,20+wall_cell] = 100
    raw = np.column_stack((np.full(31,wall_range),np.linspace(-.28,.28,31))) @ rot.T + center
    node.observations = {k: (raw[::3],1.85,1.,None,raw.copy()) for k in ('scan','cloud')}
    node.events = []
    node.command = lambda *args: node.events.append(args)
    return node


def depart(n,t=2.):
    return n._clear_start(n.pose_start,t,n.occupancy)


class WallStart(unittest.TestCase):
    def test_moves_outward_with_start_yaw_and_rotated_map(self):
        for yaw in np.arange(-math.pi,math.pi,.3):
            for angle in (0.,.26,-.5,math.pi/2,math.pi):
                n = fixture(yaw,angle)
                self.assertTrue(depart(n))
                vx,wz,vy = n.events[-1]
                self.assertAlmostEqual(wz,0.)
                self.assertGreaterEqual(math.hypot(vx,vy),.1)
                self.assertLessEqual(math.hypot(vx,vy),.120001)
                self.assertLess(vx*math.cos(yaw-angle)-vy*math.sin(yaw-angle),-.09)

    def test_other_missions_and_invalid_states_remain_stopped(self):
        for change in ({'cone_mission':False},{'path_recovery':Obj(active=True)},
                       {'pivot_active':True},{'started':-3.},{'started':1.9}):
            n=fixture()
            vars(n).update(change)
            self.assertFalse(depart(n))
            self.assertFalse(n.events)
        self.assertFalse(depart(fixture(center=(12.2,19.5))))
        for wall in (2,3,6,7):
            self.assertFalse(depart(fixture(wall_cell=wall)))

    def test_no_translation_with_bad_sensor_or_close_hit(self):
        for key in ('scan','cloud'):
            for field,value in [(1,1.),(1,2.1),(3,'bad scan'),(4,np.empty((0,2))),
                                (4,np.array([[np.nan,8.],[15.9,8.]]))]:
                n=fixture()
                ob=list(n.observations[key])
                ob[field]=value
                n.observations[key]=tuple(ob)
                self.assertFalse(depart(n))
                self.assertFalse(n.events)
            for offset in ((-.45,0.),(.352,0.),(.1,.4),(-.50,0.)):
                n=fixture()
                n.observations[key][4][0] = n.pose_start[:2]+offset
                self.assertFalse(depart(n))
                self.assertFalse(n.events)

    def test_unknown_floor_and_corners_veto_the_step(self):
        for row,col,val in [(20,18,-1),(21,20,38),(20,19,100),(16,20,100),(20,14,100)]:
            n=fixture()
            n.occupancy[row,col]=val
            self.assertFalse(depart(n))
            self.assertFalse(n.events)
