"""Deterministic handoff screening. No ROS, pixels, physics or official referee.

Run from the repository with python tests/mission2_matrix.py OUTPUT.csv.
Re-run with --baseline to compare the original 15 cm disk on the same input.
Graph connectivity is an optimistic necessary condition, not a walking test.
"""
from __future__ import annotations

from collections import deque, Counter
import csv
from functools import lru_cache
from itertools import permutations, product
from math import atan2, cos, hypot, pi, sin, remainder
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS

import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / 'src/custom/common'
sys.path[:0] = [str(ROOT/'src'), str(COMMON/'haic_navigation'), str(COMMON/'haic_sensors')]
from test_m2_entry import load_mission
from haic_navigation import planning
from haic_navigation.public_map import DOOR_GEOMETRY, get_landmark
from haic_navigation.configuration import load_runtime
from custom.common.landmark_routes import plan_coordinate_route

mission = load_mission()
proto = runpy.run_path(str(COMMON/'haic_navigation/tests/test_navigation_protocol.py'))
Navigator = proto['namespace']['Navigator']
params = load_runtime(COMMON/'config/navigation.json')
G = planning.GridGeometry(.1, 4.95, -1.05, 0.)
ORIGINS = {
    'spawn': (16.,11.), '1_corridor':(14.,1.5), '1_upper':(15.5,20.),
    '1_wall':(17.47,11.06), '3_entry':(13.85,20.125),
    '3_exit':(13.58,11.375), '3_stopped':(12.65,20.513),
    '4_north':(18.95,17.5), '4_middle':(18.95,10.5), '4_south':(18.95,3.59),
    '4_view':(17.,17.5), '5_parked':(15.9,12.), '5_after_cone':(14.04,24.),
    '6_tap':(9.182,7.845), '6_jamb':(13.363,8.791),
    '6_flag':(12.231,10.039), '6_wall':(11.966,10.174), '6_gate':(12.28,9.04),
    'cone_threshold':(15.655,21.), 'cone_inside':(15.5,22.2),
}
YAW = (0., pi/2, pi, -pi/2, .82, 2.792)
COLORS = ('blue','green','orange')
# Pose estimate error (metres, radians) and camera centroid error (metres).
SENSORS = {'nominal':(0.,0.,0.,0.), 'left':(-.06,.04,.045,-.055),
           'right':(.08,-.03,-.06,.07)}
# Motion remaining after the previous controller released the walk command.
CARRY = {'settled':(0.,0.), 'coast':(.09,0.), 'turn':(.025,.19), 'braking':(-.055,-.08)}
MAPS = ('surveyed','stale_jamb','unknown_strip')

def grid_for(history):
    rows, cols = np.indices((285,193))
    x,y = 5.+.1*cols,-1.+.1*rows
    def bar(v,c): return np.abs(v-c)<.049
    walls = (bar(y,0)|bar(y,21)|bar(y,26)|bar(x,13)|bar(x,18)|bar(x,23)|bar(x,5.5)
             | ((x>=18)&(bar(y,7)|bar(y,14))) | ((x<=13)&bar(y,10.5)))
    for door in DOOR_GEOMETRY:
        dx,dy = get_landmark(door.landmark).xy
        opening = (bar(x,dx)&(abs(y-dy)<door.width_m/2-1e-6) if door.normal[0]
                   else bar(y,dy)&(abs(x-dx)<door.width_m/2-1e-6))
        walls[opening] = False
    grid = np.full(x.shape,5,dtype=np.int8)
    grid[(x<13)&(y>10.5)&(y<21)] = -1
    grid[walls] = 100
    # Anonymous hard return from the replay. Used by the fixture only.
    i,j=G.cell((12.494,10.212))
    grid[j,i] = 100
    if history=='stale_jamb':
        grid[bar(y,21)&(x>=16.0)&(x<16.2)] = 100
    if history=='unknown_strip':
        grid[(abs(y-17.9)<.15)&(x>=13.0)&(x<15.3)] = -1
    return grid

GRIDS={h:grid_for(h) for h in MAPS}
WALLS=np.array([G.center((i,j)) for j,i in zip(*np.where(GRIDS['surveyed']==100))])
@lru_cache(None)
def graph(history,radius):
    free=planning.inflated_free_grid(GRIDS[history],G.resolution,radius)
    return label(free)[0]

@lru_cache(None)
def leg(history,xy,target,baseline):
    nav=object.__new__(Navigator)
    nav.p=params.get
    nav.geom,nav.occupancy=G,GRIDS[history]
    near=WALLS[np.max(abs(WALLS-xy),axis=1)<.85]
    nav.observations={key:(near,0.,0.,None,near) for key in ('scan','cloud')}
    disk=params['robot_radius_m']+params['safety_margin_m']
    if not baseline:
        disk=nav._clearance(np.array(xy),True)
    i,j=G.cell(xy);u,v=G.cell(target)
    if not (0 <= i < nav.occupancy.shape[1] and 0 <= j < nav.occupancy.shape[0]
            and 0 <= u < nav.occupancy.shape[1] and 0 <= v < nav.occupancy.shape[0]):
        return 'outside'
    components=graph(history,disk)
    if not components[j,i]:
        if nav.occupancy[j,i]<0: return 'floor_unobserved'
        if not graph(history,params['robot_radius_m'])[j,i]: return 'body_or_unknown'
        return 'start_margin'
    points,padding=nav._collision_sample('scan',disk < params['robot_radius_m']+params['safety_margin_m'])
    if planning.swept_collision(points,(*xy,0.),0.,0.,disk+padding):
        return 'live_start'
    if not components[v,u]: return 'goal_unavailable'
    if components[j,i]!=components[v,u]:return 'disconnected'
    return 'ok'

def simulate(place,heading,order,color,sensor,history,carry,baseline):
    x,y=ORIGINS[place]
    step,turn=CARRY[carry]
    dx,dy,dh,dc=SENSORS[sensor]
    p=NS(x=x+step*cos(heading)+dx,y=y+step*sin(heading)+dy,yaw=heading+turn+dh,
         epoch='measurement:1',map_id=history,frame='world',valid=True)
    obj=object.__new__(mission.Mission2)
    obj._floor_heights=deque()
    obj.log=lambda _:None
    obj.context=NS(ok=lambda:True)
    obj.get_clock=lambda:NS(now=lambda:NS(nanoseconds=0))
    n=0
    def go(x,y,yaw=None,**kw):
        nonlocal n
        n+=1
        assert kw['observation_session']==(p.epoch,p.map_id)
        why=leg(history,(p.x,p.y),(x,y),baseline)
        if why!='ok':raise RuntimeError(why)
        if n>30:raise RuntimeError('loop')
        if yaw is not None:p.yaw=yaw
        elif hypot(x-p.x,y-p.y)>.05:p.yaw=atan2(y-p.y,x-p.x)
        p.x,p.y=x,y
        return NS(succeeded=True,epoch=p.epoch,map_id=p.map_id)
    obj.navigation=NS(get_position=lambda:p,go_to=go)
    tx,ty=14.+1.5*order.index(color),24.8
    def camera(wanted,stamp,counts,session):
        assert session==(p.epoch,p.map_id)
        counts['valid_frames']+=1
        angle=atan2(ty-p.y,tx-p.x)
        if wanted!=color or abs(remainder(angle-p.yaw+dh,2*pi))>.45:return stamp+1,None
        if sensor!='nominal' and counts['valid_frames']==1:
            return stamp+1,np.array([tx+.6,ty-.5])
        return stamp+1,np.array([tx+dc,ty+dc*.5])
    obj._camera_observation=camera
    try:
        _,goal=obj._find_and_approach(color)
        if max(abs(p.x-tx-dx),abs(p.y-(ty-.75)-dy))>=.25:return 'box_miss',n
        return 'ok',n
    except (ValueError,RuntimeError) as e:
        return str(e),n

def run(path,baseline):
    mission.sleep=lambda _:None
    counts=Counter()
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['origin','yaw','permutation','color','sensor','map','carry','outcome','goals'])
        for data in product(ORIGINS,YAW,permutations(COLORS),COLORS,SENSORS,MAPS,CARRY):
            result,n=simulate(*data,baseline)
            counts[result]+=1
            w.writerow([data[0],round(data[1],5),''.join(c[0] for c in data[2]),*data[3:],result,n])
    print('inputs',sum(counts.values()),'unique segment checks',leg.cache_info().currsize,counts)

if __name__=='__main__':
    run(sys.argv[1], '--baseline' in sys.argv)
