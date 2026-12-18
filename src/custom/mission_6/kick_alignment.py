"""Ball-relative kick setup via the normal walking controller and ROS estimates."""
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation


class StrikeObservationUnavailable(TimeoutError):
    """The short-range ball estimate is missing, stale or in another frame."""


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def kick_pose(ball_xy, goal_xy, front_m=.30, left_m=-.15, heading_bias_deg=4.2):
    """Own right-foot sweep's 30cm/front,15cm/right stance; compensate mean bias."""
    ball, goal = np.asarray(ball_xy, float), np.asarray(goal_xy, float)
    if ball.shape != (2,) or goal.shape != (2,) or not np.isfinite(np.r_[ball,goal,front_m,left_m,heading_bias_deg]).all():
        raise ValueError('Finite 2D ball and goal coordinates required')
    if np.linalg.norm(goal-ball)<.25 or not .12<=front_m<=.5 or abs(left_m)>.3:
        raise ValueError('Invalid goal distance or kick stance')
    yaw = math.atan2(*(goal-ball)[::-1]) + math.radians(heading_bias_deg)
    c,s = math.cos(yaw),math.sin(yaw)
    return ball-np.array([[c,-s],[s,c]])@np.array([front_m,left_m]),wrap(yaw)


@dataclass(frozen=True)
class AlignmentResult:
    succeeded: bool
    reason: str
    start_sim_sec: float
    end_sim_sec: float
    final_position_error_m: float
    final_yaw_error_deg: float
    ball_relative_front_left_m: list
    ball_relative_planar_front_left_m: list


class KickAlignmentController:
    def __init__(self, node, estimates):
        self.node,self.estimates=node,estimates
        self.trace=[]

    def snapshot(self, *, strike=False):
        e=self.estimates
        visual_guard = getattr(getattr(self.node, '_sensor_behaviour', None), 'check_epoch', None)
        if visual_guard is not None:
            visual_guard()
        with e.cv:
            if not strike and not e.ready():
                self.node.stop()
                e.wait_ready(timeout=5.)
            if strike:
                deadline = time.monotonic() + 2.
                while not (e.ready() and e.strike is not None
                           and time.monotonic() - e.strike['wall'] < .5
                           and -.03 <= e.clock - e.strike['t'] < .12
                           and e.strike['frame'] == e.root['frame']):
                    if visual_guard is not None:
                        visual_guard()
                    self.node.stop()
                    if time.monotonic() >= deadline:
                        raise StrikeObservationUnavailable('strike_track_requires_observation')
                    e.cv.wait(.025)
            if visual_guard is not None:
                visual_guard()
            root = e.root.copy()
            ball = (e.strike if strike else e.ball).copy()
            t = float(e.clock)
        r=Rotation.from_quat(root['q'])
        tilt=math.acos(float(np.clip(r.as_matrix()[2,2],-1,1)))
        if root['p'][2]<.3 or tilt>math.radians(60):raise RuntimeError('fall_during_alignment')
        yaw=math.atan2(r.as_matrix()[1,0],r.as_matrix()[0,0])
        return t,root,ball,yaw

    def align(self, *, goal_xy, front_m=.30, left_m=-.15, heading_bias_deg=4.2,
              position_tolerance_m=.02, yaw_tolerance_deg=2., max_seconds=35., fine_pulses=False, strike=False, follow_goal=True):
        if min(position_tolerance_m,yaw_tolerance_deg,max_seconds)<=0:raise ValueError('Positive limits required')
        snapshot = (lambda: self.snapshot(strike=True)) if strike else self.snapshot
        self.trace=[];start,root,ball,yaw=snapshot();t=start
        deadline=time.monotonic()+max_seconds*12+30;stable=None;success=False;reason='alignment_timeout'
        error=np.array([float('inf'),0]);yaw_error=math.pi
        try:
            while time.monotonic()<deadline:
                t,root,ball,yaw=snapshot()
                if t-start>max_seconds:break
                visual = getattr(self.node, '_sensor_behaviour', None)
                aim = goal_xy
                if strike and follow_goal and visual and self.node.params.get('follow_registered_goal'):
                    aim = visual.registered_goal(t, goal_xy)
                xy,heading=kick_pose(ball['p'][:2],aim,front_m,left_m,heading_bias_deg)
                c,s=math.cos(yaw),math.sin(yaw)
                error=np.array([[c,s],[-s,c]])@(xy-root['p'][:2])
                yaw_error=wrap(heading-yaw)
                aligned=np.linalg.norm(error)<=position_tolerance_m and abs(yaw_error)<=math.radians(yaw_tolerance_deg)
                if aligned:
                    self.node.stop()
                    if stable is None:stable=t
                    if t-stable>=.3:success=True;reason='aligned';break
                    cmd=np.zeros(3)
                else:
                    stable=None
                    # Turn first: avoid walking into the ball while facing away.
                    translation=np.clip(1.2*error,-.10,.10) if abs(yaw_error)<.12 else np.zeros(2)
                    translation[np.abs(error)<min(.010,.5*position_tolerance_m)]=0
                    cmd=np.r_[translation,np.clip(1.5*yaw_error,-.35,.35)]
                    # The bundled walker disables phase observation below norm0.1.
                    # Retain that official policy; use a bounded command that walks.
                    magnitude=float(np.linalg.norm(cmd))
                    if 0<magnitude<.12:cmd*=.12/magnitude
                    if fine_pulses and np.linalg.norm(error)<.05 and abs(yaw_error)<.08 and (t-start)%.25>=.08:cmd[:]=0
                    self.node.cmd_vel(*cmd)
                self.trace.append([t,*root['p'][:2],yaw,*ball['p'][:2],*error,yaw_error,*cmd])
                with self.estimates.cv:self.estimates.cv.wait(.02)
        except StrikeObservationUnavailable:
            raise
        except Exception as exc:reason=str(exc)
        finally:self.node.stop()
        t,root,ball,yaw=snapshot()
        rel=Rotation.from_quat(root['q']).inv().apply(ball['p']-root['p'])[:2]
        c,s=math.cos(yaw),math.sin(yaw)
        planar=np.array([[c,s],[-s,c]])@(ball['p'][:2]-root['p'][:2])
        return AlignmentResult(success,reason,start,t,float(np.linalg.norm(error)),math.degrees(yaw_error),rel.tolist(),planar.tolist())

    def hold_still(self, *, seconds=1., max_seconds=15.):
        if not math.isfinite(seconds) or seconds<1. or max_seconds<seconds:raise ValueError('Hold at least one simulated second')
        start,root,ball,yaw=self.snapshot();t=start;quiet=None;rows=[]
        deadline=time.monotonic()+max_seconds*12+30
        while time.monotonic()<deadline and t-start<max_seconds:
            self.node.stop();t,root,ball,yaw=self.snapshot()
            speed=float(np.linalg.norm(root['v'][:2]));angular=abs(float(root['w'][2]));ball_speed=float(np.linalg.norm(ball['v']))
            still=speed<.06 and angular<.15 and ball_speed<.05
            if still:
                if quiet is None:quiet=t
                if t-quiet>=seconds:
                    return dict(succeeded=True,start_sim_sec=quiet,end_sim_sec=t,stationary_seconds=t-quiet,
                                max_root_speed_mps=max(x[1] for x in rows if x[0]>=quiet),
                                max_ball_speed_mps=max(x[3] for x in rows if x[0]>=quiet))
            else:quiet=None
            rows.append([t,speed,angular,ball_speed])
            with self.estimates.cv:self.estimates.cv.wait(.02)
        return dict(succeeded=False,reason='stationary_hold_timeout',start_sim_sec=start,end_sim_sec=t,stationary_seconds=0.)
