"""Active observation and visual keeper timing from public ROS sensor estimates."""
from collections import deque
import json,math,time,threading
import numpy as np
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from rclpy.qos import qos_profile_sensor_data
from rclpy.callback_groups import ReentrantCallbackGroup


def wrap(a):return math.atan2(math.sin(a),math.cos(a))


class LocalizationEpochChanged(RuntimeError):
 def __init__(self,reason,respawn=False):
  super().__init__(reason);self.respawn=respawn


class VisualBehaviour:
 def __init__(self,node,progress=None):
  self.node=node;self.cv=threading.Condition();self.status={};self.scan=None;self.progress=progress;self.history=[]
  self.epoch=None;self.epoch_error=None;self.start_respawns=node.prepare_ball_estimates().respawns
  self.keeper_history = deque(maxlen=66)
  self.group=ReentrantCallbackGroup()
  self.subs=[node.create_subscription(String,'/mission6/perception_status',self.on_status,10,callback_group=self.group),
    node.create_subscription(LaserScan,'/scan',self.on_scan,qos_profile_sensor_data,callback_group=self.group)]
 def on_status(self,m):
  try:d=json.loads(m.data)
  except ValueError:return
  with self.cv:
   epoch=d.get('odom',{}).get('epoch')
   if epoch and self.epoch and epoch!=self.epoch:
    reason=d.get('odom',{}).get('epoch_reason','ODOMETRY_EPOCH_CHANGED')
    self.epoch_error=LocalizationEpochChanged(reason,respawn='RESPAWN' in reason)
   elif epoch and self.epoch is None:self.epoch=epoch
   rows, goal = d.get('keeper'), d.get('goal')
   if rows and goal and not self.epoch_error and 0 <= d['t'] - rows[-1]['t'] < 1.8:
    if not self.keeper_history or rows[-1]['t'] - self.keeper_history[-1][2][-1]['t'] >= .5:
     self.keeper_history.append((d['t'], goal, rows))
   self.status=d;self.cv.notify_all()
 def keeper_observations(self):
  with self.cv:
   return tuple(self.keeper_history)
 def on_scan(self,m):self.scan=m
 def check_epoch(self):
  if self.node.prepare_ball_estimates().respawns!=self.start_respawns:
   raise LocalizationEpochChanged('robot_respawned',respawn=True)
  if self.epoch_error:raise self.epoch_error
 def close(self):
  for subscription in self.subs:self.node.destroy_subscription(subscription)
 def emit(self,stage,**kw):
  row=dict(stage=stage,**kw);self.history.append(row)
  if self.progress:self.progress(row)
 def root(self):
  self.check_epoch()
  e=self.node.prepare_ball_estimates();deadline=time.monotonic()+5.
  with e.cv:
   while e.root is None or e.clock is None or time.monotonic()-e.root['wall']>.8:
    self.node.stop();self.check_epoch()
    if time.monotonic()>deadline:raise RuntimeError('Waiting for sensor-only root pose')
    e.cv.wait(.05)
   r=e.root.copy();t=float(e.clock)
  rotation=Rotation.from_quat(r['q']);yaw=rotation.as_euler('xyz')[2]
  return t,r,yaw
 def wait_root(self,timeout=120):
  end=time.monotonic()+timeout
  while time.monotonic()<end:
   try:
    result=self.root()
    if self.scan is not None and self.status.get('root_ready'):return result
    self.node.stop();self.wait(.05)
   except LocalizationEpochChanged:raise
   except RuntimeError:
    self.node.stop()
    with self.cv:self.cv.wait(.1)
  raise TimeoutError('No LiDAR/IMU/encoder root pose')
 def clearance(self,angle):
  if self.scan is None:return 0.
  s=self.scan;angles=s.angle_min+np.arange(len(s.ranges))*s.angle_increment
  delta=np.arctan2(np.sin(angles-angle),np.cos(angles-angle));ranges=np.asarray(s.ranges)
  selected=ranges[(abs(delta)<.30)&np.isfinite(ranges)&(ranges>.1)]
  return float(np.percentile(selected,10)) if len(selected) else 4.
 def wait(self,seconds=.025):
  with self.cv:self.cv.wait(seconds)
 def entry(self,distance=1.4):
  t,r,yaw=self.wait_root();origin=r['p'][:2].copy();forward=np.array([math.cos(yaw),math.sin(yaw)])
  self.emit('enter_field_using_lidar',distance_m=distance);end=time.monotonic()+90
  while time.monotonic()<end:
   now,r,heading=self.root();travel=(r['p'][:2]-origin)@forward
   if travel>=distance:break
   if self.clearance(0)<.55:raise RuntimeError('Obstacle at field entry')
   self.node.cmd_vel(.15,0.,np.clip(1.5*wrap(yaw-heading),-.25,.25));self.wait()
  self.node.stop();return travel
 def survey(self,timeout_sim=55):
  start,r,yaw=self.wait_root();self.emit('visual_search_ball_and_goal');end=time.monotonic()+300
  while time.monotonic()<end:
   t,r,yaw=self.root();s=self.status
   if s.get('goal') is not None and s.get('ball_observed_at') is not None:break
   if t-start>timeout_sim:raise TimeoutError('Visual search could not recognize ball and goal')
   candidate=s.get('goal_candidate')
   if s.get('goal') is not None and s.get('ball_observed_at') is None:
    self.node.cmd_vel(.14 if t-start>25 and self.clearance(0)>.70 else 0.,0.,.18)
   elif candidate is not None and t-candidate['observed_at']<3.:
    err=wrap(math.atan2(candidate['center'][1]-r['p'][1],candidate['center'][0]-r['p'][0])-yaw)
    self.node.cmd_vel(0.,0.,np.clip(err,-.12,.12)) if abs(err)>.05 else self.node.stop()
   else:self.node.cmd_vel(.14 if t-start>30 and s.get('ball_observed_at') is None and self.clearance(0)>.7 else 0.,0.,.20)
   self.wait()
  else:raise TimeoutError('Visual search wall timeout')
  self.node.stop();self.emit('ball_and_goal_recognized',goal=self.status['goal'],ball=self.status['ball_position'])
  self.ensure_ball(after=-1)
  return self.status['goal']
 def ensure_ball(self,after=-1,maximum_age=1.0,timeout_sim=80):
  """Back out of the near blind zone, then acquire a real post-action image."""
  start,root,yaw=self.wait_root();end=time.monotonic()+600;side=None
  seed=self.status.get('recovery_seed') or {}
  last=self.status.get('ball_position') or seed.get('ball');goal=self.status.get('goal')
  if goal is None and seed.get('goal') is not None:goal=dict(center=seed['goal'])
  # At touching distance, pointing at an old ball coordinate is ill-conditioned:
  # normal turning gait shifts the pelvis across that coordinate. Keep a fixed
  # field-facing heading until translation creates enough viewing distance.
  if last is not None and np.linalg.norm(np.asarray(last)[:2]-root['p'][:2])<.8 and goal:
   direction=np.asarray(goal['center'])-root['p'][:2]
   escape_heading=math.atan2(direction[1],direction[0])
  else:escape_heading=yaw
  self.emit('reacquire_ball_from_camera',after=after)
  while time.monotonic()<end:
   t,r,yaw=self.root();s=self.status;seen=s.get('ball_observed_at')
   if seen is not None and seen>after and t-seen<maximum_age:
    self.node.stop();return s['ball_position']
   if t-start>timeout_sim:
    self.node.stop();raise TimeoutError('No camera reacquisition within movement budget')
   ball=s.get('ball_position') or (s.get('recovery_seed') or {}).get('ball')
   if ball is None:
    self.node.cmd_vel(0.,0.,.18);self.wait();continue
   delta=np.asarray(ball)[:2]-r['p'][:2];distance=float(np.linalg.norm(delta))
   heading=escape_heading if distance<.8 else math.atan2(delta[1],delta[0])
   err=wrap(heading-yaw)
   needed=float(np.clip(s.get('view_range_m',3.2)+.3+.03*(t-start),2.2,4.2))
   if abs(err)>.25:self.node.cmd_vel(0.,0.,np.clip(1.5*err,-.30,.30))
   elif distance<needed:
    if self.clearance(math.pi)>.55:self.node.cmd_vel(-.15,0.,np.clip(1.5*err,-.25,.25))
    else:
     if side is None:side=1. if self.clearance(math.pi/2)>self.clearance(-math.pi/2) else -1.
     if self.clearance(side*math.pi/2)<.55:
      if self.clearance(-side*math.pi/2)>.55:side=-side
      else:self.node.stop();raise RuntimeError('No safe camera reacquisition position')
     self.node.cmd_vel(0.,side*.15,np.clip(1.5*err,-.25,.25))
   else:self.node.cmd_vel(0.,0.,np.clip(1.5*err,-.25,.25))
   self.wait()
  self.node.stop();raise TimeoutError('Camera reacquisition wall timeout')
 def move_to(self,point,tolerance=.10,max_sim=45.):
  start,_,_=self.root();end=time.monotonic()+300
  while time.monotonic()<end:
   t,r,yaw=self.root();delta=np.asarray(point)-r['p'][:2];distance=np.linalg.norm(delta)
   if distance<tolerance:break
   if t-start>max_sim:raise TimeoutError('Sensor waypoint approach timeout')
   error=wrap(math.atan2(delta[1],delta[0])-yaw)
   if abs(error)>.25:self.node.cmd_vel(0.,0.,np.clip(error,-.30,.30))
   else:
    if self.clearance(0)<.5:raise RuntimeError('Obstacle on visual approach waypoint')
    self.node.cmd_vel(.16,0.,np.clip(error,-.25,.25))
   self.wait()
  self.node.stop()
 def prepare_approach(self,goal_xy):
  e=self.node.prepare_ball_estimates();t,r,yaw=self.root()
  with e.cv:ball=e.ball['p'][:2].copy()
  desired=math.atan2(*(ball-np.asarray(goal_xy))[::-1]);current=math.atan2(*(r['p'][:2]-ball)[::-1])
  difference=wrap(desired-current)
  if abs(difference)>.50:
   self.emit('walk_around_ball_to_strike_side')
   self.move_to(ball+.85*np.array([math.cos(current),math.sin(current)]))
   for angle in np.linspace(current,current+difference,max(2,int(abs(difference)/.45)+1))[1:]:
    self.move_to(ball+.85*np.array([math.cos(angle),math.sin(angle)]))
  elif np.linalg.norm(r['p'][:2]-ball)>1.1:
   self.emit('approach_visually_measured_ball')
   self.move_to(ball+.85*np.array([math.cos(desired),math.sin(desired)]))

 def goal_geometry(self):
  g=self.status.get('goal')
  if g is None:raise RuntimeError('A visually recognized goal is required')
  center=np.asarray(g['center']);normal=np.asarray(g['normal'])
  return center-normal*.5,center+normal*1.5
 def registered_goal(self, now, fallback):
  goal=self.status.get('goal')
  if not goal or not 0 <= now-goal.get('registered_at',-1.) < 2.:
   return fallback
  return np.asarray(goal['center'])-.5*np.asarray(goal['normal'])
 def keeper_opening(self,node,max_seconds=25):
  """Fit observed lateral motion; no modulo-clock or hidden keeper phase."""
  if node.params.get('calibrated_keeper_timing'):
   from ..shot_window import wait_for_calibrated_opening
   return wait_for_calibrated_opening(self,node,max_seconds)
  if getattr(node,'params',{}).get('shot_front_m') is not None:
   from ..shot_window import wait_for_opening
   return wait_for_opening(self,node,max_seconds)
  t0,_,_=self.root();self.emit('observe_keeper_and_wait_for_opening');end=time.monotonic()+180
  while time.monotonic()<end:
   t,_,_=self.root();rows=self.status.get('keeper',[])
   if t-t0>max_seconds:raise TimeoutError('No confident visually predicted keeper opening')
   rows=[r for r in rows if t-r['t']<18.]
   if len(rows)>=10 and rows[-1]['t']-rows[0]['t']>6. and t-rows[-1]['t']<.8:
    ts=np.array([r['t'] for r in rows]);g=self.status['goal']
    x=np.array([(np.asarray(r['center'])[:2]-g['center'])@g['axis'] for r in rows]);ts-=ts[0];best=None
    for period in np.linspace(2.,5.,601):
     omega=2*np.pi/period;A=np.c_[np.sin(omega*ts),np.cos(omega*ts),np.ones(len(ts))]
     coeff=np.linalg.lstsq(A,x,rcond=None)[0];err=float(np.sqrt(np.mean((A@coeff-x)**2)))
     if best is None or err<best[0]:best=(err,period,coeff)
    error,period,c=best;offset=t-rows[0]['t'];omega=2*np.pi/period
    # Delay is a motor/flight calibration, not a goalkeeper truth signal.
    delay=8.7;pred=float(np.array([math.sin(omega*(offset+delay)),math.cos(omega*(offset+delay)),1.])@c)
    if error<.12 and abs(pred)>1.35:
     node.stop();return dict(source='RGB-D observed trajectory fit',period_estimate_s=period,rmse_m=error,predicted_lateral_m=pred,observation_stamp=rows[-1]['t'])
   node.stop();self.wait(.05)
  raise TimeoutError('Visual keeper wait wall timeout')
 def execute(self,max_touches=90,enter_field=True):
  self.wait_root()
  if enter_field:self.entry()
  else:
   self.emit('recover_visual_geometry_after_odometry_reset')
   self.ensure_ball(after=self.status.get('odom',{}).get('epoch_start_sim_sec',-1))
  self.survey();goal,staging=self.goal_geometry()
  self.node._sensor_behaviour=self
  return self.node.score_goal(goal_xy=goal,pre_shot_xy=staging,front_m=.24,left_m=-.1,
   heading_bias_deg=-.7678966783,position_tolerance_m=.02,max_touches=max_touches,max_seconds=4500.,
   progress=self.progress,shoot_when=self.keeper_opening)
