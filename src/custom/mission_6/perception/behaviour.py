"""Active observation and visual keeper timing from public ROS sensor estimates."""
from collections import deque
import json,math,time,threading
import numpy as np
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Vector3Stamped
from std_msgs.msg import String
from rclpy.qos import qos_profile_sensor_data
from rclpy.callback_groups import ReentrantCallbackGroup


def wrap(a):return math.atan2(math.sin(a),math.cos(a))


class LocalizationEpochChanged(RuntimeError):
 def __init__(self,reason,respawn=False):
  super().__init__(reason);self.respawn=respawn


class ObservationTimeout(TimeoutError):
 """The current view did not yield fresh sensor geometry."""


class ApproachBlocked(RuntimeError):
 """The lidar clearance prevents continuing on the intended path."""


class VisualBehaviour:
 def __init__(self,node,progress=None):
  self.node=node;self.cv=threading.Condition();self.status={};self.scan=None;self.progress=progress;self.history=[]
  self.epoch=None;self.epoch_error=None;self.start_respawns=node.prepare_ball_estimates().respawns
  self.keeper_history = deque(maxlen=66)
  self.tap_stance = None
  self.group=ReentrantCallbackGroup()
  self.subs=[node.create_subscription(String,'/mission6/perception_status',self.on_status,10,callback_group=self.group),
    node.create_subscription(LaserScan,'/scan',self.on_scan,qos_profile_sensor_data,callback_group=self.group),
    node.create_subscription(Vector3Stamped,'/mission6/tap_stance',self.on_tap_stance,
                             qos_profile_sensor_data,callback_group=self.group)]
 def on_tap_stance(self,m):
  stamp=m.header.stamp
  self.tap_stance=dict(time=stamp.sec+stamp.nanosec*1.e-9,width_m=m.vector.x,
                       stagger_m=m.vector.y,sole_height_difference_m=m.vector.z)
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
    if time.monotonic()>deadline:raise ObservationTimeout('Waiting for sensor-only root pose')
    e.cv.wait(.05)
   r=e.root.copy();t=float(e.clock)
  rotation=Rotation.from_quat(r['q']);yaw=rotation.as_euler('xyz')[2]
  return t,r,yaw
 def wait_root(self,timeout=300):
  end=time.monotonic()+timeout
  while time.monotonic()<end:
   try:
    result=self.root()
    if self.scan is not None and self.status.get('root_ready'):return result
    self.node.stop();self.wait(.05)
   except LocalizationEpochChanged:raise
   except ObservationTimeout:
    self.node.stop()
    with self.cv:self.cv.wait(.1)
  raise ObservationTimeout('No LiDAR/IMU/encoder root pose')
 def clearance(self,angle):
  if self.scan is None:return 0.
  s=self.scan;angles=s.angle_min+np.arange(len(s.ranges))*s.angle_increment
  delta=np.arctan2(np.sin(angles-angle),np.cos(angles-angle));ranges=np.asarray(s.ranges)
  selected=ranges[(abs(delta)<.30)&np.isfinite(ranges)&(ranges>.1)]
  return float(np.percentile(selected,10)) if len(selected) else 4.
 def tap_recovery_clearance(self, now):
  """Save a recently observed rear sector while still standing before a tap."""
  scan = self.scan
  if scan is None:
   return None
  stamp = scan.header.stamp.sec + scan.header.stamp.nanosec * 1.e-9
  if not -.03 <= now - stamp <= .35:
   return None
  values = np.asarray(scan.ranges)
  bearings = scan.angle_min + np.arange(len(values)) * scan.angle_increment
  rear = np.abs(np.arctan2(np.sin(bearings-math.pi), np.cos(bearings-math.pi))) <= .55
  observed = values[rear]
  if len(observed) < 10 or not math.isfinite(scan.range_max) or scan.range_max < 1.:
   return None
  valid = np.isposinf(observed) | (np.isfinite(observed) & (observed >= scan.range_min))
  if not valid.all():
   return None
  shortest = float(np.min(np.minimum(observed, scan.range_max)))
  return dict(time=stamp, rear_clearance_m=shortest) if shortest >= 1. else None

 def wait(self,seconds=.025):
  with self.cv:self.cv.wait(seconds)
 def entry(self,distance=1.4):
  t,r,yaw=self.wait_root();origin=r['p'][:2].copy();forward=np.array([math.cos(yaw),math.sin(yaw)])
  self.emit('enter_field_using_lidar',distance_m=distance);end=time.monotonic()+90
  while time.monotonic()<end:
   now,r,heading=self.root();travel=(r['p'][:2]-origin)@forward
   if travel>=distance:break
   if self.clearance(0)<.55:
    if not self.node.params.get('stage_recovery'):
     raise ApproachBlocked('Obstacle at field entry')
    self.emit('survey_from_clear_entry_position', distance_m=float(travel))
    break
   self.node.cmd_vel(.15,0.,np.clip(1.5*wrap(yaw-heading),-.25,.25));self.wait()
  self.node.stop();return travel
 def survey(self,timeout_sim=137.5,*,after_goal=None):
  try:
   return self._survey(timeout_sim, turn_direction=1., after_goal=after_goal)
  except (ObservationTimeout, ApproachBlocked):
   self.node.stop()
   if not self.node.params.get('stage_recovery'):
    raise
  self.emit('retry_survey_from_wider_view')
  try:
   self._widen_view()
  except (ObservationTimeout, ApproachBlocked):
   self.node.stop()
   self.emit('retry_survey_from_current_position')
  try:
   return self._survey(timeout_sim, turn_direction=-1., after_goal=after_goal)
  except ObservationTimeout:
   self.node.stop()
   goal = self.status.get('goal')
   if not goal or (after_goal is not None and goal['observed_at'] <= after_goal):
    raise
   self.emit('search_ball_from_confirmed_goal')
   self.ensure_ball(timeout_sim=min(35., timeout_sim))
   return self.status['goal']

 def _widen_view(self):
  start, root, yaw = self.wait_root()
  pose = self.status.get('ball_position')
  if pose is not None:
   delta = np.asarray(pose[:2]) - root['p'][:2]
   if np.linalg.norm(delta) > .5:
    yaw = math.atan2(delta[1], delta[0])
  axis = np.array([math.cos(yaw), math.sin(yaw)])
  deadline = time.monotonic() + 90.
  try:
   while time.monotonic() < deadline:
    now, current, heading = self.root()
    if now-start >= 20. or -(current['p'][:2]-root['p'][:2]) @ axis >= 1.65:
     break
    error = wrap(yaw-heading)
    if abs(error) > .16:
     self.node.cmd_vel(0., 0., np.clip(1.5*error, -.30, .30))
    elif self.clearance(math.pi) > .65:
     self.node.cmd_vel(-.16, 0., np.clip(1.5*error, -.25, .25))
    else:
     break
    self.wait()
  finally:
   self.node.stop()

 def revisit_goal_after_epoch(self):
  """Use the previous goal only to choose viewpoints after odometry resets."""
  start,root,_=self.wait_root()
  seed=self.status.get('recovery_seed') or {}
  if seed.get('epoch')!=self.epoch or seed.get('goal') is None or seed.get('goal_normal') is None:
   return False
  goal=np.asarray(seed['goal'])
  normal=np.asarray(seed['goal_normal'])
  magnitude=np.linalg.norm(normal)
  if not np.isfinite(goal).all() or not .9<=magnitude<=1.1:
   return False
  normal=normal/magnitude
  origin=root['p'][:2].copy()
  width=seed.get('goal_width') or 5.
  width=float(np.clip(width,4.55,5.45))
  axis=np.array([-normal[1],normal[0]])
  posts=(goal-.5*width*axis,goal+.5*width*axis)
  # Keep the crossbar and both posts inside the 55-degree camera view.
  field_gap=float((origin-goal)@normal)
  retreat=float(np.clip(width/(2.*math.tan(math.radians(24.)))+.70-field_gap,0.,2.95))
  epoch_start=self.status.get('odom',{}).get('epoch_start_sim_sec',start)
  deadline=time.monotonic()+350.
  view_index=0
  still_since=None
  last_fresh_scan=start
  backing=retreat>.08
  viewpoints=(0.,-.16,.16,-.31,.31,-.46,.46)
  self.emit('recover_goal_from_new_viewpoint',search_goal_xy=goal.tolist())
  try:
   while time.monotonic()<deadline:
    now,current,yaw=self.root()
    if now-start>55. or view_index>=len(viewpoints):
     return False
    observation=self.status.get('goal')
    if observation is not None and observation['observed_at']>=epoch_start:
     return True
    pos=current['p'][:2]
    travelled=float((pos-origin)@normal)
    if backing:
     c,s=math.cos(yaw),math.sin(yaw)
     local=np.array([[c,s],[-s,c]])@normal
     direction=math.atan2(local[1],local[0])
     scan=self.scan
     fresh=(scan is not None
            and -.02<=now-(scan.header.stamp.sec+scan.header.stamp.nanosec*1e-9)<=.45)
     if fresh:
      last_fresh_scan=now
     if travelled<retreat and now-start<24.:
      if fresh and self.clearance(direction)>.65:
       self.node.cmd_vel(*(.15*local),0.)
       self.wait(.05)
       continue
      if not fresh and now-last_fresh_scan<.65:
       self.node.stop()
       self.wait(.05)
       continue
     self.node.stop()
     backing=False
     self.emit('goal_search_retreat_finished', travelled_m=travelled, target_m=retreat)
    bearings=[math.atan2(post[1]-pos[1],post[0]-pos[0]) for post in posts]
    target=bearings[0]+.5*wrap(bearings[1]-bearings[0])
    error=wrap(target+viewpoints[view_index]-yaw)
    if abs(error)>.07:
     still_since=None
     self.node.cmd_vel(0.,0.,math.copysign(min(.30,max(.12,1.5*abs(error))),error))
    else:
     self.node.stop()
     if still_since is None:still_since=now
     if now-still_since>=1.7:
      view_index+=1
      still_since=None
    self.wait(.05)
  finally:
   self.node.stop()
  return False

 def _survey(self,timeout_sim,*,turn_direction,after_goal):
  start,r,yaw=self.wait_root();self.emit('visual_search_ball_and_goal');end=time.monotonic()+750
  first_heading = yaw
  viewpoints = (0., -.28, .28, -.55, .55)
  while time.monotonic()<end:
   t,r,yaw=self.root();s=self.status
   goal=s.get('goal')
   goal_ready=goal is not None and (after_goal is None or goal['observed_at'] > after_goal)
   if goal_ready and s.get('ball_observed_at') is not None:break
   if t-start>timeout_sim:raise ObservationTimeout('Visual search could not recognize ball and goal')
   candidate=s.get('goal_candidate')
   viewpoint = int((t-start)/4.)
   if turn_direction < 0. and not goal_ready and candidate is None and viewpoint < len(viewpoints):
    error = wrap(first_heading + viewpoints[viewpoint] - yaw)
    if abs(error) <= .07:
     self.node.stop()
    else:
     turn = math.copysign(np.clip(1.5*abs(error), .12, .25), error)
     self.node.cmd_vel(0., 0., turn)
    self.wait();continue
   if goal_ready and s.get('ball_observed_at') is None:
    self.node.cmd_vel(.14 if t-start>25 and self.clearance(0)>.70 else 0.,0.,turn_direction*.18)
   elif candidate is not None and t-candidate['observed_at']<3.:
    err=wrap(math.atan2(candidate['center'][1]-r['p'][1],candidate['center'][0]-r['p'][0])-yaw)
    self.node.cmd_vel(0.,0.,np.clip(err,-.12,.12)) if abs(err)>.05 else self.node.stop()
   else:self.node.cmd_vel(.14 if t-start>30 and s.get('ball_observed_at') is None and self.clearance(0)>.7 else 0.,0.,turn_direction*.20)
   self.wait()
  else:raise ObservationTimeout('Visual search wall timeout')
  self.node.stop();self.emit('ball_and_goal_recognized',goal=self.status['goal'],ball=self.status['ball_position'])
  self.ensure_ball(after=-1)
  return self.status['goal']
 def fresh_post_tap_observation(self, now, after):
  """Return the timestamp of a current RGB-D ball observation after a tap."""
  self.check_epoch()
  status = self.status
  epoch = status.get('odom', {}).get('epoch')
  observed_at = status.get('ball_observed_at')
  if (epoch and epoch == self.epoch and status.get('root_ready')
      and status.get('needs_reacquire') is False and status.get('ball_position') is not None
      and observed_at is not None and observed_at > after and -.03 <= now-observed_at < 1.):
   return observed_at
  return None

 def ensure_ball(self,after=-1,maximum_age=1.0,timeout_sim=200,*,retreat_m=None,face_retreat_ball=False):
  """Back out of the near blind zone, then acquire a real post-action image."""
  start,root,yaw=self.wait_root();end=time.monotonic()+1500;side=None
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
  recovery = self.node.params.get('stage_recovery', False)
  if retreat_m is None:
   blind = last is not None and np.linalg.norm(np.asarray(last)[:2]-root['p'][:2]) < 1.
   retreat_m = .85 if recovery and blind else 0.
  retreat_heading = yaw
  if face_retreat_ball and last is not None:
   delta = np.asarray(last)[:2]-root['p'][:2]
   if np.linalg.norm(delta) > .4:
    retreat_heading = math.atan2(delta[1], delta[0])
  search_heading = None
  search_start = None
  retreat_direction = np.array([math.cos(retreat_heading), math.sin(retreat_heading)])
  self.emit('reacquire_ball_from_camera',after=after)
  while time.monotonic()<end:
   t,r,yaw=self.root();s=self.status;seen=s.get('ball_observed_at')
   if seen is not None and seen>after and t-seen<maximum_age:
    self.node.stop();return s['ball_position']
   if t-start>timeout_sim:
    self.node.stop();raise ObservationTimeout('No camera reacquisition within movement budget')
   if retreat_m:
    # Move out of the near blind zone without turning toward a stale estimate.
    travel = -(r['p'][:2] - root['p'][:2]) @ retreat_direction
    if travel < retreat_m:
     error = wrap(retreat_heading-yaw)
     if abs(error) > .18:
      self.node.cmd_vel(0., 0., np.clip(1.5*error, -.30, .30));self.wait();continue
     if self.clearance(math.pi) > .55:
      correction = np.clip(1.5*error, -.25, .25)
      self.node.cmd_vel(-.15, 0., correction);self.wait();continue
    retreat_m = 0.
   ball=s.get('ball_position') or (s.get('recovery_seed') or {}).get('ball')
   if ball is None:
    self.node.cmd_vel(0.,0.,.18);self.wait();continue
   delta=np.asarray(ball)[:2]-r['p'][:2];distance=float(np.linalg.norm(delta))
   heading=escape_heading if distance<.8 else math.atan2(delta[1],delta[0])
   if recovery and t-start>=min(20., .60*timeout_sim):
    # Sweep both sides of the last estimated bearing instead of looking
    # indefinitely at the same odometry position.
    if search_start is None:
     search_start, search_heading = t, heading
     self.emit('sweep_camera_around_last_ball_bearing', sim_time=t)
    elapsed = t-search_start
    bearing = search_heading + (.52 if int(elapsed/4.) % 2 == 0 else -.52)
    if int(elapsed/8.) % 2:
     bearing = search_heading + (.95 if int(elapsed/4.) % 2 == 0 else -.95)
    if elapsed % 8. < 6.:
     self.node.cmd_vel(0., 0., np.clip(1.5*wrap(bearing-yaw), -.30, .30))
     self.wait();continue
   err=wrap(heading-yaw)
   needed=float(np.clip(s.get('view_range_m',3.2)+.3+.03*(t-start),2.2,4.2))
   if abs(err)>.25:self.node.cmd_vel(0.,0.,np.clip(1.5*err,-.30,.30))
   elif distance<needed:
    if self.clearance(math.pi)>.55:self.node.cmd_vel(-.15,0.,np.clip(1.5*err,-.25,.25))
    else:
     if side is None:side=1. if self.clearance(math.pi/2)>self.clearance(-math.pi/2) else -1.
     if self.clearance(side*math.pi/2)<.55:
      if self.clearance(-side*math.pi/2)>.55:side=-side
      else:self.node.stop();raise ApproachBlocked('No safe camera reacquisition position')
     self.node.cmd_vel(0.,side*.15,np.clip(1.5*err,-.25,.25))
   else:self.node.cmd_vel(0.,0.,np.clip(1.5*err,-.25,.25))
   self.wait()
  self.node.stop();raise ObservationTimeout('Camera reacquisition wall timeout')
 def move_to(self,point,tolerance=.10,max_sim=112.5):
  start,_,_=self.root();end=time.monotonic()+750
  try:
   while time.monotonic()<end:
    t,r,yaw=self.root();delta=np.asarray(point)-r['p'][:2];distance=np.linalg.norm(delta)
    if distance<tolerance:return
    if t-start>max_sim:raise ObservationTimeout('Sensor waypoint approach timeout')
    error=wrap(math.atan2(delta[1],delta[0])-yaw)
    if abs(error)>.25:self.node.cmd_vel(0.,0.,np.clip(error,-.30,.30))
    else:
     if self.clearance(0)<.5:raise ApproachBlocked('Obstacle on visual approach waypoint')
     self.node.cmd_vel(.16,0.,np.clip(error,-.25,.25))
    self.wait()
   raise ObservationTimeout('Sensor waypoint approach wall timeout')
  finally:
   self.node.stop()
 def prepare_approach(self,goal_xy):
  e=self.node.prepare_ball_estimates().wait_ready(timeout=5.)
  t,r,yaw=self.root()
  with e.cv:
   self.check_epoch()
   if e.ball is None:raise ObservationTimeout('Ball estimate lost before approach')
   ball=e.ball['p'][:2].copy()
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
  if g is None:raise ObservationTimeout('A visually recognized goal is required')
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
 def wait_initial_pose(self):
  try:
   return self.wait_root()
  except ObservationTimeout:
   if not self.node.params.get('stage_recovery'):
    raise
   self.emit('retry_initial_pose_observation')
   return self.wait_root(timeout=35)

 def execute(self,max_touches=90,enter_field=True,*,entry_distance=1.4):
  self.wait_initial_pose()
  if enter_field:
   try:
    self.entry(distance=entry_distance)
   except ObservationTimeout:
    if not self.node.params.get('stage_recovery'):
     raise
    self.node.stop()
    self.emit('survey_after_interrupted_entry')
  else:
   self.emit('recover_visual_geometry_after_odometry_reset')
   if self.node.params.get('use_epoch_goal_hint'):
    try:
     if self.revisit_goal_after_epoch() and self.status.get('ball_observed_at') is None:
      self.ensure_ball(after=self.status.get('odom',{}).get('epoch_start_sim_sec',-1),
                       timeout_sim=32.)
    except (ObservationTimeout, ApproachBlocked):
     self.node.stop()
     self.emit('resume_general_search_after_epoch_hint')
   elif not self.node.params.get('stage_recovery'):
    self.ensure_ball(after=self.status.get('odom',{}).get('epoch_start_sim_sec',-1))
  self.survey();goal,staging=self.goal_geometry()
  self.node._sensor_behaviour=self
  return self.node.score_goal(goal_xy=goal,pre_shot_xy=staging,front_m=.24,left_m=-.1,
   heading_bias_deg=-.7678966783,position_tolerance_m=.02,max_touches=max_touches,max_seconds=11250.,
   progress=self.progress,shoot_when=self.keeper_opening)
