#!/usr/bin/env python3
"""RGB-D + encoder/IMU kinematics + LiDAR odometry, no ground-truth inputs."""
from collections import deque
import argparse,json,math,os,threading,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import qos_profile_sensor_data
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import Buffer,TransformListener
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Vector3Stamped
from sensor_msgs.msg import Image,CameraInfo,Imu,LaserScan
from std_msgs.msg import String
from custom.mission_6.kick_policy import ImuAttitude
from .tap_tracking import TapTracking
from .strike_tracking import StrikeTracking
from .strike_scan import make_anchor, estimate
from .goal_tracking import GoalTrack
from .keeper_scan import keeper_from_scan
from .ball_association import BallAssociation
from haic_navigation.geometry import scan_points
from tf2_ros import TransformException
from .geometry import spheres,goal_posts,keeper,fit_floor


def stamp(s):return s.sec+s.nanosec*1e-9

def transform(t):
 p=t.transform.translation;q=t.transform.rotation
 return Rotation.from_quat([q.x,q.y,q.z,q.w]),np.array([p.x,p.y,p.z])


class SoccerPerception(Node):
 def __init__(self,output):
  super().__init__('mission6_sensor_perception',parameter_overrides=[Parameter('use_sim_time',value=True)])
  self.output=output;output.mkdir(parents=True,exist_ok=True)
  self.lock=threading.RLock();self.processing=threading.Lock();self.group=ReentrantCallbackGroup()
  self.buffer=Buffer(cache_time=Duration(seconds=20));self.listener=TransformListener(self.buffer,self)
  self.rgb=self.depth=self.info=self.odom=None;self.rgbs=deque(maxlen=10);self.depths=deque(maxlen=10);self.attitude=None;self.imu_stamp=None;self.gyro=np.zeros(3)
  self.root=None;self.history=deque(maxlen=2000);self.last_frame=-1.;self.last_goal=None;self.goal_hits=0;self.goal_candidate=None;self.view_range=3.2
  self.ball=None;self.ball_last=None;self.ball_observed=None;self.ball_velocity=np.zeros(3)
  self.ball_association=BallAssociation()
  self.goal=None;self.keeper_history=deque(maxlen=120);self.needs_reacquire=True;self.last_motion=-1.
  self.lidar_keeper_history=deque(maxlen=100);self.last_keeper_scan=-1.
  self.tap_stance=None;self.last_stance_pub=-1.
  self.tracking=TapTracking(output)
  self.strike_tracking=StrikeTracking()
  self.strike_scan_anchor=None;self.strike_scan_result=None;self.strike_scan_log=None
  self.goal_track=None
  self.create_timer(.45,self.update_goal_track,callback_group=self.group)
  self.create_timer(.24,self.update_strike_scan,callback_group=self.group)
  self.create_timer(.20,self.update_lidar_keeper,callback_group=self.group)
  self.odom_status={};self.recovery_seed=None;self.velocity=np.zeros(3);self.counts=dict(images=0,ball_observations=0,goal_observations=0,tf_failures=0)
  self.last_error='WAIT_SENSORS';self.last_save=-1.;self.frame_index=0
  self.root_pub=self.create_publisher(Odometry,'/mission6/root_state',10);self.ball_pub=self.create_publisher(Odometry,'/mission6/ball_state',10)
  self.strike_pub=self.create_publisher(Odometry,'/mission6/strike_ball_state',10)
  self.status_pub=self.create_publisher(String,'/mission6/perception_status',10)
  self.stance_pub=self.create_publisher(Vector3Stamped,'/mission6/tap_stance',qos_profile_sensor_data)
  for kind,topic,cb in [(Image,'/camera/color/image_raw',self.on_rgb),(Image,'/camera/depth/image_raw',self.on_depth),
     (CameraInfo,'/camera/camera_info',self.on_info),(Imu,'/imu',self.on_imu),(Odometry,'/odom',self.on_odom)]:
   self.create_subscription(kind,topic,cb,qos_profile_sensor_data,callback_group=self.group)
  self.create_subscription(LaserScan,'/scan',self.on_scan,qos_profile_sensor_data,callback_group=self.group)
  self.create_subscription(String,'/haic/odometry_status',self.on_odom_status,10,callback_group=self.group)
  self.create_subscription(String,'/haic/kick_status',self.on_motion,10,callback_group=self.group)
  self.create_timer(.02,self.publish_root,callback_group=self.group)
  self.create_timer(.18,self.process,callback_group=self.group)
  self.create_timer(.5,self.publish_status,callback_group=self.group)
 def on_rgb(self,m):
  a=np.frombuffer(m.data,dtype=np.uint8).reshape(m.height,m.step)[:,:m.width*3].reshape(m.height,m.width,3)
  if m.encoding=='bgr8':a=a[:,:,::-1]
  with self.lock:
   self.rgb=(stamp(m.header.stamp),a.copy(),m.header);self.rgbs.append(self.rgb)
 def on_depth(self,m):
  dtype=np.dtype('>f4' if m.is_bigendian else '<f4') if m.encoding=='32FC1' else np.dtype('>u2' if m.is_bigendian else '<u2')
  a=np.frombuffer(m.data,dtype=dtype).reshape(m.height,m.step//dtype.itemsize)[:,:m.width].astype(float)
  if m.encoding!='32FC1':a*=.001
  with self.lock:
   self.depth=(stamp(m.header.stamp),a,m.header);self.depths.append(self.depth)
 def on_info(self,m):
  with self.lock:self.info=(m.k[0],m.k[4],m.k[2],m.k[5])
 def on_scan(self,m):
  with self.lock:self.tracking.scans.append(m)
 def on_odom_status(self,m):
  try:
   d=json.loads(m.data)
   with self.lock:self.accept_status(self.tracking.update(d))
  except (ValueError,KeyError):pass
 @staticmethod
 def search_seed(previous, current, root, ball, goal, carried):
  """Transfer local search directions only through nearby odometry epochs."""
  epoch=current.get('epoch')
  reason=current.get('epoch_reason','')
  stamp=current.get('epoch_start_sim_sec',-math.inf)
  if (not epoch or 'RESPAWN' in reason or 'CLOCK' in reason
      or previous.get('epoch','').rsplit(':',1)[0]!=epoch.rsplit(':',1)[0]):
   return None
  near_origin=root is None or np.linalg.norm(root[1][:2])<.25
  same_tracking_gap=(reason=='TRACKING_GAP_NEW_ODOM_EPOCH' and (
      root is None or (np.linalg.norm(root[1][:2])<.55
                       and abs(root[2].as_euler('xyz')[2])<.30)))
  # A stopped robot can publish several short-lived odometry origins while
  # the scan geometry recovers. Keep only the original search direction.
  carry_limit=12. if same_tracking_gap else 6.
  valid_carry=(carried and carried.get('epoch')==previous.get('epoch')
               and 0.<=stamp-carried.get('created_at',-math.inf)<=carry_limit
               and (near_origin or same_tracking_gap))
  if valid_carry and (root is None or goal is None and carried.get('goal') is not None):
   return dict(carried,epoch=epoch)
  if root is not None and (ball is not None or goal is not None):
   _,position,rotation=root
   basis=Rotation.from_euler('z',-rotation.as_euler('xyz')[2])
   def local(point):
    return basis.apply(np.r_[np.asarray(point)[:2]-position[:2],0.])[:2].tolist()
   return dict(epoch=epoch,created_at=stamp,source='previous camera geometry for search only',
               ball=local(ball) if ball is not None else None,
               goal=local(goal['center']) if goal is not None else None,
               goal_width=goal.get('width') if goal is not None else None,
               goal_normal=basis.apply(np.r_[goal['normal'],0.])[:2].tolist() if goal is not None else None)
  return dict(carried,epoch=epoch) if valid_carry else None

 def accept_status(self,d):
  if self.odom_status.get('epoch') and d.get('epoch')!=self.odom_status['epoch']:
   with self.lock:
    self.recovery_seed=self.search_seed(self.odom_status,d,self.root,self.ball,self.goal,self.recovery_seed)
    self.ball=self.ball_last=self.ball_observed=self.goal=self.goal_candidate=None;self.goal_hits=0;self.last_goal=None
    self.keeper_history.clear();self.lidar_keeper_history.clear();self.last_keeper_scan=-1.
    self.goal_track=None;self.ball_association.reset();self.reset_strike_tracking()
    self.root=None;self.odom=None;self.history.clear();self.rgbs.clear();self.depths.clear();self.needs_reacquire=True
  self.odom_status=d
 def on_imu(self,m):
  t=stamp(m.header.stamp);g=m.angular_velocity;a=m.linear_acceleration;g=np.array([g.x,g.y,g.z]);a=np.array([a.x,a.y,a.z])
  with self.lock:
   if self.attitude is None:
    if abs(np.linalg.norm(a)-9.81)<.8 and np.linalg.norm(g)<.3:self.attitude=ImuAttitude(a)
   elif self.imu_stamp is not None and 0<t-self.imu_stamp<=.05:self.attitude.update(g,a,t-self.imu_stamp)
   self.imu_stamp=t;self.gyro=g
 def on_odom(self,m):
  with self.lock:
   self.odom=m
   self.tracking.accepted.append(stamp(m.header.stamp))
 def on_motion(self,m):
  try:
   d=json.loads(m.data)
   if d.get('state')=='RUNNING':
    # A glimpse during the backswing is not a post-contact measurement.
    with self.lock:
     self.needs_reacquire=True
     self.last_motion=float(d['start_sim_sec'])+float(d.get('duration_sec',0.))
     if hasattr(self, 'ball_association'):self.ball_association.reset()
     if hasattr(self, 'strike_tracking'):
      self.reset_strike_tracking()
     if d.get('motion')=='tap' and self.tracking.pause(self.buffer,float(d['start_sim_sec']),float(d['duration_sec'])):
      self.odom_status=self.tracking.status()
      self.history.clear();self.ball_last=None;self.ball_velocity[:]=0.
      self.last_error='TAP_TRACKING_PAUSED'
  except (ValueError,KeyError):pass
 def reset_strike_tracking(self):
  self.strike_tracking.reset()
  self.strike_scan_anchor=None;self.strike_scan_result=None;self.strike_scan_log=None
 def observed_scan(self,start,end):
  for t,scan in self.tracking.candidates(start,end):
   try:
    pose=self.tracking.offset @ self.tracking.scan_pose(self.buffer,scan)
    return t,scan_points(scan,680),pose
   except (TransformException,ValueError):
    continue
  return None
 def update_goal_track(self):
  with self.lock:
   goal=self.goal
   if goal is None or self.tracking.anchor is not None or not self.odom_status.get('ready'):
    return
   current=self.goal_track
   image_time=goal['observed_at']
   if current is None or image_time != current.observed_goal['observed_at']:
    sample=self.observed_scan(image_time-.12,image_time+.04)
    if sample is not None:
     scan_time,points,pose=sample
     self.goal_track=GoalTrack.observe(points,pose,scan_time,goal)
    return
   now=self.get_clock().now().nanoseconds*1e-9
   sample=self.observed_scan(now-.44,now)
   if sample is None or sample[0] <= current.stamp:
    return
  scan_time,points,pose=sample
  updated,registered=current.update(points,pose,scan_time)
  if updated is not None:
   with self.lock:
    if self.goal_track is current and self.goal is goal:
     self.goal_track=updated
     self.goal=registered
 def update_lidar_keeper(self):
  with self.lock:
   goal = self.goal
   now = self.get_clock().now().nanoseconds * 1e-9
   if (goal is None or self.tracking.anchor is not None or not self.odom_status.get('ready')
       or not 0 <= now - goal.get('registered_at', goal['observed_at']) < 1.5):
    return
   scan = self.observed_scan(now-.38, now)
   if scan is None or scan[0] <= self.last_keeper_scan:
    return
   stamp, points, pose = scan
   self.last_keeper_scan = stamp
   observation = keeper_from_scan(points, pose, goal)
   if observation is not None:
    self.lidar_keeper_history.append(dict(t=stamp, **observation))
 def update_strike_scan(self):
  with self.lock:
   anchor=self.strike_scan_anchor
   now=self.get_clock().now().nanoseconds*1e-9
   if anchor is None or self.needs_reacquire or not .55<now-anchor.time<34.:
    return
   scan=self.observed_scan(now-.38,now)
   if scan is None or (self.strike_scan_result and scan[0]<=self.strike_scan_result[0]):
    return
  t,points,pose=scan
  point,details=estimate(anchor,points,pose)
  with self.lock:
   if self.strike_scan_anchor is not anchor or (
       self.strike_scan_result is not None and t <= self.strike_scan_result[0]):
    return
   self.strike_scan_log=dict(t=t,observed_at=anchor.time,result=details)
   if point is not None:
    self.strike_scan_result=(t,point)
 def publish_root(self):
  with self.lock:
   if self.tracking.anchor is not None:
    self.tracking.resume(self.buffer,self.get_clock().now().nanoseconds*1e-9,self.gyro)
    if self.tracking.anchor is not None:return
    self.accept_status(self.tracking.status())
    self.velocity[:]=0.
   revision=self.tracking.revision;offset=self.tracking.offset
   odom=self.odom;att=self.attitude;g=self.gyro.copy();root_epoch=self.odom_status.get('epoch')
   if odom is None or att is None:return
   now=self.get_clock().now();t=now.nanoseconds*1e-9;age=t-stamp(odom.header.stamp)
   if age<-.1 or age>.45 or stamp(odom.header.stamp)<self.odom_status.get('epoch_start_sim_sec',0)-.01 or not self.odom_status.get('ready',False):self.last_error='WAIT_FRESH_LIDAR_ODOMETRY';return
   roll,pitch,_=att.rotation.as_euler('xyz');q=odom.pose.pose.orientation;yaw=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_euler('xyz')[2]
   yaw+=math.atan2(offset[1,0],offset[0,0])
   rotation=Rotation.from_euler('xyz',[roll,pitch,yaw])
  try:
   minima=[];ankles=[];foot_times=[];soles=[]
   for side in ['left','right']:
    tf=self.buffer.lookup_transform('pelvis',side+'_ankle_roll_link',Time())
    r,p=transform(tf)
    ankles.append(p);foot_times.append(stamp(tf.header.stamp))
    soles.append(rotation.apply(p+r.apply([.035,0.,-.035])))
    local=np.array([[-.05,.025,-.03],[-.05,-.025,-.03],[.12,.03,-.03],[.12,-.03,-.03]])
    minima.append(float(np.min(rotation.apply(r.apply(local)+p)[:,2]-.005)))
   height=-float(min(minima))
   if not .35<height<1.1:raise ValueError('invalid_kinematic_height')
  except Exception as error:self.last_error='WAIT_FOOT_TF:'+str(error)[:100];return
  p=odom.pose.pose.position;v=odom.twist.twist.linear
  velocity=Rotation.from_euler('z',yaw).apply([v.x,v.y,0.]);self.velocity=.25*velocity+.75*self.velocity
  position=offset@np.array([p.x,p.y,1.]);position[2]=height;stampmsg=now.to_msg()
  m=Odometry();m.header.stamp=stampmsg;m.header.frame_id='mission6_local';m.child_frame_id='pelvis'
  m.pose.pose.position.x,m.pose.pose.position.y,m.pose.pose.position.z=map(float,position)
  x,y,z,w=rotation.as_quat();m.pose.pose.orientation.x=x;m.pose.pose.orientation.y=y;m.pose.pose.orientation.z=z;m.pose.pose.orientation.w=w
  body=rotation.inv().apply(self.velocity);m.twist.twist.linear.x,m.twist.twist.linear.y,m.twist.twist.linear.z=map(float,body)
  m.twist.twist.angular.x,m.twist.twist.angular.y,m.twist.twist.angular.z=map(float,g)
  with self.lock:
   if revision!=self.tracking.revision or root_epoch!=self.odom_status.get('epoch'):return
   self.root_pub.publish(m)
   # Express ankle separation laterally in the horizontal heading frame.
   span=Rotation.from_euler('xyz',[roll,pitch,0.]).apply(ankles[0]-ankles[1])
   self.tap_stance=dict(time=min(foot_times),width_m=float(span[1]),stagger_m=float(span[0]),
                        sole_height_difference_m=abs(minima[0]-minima[1]))
   if (t<self.last_stance_pub or t-self.last_stance_pub>=.049) and all(-.01<=t-foot_time<=.13 for foot_time in foot_times):
    stance=Vector3Stamped()
    stance.header.stamp=Time(nanoseconds=round(self.tap_stance['time']*1.e9)).to_msg()
    stance.header.frame_id='pelvis'
    stance.vector.x=self.tap_stance['width_m']
    stance.vector.y=self.tap_stance['stagger_m']
    stance.vector.z=self.tap_stance['sole_height_difference_m']
    self.stance_pub.publish(stance)
    self.last_stance_pub=t
   self.root=(t,position,rotation);self.history.append(self.root)
   if all(0 <= t-foot_time <= .13 for foot_time in foot_times):
    self.strike_tracking.update(min(foot_times),np.asarray(soles),position[:2])
   if self.ball is not None:
    b=Odometry();b.header=m.header;b.child_frame_id=m.header.frame_id;b.pose.pose.orientation.w=1.
    b.pose.pose.position.x,b.pose.pose.position.y,b.pose.pose.position.z=map(float,self.ball)
    predicted_velocity=self.ball_velocity*np.exp(-max(0.,t-self.ball_observed-.2)/.5) if not self.needs_reacquire else self.ball_velocity
    b.twist.twist.linear.x,b.twist.twist.linear.y,b.twist.twist.linear.z=map(float,predicted_velocity)
    # Predicted positions are explicitly marked through covariance/status.
    ageball=max(0,t-self.ball_observed);sigma=.008+ageball*(.10 if self.needs_reacquire else .001)
    for i in [0,7,14]:b.pose.covariance[i]=sigma*sigma
    self.ball_pub.publish(b)
    if not self.needs_reacquire:
     strike=self.strike_tracking.estimate(t,position[:2])
     result=self.strike_scan_result
     if result is not None and 0<=t-result[0]<.50:
      strike=np.r_[result[1],self.ball[2]]
     if strike is not None:
      b.pose.pose.position.x,b.pose.pose.position.y,b.pose.pose.position.z=map(float,strike)
      self.strike_pub.publish(b)
 def process(self):
  if not self.processing.acquire(False):return
  try:
   with self.lock:
    if self.tracking.anchor is not None or any(x is None for x in [self.rgb,self.depth,self.info,self.root]):return
    revision=self.tracking.revision
    now=self.get_clock().now().nanoseconds*1e-9;frame_epoch=self.odom_status.get('epoch')
    pairs=[(a,b) for a in self.rgbs for b in self.depths if abs(a[0]-b[0])<.001 and self.last_frame<a[0]<=now-.06]
    if not pairs:return
    pair=max(pairs,key=lambda p:p[0][0]);ts,rgb,header=pair[0];td,depth,_=pair[1];k=self.info
    root=min(self.history,key=lambda p:abs(p[0]-ts))
    if abs(root[0]-ts)>.08:self.last_error='WAIT_IMAGE_TIME_POSE';return
   extrinsic,pos=transform(self.buffer.lookup_transform('pelvis',header.frame_id,Time.from_msg(header.stamp)))
   camera_rotation=(root[2]*extrinsic).as_matrix();camera_position=root[1]+root[2].apply(pos)
   self.last_frame=ts
   up=camera_rotation.T@np.array([0.,0.,1.])
   floor=fit_floor(depth,k,up,camera_position[2])
   if floor is None:self.last_error='WAIT_OBSERVED_FLOOR';return
   # Align the depth-observed floor with the local vertical. This corrects
   # geometric projection using sensor evidence, not simulator transforms.
   normal,offset=floor
   correction=Rotation.align_vectors(np.array([[0.,0.,1.]]),np.array([camera_rotation@normal]))[0]
   camera_rotation=correction.as_matrix()@camera_rotation;camera_position[2]=offset
   bottom_ray=np.array([0.,(depth.shape[0]-25-k[3])/k[1],1.])
   self.view_range=float(np.clip(offset/max(.15,-normal@bottom_ray)+.15,1.3,3.5))
   balls=spheres(rgb,depth,k,normal,offset,floor_model=floor);goals,mask=goal_posts(rgb,depth,k,camera_rotation,camera_position)
   with self.lock:
    if revision!=self.tracking.revision or frame_epoch!=self.odom_status.get('epoch') or ts<self.odom_status.get('epoch_start_sim_sec',0):return
    self.counts['images']+=1
    if balls:
     point=camera_rotation@np.array(balls[0]['center'])+camera_position
     if self.ball_association.accept(point,ts,self.ball,self.ball_observed,self.needs_reacquire,balls[0]):
      if self.ball_last is not None and 0<ts-self.ball_last[0]<.5:
       v=(point-self.ball_last[1])/(ts-self.ball_last[0]);self.ball_velocity=.35*v+.65*self.ball_velocity
      else:self.ball_velocity[:]=0.
      self.ball_last=(ts,point);self.ball=point;self.ball_observed=ts;self.needs_reacquire=ts<=self.last_motion
      if not self.needs_reacquire:
       self.strike_tracking.observe(ts,point)
       if self.goal:
        scout=self.observed_scan(ts-.12,ts+.04)
        if scout is not None:
         _,points,pose=scout
         anchor=make_anchor(ts,points,pose,point,self.goal)
         if anchor is not None:
          self.strike_scan_anchor=anchor;self.strike_scan_result=None
      self.counts['ball_observations']+=1
    if goals and 4.75<goals[0]['width']<5.25:
     proposed=goals[0];self.goal_candidate=dict(proposed,observed_at=ts)
     if self.last_goal is None or np.linalg.norm(np.array(proposed['center'])-self.last_goal)<.3:self.goal_hits+=1
     else:self.goal_hits=1
     self.last_goal=np.array(proposed['center'])
     if self.goal_hits>=3:
      self.goal=dict(proposed,observed_at=ts)
      sample=self.observed_scan(ts-.12,ts+.04)
      if sample is not None:
       scan_time,points,pose=sample
       track=GoalTrack.observe(points,pose,scan_time,self.goal)
       if track is not None:
        self.goal_track=track
     self.counts['goal_observations']+=1
    person=keeper(rgb,depth,k,camera_rotation,camera_position,self.goal) if self.goal else None
    if person:self.keeper_history.append(dict(t=ts,**person))
    self.last_error='SENSORS_OK'
   if ts-self.last_save>3. or balls or goals:
    if ts-self.last_save>.8:
     import cv2
     self.frame_index+=1;name=f'frame_{self.frame_index:05d}'
     cv2.imwrite(str(self.output/(name+'.jpg')),rgb[:,:,::-1]);cv2.imwrite(str(self.output/(name+'_posts.png')),mask)
     if self.frame_index<=5 or (goals and self.counts['goal_observations']<12):np.savez_compressed(self.output/(name+'.npz'),rgb=rgb,depth=depth,k=k,camera_rotation=camera_rotation,camera_position=camera_position)
     (self.output/(name+'.json')).write_text(json.dumps(dict(t=ts,balls=balls,goals=goals,keeper=person,camera_rotation=camera_rotation.tolist(),camera_position=camera_position.tolist())))
     self.last_save=ts
  except Exception as error:
   self.counts['tf_failures']+=1;self.last_error=type(error).__name__+':'+str(error)[:180]
  finally:self.processing.release()
 def publish_status(self):
  with self.lock:
   t=self.get_clock().now().nanoseconds*1e-9
   payload=dict(t=t,tap_stance=self.tap_stance,state=self.last_error,counts=self.counts,root_ready=self.root is not None and self.tracking.anchor is None,
    ball_position=self.ball.tolist() if self.ball is not None else None,ball_observed_at=self.ball_observed,
    ball_age=t-self.ball_observed if self.ball_observed is not None else None,needs_reacquire=self.needs_reacquire,
    strike_scan=self.strike_scan_log,goal=self.goal,goal_candidate=self.goal_candidate,recovery_seed=self.recovery_seed,view_range_m=self.view_range,root_position=self.root[1].tolist() if self.root else None,root_yaw=self.root[2].as_euler('xyz')[2] if self.root else None,keeper=list(self.keeper_history)[-120:],lidar_keeper=list(self.lidar_keeper_history),odom=self.odom_status,
    input_topics=['scan','camera/color/image_raw','camera/depth/image_raw','camera/camera_info','imu','joint_states->TF','odom(LiDAR ICP)'])
  self.status_pub.publish(String(data=json.dumps(payload)))
  temp=self.output/'status.tmp';temp.write_text(json.dumps(payload,indent=2));os.replace(temp,self.output/'status.json')


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 rclpy.init();node=SoccerPerception(a.output);executor=rclpy.executors.MultiThreadedExecutor(num_threads=3);executor.add_node(node)
 try:executor.spin()
 finally:executor.shutdown();node.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
