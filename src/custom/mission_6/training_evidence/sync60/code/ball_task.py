"""Physical single-touch PPO: measured ball delivery, clean contact and recovery.

Actor remains 154-D IMU/encoder/reference only. Ball truth is reward/critic only.
Every episode starts BEFORE contact, holds the last pose after the reference,
and ends after recovery. No reference-state resets or root assistance in flight.
"""
from pathlib import Path
import json
from dataclasses import dataclass,fields
import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch,ContactSensorCfg
from mjlab.utils.lab_api.math import quat_apply_inverse,quat_apply,quat_from_euler_xyz
from src.tasks.tracking.mdp.commands import MotionCommand,MotionCommandCfg
import stable_task

TARGET=.25
EPISODE_SECONDS=7.
FRONT=.155
LEFT=-.10
PLACEMENT_JITTER=.003
TASK_CONFIG={}
START_BANK=[]


def env_steps(env):
    return int(getattr(env,'common_step_counter',0))


def ball_spec():
    # Same collision sphere, mass, solref, and tuned friction as native harness.
    spec=mujoco.MjSpec.from_string('''<mujoco><worldbody><body name="ball">
      <freejoint name="root"/><geom name="collision" type="sphere" size=".11"
      mass=".43" friction=".72 .02 .01" solref=".008 1" condim="6" priority="1"/>
      </body></worldbody></mujoco>''')
    spec.geoms[0].friction=TASK_CONFIG.get('ball_friction',[.72,.02,.01])
    return spec


class FullTouchCommand(MotionCommand):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.initial_ball=torch.zeros((env.num_envs,3),device=self.device)
        self.initial_root=self.initial_ball.clone()
        self.foot_seen=torch.zeros(env.num_envs,device=self.device,dtype=torch.bool)
        self.bad_seen=self.foot_seen.clone();self.first_foot=self.foot_seen.clone()
        self.previous_potential=torch.zeros(env.num_envs,device=self.device)
        self.potential_delta=self.previous_potential.clone()
        self.cache_step=-1;self.collect_outcomes=False;self.outcomes=[]
        self.start_bank=START_BANK
        for name in ('forward_m','lateral_abs_m','root_drift_m','right_foot_seen','nonfoot_seen','success'):
            self.metrics['ball_'+name]=torch.zeros(env.num_envs,device=self.device)

    def _resample_command(self,env_ids):
        # Start sampling is mandatory; adaptive mid-motion resets are disabled.
        super()._resample_command(env_ids)
        if not len(env_ids):return
        root=self.body_pos_w[env_ids,0].clone()
        if self.start_bank:
            selected=torch.randint(len(self.start_bank),(len(env_ids),),device='cpu').tolist()
            rows=[self.start_bank[i] for i in selected]
            q=torch.tensor([r['q'] for r in rows],device=self.device)
            qd=torch.tensor([r['qd'] for r in rows],device=self.device)
            noise=(torch.rand_like(q)-.5)*.02
            self.robot.write_joint_state_to_sim(q+noise,qd,env_ids=env_ids)
            root[:,2]=torch.tensor([r['root_z'] for r in rows],device=self.device)
            rpy=torch.tensor([r['root_rpy'] for r in rows],device=self.device);rpy[:,2]=0
            rotation=quat_from_euler_xyz(rpy[:,0],rpy[:,1],rpy[:,2])
            velocity=torch.tensor([r['linear_velocity']+r['angular_velocity'] for r in rows],device=self.device)
            self.robot.write_root_state_to_sim(torch.cat([root,rotation,velocity],dim=-1),env_ids=env_ids)

        jitter=(torch.rand((len(env_ids),2),device=self.device)*2-1)*PLACEMENT_JITTER
        if TASK_CONFIG.get('repeat_tap'):
            # Episodes start opposite the goal in a local coordinate system.
            # Introduce distance and heading error after the clean-contact warm-up.
            fraction=min(1.,env_steps(self._env)/max(1,TASK_CONFIG['curriculum_steps']))
            radius=min(PLACEMENT_JITTER, int(fraction*4)*.01)
            jitter*=radius/max(1e-8,PLACEMENT_JITTER)
            angle=(torch.rand(len(env_ids),device=self.device)*2-1)*(.035 if fraction>=.5 else 0.)
            jitter[:,0]+=FRONT*(angle.cos()-1)-LEFT*angle.sin()
            jitter[:,1]+=LEFT*(angle.cos()-1)+FRONT*angle.sin()
        ball=root.clone();ball[:,:2]+=torch.tensor([FRONT,LEFT],device=self.device)+jitter
        ball[:,2]=.11
        state=torch.zeros((len(env_ids),13),device=self.device);state[:,:3]=ball;state[:,3]=1.
        self._env.scene['ball'].write_root_state_to_sim(state,env_ids=env_ids)
        self.initial_ball[env_ids]=ball;self.initial_root[env_ids]=root
        self.foot_seen[env_ids]=False;self.bad_seen[env_ids]=False;self.first_foot[env_ids]=False
        self.previous_potential[env_ids]=-1.;self.potential_delta[env_ids]=0.;self.cache_step=-1

    def reset(self,env_ids):
        if self.collect_outcomes and env_ids is not None:
            for i in env_ids[self._env.episode_length_buf[env_ids]>0].tolist():
                if len(self.outcomes)<64:
                    self.outcomes.append({k:float(v[i]) for k,v in self.metrics.items() if k.startswith('ball_')})
        return super().reset(env_ids)

    def _update_command(self):
        # Base class increments once. Stay on the final frame without its wrap
        # callback, which otherwise teleports the robot mid-episode.
        self.time_steps.clamp_(max=self.motion.time_step_total-2)
        super()._update_command()


@dataclass(kw_only=True)
class FullTouchCommandCfg(MotionCommandCfg):
    def build(self,env):return FullTouchCommand(self,env)

def contact(env,name):
    sensor=env.scene[name].data
    found=(sensor.found>0).any(dim=-1)
    if sensor.force_history is not None:
        found|=sensor.force_history.square().sum(dim=-1).amax(dim=(-1,-2))>1e-4
    return found


def state(env):
    cmd=env.command_manager.get_term('motion')
    if cmd.cache_step!=env.common_step_counter:
        right=contact(env,'ball_right_foot');bad=contact(env,'ball_nonfoot')
        cmd.first_foot=right & ~cmd.foot_seen
        cmd.foot_seen|=right;cmd.bad_seen|=bad
        delta=env.scene['ball'].data.root_link_pos_w-cmd.initial_ball
        potential=-((delta[:,0]-TARGET).abs()/TARGET+delta[:,1].abs()/.10)
        cmd.potential_delta=potential-cmd.previous_potential
        cmd.previous_potential=potential.detach().clone();cmd.cache_step=env.common_step_counter
    ball=env.scene['ball'].data;robot=env.scene['robot'].data
    delta=ball.root_link_pos_w-cmd.initial_ball
    speed=ball.root_link_lin_vel_w.norm(dim=-1)
    drift=(robot.root_link_pos_w[:,:2]-cmd.initial_root[:,:2]).norm(dim=-1)
    up=-quat_apply_inverse(robot.root_link_quat_w,robot.gravity_vec_w)[:,2]
    gyro=robot.root_link_ang_vel_b.norm(dim=-1)
    elapsed=env.episode_length_buf*env.step_dt
    success=(elapsed>=6.8)&cmd.foot_seen&~cmd.bad_seen&(delta[:,0].sub(TARGET).abs()<float(TASK_CONFIG.get('distance_tolerance_m',.08)))&(delta[:,1].abs()<float(TASK_CONFIG.get('lateral_tolerance_m',.08)))&(speed<.03)&(drift<.20)&(up>.9848)&(gyro<.3)
    for k,v in dict(forward_m=delta[:,0],lateral_abs_m=delta[:,1].abs(),root_drift_m=drift,
        right_foot_seen=cmd.foot_seen.float(),nonfoot_seen=cmd.bad_seen.float(),success=success.float()).items():
        cmd.metrics['ball_'+k]=v.detach().clone()
    return cmd,delta,speed,drift,up,gyro,elapsed,success


def privileged_ball(env):
    cmd,delta,speed,drift,up,gyro,elapsed,success=state(env)
    return torch.cat((delta,env.scene['ball'].data.root_link_lin_vel_w,
        cmd.foot_seen[:,None].float(),cmd.bad_seen[:,None].float(),
        torch.full_like(elapsed[:,None],TARGET),elapsed[:,None]/EPISODE_SECONDS),dim=-1)


def delivery(env):
    cmd,delta,speed,drift,up,gyro,t,success=state(env)
    # Progress potential is paid only after a clean foot touch; no reward for
    # standing next to a stationary ball or advancing it with the knee.
    clean=cmd.foot_seen&~cmd.bad_seen
    potential=cmd.potential_delta.clamp(-1,1)*clean/env.step_dt
    settled=torch.exp(-((delta[:,0]-TARGET)/float(TASK_CONFIG.get('delivery_sigma_m',.09))).square()-(delta[:,1]/float(TASK_CONFIG.get('lateral_sigma_m',.06))).square()-(speed/.15).square())
    if TASK_CONFIG.get('repeat_tap'):
        # Reward a settled delivery only after the robot has recovered.
        return settled*clean*(t>4.5)*(up>.96)*(gyro<.8)
    return 2.*potential+settled*clean*(t>3.)


def foot_event(env):
    cmd,*_=state(env)
    return (cmd.first_foot&~cmd.bad_seen).float()/env.step_dt


def terminal_success(env):
    *_,t,success=state(env)
    if TASK_CONFIG.get('repeat_tap'):
        # The deployed walker is checked separately in the native + ROS gates.
        robot=env.scene['robot']
        success=success & ~stable_task.absolute_fall(env) & (robot.data.joint_vel.square().mean(-1)<.25)
    return (success&(t>=EPISODE_SECONDS-.001)).float()/env.step_dt


def unwanted_contact(env):
    cmd,*_=state(env)
    return cmd.bad_seen.float()/env.step_dt


def escape(env):
    cmd,d,s,drift,up,gyro,t,success=state(env)
    return (d[:,1]/float(TASK_CONFIG.get('lateral_cost_scale_m',.10))).square().clamp(max=25)+(d[:,0]-TARGET-float(TASK_CONFIG.get('overshoot_margin_m',.10))).clamp(min=0).square()*40+drift.square()*20


def fall_event(env):
    return stable_task.absolute_fall(env).float()/env.step_dt


def invalid_touch(env):
    cmd,d,s,drift,up,gyro,t,success=state(env)
    return cmd.bad_seen|(drift>.25)|(d[:,1].abs()>.25)|(d[:,0]>float(TASK_CONFIG.get('max_ball_forward_m',.65)))|(d[:,2]>.35)


class BallRunner(stable_task.MotionTrackingOnPolicyRunner):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Keep the actor's feature scaling consistent with native deployment.
        # Network weights stay trainable; the ball critic learns its own scale.
        self.alg.actor.update_normalization=lambda _obs:None
    def load(self,path,load_cfg=None,strict=True,map_location=None):
        checkpoint=torch.load(path,map_location=self.device,weights_only=False)
        own=(checkpoint.get('infos') or {}).get('task_kind')=='physical_ball_v2' and (checkpoint.get('infos') or {}).get('physical_task',{})==TASK_CONFIG
        self.alg.actor.load_state_dict(checkpoint['actor_state_dict'],strict=True)
        if own:
            self.alg.critic.load_state_dict(checkpoint['critic_state_dict'],strict=True)
            self.current_learning_iteration=checkpoint['iter']
        else:
            self.current_learning_iteration=0
            # A new ball critic learns from scratch; stale imitation value/optimizer
            # and normalizer statistics do not define the physical objective.
            for name,value in self.alg.actor.state_dict().items():
                if name.endswith('distribution.std_param'):value.clamp_(min=float(TASK_CONFIG.get('action_std_min',.04)),max=float(TASK_CONFIG.get('action_std_max',.08)))
        print('Ball task load:', 'own ball actor/critic' if own else 'actor initialization; fresh ball critic/optimizer',flush=True)
        return checkpoint.get('infos',{})
    def save(self,path,infos=None):
        return super().save(path,dict(infos or {},task_kind='physical_ball_v2',physical_task=TASK_CONFIG))
    def learn(self,num_learning_iterations,init_at_random_ep_len=False):
        return super().learn(num_learning_iterations,init_at_random_ep_len=False)


def upright_recovery(env):
    cmd,d,speed,drift,up,gyro,t,success=state(env)
    tilt=torch.acos(up.clamp(-1,1))
    return torch.exp(-(tilt/.08).square()-(gyro/.3).square())*(t>4.5)


def handoff_pose(env):
    """Finish in a quiet walking-compatible pose instead of a held kick stance."""
    *_,t,success=state(env)
    robot=env.scene['robot'];walk=torch.as_tensor(stable_task.WALK,device=env.device)
    error=(robot.data.joint_pos-walk).square().mean(dim=-1)
    speed=robot.data.joint_vel.square().mean(dim=-1)
    if TASK_CONFIG.get('repeat_tap'):
        # Penalize unfinished recovery even outside the narrow exponential peak.
        return -(torch.sqrt(error+.0001)+.12*torch.sqrt(speed+.0001)).clamp(max=3.)*(t>4.5)
    return torch.exp(-error/.0144-speed/.25)*(t>5.)


def recovery_cost(env):
    _,_,_,_,up,gyro,t,_=state(env)
    # Allow a natural swing. Increase balance pressure once contact has passed.
    return ((.94-up).clamp(min=0)*8 + (gyro-1.).clamp(min=0,max=8)*.15)*(t>2.65)



def foot_reach(env):
    cmd,d,speed,drift,up,gyro,t,success=state(env)
    robot=env.scene['robot'];index=robot.body_names.index('right_ankle_roll_link')
    pos=robot.data.body_link_pos_w[:,index];q=robot.data.body_link_quat_w[:,index]
    local=torch.tensor([.12,0.,-.03],device=env.device).expand(env.num_envs,-1)
    toe=pos+quat_apply(q,local)
    desired=env.scene['ball'].data.root_link_pos_w+torch.tensor([-.105,0.,-.03],device=env.device)
    error=(toe-desired).square().sum(dim=-1)
    return torch.exp(-error/.01)*(t>2.)*(t<3.2)*~cmd.bad_seen


def configure(cfg,physical_task=None):
    global TARGET,FRONT,LEFT,PLACEMENT_JITTER,TASK_CONFIG,START_BANK
    TASK_CONFIG=dict(physical_task or {})
    TARGET=float(TASK_CONFIG.get('target_m',.25));FRONT=float(TASK_CONFIG.get('front_m',.155))
    LEFT=float(TASK_CONFIG.get('left_m',-.10));PLACEMENT_JITTER=float(TASK_CONFIG.get('placement_jitter_m',.003))
    START_BANK=TASK_CONFIG.get('start_bank',[])
    cfg.episode_length_s=EPISODE_SECONDS
    old=cfg.commands['motion']
    cmd=FullTouchCommandCfg(**{f.name:getattr(old,f.name) for f in fields(MotionCommandCfg)})
    cfg.commands['motion']=cmd
    cmd.sampling_mode='start';cmd.start_frame=0
    cmd.pose_range={k:(0.,0.) for k in ['x','y','z','roll','pitch','yaw']}
    cmd.joint_position_range=(-float(TASK_CONFIG.get('joint_jitter_rad',.005)),float(TASK_CONFIG.get('joint_jitter_rad',.005)))
    if TASK_CONFIG:
        for axis in ['roll','pitch']:cmd.pose_range[axis]=(-.02,.02)
        cmd.velocity_range.update(x=(-.02,.02),y=(-.02,.02),roll=(-.03,.03),pitch=(-.03,.03))
    if not TASK_CONFIG:cmd.velocity_range={k:(0.,0.) for k in ['x','y','z','roll','pitch','yaw']}
    cfg.scene.entities['ball']=EntityCfg(spec_fn=ball_spec,init_state=EntityCfg.InitialStateCfg(pos=(FRONT,LEFT,.11)))
    extra=[]
    for name,pattern,exclude in [('ball_right_foot','right_ankle_roll_link',()),('ball_nonfoot','.*',('left_ankle_roll_link','right_ankle_roll_link'))]:
        extra.append(ContactSensorCfg(name=name,primary=ContactMatch(mode='body',pattern=pattern,entity='robot',exclude=exclude),
            secondary=ContactMatch(mode='body',pattern='ball',entity='ball'),fields=('found','force'),
            reduce='netforce',history_length=10))
    cfg.scene.sensors=(*cfg.scene.sensors,*extra)
    cfg.observations['critic'].terms['privileged_ball']=ObservationTermCfg(func=privileged_ball)
    # The reference provides a weak prior, so exact tracking cannot dominate
    # settled delivery, correct contact and physically stable recovery.
    for name,term in cfg.rewards.items():
        if term.weight>0:term.weight*=.10
    if 'new_reference_joint_tracking' in cfg.rewards:cfg.rewards['new_reference_joint_tracking'].weight=.25
    cfg.rewards.update(
        ball_delivery=RewardTermCfg(func=delivery,weight=float(TASK_CONFIG.get('delivery_weight',4.))),
        first_clean_foot=RewardTermCfg(func=foot_event,weight=1.),
        delivery_success=RewardTermCfg(func=terminal_success,weight=40.),
        nonfoot_ball_contact=RewardTermCfg(func=unwanted_contact,weight=-40.),
        ball_escape=RewardTermCfg(func=escape,weight=-1.),
        ball_task_fall=RewardTermCfg(func=fall_event,weight=-float(TASK_CONFIG.get('fall_weight',40.))))
    for name in ['reference_complete','anchor_pos','anchor_ori','ee_body_pos']:cfg.terminations.pop(name,None)
    if TASK_CONFIG.get('upright_weight'):
        cfg.rewards['upright_recovery']=RewardTermCfg(func=upright_recovery,weight=float(TASK_CONFIG['upright_weight']))
    if TASK_CONFIG.get('foot_reach_weight'):
        cfg.rewards['foot_reach']=RewardTermCfg(func=foot_reach,weight=float(TASK_CONFIG['foot_reach_weight']))
    if TASK_CONFIG.get('handoff_pose_weight'):
        cfg.rewards['walking_handoff_pose']=RewardTermCfg(func=handoff_pose,weight=float(TASK_CONFIG['handoff_pose_weight']))
    if TASK_CONFIG.get('repeat_tap'):
        cfg.rewards['recovery_cost']=RewardTermCfg(func=recovery_cost,weight=-4.)
    cfg.terminations['invalid_touch']=TerminationTermCfg(func=invalid_touch)
    return cfg
