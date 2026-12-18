"""Project-owned competition-model kick task; does not change the lab backend."""
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.utils.lab_api.math import quat_apply_inverse,quat_from_euler_xyz,quat_inv,quat_mul,matrix_from_quat

from src.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from src.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from src.tasks.tracking.mdp.commands import MotionCommand,MotionCommandCfg
from src.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from prepare_stable_kick import ROBOT_XML,WALK

TASK='HAIC-G1-Kick-Stable-v2'


def competition_spec():
    spec=mujoco.MjSpec.from_file(str(ROBOT_XML))
    spec.meshdir=str(ROBOT_XML.parent/'assets')
    spec.texturedir=str(ROBOT_XML.parent)
    # MjLab supplies PD actuators; preserve official masses, geometry and joints.
    for actuator in list(spec.actuators): spec.delete(actuator)
    for key in list(spec.keys): spec.delete(key)
    # The official robot's collision spheres are unnamed. Give only labels
    # for DR/sensors; leave their shapes, transforms and contact properties intact.
    for body in spec.bodies:
        foot=0
        for index,geom in enumerate(body.geoms):
            if body.name in ('left_ankle_roll_link','right_ankle_roll_link') and geom.type==mujoco.mjtGeom.mjGEOM_SPHERE:
                foot+=1
                geom.name=f'{body.name.split("_")[0]}_foot{foot}_collision'
            elif not geom.name:
                geom.name=f'{body.name}_geom_{index}'
    # MuJoCo-Warp explicitly does not implement the native no-slip solver.
    # Match supported physics parameters and train with foot-slip disturbances.
    spec.option.noslip_iterations=0
    return spec


class StableMotionCommand(MotionCommand):
    def _resample_command(self,env_ids):
        super()._resample_command(env_ids)
        if not len(env_ids): return
        if not hasattr(self,'_stable_info'):
            self._stable_info=json.loads(Path(os.environ['HAIC_STABLE_CORRECTIONS']).read_text())
        info=self._stable_info
        # 35% complete sequences/cycle entries, remaining samples adaptive RSI.
        selected=env_ids[torch.rand(len(env_ids),device=self.device)<.35]
        if len(selected):
            starts=torch.tensor(info['cycle_start_frames'],device=self.device)
            self.time_steps[selected]=starts[torch.randint(0,len(starts),(len(selected),),device=self.device)]
            mode=self.cfg.sampling_mode
            self.cfg.sampling_mode='start'
            # Base implementation uses cfg.start_frame for all envs; reset each
            # entry group without resetting at later cycle boundaries.
            old_start=self.cfg.start_frame
            for start in info['cycle_start_frames']:
                group=selected[self.time_steps[selected]==start]
                if len(group):
                    self.cfg.start_frame=start
                    super()._resample_command(group)
            self.cfg.sampling_mode=mode
            self.cfg.start_frame=old_start


def requested_actions(env):
    return getattr(env,'_kick_requested_actions',env.action_manager.action)


def orientation_with_estimator_error(env,command_name):
    cmd=env.command_manager.get_term(command_name)
    relative=quat_mul(quat_inv(cmd.robot_anchor_quat_w),cmd.anchor_quat_w)
    if hasattr(env,'_kick_orientation_error'):
        relative=quat_mul(quat_inv(env._kick_orientation_error),relative)
    return matrix_from_quat(relative)[...,:2].reshape(env.num_envs,6)


def absolute_fall(env):
    robot=env.scene['robot']
    up=quat_apply_inverse(robot.data.root_link_quat_w,robot.data.gravity_vec_w)[:,2]
    # gravity_vec_w is unit down, so upright gives -1.
    return (robot.data.root_link_pos_w[:,2]<.40)|(up>-.5)


def reference_complete(env,command_name):
    cmd=env.command_manager.get_term(command_name)
    return cmd.time_steps>=cmd.motion.time_step_total-2


def idle_stability(env,command_name):
    cmd=env.command_manager.get_term(command_name)
    walk=torch.as_tensor(WALK,device=env.device,dtype=cmd.joint_pos.dtype)
    idle=((cmd.joint_pos-walk).abs().amax(dim=1)<.08)&(cmd.joint_vel.abs().amax(dim=1)<.15)
    speed=env.scene['robot'].data.root_link_ang_vel_b.square().sum(dim=1)
    error=(cmd.robot_joint_pos-walk).square().mean(dim=1)
    return idle*torch.exp(-speed/.3-error/.03)


def landing_cost(env,command_name):
    cmd=env.command_manager.get_term(command_name)
    indexes=[cmd.cfg.body_names.index(n) for n in ('left_ankle_roll_link','right_ankle_roll_link')]
    near=cmd.robot_body_pos_w[:,indexes,2]<.12
    downward=torch.clamp(-cmd.robot_body_lin_vel_w[:,indexes,2],min=0)
    return (near*downward.square()).sum(dim=1)


class StableEnv(ManagerBasedRlEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._kick_requested_actions=torch.zeros((self.num_envs,29),device=self.device)
        self._kick_previous_actions=self._kick_requested_actions.clone()
        self._kick_delay=torch.rand(self.num_envs,device=self.device)<.35
        self._kick_orientation_error=quat_from_euler_xyz(*[torch.zeros(self.num_envs,device=self.device) for _ in range(3)])

    def _reset_idx(self,env_ids=None):
        super()._reset_idx(env_ids)
        if not hasattr(self,'_kick_requested_actions'): return
        ids=slice(None) if env_ids is None else env_ids
        self._kick_requested_actions[ids]=0
        self._kick_previous_actions[ids]=0
        self._kick_delay[ids]=torch.rand_like(self._kick_delay[ids],dtype=torch.float32)<.35
        n=self.num_envs if env_ids is None else len(env_ids)
        errors=(torch.rand((3,n),device=self.device)*2-1)*torch.tensor([.04,.04,.06],device=self.device)[:,None]
        self._kick_orientation_error[ids]=quat_from_euler_xyz(*errors)

    def step(self,actions):
        # Simulate a 0/20 ms command delay, while actor 'last action' remains
        # the last requested action as in the real ROS kick client.
        applied=torch.where(self._kick_delay[:,None],self._kick_previous_actions,actions)
        self._kick_requested_actions=actions.detach().clone()
        self._kick_previous_actions=actions.detach().clone()
        return super().step(applied)


def env_cfg(play=False):
    cfg=unitree_g1_flat_tracking_env_cfg(has_state_estimation=False,play=play)
    robot=get_g1_robot_cfg()
    robot.spec_fn=competition_spec
    robot.sort_actuators=True
    robot.collisions=()  # Preserve the official collision masks/friction/spheres.
    names=['left_hip_pitch_joint','left_hip_roll_joint','left_hip_yaw_joint','left_knee_joint','left_ankle_pitch_joint','left_ankle_roll_joint',
           'right_hip_pitch_joint','right_hip_roll_joint','right_hip_yaw_joint','right_knee_joint','right_ankle_pitch_joint','right_ankle_roll_joint',
           'waist_yaw_joint','waist_roll_joint','waist_pitch_joint','left_shoulder_pitch_joint','left_shoulder_roll_joint','left_shoulder_yaw_joint',
           'left_elbow_joint','left_wrist_roll_joint','left_wrist_pitch_joint','left_wrist_yaw_joint','right_shoulder_pitch_joint','right_shoulder_roll_joint',
           'right_shoulder_yaw_joint','right_elbow_joint','right_wrist_roll_joint','right_wrist_pitch_joint','right_wrist_yaw_joint']
    robot.init_state.joint_pos=dict(zip(names,WALK.tolist()))
    robot.init_state.pos=(0,0,.79)
    cfg.scene.entities={'robot':robot}
    cfg.scene.env_spacing=6.
    cfg.sim.mujoco.timestep=.002
    cfg.sim.mujoco.integrator='implicitfast'
    cfg.sim.mujoco.cone='elliptic'
    cfg.sim.mujoco.impratio=10.
    cfg.sim.mujoco.iterations=100
    cfg.sim.mujoco.ls_iterations=50
    cfg.sim.nconmax=96
    cfg.sim.njmax=600
    cfg.decimation=10
    cfg.episode_length_s=70.
    cmd=cfg.commands['motion']
    cmd.class_type=StableMotionCommand
    cmd.pose_range.update(z=(-.02,.02),roll=(-.08,.08),pitch=(-.08,.08))
    cmd.velocity_range=dict(x=(-.15,.15),y=(-.15,.15),z=(-.05,.05),roll=(-.15,.15),pitch=(-.15,.15),yaw=(-.2,.2))
    cmd.joint_position_range=(-.07,.07)
    actor=cfg.observations['actor'].terms
    actor['motion_anchor_ori_b'].func=orientation_with_estimator_error
    actor['actions'].func=requested_actions
    cfg.rewards['idle_stability']=RewardTermCfg(func=idle_stability,weight=.3,params={'command_name':'motion'})
    cfg.rewards['landing_impact']=RewardTermCfg(func=landing_cost,weight=-.08,params={'command_name':'motion'})
    cfg.terminations['absolute_fall']=TerminationTermCfg(func=absolute_fall)
    cfg.terminations['reference_complete']=TerminationTermCfg(func=reference_complete,
        time_out=True,params={'command_name':'motion'})
    cfg.events['base_com'].params['ranges']={i:(-.015,.015) for i in range(3)}
    cfg.events['foot_friction'].params['ranges']=(.4,1.0)
    cfg.events['foot_friction'].params['asset_cfg'].geom_names=r'^(left|right)_foot[1-8]_collision$'
    if 'push_robot' in cfg.events:
        cfg.events['push_robot'].interval_range_s=(5.,8.)
        cfg.events['push_robot'].params['velocity_range']=dict(x=(-.2,.2),y=(-.2,.2),z=(0.,0.),roll=(-.1,.1),pitch=(-.1,.1),yaw=(-.2,.2))
    return cfg


def agent_cfg():
    cfg=unitree_g1_tracking_ppo_runner_cfg()
    cfg.experiment_name='mission6_kick_stable_v2'
    cfg.actor.distribution_cfg['init_std']=.6
    cfg.algorithm.entropy_coef=.003
    cfg.seed=20261206
    cfg.save_interval=500
    return cfg


register_mjlab_task(task_id=TASK,env_cfg=env_cfg(),play_env_cfg=env_cfg(play=True),
                   rl_cfg=agent_cfg(),runner_cls=MotionTrackingOnPolicyRunner)
