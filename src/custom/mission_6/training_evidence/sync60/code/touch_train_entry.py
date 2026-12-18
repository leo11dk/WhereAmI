"""New-reference PPO on official G1; optional actor weight initialization, no old motion samples."""
import argparse
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import sys

p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
p.add_argument('--iterations',type=int,required=True);p.add_argument('--num-envs',type=int,default=64)
p.add_argument('--phase',default='pilot');p.add_argument('--resume-from',type=Path)
a=p.parse_args();training=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(training));lab=Path.home()/'lecture/lab-session-omen5060';repo=lab/'repos/unitree_rl_mjlab'
sys.path.insert(0,str(repo));os.environ['HAIC_STABLE_CORRECTIONS']=str(a.run/'references/corrections.json')
import src.tasks
import stable_task
from mjlab.tasks.registry import register_mjlab_task

TASK='HAIC-G1-New-LowTouch-v1'
cfg=stable_task.env_cfg();cfg.scene.num_envs=a.num_envs;cfg.episode_length_s=15.
cfg.commands['motion'].pose_range.update(roll=(-.02,.02),pitch=(-.02,.02),z=(-.005,.005))
cfg.commands['motion'].joint_position_range=(-.02,.02)
cfg.commands['motion'].velocity_range=dict(x=(-.03,.03),y=(-.03,.03),z=(-.01,.01),roll=(-.03,.03),pitch=(-.03,.03),yaw=(-.03,.03))
cfg.events.pop('push_robot',None)
from mjlab.managers.reward_manager import RewardTermCfg
from src.tasks.tracking.mdp.rewards import motion_relative_body_position_error_exp,motion_global_body_linear_velocity_error_exp
cfg.rewards['precise_feet']=RewardTermCfg(func=motion_relative_body_position_error_exp,weight=2.,params=dict(command_name='motion',std=.05,body_names=('left_ankle_roll_link','right_ankle_roll_link')))
cfg.rewards['precise_foot_velocity']=RewardTermCfg(func=motion_global_body_linear_velocity_error_exp,weight=1.,params=dict(command_name='motion',std=.3,body_names=('right_ankle_roll_link',)))
cfg.rewards['motion_global_root_pos'].params['std']=.10
cfg.rewards['motion_global_root_pos'].weight=1.
# Dense pose tracking prevents a standing policy collecting high body rewards.
# Targets come exclusively from the selected NEW reference.
import torch
def new_reference_joint_tracking(env,command_name='motion',std=.3):
    command=env.command_manager.get_term(command_name)
    robot=env.scene['robot']
    error=(command.joint_pos-robot.data.joint_pos).square().mean(dim=-1)
    return torch.exp(-error/(std*std))
cfg.rewards['new_reference_joint_tracking']=RewardTermCfg(func=new_reference_joint_tracking,weight=6.,params=dict(std=.3))


agent=stable_task.agent_cfg();agent.experiment_name='mission6_new_low_touch'
agent.run_name=a.phase;agent.seed=20261212;agent.max_iterations=a.iterations;agent.save_interval=100
agent.actor.distribution_cfg['init_std']=.25;agent.algorithm.learning_rate=3e-4
agent.algorithm.entropy_coef=.002;agent.logger='tensorboard'
overrides=a.run/'training_overrides.json'
if overrides.exists():
    correction=json.loads(overrides.read_text())
    agent.algorithm.learning_rate=correction['learning_rate']
    agent.algorithm.entropy_coef=correction['entropy_coef']

runner_cls=stable_task.MotionTrackingOnPolicyRunner
run_spec=json.loads((a.run/'run.json').read_text())
if run_spec.get('task_kind')=='physical_ball_v2':
    from ball_task import configure,BallRunner
    cfg=configure(cfg,run_spec.get('physical_task'));runner_cls=BallRunner;TASK='HAIC-G1-Physical-Touch-v2'
    agent.experiment_name='mission6_physical_touch_v2';agent.actor.distribution_cfg['init_std']=.08
    agent.algorithm.learning_rate=5e-5;agent.algorithm.entropy_coef=.0005
    if run_spec['physical_task'].get('repeat_tap'):
        agent.algorithm.learning_rate=run_spec['physical_task']['fine_tune_lr']
        agent.algorithm.entropy_coef=.00005
        agent.save_interval=250
    agent.algorithm.clip_param=.1;agent.algorithm.desired_kl=.005;agent.algorithm.schedule='fixed'
    if overrides.exists():
        agent.algorithm.learning_rate=correction['learning_rate']
        agent.algorithm.entropy_coef=correction['entropy_coef']
        for term,key in [('ball_delivery','delivery_weight'),('ball_escape','escape_weight'),('nonfoot_ball_contact','nonfoot_weight')]:
            if key in correction:cfg.rewards[term].weight=correction[key]

register_mjlab_task(task_id=TASK,env_cfg=cfg,play_env_cfg=cfg,rl_cfg=agent,runner_cls=runner_cls)
spec=importlib.util.spec_from_file_location('low_touch_backend',repo/'scripts/train.py')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
module.ManagerBasedRlEnv=stable_task.StableEnv
config=module.TrainConfig.from_task(TASK)
if a.resume_from:
    config.agent.resume=True
    module.get_checkpoint_path=lambda *args,**kwargs:a.resume_from
else:config.agent.resume=False
config=replace(config,motion_file=str(a.run/'references/training_sequence_50hz.npz'),enable_nan_guard=True,video=False,gpu_ids=[0])
(a.run/a.phase/'logs').mkdir(parents=True,exist_ok=True)
module.run_train(TASK,config,a.run/a.phase/'logs')
