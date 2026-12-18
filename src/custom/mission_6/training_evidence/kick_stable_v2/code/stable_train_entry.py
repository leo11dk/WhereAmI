#!/usr/bin/env python3
"""Worker entry: register the project task and use the installed PPO backend."""
import argparse
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import sys

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run',type=Path,required=True)
parser.add_argument('--num-envs',type=int,required=True)
parser.add_argument('--iterations',type=int,required=True)
parser.add_argument('--phase',choices=['smoke','full'],required=True)
args=parser.parse_args()
lab=Path(os.environ.get('HAIC_M6_LAB_ROOT',Path.home()/'lecture/lab-session-omen5060'))
repo=lab/'repos/unitree_rl_mjlab'
sys.path.insert(0,str(repo))
os.environ['HAIC_STABLE_CORRECTIONS']=str(args.run/'references/corrections.json')
import src.tasks
import stable_task

spec=importlib.util.spec_from_file_location('haic_lab_train',repo/'scripts/train.py')
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
module.ManagerBasedRlEnv=stable_task.StableEnv
config=module.TrainConfig.from_task(stable_task.TASK)
config.env.scene.num_envs=args.num_envs
config.agent.max_iterations=args.iterations
config.agent.run_name='stable_v2_'+args.phase
config.agent.resume=False
config.agent.logger='tensorboard'
config=replace(config,motion_file=str(args.run/'references/training_sequence_50hz.npz'),
               enable_nan_guard=True,video=False,gpu_ids=[0])
module.launch_training(stable_task.TASK,config)
