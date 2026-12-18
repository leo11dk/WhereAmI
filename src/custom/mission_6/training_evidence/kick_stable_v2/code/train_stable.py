#!/usr/bin/env python3
"""Prepare corrected kick data and start/status/stop fresh stable-v2 PPO training."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

from train import child_environment,git_revision,run_logged,save_manifest,sha256

HERE=Path(__file__).resolve().parent
LAB=Path(os.environ.get('HAIC_M6_LAB_ROOT',Path.home()/'lecture/lab-session-omen5060'))
LATEST=HERE/'runs/stable_latest.json'


def alive(run,data):
    try:
        cmd=Path(f'/proc/{data["pid"]}/cmdline').read_bytes().split(b'\0')
        return str(run).encode() in cmd and b'run' in cmd
    except (OSError,KeyError):
        return False


def tail(path):
    if not path.exists():return ''
    with path.open('rb') as stream:
        stream.seek(0,2)
        stream.seek(max(0,stream.tell()-32000))
        return stream.read().decode(errors='replace')


def worker(run):
    manifest=json.loads((run/'run.json').read_text())
    manifest.update(pid=os.getpid(),status='preparing',phase='prepare')
    save_manifest(run,manifest)
    def interrupt(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    try:
        from prepare_stable_kick import prepare
        corrections=prepare(run/'references',LAB)
        manifest['corrections']=corrections
        manifest['reference_sha256']=sha256(run/'references/training_sequence_50hz.npz')
        manifest['candidate_reference']=str(run/'references/single_kick_50hz.npz')
        manifest['source_snapshots']={}
        snapshot=run/'code'
        snapshot.mkdir()
        for name in ('prepare_stable_kick.py','stable_task.py','stable_train_entry.py','train_stable.py'):
            original=HERE/name
            (snapshot/name).write_bytes(original.read_bytes())
            manifest['source_snapshots'][name]=sha256(original)
        for phase,envs,iterations in [('smoke',32,20),('full',manifest['num_envs'],manifest['iterations'])]:
            directory=run/phase
            directory.mkdir()
            command=[sys.executable,'-u',str(HERE/'stable_train_entry.py'),'--run',str(run),
                     '--num-envs',str(envs),'--iterations',str(iterations),'--phase',phase]
            manifest.update(status='running',phase=phase,command=command)
            save_manifest(run,manifest)
            code=run_logged(command,directory,child_environment(LAB/'repos/unitree_rl_mjlab',manifest['gpu']),directory/'train.log')
            if code:
                manifest.update(status='interrupted' if code==130 else 'failed',exit_code=code)
                return code
        manifest.update(status='completed',phase='completed',exit_code=0)
        return 0
    except KeyboardInterrupt:
        manifest.update(status='interrupted',exit_code=130)
        return 130
    except Exception as exc:
        manifest.update(status='failed',error=str(exc))
        print(str(exc),file=sys.stderr,flush=True)
        return 1
    finally:
        save_manifest(run,manifest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['start','run','status','stop'])
    parser.add_argument('--run',type=Path)
    parser.add_argument('--num-envs',type=int,default=128)
    parser.add_argument('--iterations',type=int,default=60000)
    parser.add_argument('--gpu',type=int,default=0)
    args=parser.parse_args()
    if args.operation=='start':
        if min(args.num_envs,args.iterations)<=0 or args.gpu<0:parser.error('Invalid training size/GPU')
        if LATEST.exists():
            previous=Path(json.loads(LATEST.read_text())['run'])
            if alive(previous,json.loads((previous/'run.json').read_text())):
                parser.error('Stable-v2 training is already running')
        run=HERE/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_kick_stable_v2')
        run.mkdir(parents=True)
        save_manifest(run,dict(status='starting',phase='starting',num_envs=args.num_envs,iterations=args.iterations,
             gpu=args.gpu,task='HAIC-G1-Kick-Stable-v2',fresh_training=True,resume=False,
             active_deployment_updated=False,project_commit=git_revision(HERE.parents[3]),
             lab_commit=git_revision(LAB),python=sys.executable))
        LATEST.write_text(json.dumps(dict(run=str(run)),indent=2))
        with (run/'pipeline.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(HERE/'train_stable.py'),'run','--run',str(run)],
                  stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(f'Started PID {child.pid}\nRun: {run}')
        return 0
    run=args.run.expanduser().resolve() if args.run else Path(json.loads(LATEST.read_text())['run'])
    if args.operation=='run':return worker(run)
    data=json.loads((run/'run.json').read_text())
    if args.operation=='stop':
        if alive(run,data):
            os.kill(data['pid'],signal.SIGTERM)
            print('Stop requested; status will change to interrupted')
        else: print('No active training worker')
        return 0
    print(f'Run: {run}\nStatus: {data["status"]}\nPhase: {data["phase"]}\nWorker alive: {alive(run,data)}')
    print(f'Fresh policy; target: {data["iterations"]} iterations, {data["num_envs"]} parallel environments')
    if data.get('error'):print('Error:',data['error'])
    for phase in ('smoke','full'):
        log=run/phase/'train.log'
        content=tail(log)
        matches=re.findall(r'Learning iteration\s+(\d+)\s*/\s*(\d+)',content)
        if matches:
            current,total=map(int,matches[-1]);done=min(current+1,total)
            print(f'{phase}: {done}/{total} ({done/total:.1%})')
        rewards=re.findall(r'Mean reward:\s*([-+\d.eE]+)',content)
        if rewards:print(f'{phase} latest mean reward: {rewards[-1]}')
        eta=re.findall(r'ETA:\s*([^\n\r]+)',content)
        if eta:print(f'{phase} ETA: {eta[-1].strip()}')
        checkpoints=list((run/phase/'logs').rglob('model_*.pt'))
        if checkpoints:
            latest=max(checkpoints,key=lambda p:int(p.stem.split('_')[-1]))
            print(f'{phase} latest checkpoint: {latest}')
    print('Live log:',run/data['phase']/'train.log' if data['phase'] in ('smoke','full') else run/'pipeline.log')
    print('TensorBoard: http://localhost:6006 (select mission6_kick_stable_v2 / stable_v2_full)')
    print('Deployment: candidate only; must pass actual Mission6.kick() ROS tests after training')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
