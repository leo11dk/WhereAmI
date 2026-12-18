#!/usr/bin/env python3
"""Start/status/stop fresh new-reference learning; pilot or main run."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
PYTHON=Path.home()/'anaconda3/envs/unitree_mjlab_omen5060/bin/python'
LATEST=HERE/'runs/latest.json'

def atomic(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));os.replace(temp,path)

def alive(pid,run):
    try:return str(run).encode() in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except (OSError,TypeError):return False

def worker(run):
    data=json.loads((run/'run.json').read_text());data.update(pid=os.getpid(),state='building');atomic(run/'run.json',data)
    phase=data['phase'];directory=run/phase;directory.mkdir(exist_ok=True)
    cmd=[str(PYTHON),'-u',str(HERE/'touch_train_entry.py'),'--run',str(run),'--phase',phase,
        '--iterations',str(data['iterations']),'--num-envs',str(data['num_envs'])]
    if data.get('resume_from'):cmd+=['--resume-from',data['resume_from']]
    if (directory/'train.log').exists():
        (directory/'train.log').rename(directory/('train_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.log'))
    with (directory/'train.log').open('w') as log:
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,
            CUDA_VISIBLE_DEVICES='0',MUJOCO_GL='egl',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    data.update(worker_pid=child.pid,state='training');atomic(run/'run.json',data)
    def stop(*_):
        data['stop_requested']=True
        if alive(child.pid,run):os.killpg(child.pid,signal.SIGINT)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    while child.poll() is None:
        correction=run/'adaptive_request.json'
        if correction.exists() and not data.get('stop_requested') and not data.get('correction_requested'):
            data['correction_requested']=json.loads(correction.read_text());correction.unlink()
            if alive(child.pid,run):os.killpg(child.pid,signal.SIGINT)
        content=(directory/'train.log').read_text(errors='replace')[-60000:]
        matches=re.findall(r'Learning iteration\s+(\d+)\s*/\s*(\d+)',content)
        rewards=re.findall(r'Mean reward:\s*([-+\d.eE]+)',content)
        if matches:data.update(iteration=int(matches[-1][0])+1,target=int(matches[-1][1]))
        if rewards:data['mean_reward']=float(rewards[-1])
        files=list((directory/'logs').rglob('model_*.pt'))
        if files:data['latest_checkpoint']=str(max(files,key=lambda f:int(f.stem.split('_')[-1])))
        data['updated']=time.time();atomic(run/'run.json',data);time.sleep(2)
    data.update(state='interrupted' if data.get('stop_requested') else 'correction_required' if data.get('correction_requested') else 'completed' if child.returncode==0 else 'failed',exit_code=child.returncode,updated=time.time())
    atomic(run/'run.json',data)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['start','run','status','stop'])
    p.add_argument('--run',type=Path);p.add_argument('--reference',type=Path)
    p.add_argument('--phase',choices=['pilot','main'],default='pilot');p.add_argument('--iterations',type=int,default=1000)
    p.add_argument('--num-envs',type=int,default=64);p.add_argument('--resume-from',type=Path)
    p.add_argument('--evidence',type=Path)
    p.add_argument('--task-kind',choices=['motion','physical_ball_v2'],default='motion')
    p.add_argument('--physical-config',type=Path)
    a=p.parse_args()
    if a.command=='start':
        if not a.reference or not a.reference.is_file():p.error('Need a prepared official-model reference')
        if LATEST.exists():
            previous=Path(json.loads(LATEST.read_text())['run']);d=json.loads((previous/'run.json').read_text())
            if alive(d.get('pid'),previous):p.error('A new-reference learning run is active')
        if a.phase=='main':
            if not a.evidence or not a.evidence.is_file():p.error('Main learning requires physical qualification evidence')
            evidence=json.loads(a.evidence.read_text())
            digest=hashlib.sha256(a.reference.read_bytes()).hexdigest()
            results=evidence.get('results',[])
            if not (evidence.get('qualified') is True and evidence.get('trials',0)>=3
                and len(results)==evidence['trials'] and evidence.get('reference_sha256')==digest
                and all(r.get('reference_qualified_trial') is True and not r.get('ever_fell',True)
                    and r.get('max_skill_root_support_force',r.get('max_root_support_force',1))<1e-6 for r in results)):
                p.error('Evidence must contain at least 3 passing unsupported physical trials for this exact reference')
        run=HERE/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_new_reference_'+a.phase)
        (run/'references').mkdir(parents=True)
        import shutil
        shutil.copyfile(a.reference,run/'references/training_sequence_50hz.npz')
        shutil.copyfile(a.reference,run/'references/single_touch_50hz.npz')
        atomic(run/'references/corrections.json',dict(cycle_start_frames=[0]))
        if a.evidence:shutil.copyfile(a.evidence,run/'physical_evidence.json')
        initialization={}
        if a.resume_from and a.resume_from.with_suffix('.json').is_file():
            initialization=json.loads(a.resume_from.with_suffix('.json').read_text())
        atomic(run/'run.json',dict(state='starting',phase=a.phase,iterations=a.iterations,num_envs=a.num_envs,
            created=datetime.now(timezone.utc).isoformat(),task_kind=a.task_kind,physical_task=json.loads(a.physical_config.read_text()) if a.physical_config else {},reference=str(a.reference.resolve()),
            reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
            resume_from=str(a.resume_from.resolve()) if a.resume_from else None,
            initial_resume_from=str(a.resume_from.resolve()) if a.resume_from else None,
            fresh_policy=not bool(a.resume_from),old_dribble_teacher=False,
            old_kick_checkpoint=bool(initialization.get('actor_initialization')),old_reference_used=False,
            initialization_provenance=initialization,all_actor_parameters_trainable=True,
            training_kind='physical ball delivery/contact/recovery PPO; actor IMU/encoders only' if a.task_kind=='physical_ball_v2' else 'new-reference motion-skill PPO; ball delivery validated separately in native competition map'))
        atomic(LATEST,dict(run=str(run)))
        with (run/'pipeline.log').open('w') as log:
            child=subprocess.Popen([str(PYTHON),'-u',str(HERE/'train_touch.py'),'run','--run',str(run)],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        if a.phase=='main':
            with (run/'watch.log').open('w') as watch:
                subprocess.Popen([str(PYTHON),'-u',str(HERE/'watch_training.py'),'--run',str(run)],stdin=subprocess.DEVNULL,stdout=watch,stderr=subprocess.STDOUT,start_new_session=True)
        print('Started',a.phase,'PID',child.pid,'\nRun:',run);return
    run=a.run or Path(json.loads(LATEST.read_text())['run'])
    if a.command=='run':worker(run);return
    d=json.loads((run/'run.json').read_text())
    if a.command=='stop':
        (run/'STOP').touch()
        if alive(d.get('pid'),run):os.kill(d['pid'],signal.SIGTERM)
        return
    watch=run/'watch.json'
    if watch.exists():d['physical_validation']=json.loads(watch.read_text())
    print(json.dumps(dict(run=str(run),alive=alive(d.get('pid'),run),**d),indent=2))

if __name__=='__main__':main()
