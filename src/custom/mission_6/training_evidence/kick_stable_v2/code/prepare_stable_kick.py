#!/usr/bin/env python3
"""Build a grounded, slower kick plus standing return and 3 continuous cycles."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from reference import validate_reference

HERE = Path(__file__).resolve().parent
PROJECT_SRC = HERE.parents[2]
ROBOT_XML = PROJECT_SRC/'environment/robots/mujoco/g1/models/g1_dex_sensors_missions.xml'
WALK = np.array([-.1,0,0,.3,-.2,0,-.1,0,0,.3,-.2,0,0,0,0,
                 .35,.18,0,.87,0,0,0,.35,-.18,0,.87,0,0,0])


def interpolate(qpos, times):
    source = np.arange(len(qpos))/50.
    result = np.column_stack([np.interp(times,source,qpos[:,i]) for i in range(36)])
    result[:,3:7] = Slerp(source,Rotation.from_quat(qpos[:,[4,5,6,3]]))(times).as_quat()[:,[3,0,1,2]]
    return result


def blend(a,b,frames):
    u = np.linspace(0,1,frames)
    weights = 10*u**3-15*u**4+6*u**5
    out = a[None]+weights[:,None]*(b-a)[None]
    out[:,3:7] = Slerp([0,1],Rotation.from_quat(np.array([a,b])[:,[4,5,6,3]]))(weights).as_quat()[:,[3,0,1,2]]
    return out


def ground(qpos, model):
    data = mujoco.MjData(model)
    feet = [i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name in
            ('left_ankle_roll_link','right_ankle_roll_link') and model.geom_contype[i]
            and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE]
    if len(feet)<8:
        raise ValueError('Expected official G1 spherical foot collision geoms')
    minimum=[]
    for pose in qpos:
        data.qpos[:]=pose
        mujoco.mj_forward(model,data)
        minimum.append(np.min(data.geom_xpos[feet,2]-model.geom_size[feet,0]))
    correction=gaussian_filter1d(-np.asarray(minimum),sigma=2,mode='nearest')
    if np.max(abs(correction))>.12:
        raise ValueError('Foot grounding would change root height by more than 12cm')
    out=qpos.copy()
    out[:,2]+=correction
    return out,dict(max_abs_root_z_correction_m=float(abs(correction).max()),
                    correction_method='smooth minimum foot sole Z; one support foot, no jumping')


def build(source,model):
    original=np.asarray(source['qpos'],float)
    if original.shape[1]!=36 or float(np.asarray(source['fps']).item())!=50:
        raise ValueError('Expected a 50Hz G1 qpos input')
    duration=(len(original)-1)/50
    times=np.linspace(0,duration,round(duration*1.25*50)+1)
    slow=interpolate(original,times)
    initial=np.r_[0.,0.,.79,1.,0.,0.,0.,WALK]
    end=slow[-1].copy()
    matrix=Rotation.from_quat(end[[4,5,6,3]]).as_matrix()
    yaw=float(np.arctan2(matrix[1,0],matrix[0,0]))
    end[3:7]=Rotation.from_euler('z',yaw).as_quat()[[3,0,1,2]]
    end[2]=.79
    end[7:]=WALK
    single=np.concatenate((np.tile(initial,(30,1)),blend(initial,slow[0],41)[1:],
                           slow[1:],blend(slow[-1],end,41)[1:]))
    single,ground_report=ground(single,model)
    # End at exactly the same standing sole height; smooth filtering at a
    # finite clip edge otherwise leaves a tiny discontinuity at the next kick.
    u=np.linspace(0,1,40)
    single[-40:,2]+=(10*u**3-15*u**4+6*u**5)*(single[0,2]-single[-1,2])
    cycle=np.concatenate((single,np.tile(single[-1],(250,1))))
    repeated=[]
    offset=np.zeros(2)
    heading=Rotation.identity()
    for _ in range(3):
        poses=cycle.copy()
        poses[:,:3]=heading.apply(poses[:,:3])
        poses[:,:2]+=offset
        poses[:,3:7]=(heading*Rotation.from_quat(poses[:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
        repeated.append(poses)
        offset=poses[-1,:2].copy()
        heading=heading*Rotation.from_euler('z',yaw)
    sequence=np.concatenate(repeated)
    return single,sequence,dict(single_frames=len(single),hold_frames=250,cycle_frames=len(cycle),
           cycles=3,single_seconds=len(single)/50,training_seconds=len(sequence)/50,
           speed_factor=.8,transition_seconds=.8,initial_stand_seconds=.6,
           cycle_start_frames=[i*len(cycle) for i in range(3)],**ground_report)


def prepare(output,lab_root):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    model=mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    source_path=HERE/'references/robonaldo/prepared/g1_qpos.npz'
    with np.load(source_path,allow_pickle=False) as archive:
        single,sequence,report=build(archive,model)
        names=archive['joint_names'].copy()
    for name,qpos in [('single_kick',single),('training_sequence',sequence)]:
        raw,full=output/(name+'_qpos.npz'),output/(name+'_50hz.npz')
        np.savez_compressed(raw,qpos=qpos.astype(np.float32),fps=50.,joint_names=names)
        subprocess.run([sys.executable,str(Path(lab_root)/'scripts/04_prepare_mjlab_motion.py'),
                        '--input',str(raw),'--output',str(full),'--xml',str(ROBOT_XML),'--fps','50'],check=True)
        validate_reference(full,model,require_prepared=True)
    report.update(robot_xml=str(ROBOT_XML),robot_xml_sha256=hashlib.sha256(ROBOT_XML.read_bytes()).hexdigest(),
                  mass_kg=float(model.body_mass.sum()),body_count=model.nbody-1,
                  source=str(source_path),source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest())
    (output/'corrections.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--lab-root',type=Path,default=Path.home()/'lecture/lab-session-omen5060')
    args=parser.parse_args()
    print(json.dumps(prepare(args.output,args.lab_root),indent=2))
