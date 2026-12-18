"""Sensor-only 50 Hz adapter for the trained G1 kick policy.

Inputs are pelvis gyro/accelerometer and joint encoders. Global position and
simulator body poses are deliberately absent from this interface.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation


class ImuAttitude:
    def __init__(self, acceleration):
        up = np.asarray(acceleration, dtype=float)
        if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1:
            raise ValueError('Initialize IMU attitude while standing still')
        up = up / np.linalg.norm(up)
        axis = np.cross(up, [0, 0, 1])
        angle = np.arccos(np.clip(up[2], -1, 1))
        self.rotation = Rotation.identity() if np.linalg.norm(axis) < 1e-8 else Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle)

    def update(self, gyro, acceleration, dt):
        gyro, acceleration = np.asarray(gyro, float), np.asarray(acceleration, float)
        if not 0 < dt <= .05 or not np.isfinite(np.r_[gyro, acceleration]).all():
            raise ValueError('Invalid IMU update')
        # Gate accelerometer correction during motion; yaw is a local heading,
        # integrated from the gyro, rather than an unavailable world orientation.
        norm = np.linalg.norm(acceleration)
        if abs(norm - 9.81) < .5 and np.linalg.norm(gyro) < .15:
            predicted_up = self.rotation.inv().apply([0, 0, 1])
            gyro = gyro + .2 * np.cross(acceleration / norm, predicted_up)
        self.rotation = self.rotation * Rotation.from_rotvec(gyro * dt)


class KickPolicy:
    def __init__(self, directory):
        directory = Path(directory)
        self.metadata = json.loads((directory / 'metadata.json').read_text())
        model = directory / 'policy.onnx'
        if hashlib.sha256(model.read_bytes()).hexdigest() != self.metadata['policy_sha256']:
            raise ValueError('Policy hash differs from deployment metadata')
        self.names = tuple(self.metadata['joint_names'])
        self.default = np.asarray(self.metadata['default_joint_pos'])
        self.scale = np.asarray(self.metadata['action_scale'])
        self.kp = np.asarray(self.metadata['joint_stiffness'])
        self.kd = np.asarray(self.metadata['joint_damping'])
        with np.load(directory / 'reference_50hz.npz', allow_pickle=False) as source:
            if source['joint_names'].tolist() != list(self.names) or float(source['fps'].item()) != 50:
                raise ValueError('Reference joint order/frequency mismatch')
            self.reference_q = source['joint_pos'].copy()
            self.reference_v = source['joint_vel'].copy()
            bodies = source['body_names'].tolist()
            self.reference_torso = Rotation.from_quat(source['body_quat_w'][:, bodies.index('torso_link')][:, [1, 2, 3, 0]])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
        if self.session.get_inputs()[0].shape != [1, 154] or self.session.get_outputs()[0].shape != [1, 29]:
            raise ValueError('Expected 154 observations / 29 actions')
        self.input_name = self.session.get_inputs()[0].name
        self.last_action = np.zeros(29, np.float32)
        self.waist = [self.names.index(n) for n in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')]
        self.heading = Rotation.identity()

    def start(self, pelvis_rotation):
        self.last_action[:] = 0
        # The reference is canonicalized to initial pelvis yaw zero.
        matrix = pelvis_rotation.as_matrix()
        self.heading = Rotation.from_euler('z', np.arctan2(matrix[1, 0], matrix[0, 0]))

    def target(self, frame, positions, velocities, gyro, pelvis_rotation):
        q, qd = np.asarray(positions, float), np.asarray(velocities, float)
        if q.shape != (29,) or qd.shape != (29,):
            raise ValueError('Need all 29 joint encoders in metadata order')
        yaw, roll, pitch = q[self.waist]
        torso = pelvis_rotation * Rotation.from_euler('z', yaw) * Rotation.from_euler('x', roll) * Rotation.from_euler('y', pitch)
        index = min(int(frame), len(self.reference_q)-1)
        reference_torso = self.heading * self.reference_torso[index]
        relative = (torso.inv() * reference_torso).as_matrix()[:, :2].reshape(6)
        velocity = self.reference_v[index] if frame < len(self.reference_q) else np.zeros(29)
        observation = np.concatenate((self.reference_q[index], velocity, relative,
                                      gyro, q-self.default, qd, self.last_action)).astype(np.float32)
        if observation.shape != (154,) or not np.isfinite(observation).all():
            raise ValueError('Invalid policy observation')
        action = self.session.run(None, {self.input_name: observation[None]})[0][0]
        if not np.isfinite(action).all():
            raise FloatingPointError('Non-finite policy output')
        self.last_action[:] = action
        return self.default + self.scale * action
