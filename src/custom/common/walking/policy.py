"""Sensor front end for the supplied G1 29-DoF network. All times are sensor seconds."""
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

# Joint order, scale and gains of the supplied g1_29dof_velocity.onnx contract.
JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

DEFAULT_POS = np.array(
    [-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0,
     0, 0, 0, 0.35, 0.18, 0, 0.87, 0, 0, 0,
     0.35, -0.18, 0, 0.87, 0, 0, 0], dtype=float,
)
KP = np.array(
    [40.179, 99.098, 40.179, 99.098, 28.501, 28.501,
     40.179, 99.098, 40.179, 99.098, 28.501, 28.501,
     40.179, 28.501, 28.501,
     14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778,
     14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778], dtype=float,
)
KD = np.array(
    [2.558, 6.309, 2.558, 6.309, 1.814, 1.814,
     2.558, 6.309, 2.558, 6.309, 1.814, 1.814,
     2.558, 1.814, 1.814,
     0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068,
     0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068], dtype=float,
)
ACTION_SCALE = np.array(
    [0.548, 0.351, 0.548, 0.351, 0.439, 0.439,
     0.548, 0.351, 0.548, 0.351, 0.439, 0.439,
     0.548, 0.439, 0.439,
     0.439, 0.439, 0.439, 0.439, 0.439, 0.075, 0.075,
     0.439, 0.439, 0.439, 0.439, 0.439, 0.075, 0.075], dtype=float,
)

NOMINAL_DT = 0.002
CONTROL_DECIMATION = 10
POLICY_DT = NOMINAL_DT * CONTROL_DECIMATION
GAIT_PERIOD = 0.6
NUM_OBS = 98

CUSTOM = Path(__file__).resolve().parents[2]
MODEL = CUSTOM.parent / "environment/robots/control/g1/walking/g1_29dof_velocity.onnx"
VELOCITY_TOPIC = "/haic/walk/cmd_vel"
SLEW = np.array([1.2, 1.2, 2.4]) * POLICY_DT
MAX_SENSOR_SKEW = 0.015
MAX_COMMAND_AGE = 0.35


def vec(values, size):
    value = np.asarray(values, dtype=float)
    if value.shape != (size,) or not np.all(np.isfinite(value)):
        raise ValueError(f"Expected {size} finite values")
    return value


def load_policy():
    import onnxruntime as ort

    cfg = yaml.safe_load((CUSTOM / "robot.yaml").read_text())["walking"]
    limits = [cfg["max_vel"][key] for key in ("vx", "vy", "wz")]
    path = (CUSTOM / cfg["policy"]).resolve() if cfg.get("policy") else MODEL
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    src, dst = session.get_inputs()[0], session.get_outputs()[0]
    if src.shape != [1, NUM_OBS] or dst.shape != [1, len(JOINTS)]:
        raise ValueError("Walking policy must map 98 observations to 29 actions")

    def infer(obs):
        return session.run([dst.name], {src.name: obs[None]})[0][0]

    vec(infer(np.zeros(NUM_OBS, dtype=np.float32)), 29)
    return SensorWalk(infer, limits)


class SensorWalk:
    def __init__(self, infer, limits):
        self.infer = infer
        self.limits = vec(limits, 3)
        if np.any(self.limits <= 0):
            raise ValueError("Invalid walking velocity limit")
        self.n = 0
        self.reset()

    def reset(self):
        self.view_t = None
        self.rotation = None
        self.imu_t = self.joint_t = self.command_t = None
        self.omega = self.goal = np.zeros(3)
        self._stand()

    def _stand(self):
        self.cmd = np.zeros(3)
        self.action = np.zeros(29, np.float32)
        self.phase = 0.
        self.active = False

    def set_command(self, vx, vy, wz):
        self.goal = np.clip(vec([vx, vy, wz], 3), -self.limits, self.limits)
        self.command_t = self.imu_t

    def read_imu(self, t, gyro, accel):
        if not np.isfinite(t):
            raise ValueError("Invalid IMU stamp")
        gyro, accel = vec(gyro, 3), vec(accel, 3)
        if self.imu_t is not None:
            dt = t - self.imu_t
            if dt == 0:
                return
            if dt < 0 or dt > .05:
                self.reset()
        norm = np.linalg.norm(accel)
        if self.rotation is None:
            # Initialize tilt only from a plausible stationary gravity sample.
            if abs(norm - 9.81) > 1.0 or np.linalg.norm(gyro) > .4:
                return
            up = accel / norm
            axis = np.cross(up, [0., 0., 1.])
            mag = np.linalg.norm(axis)
            if up[2] <= 0:
                return
            self.rotation = (Rotation.identity() if mag < 1e-8 else
                             Rotation.from_rotvec(axis / mag * np.arccos(np.clip(up[2], -1, 1))))
        else:
            rate = gyro
            if abs(norm - 9.81) < .5 and np.linalg.norm(gyro) < .15:
                predicted = self.rotation.inv().apply([0., 0., 1.])
                rate = gyro + .2 * np.cross(accel / norm, predicted)
            self.rotation = self.rotation * Rotation.from_rotvec(rate * dt)
        self.imu_t, self.omega = t, gyro.copy()

    def steady_view(self):
        # A short lease keeps the torso balanced during a camera exposure.
        self.view_t = self.imu_t

    def read_encoders(self, t, positions, velocities):
        if not np.isfinite(t):
            raise ValueError("Invalid encoder stamp")
        if self.joint_t is not None:
            delta = t - self.joint_t
            if delta < 0 or delta >= .18:
                self.reset()
                return None
            if delta < .01:
                return None
        if self.imu_t is None or abs(t - self.imu_t) > MAX_SENSOR_SKEW:
            return None
        self.joint_t = t
        if self.command_t is None or t - self.command_t > MAX_COMMAND_AGE:
            self.goal = np.zeros(3)
        self.cmd += np.clip(self.goal - self.cmd, -SLEW, SLEW)
        speed = np.linalg.norm(self.cmd)
        viewing = self.view_t is not None and 0 <= t - self.view_t <= .35
        if speed <= .001 and np.linalg.norm(self.goal) <= .001 and not viewing:
            if self.active:
                self._stand()
            return None
        self.phase = (self.phase + POLICY_DT / GAIT_PERIOD) % 1.
        angle = 2 * np.pi * self.phase
        phase = (np.sin(angle), np.cos(angle)) if speed >= .1 else (0., 0.)
        gravity = self.rotation.inv().apply([0., 0., -1.])
        obs = np.concatenate((self.omega, gravity, self.cmd, phase,
                              vec(positions, 29) - DEFAULT_POS,
                              vec(velocities, 29), self.action)).astype(np.float32)
        if obs.shape != (NUM_OBS,) or not np.isfinite(obs).all():
            raise ValueError("Invalid walking observation")
        self.action[:] = vec(self.infer(obs), 29)
        if not np.isfinite(self.action).all():
            raise ValueError("Invalid walking action")
        self.n += 1
        self.active = True
        return DEFAULT_POS + ACTION_SCALE * self.action
