"""Kicks use the 50 Hz encoder stream and the closest available 100 Hz IMU sample."""
from collections import deque
import math
import numpy as np


def supported_shot_handoff(start, tick, imu_sample, stance):
    """Check for a level pair of soles and bounded body motion after contact."""
    if not 9.22 - 1e-6 <= tick - start <= 9.32 + 1e-6 or not stance or imu_sample is None:
        return False
    stamp, gyro, rotation = imu_sample
    sole_difference = stance.get('sole_height_difference_m', math.inf)
    tilt = math.degrees(math.acos(float(np.clip(rotation.as_matrix()[2, 2], -1, 1))))
    return (abs(tick - stamp) <= .012 and
            start + 8.85 <= stance['time'] <= tick and tick - stance['time'] <= .32 and
            sole_difference <= .025 and tilt <= 12. and np.linalg.norm(gyro) <= 1.25)


class KickFeedback:
    def __init__(self):
        self.imu = deque(maxlen=8)
        self.release = None
        self.last = self.quiet_start = None
        self.rejections = {}
        self.latest = {}

    def closest(self, stamp):
        if not self.imu:
            return None
        sample = min(self.imu, key=lambda x: abs(x[0] - stamp))
        return sample if abs(sample[0] - stamp) <= .012 else None

    def observe(self, stamp, velocity):
        if self.release is None or stamp <= self.release or (self.last is not None and stamp <= self.last):
            return
        sample = self.closest(stamp)
        reject = None
        if self.last is not None and stamp - self.last > .045:
            reject = 'encoder_gap'
        elif sample is None:
            reject = 'imu_gap'
        else:
            _, gyro, rotation = sample
            tilt = math.degrees(math.acos(float(np.clip(rotation.as_matrix()[2,2], -1, 1))))
            speed = float(np.linalg.norm(gyro))
            joint_speed = float(np.linalg.norm(velocity))
            self.latest = dict(tilt_deg=tilt, gyro_rad_s=speed, joint_speed_norm=joint_speed)
            if not all(map(math.isfinite, self.latest.values())):
                reject = 'invalid'
            elif tilt > 10.:
                reject = 'tilt'
            elif speed > .15:
                reject = 'angular_velocity'
            elif joint_speed > 1.5:
                reject = 'joint_velocity'
        self.last = stamp
        if reject:
            self.rejections[reject] = self.rejections.get(reject, 0) + 1
            self.quiet_start = None
        elif self.quiet_start is None:
            self.quiet_start = stamp

    @property
    def quiet(self):
        return 0. if self.quiet_start is None else self.last - self.quiet_start
