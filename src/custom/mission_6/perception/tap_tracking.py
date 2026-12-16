"""Keep the Mission 6 frame across a tap without changing global ROS TF."""
from collections import deque
import json
import numpy as np
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from tf2_ros import TransformException

from haic_navigation.geometry import matrix_pose, scan_points, se2_matrix
from haic_navigation.tracking_pause import pause_tracking, resume_tracking


def timestamp(message):
    t = message.header.stamp
    return t.sec + 1e-9*t.nanosec


class TapTracking:
    """All methods are called under SoccerPerception.lock."""
    def __init__(self, output):
        self.log = output/'tap_tracking.jsonl'
        self.scans = deque(maxlen=12)
        self.accepted = deque(maxlen=12)
        self.raw = {}
        self.offset = np.eye(3)
        self.anchor = None
        self.local_epoch = None
        self.resume_at = 0.
        self.last_try = None
        self.gaps = 0
        self.proposal = None
        self.revision = 0

    def record(self, event, **fields):
        with self.log.open('a') as stream:
            stream.write(json.dumps(dict(event=event, raw_epoch=self.raw.get('epoch'),
                                         gaps=self.gaps, **fields))+'\n')

    def scan_pose(self, buffer, scan):
        tf = buffer.lookup_transform('odom', scan.header.frame_id,
                                     Time.from_msg(scan.header.stamp)).transform
        q = tf.rotation
        rot = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        return se2_matrix([tf.translation.x, tf.translation.y, np.arctan2(rot[1,0],rot[0,0])])

    def candidates(self, start, end):
        # Exact odom stamps avoid TF interpolation across an origin reset.
        for scan in reversed(self.scans):
            t = timestamp(scan)
            if start <= t <= end and any(abs(t-u)<1e-5 for u in self.accepted):
                yield t, scan

    def pause(self, buffer, start, duration):
        if self.anchor is not None or not self.raw.get('ready') or not 0 < duration <= 8.:
            return False
        self.gaps = 0
        for t, scan in self.candidates(max(start-.45, self.raw['epoch_start_sim_sec']), start):
            try:
                pose = self.offset @ self.scan_pose(buffer, scan)
                self.anchor = pause_tracking(scan_points(scan,600), pose, t)
            except (ValueError,TransformException):
                continue
            self.resume_at = start + duration + .65
            self.last_try = self.proposal = None
            self.revision += 1
            self.record('paused', t=t, start=start, resume_at=self.resume_at)
            return True
        self.record('no_anchor', start=start)
        return False

    def update(self, status):
        """Only bridge a tracking gap in the same process during an armed tap."""
        previous = self.raw.get('epoch')
        current = status['epoch']
        self.raw = status
        if previous and previous != current:
            self.accepted.clear()
            self.scans.clear()
            if (self.anchor is not None
                    and status.get('epoch_reason')=='TRACKING_GAP_NEW_ODOM_EPOCH'
                    and previous.rsplit(':',1)[0]==current.rsplit(':',1)[0]
                    and self.anchor[2]<status['epoch_start_sim_sec']<=self.resume_at+1.):
                self.gaps += 1
                self.proposal = None
                self.record('gap', t=status['epoch_start_sim_sec'])
            else:
                self.discard(status.get('epoch_reason'))
        if self.local_epoch is None:
            self.local_epoch = current
        return self.status()

    def status(self):
        result = dict(self.raw, raw_epoch=self.raw.get('epoch'), epoch=self.local_epoch)
        if self.anchor is not None:
            result.update(ready=False, state='TAP_TRACKING_PAUSED')
        return result

    def discard(self, reason):
        self.record('discarded', reason=reason)
        self.anchor = self.proposal = None
        self.local_epoch = self.raw.get('epoch')
        self.offset = np.eye(3)
        self.revision += 1

    def resume(self, buffer, now, gyro):
        if self.anchor is None:
            return
        if now > self.resume_at+1. or now < self.anchor[2]-.1:
            # No reset happened: the previous offset is still valid.
            if self.gaps:
                self.discard('no_verified_match')
            else:
                self.record('unchanged_odom', t=now)
                self.anchor = self.proposal = None
                self.revision += 1
            return
        if now < self.resume_at or not self.raw.get('ready') or np.linalg.norm(gyro)>.35:
            return
        for t, scan in self.candidates(max(self.resume_at, now-.4, self.raw['epoch_start_sim_sec']), now+.01):
            if self.last_try is not None and t<=self.last_try:
                break
            try:
                pose = self.scan_pose(buffer, scan)
                candidate, metrics = resume_tracking(self.anchor, scan_points(scan,600), pose, t)
            except (TransformException, ValueError):
                continue
            self.last_try = t
            if candidate is None:
                self.record('rejected', t=t, **metrics)
                self.proposal = None
                return
            if self.proposal is not None:
                delta = matrix_pose(np.linalg.inv(self.proposal) @ candidate)
                if np.linalg.norm(delta[:2])<.035 and abs(delta[2])<.025:
                    self.offset = candidate
                    self.anchor = self.proposal = None
                    self.revision += 1
                    self.record('resumed', t=t, local_from_odom=matrix_pose(candidate).tolist(), **metrics)
                    return
            self.proposal = candidate
            self.record('candidate', t=t, **metrics)
            return
