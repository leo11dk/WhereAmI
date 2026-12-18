"""Blocking mission-facing kick() using the official ROS sensor/command topics.

The MissionRunner owns ROS initialization and spinning. Call kick() from the
mission's run thread, while its sensor callbacks keep running in the executor.
"""
from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import threading
import time

import numpy as np

from .kick_feedback import KickFeedback, supported_shot_handoff
from .kick_policy import ImuAttitude, KickPolicy


@dataclass(frozen=True)
class KickResult:
    succeeded: bool
    reason: str
    seconds: float
    commands_sent: int
    skipped_frames: int
    max_command_gap_sec: float
    start_sim_sec: float | None
    end_sim_sec: float | None
    release_sim_sec: float | None


def motion_interrupted(reason):
    """Classify transient command/input failures that can be checked after release."""
    return reason.partition(':')[0] in {
        'ready_timeout', 'tap_sensor_sync_timeout', 'kick_sensor_sync_timeout',
        'sensor_command_gap', 'imu_time_gap', 'wall_timeout', 'release_clock_timeout',
    }


def stamp_seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec)*1e-9


# Only the tested sync60 policy has a verified post-contact handoff at 4.60 s.
SYNC60_SHA = 'ad1d7be8009e19c44e76b069e47f29702d761af368c41f0cd793565ca3622e59'

STABLE_KICK_SHA = 'a055944446cafc1d3b33f5c724490d72c1e1bbf20d5cbd56b89458c86f28be34'

def command_duration(policy, hold_seconds, *, tap, recovery):
    duration = len(policy.reference_q)*.02 + hold_seconds
    if tap and recovery:
        if policy.metadata.get('policy_sha256') != SYNC60_SHA:
            raise ValueError('Early handoff requires the validated sync60 policy')
        return min(duration, 4.60)
    return duration


class KickController:
    def __init__(self, node, model_dir=None):
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Imu, JointState
        from std_msgs.msg import Empty, String

        self.node = node
        self.policy = KickPolicy(model_dir or Path(__file__).parent/'models/kick_stable_v2')
        self._JointState, self._String = JointState, String
        self._cv = threading.Condition()
        self._call_lock = threading.Lock()
        self._group = MutuallyExclusiveCallbackGroup()
        self._clock = self._clock_message = None
        self._joints = self._imu = None
        self._samples = deque(maxlen=250)
        self._attitude = None
        self._fault = None
        self.targets = []
        self.synchronized_tap = self.policy.metadata.get('synchronized_tap', False)
        self.trace = None  # Optional practice-only sensor recorder
        self._active = False
        self._feedback = None
        self._command = node.create_publisher(JointState, '/g1/joint_command', 10)
        self._gains = node.create_publisher(JointState, '/g1/joint_gains', 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._status = node.create_publisher(String, '/haic/kick_status', latched)
        self._subscriptions = [
            node.create_subscription(Clock, '/clock', self._on_clock, qos_profile_sensor_data, callback_group=self._group),
            node.create_subscription(Imu, '/imu', self._on_imu, qos_profile_sensor_data, callback_group=self._group),
            node.create_subscription(JointState, '/joint_states', self._on_joints, qos_profile_sensor_data, callback_group=self._group),
            node.create_subscription(Empty, '/g1/respawned', self._on_respawn, 10, callback_group=self._group),
        ]

    def _on_clock(self, message):
        with self._cv:
            stamp = stamp_seconds(message.clock)
            if self._active and self._clock is not None and stamp < self._clock-.001:
                self._fault = 'simulation_clock_reset'
            self._clock, self._clock_message = stamp, message.clock
            self._cv.notify_all()

    def _on_imu(self, message):
        stamp = stamp_seconds(message.header.stamp)
        gyro = np.array([message.angular_velocity.x,message.angular_velocity.y,message.angular_velocity.z])
        accel = np.array([message.linear_acceleration.x,message.linear_acceleration.y,message.linear_acceleration.z])
        if not np.isfinite(np.r_[gyro,accel,stamp]).all():
            return
        with self._cv:
            if self._imu is not None and self._attitude is not None:
                dt = stamp-self._imu[0]
                if dt > 1e-6:
                    try:
                        self._attitude.update(gyro,accel,dt)
                    except ValueError:
                        if self._active: self._fault = 'imu_time_gap'
                elif dt < -.001 and self._active:
                    self._fault = 'imu_clock_reset'
            if self._feedback is not None and self._attitude is not None:
                self._feedback.imu.append((stamp,gyro,self._attitude.rotation))
            self._imu = (stamp,gyro,accel,time.monotonic())
            self._samples.append((stamp,gyro.copy(),accel.copy()))
            self._cv.notify_all()

    def _on_joints(self, message):
        names = {name.rsplit('/',1)[-1]: i for i,name in enumerate(message.name)}
        if not all(name in names for name in self.policy.names):
            return
        indexes = [names[name] for name in self.policy.names]
        if not indexes or max(indexes) >= min(len(message.position),len(message.velocity)):
            return
        q, qd = np.asarray(message.position)[indexes], np.asarray(message.velocity)[indexes]
        if not np.isfinite(np.r_[q,qd]).all():
            return
        with self._cv:
            if (self.trace is not None and self._attitude is not None and self._imu is not None
                    and (self._active or not self.targets or self._imu[0] - self.targets[-1][0] < 5.)):
                self.trace.append((stamp_seconds(message.header.stamp), self._imu[0], *self._imu[1],
                                   *self._attitude.rotation.as_quat(), *q, *qd))
            self._joints = (stamp_seconds(message.header.stamp),q.copy(),qd.copy(),time.monotonic())
            if self._feedback is not None:
                self._feedback.observe(self._joints[0],qd)
            self._cv.notify_all()

    def _on_respawn(self, _message):
        with self._cv:
            if self._active or self._feedback is not None: self._fault = 'robot_respawned'
            self._attitude = None
            self._samples.clear()
            self._cv.notify_all()

    def _state(self, name, **values):
        import rclpy
        if rclpy.ok():
            self._status.publish(self._String(data=json.dumps(dict(state=name,**values))))

    def _ready(self):
        if self._clock is None or self._joints is None or self._imu is None:
            return False
        if (time.monotonic()-self._joints[3] > .5 or time.monotonic()-self._imu[3] > .5
                or self._clock-self._joints[0] > .1 or self._clock-self._imu[0] > .05):
            return False
        recent = [x for x in self._samples if self._imu[0]-x[0] <= .8]
        if len(recent) < 30 or recent[-1][0]-recent[0][0] < .5:
            return False
        gyro,accel = np.array([x[1] for x in recent]),np.array([x[2] for x in recent])
        if np.linalg.norm(gyro,axis=1).max() > .3 or np.std(accel,axis=0).max() > .8:
            return False
        if np.linalg.norm(self._joints[2]) > 1.5:
            return False
        return self._command.get_subscription_count() > 0 and self._gains.get_subscription_count() > 0

    def kick(self, *, hold_seconds=5., ready_timeout=30., wall_timeout=90.):
        """Execute one complete kick and hold, then return joints to walking.

        Returns KickResult; it reports execution status, not a scored goal.
        Requires a standing robot and the runner's background ROS executor.
        """
        if not all(math.isfinite(v) for v in (hold_seconds,ready_timeout,wall_timeout)) or hold_seconds < 0 or min(ready_timeout,wall_timeout) <= 0:
            raise ValueError('Invalid kick timeout/hold settings')
        if not self._call_lock.acquire(blocking=False):
            raise RuntimeError('A kick is already running on this mission')
        start = end = last_send = None
        sent = skipped = 0
        max_gap = 0.
        reason = 'ready_timeout'
        succeeded = False
        early_handoff = False
        try:
            self.node.stop()
            tap = getattr(self.node, '_tap_controller', None) is self
            params = getattr(self.node, 'params', {})
            recovery = bool(params.get('balance_recovery', False))
            duration = command_duration(self.policy,hold_seconds,tap=tap,recovery=recovery)
            encoder_driven = not tap and not self.synchronized_tap
            visual = getattr(self.node, '_sensor_behaviour', None)
            check_handoff = (encoder_driven and recovery and visual is not None
                             and params.get('shot_balance_handoff', False)
                             and self.policy.metadata.get('policy_sha256') == STABLE_KICK_SHA)
            synchronized = self.synchronized_tap or recovery or encoder_driven
            self._state('PREPARING')
            deadline = time.monotonic()+ready_timeout
            with self._cv:
                self._attitude = None
                self._fault = None
                self._feedback = KickFeedback() if encoder_driven else None
                while not self._ready():
                    if time.monotonic() >= deadline:
                        raise TimeoutError('ready_timeout: need fresh IMU/encoders, a stationary robot and command subscribers')
                    self.node.stop()
                    self._cv.wait(.05)
                accel = np.mean([x[2] for x in self._samples if self._imu[0]-x[0] <= .5],axis=0)
                self._attitude = ImuAttitude(accel)
                self.policy.start(self._attitude.rotation)
                start = self._clock
                if synchronized:
                    # Begin on the next encoder tick, not on an arbitrary /clock tick.
                    initial = self._joints[0]
                    skew = .012 if encoder_driven else .001
                    while self._joints[0] <= initial + .001 or self._imu[0] < self._joints[0] - skew:
                        if time.monotonic() >= deadline or self._fault:
                            raise TimeoutError('kick_sensor_sync_timeout' if encoder_driven else 'tap_sensor_sync_timeout')
                        self._cv.wait(.005)
                    start = self._joints[0]
                self._active = True
            gain = self._JointState()
            gain.name = list(self.policy.names)
            gain.position, gain.velocity = self.policy.kp.tolist(),self.policy.kd.tolist()
            self._gains.publish(gain)
            self._state('RUNNING',start_sim_sec=start,duration_sec=duration,
                        motion='tap' if tap else 'kick')
            deadline = time.monotonic()+wall_timeout
            previous_frame = -1
            while True:
                with self._cv:
                    if self._fault:
                        raise RuntimeError(self._fault)
                    if time.monotonic() >= deadline:
                        raise TimeoutError('wall_timeout')
                    now = self._clock
                    # Only a new encoder tick can advance a shot. /clock is still
                    # authoritative for disconnects and watchdog deadlines.
                    tick = self._joints[0] if encoder_driven else now
                    frame = round((tick-start)/.02) if encoder_driven else int((tick-start)/.02+1e-6)
                    if encoder_driven and now-(last_send if last_send is not None else start) > .100001:
                        raise RuntimeError('sensor_command_gap:'+str(self._input_ages()))
                    if tick-start >= duration - 1e-8:
                        end = now
                        break
                    if frame <= previous_frame:
                        self._cv.wait(.005)
                        continue
                    # Rendering can pause simulated time, and /clock can arrive
                    # before the corresponding IMU/encoder callbacks. Wait for
                    # those inputs before advancing the policy frame.
                    if not encoder_driven and last_send is not None and now-last_send > .10:
                        raise RuntimeError('sensor_command_gap:'+str(self._input_ages()))
                    if not encoder_driven and not self._ready_inputs():
                        self._cv.wait(.005)
                        continue
                    if encoder_driven:
                        # A clock callback can precede either sensor, especially under rendering load.
                        # Do not queue old commands or wait for an exact timestamp match.
                        sample = self._feedback.closest(tick)
                        if sample is None and abs(self._imu[0]-tick) <= .012 and self._attitude is not None:
                            sample = (self._imu[0],self._imu[1],self._attitude.rotation)
                        if sample is None or not -.0021 <= now-tick <= .035:
                            self._cv.wait(.002)
                            continue
                        if check_handoff and supported_shot_handoff(start, tick, sample, visual.status.get('tap_stance')):
                            early_handoff = True
                            end = now
                            break
                    elif synchronized:
                        # /clock is published first. Do not act on the previous
                        # 50 Hz joint sample when its successor is in flight.
                        due = start + frame * .02
                        if min(self._joints[0], self._imu[0]) < due - .003:
                            self._cv.wait(.003)
                            continue
                    positions,velocities = self._joints[1].copy(),self._joints[2].copy()
                    if encoder_driven:
                        imu_stamp,gyro,rotation = sample
                    else:
                        imu_stamp,gyro,rotation = self._imu[0],self._imu[1].copy(),self._attitude.rotation
                    stamp = self._clock_message
                    sensor_times = self._joints[0], imu_stamp
                target = self.policy.target(frame,positions,velocities,gyro,rotation)
                if self.trace is not None:
                    self.targets.append((now, frame, *sensor_times, *target))
                command = self._JointState()
                command.header.stamp = stamp
                command.name,command.position = list(self.policy.names),target.tolist()
                # Repeat gains after discovery; commands alone do not set PD gains.
                if sent < 5 or frame % 50 == 0:
                    self._gains.publish(gain)
                self._command.publish(command)
                if last_send is not None:
                    max_gap = max(max_gap,now-last_send)
                skipped += max(0,frame-previous_frame-1)
                sent += 1
                previous_frame,last_send = frame,now
            succeeded,reason = True,'completed'
        except Exception as exc:
            reason = str(exc)
        finally:
            # No more joint targets: official 0.2 s watchdog releases to walking.
            self.node.stop()
            released = None
            try:
                if last_send is not None:
                    self._state('RELEASING', last_command_sim_sec=last_send, early_handoff=early_handoff)
                    deadline = time.monotonic()+10.
                    with self._cv:
                        while self._clock < last_send+.25 and time.monotonic()<deadline:
                            self._cv.wait(.01)
                        if self._clock >= last_send+.25:
                            released = self._clock
                        elif succeeded:
                            succeeded,reason = False,'release_clock_timeout'
                        if self._fault:
                            succeeded,reason = False,self._fault
                with self._cv:
                    self._active = False
                    if self._feedback is not None:
                        self._feedback.release = released
                    if self.trace is None and self._feedback is None:
                        self._attitude = None
                    end = self._clock if end is None else end
                result = KickResult(succeeded,reason,0. if start is None or end is None else end-start,
                                    sent,skipped,max_gap,start,end,released)
                self._state('SUCCEEDED' if succeeded else 'FAILED',**asdict(result))
            finally:
                self._call_lock.release()
        return result

    def wait_after_kick(self, *, seconds=2., max_sim_seconds=12., wall_timeout=120.):
        """Require continuous upright, low-motion samples after control returns to walking."""
        if not 0 < seconds <= max_sim_seconds or wall_timeout <= 0:
            raise ValueError('Invalid kick recovery window')
        deadline = time.monotonic()+wall_timeout
        with self._cv:
            fb = self._feedback
            if fb is None or fb.release is None:
                return dict(succeeded=False,reason='missing_kick_release')
            reason = 'recovery_wall_timeout'
            while time.monotonic() < deadline:
                self.node.stop()
                if self._fault or fb is not self._feedback:
                    reason = self._fault or 'new_motion'
                    break
                if self._clock-fb.release > max_sim_seconds:
                    reason = 'post_release_not_stationary'
                    break
                if fb.quiet >= seconds-1e-6 and -.02 <= self._clock-fb.last <= .05:
                    reason = 'stable'
                    break
                self._cv.wait(.04)
            return dict(succeeded=reason=='stable', reason=reason, start_sim_sec=fb.release,
                        end_sim_sec=self._clock, quiet_seconds=fb.quiet, last_sample=fb.latest.copy(),
                        rejections=fb.rejections.copy())

    def wait_standing(self, *, seconds=1., max_sim_seconds=12., wall_timeout=120., require_upright=False):
        """Let the bundled walker settle at zero command before any walking."""
        self.node.stop();quiet=None;checked=None;deadline=time.monotonic()+wall_timeout
        with self._cv:
            start=self._clock
            while time.monotonic()<deadline:
                self.node.stop();now=self._clock
                if start is None:start=now
                if start is not None and now-start>max_sim_seconds:break
                if now is None or now==checked:
                    self._cv.wait(.01);continue
                # Do not reset the quiet timer while rendering pauses the clock
                # or the corresponding new sensor callbacks are still pending.
                if self._imu is None or self._joints is None or time.monotonic()-self._imu[3]>.5 or time.monotonic()-self._joints[3]>.5:
                    self._cv.wait(.005);continue
                checked=now
                if self._ready() and (not require_upright or self._upright()):
                    if quiet is None:quiet=now
                    if now-quiet>=seconds:
                        return dict(succeeded=True,start_sim_sec=start,end_sim_sec=now,quiet_seconds=now-quiet)
                else:quiet=None
                self._cv.wait(.02)
        return dict(succeeded=False,reason='post_release_not_stationary',start_sim_sec=start,end_sim_sec=self._clock)

    def planted_shot_joints(self):
        """Read the current leg and waist positions with a fresh upright IMU sample."""
        with self._cv:
            tilt, spin = self._tilt_and_spin()
            if tilt is None or tilt > 15. or spin > .30:
                return None
            support = ['hip' in name or 'knee' in name or 'ankle' in name or 'waist' in name
                       for name in self.policy.names]
            positions, speeds = self._joints[1][support], self._joints[2][support]
            if len(positions) < 12 or np.linalg.norm(speeds) > 1.5:
                return None
            return dict(t=self._clock, joints_rad=positions.tolist())

    def activate_walk_after_interrupted_tap(self, rear_sector, released, check_epoch, *, stop_requested=None):
        """Attempt one short gait activation; callers still require upright recovery."""
        response = dict(attempted=False, reason='no_recent_clear_rear')
        if not rear_sector or rear_sector['rear_clearance_m'] < 1.:
            return response
        if not self._call_lock.acquire(blocking=False):
            return dict(attempted=False, reason='controller_busy')
        started = None
        try:
            deadline = time.monotonic() + 15.
            while time.monotonic() < deadline:
                check_epoch()
                if stop_requested is not None and stop_requested():
                    return dict(attempted=False, reason='stop_requested')
                with self._cv:
                    now = self._clock
                    if now is None or not 0. <= now - rear_sector['time'] <= 4.5:
                        return dict(attempted=False, reason='rear_clearance_expired')
                    if now - released > 2.3:
                        break
                    if now >= released + .20 and self._ready() and not self._fault:
                        angle, _ = self._tilt_and_spin()
                        if angle is not None and angle <= 20.:
                            return dict(attempted=False, reason='already_upright', tilt_deg=angle)
                        if angle is not None and angle <= 30.:
                            started = now
                            attitude = ImuAttitude(self._imu[2])
                            initial_imu_stamp = self._imu[0]
                            break
                    self._cv.wait(.02)
            if started is None:
                return dict(attempted=False, reason='no_stable_lean')
            return self._run_walk_activation(started, attitude, initial_imu_stamp, angle,
                                             check_epoch, stop_requested)
        finally:
            self.node.stop()
            self._call_lock.release()

    def _run_walk_activation(self, started, attitude, imu_stamp, initial_tilt,
                             check_epoch, stop_requested):
        response = dict(attempted=True, reason='pulse_wall_timeout',
                        pulse_start_sim_sec=started, initial_tilt_deg=initial_tilt,
                        final_tilt_deg=initial_tilt, pulse_sim_sec=0., commands_sent=0,
                        dynamic_accel_samples=0, longest_feedback_wait_sec=0., startup_spin_samples=0, tilt_samples=[])
        deadline = time.monotonic() + 7.
        previous_clock = started
        last_command = started - .05
        first_command = None
        imu_at_command = joint_at_command = float('-inf')
        next_trace = started
        spin = 0.
        accel_norm = float(np.linalg.norm(self._imu[2]))
        while time.monotonic() < deadline:
            check_epoch()
            if stop_requested is not None and stop_requested():
                response['reason'] = 'stop_requested'
                break
            with self._cv:
                now = self._clock
                if now is None or now < previous_clock - .001:
                    response['reason'] = 'motion_clock_discontinuity'
                    break
                previous_clock = now
                response['pulse_sim_sec'] = now - started
                if self._fault:
                    response.update(reason='motion_fault', fault=self._fault)
                    break
                if now-started >= .80:
                    response['reason'] = 'pulse_complete'
                    break

                wall = time.monotonic()
                wait_for_feedback = False
                for name, sample in (('imu', self._imu), ('joint', self._joints)):
                    sim_age = now - sample[0]
                    wall_age = wall - sample[3]
                    if not -.02 <= sim_age <= .070001 or wall_age > .65:
                        response.update(reason=f'stale_{name}_feedback',
                                        feedback_sim_age_sec=sim_age, feedback_wall_age_sec=wall_age)
                        break
                    if wall_age > .25:
                        wait_for_feedback = True
                        response['longest_feedback_wait_sec'] = max(response['longest_feedback_wait_sec'],
                                                                    wall_age)
                if response['reason'] != 'pulse_wall_timeout':
                    break
                if wait_for_feedback:
                    # Give a paused simulator time to deliver the next packet.
                    # Never issue a new command until both streams are fresh.
                    self._cv.wait(.02)
                    continue

                for stamp, gyro, acceleration in self._samples:
                    elapsed = stamp - imu_stamp
                    if elapsed <= 1e-6:
                        continue
                    if elapsed > .050001:
                        response.update(reason='imu_samples_discontinuous', imu_gap_sim_sec=elapsed)
                        break
                    attitude.update(gyro, acceleration, min(elapsed, .05))
                    imu_stamp = stamp
                    spin = float(np.linalg.norm(gyro))
                    accel_norm = float(np.linalg.norm(acceleration))
                    if not 7.5 <= accel_norm <= 12.1:
                        response['dynamic_accel_samples'] += 1
                    up_z = attitude.rotation.apply([0., 0., 1.])[2]
                    tilt = math.degrees(math.acos(float(np.clip(up_z, -1., 1.))))
                    response['final_tilt_deg'] = tilt
                    startup_spin = (
                        first_command is not None and response['commands_sent'] == 1
                        and 0. <= stamp - first_command <= .09
                        and tilt <= initial_tilt + .65 and spin <= 2.5
                    )
                    if tilt > min(32., initial_tilt + 3.):
                        response['reason'] = 'lean_grew'
                        break
                    if spin > 1.5 and not startup_spin:
                        response['reason'] = 'spin_limit'
                        break
                    if spin > 1.5:
                        response['startup_spin_samples'] += 1
                    if tilt <= 18.:
                        response['reason'] = 'lean_reduced'
                        break

                if now >= next_trace or response['reason'] != 'pulse_wall_timeout':
                    response['tilt_samples'].append(dict(t=now, tilt_deg=response['final_tilt_deg'],
                                                         spin_rad_s=spin, accel_norm=accel_norm))
                    next_trace = now + .10
                if response['reason'] != 'pulse_wall_timeout':
                    break

                # A brief clock-before-sensor scheduling gap can heal. While
                # waiting, require both streams to advance before renewing motion.
                joint_stamp = self._joints[0]
                if (spin <= 1.5 and now-last_command >= .039 and imu_stamp > imu_at_command + 1e-6
                        and joint_stamp > joint_at_command + 1e-6
                        and now-min(imu_stamp, joint_stamp) <= .030001):
                    self.node.cmd_vel(-.025, 0., 0.)
                    last_command = now
                    if first_command is None:
                        first_command = now
                    imu_at_command, joint_at_command = imu_stamp, joint_stamp
                    response['commands_sent'] += 1
                self._cv.wait(.02)
        return response

    def _tilt_and_spin(self):
        if self._clock is None or self._imu is None or self._joints is None:
            return None, None
        imu, joints = self._imu, self._joints
        if (time.monotonic()-min(imu[3], joints[3]) > .25
                or not -.02 <= self._clock-imu[0] <= .07
                or not -.02 <= self._clock-joints[0] <= .10):
            return None, None
        gravity = np.linalg.norm(imu[2])
        if not 7.5 <= gravity <= 12.1:
            return None, None
        tilt = math.degrees(math.acos(float(np.clip(imu[2][2] / gravity, -1., 1.))))
        return tilt, float(np.linalg.norm(imu[1]))

    def _upright(self):
        recent = [sample[2] for sample in self._samples if self._imu[0] - sample[0] <= .5]
        if not recent:
            return False
        up = np.mean(recent, axis=0)
        gravity = np.linalg.norm(up)
        return 8.5 < gravity < 11.2 and up[2] >= gravity * math.cos(math.radians(20.))

    def _input_ages(self):
        return dict(clock=self._clock,imu=None if self._imu is None else
            dict(sim=self._clock-self._imu[0],wall=time.monotonic()-self._imu[3]),
            joints=None if self._joints is None else
            dict(sim=self._clock-self._joints[0],wall=time.monotonic()-self._joints[3]))

    def _ready_inputs(self):
        return (self._imu is not None and self._joints is not None and self._attitude is not None
                and time.monotonic()-self._imu[3] <= .5 and time.monotonic()-self._joints[3] <= .5
                and -.02 <= self._clock-self._imu[0] <= .05
                and -.02 <= self._clock-self._joints[0] <= .1)
