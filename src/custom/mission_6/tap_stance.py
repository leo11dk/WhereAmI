"""Tap-only stance check. All positions come from the robot's joint TF."""
import math
import time


def measure_stance(visual, hold_end, *, timeout=8.):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        visual.check_epoch()
        s=visual.status
        observation=s.get('tap_stance')
        e=visual.node.prepare_ball_estimates()
        now=e.clock
        if observation and now is not None:
            t=observation['time']
            if hold_end-.2<=t and -.03<=now-t<=.3:
                return dict(observation)
        visual.node.stop()
        visual.wait(.02)
    return None


def stance_ok(observation, bounds):
    if not observation:
        return False
    span=observation['width_m']
    return math.isfinite(span) and bounds[0]<=span<=bounds[1]


def step_back(visual, attempt):
    """Clear the ball before walking into a new stance. No policy reset."""
    start,root,yaw=visual.root()
    direction=(math.cos(yaw), math.sin(yaw))
    distance=(.105,.15,.125)[attempt%3]
    limit=time.monotonic()+30.
    try:
        while time.monotonic()<limit:
            now,current,_=visual.root()
            dx,dy=current['p'][:2]-root['p'][:2]
            if -(dx*direction[0]+dy*direction[1])>=distance:
                return True
            if now-start>3. or visual.clearance(math.pi)<.65:
                return False
            visual.node.cmd_vel(-.16,0.,0.)
            visual.wait(.025)
        return False
    finally:
        visual.node.stop()
