"""Tap-only stance check. All positions come from the robot's joint TF."""
import math
import time


def measure_stance(visual, hold_end, *, timeout=8.):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        visual.check_epoch()
        samples = (getattr(visual, 'tap_stance', None), visual.status.get('tap_stance'))
        observation = max((s for s in samples if s), key=lambda s: s['time'], default=None)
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


def widen_stance(visual, bounds, *, ball_left_m, travel_limit_m, full_step=False, stop_requested=None):
    """Try a single short walking pulse away from the ball."""
    direction = -1. if ball_left_m > 0. else 1.
    sector = direction * math.pi / 2.
    start, root, yaw = visual.root()
    origin = root['p'][:2].copy()
    c, s = math.cos(yaw), math.sin(yaw)
    deadline = time.monotonic() + 7.
    duration = .55 if full_step else .35
    # A slow lateral step with a small opposite yaw command reduces the
    # heading drift observed when G1 restarts its gait from this stance.
    command = (0., direction * .115, -direction * .05) if full_step else (0., direction * .15, 0.)
    sent = False
    try:
        while time.monotonic() < deadline:
            if stop_requested and stop_requested():
                break
            now, current, heading = visual.root()
            observation = getattr(visual, 'tap_stance', None) or visual.status.get('tap_stance') or {}
            # Stop before deceleration and settling can carry the pelvis out of the tap pose.
            width = observation.get('width_m', 0.)
            elapsed = now - start
            if (sent and (not full_step or elapsed >= .50)
                    and -.03 <= now - observation.get('time', -1.) <= .13
                    and observation.get('time', -1.) > start
                    and observation.get('sole_height_difference_m', math.inf if full_step else 0.) <= .012
                    and bounds[0] + .006 <= width <= bounds[1]):
                break
            dx, dy = current['p'][:2] - origin
            if full_step:
                # Gait startup shifts the pelvis backward before the foot
                # lands. Limit that excursion independently from ballward motion.
                forward, lateral = c * dx + s * dy, -s * dx + c * dy
                travel_exceeded = not -.065 < forward < .015 or abs(lateral) >= travel_limit_m
            else:
                travel_exceeded = math.hypot(dx, dy) >= travel_limit_m
            if (elapsed >= duration or travel_exceeded
                    or abs(math.remainder(heading - yaw, 2. * math.pi)) >= math.radians(3.5 if full_step else 3.)):
                break
            scan = visual.scan
            if scan is None:
                break
            stamp = scan.header.stamp
            if not -.03 <= now - (stamp.sec + 1.e-9 * stamp.nanosec) <= .35:
                break
            if visual.clearance(sector) < .65 or (full_step and visual.clearance(math.pi) < .65):
                break
            visual.node.cmd_vel(*command)
            sent = True
            visual.wait(.025)
    finally:
        visual.node.stop()
    return sent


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
