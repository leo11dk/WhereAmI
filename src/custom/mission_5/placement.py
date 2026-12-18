"""Sensor-based terminal placement after the learned policy transports the pencil."""

import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .feedback import _colors, opening_mark
from .panda_policy import _OFFSETS, _RX, _TOOL, JOINTS, world_command


def arm_angles(sensors):
    with sensors.changed:
        j = sensors.latest["joints"][1]
        angles = dict(zip(j.name, j.position))
    return np.array([angles[n] for n in JOINTS[:7]])


def clearance(joints, local, length, cup):
    """Estimate joint-limit margin along a candidate turn and descent using damped IK."""
    lo = np.array([-2.897, -1.763, -2.897, -3.072, -2.897, -0.018, -2.897])
    hi = np.array([2.897, 1.763, 2.897, -0.070, 2.897, 3.753, 2.897])
    q = joints.copy()
    margin = np.inf
    for i in range(60):
        pos, r = np.zeros(3), np.eye(3)
        origins, axes = [], []
        for off, rx, rz in zip(_OFFSETS, _RX, Rotation.from_euler("z", q)):
            pos = pos + r @ off
            r = r @ rx.as_matrix() @ rz.as_matrix()
            origins.append(pos)
            axes.append(r[:, 2])
        pos = pos + np.multiply(0.2035, r[:, 2])
        axis = r @ _TOOL.apply(local)
        direction = np.multiply(np.sign(length), axis)
        turn = Rotation.align_vectors([[0.0, 0.0, -1.0]], [direction])[0].as_rotvec()
        if i == 0 and direction[2] > 0.5:
            margin = -10.0
        target = cup.copy()
        target[2] = 0.38 if i < 34 else cup[2] + abs(length) - 0.04
        move = np.r_[np.clip(target - pos, -0.012, 0.012), np.clip(turn, -0.08, 0.08)]
        J = np.vstack([np.cross(axes, pos - np.array(origins)).T, np.array(axes).T])
        q += J.T @ np.linalg.solve(J @ J.T + np.eye(6) / 1000, move)
        margin = min(margin, np.min(hi - q), np.min(q - lo))
    return margin


def choose_end(node, sensors, local, ends, cup):
    """Pick the reachable end of the image-derived pencil axis before turning."""
    if "joints" not in sensors.latest:
        sensors.observation(time.monotonic() + 2.0)
    joints = arm_angles(sensors)
    choices = ends[abs(ends) >= 0.10]
    if not len(choices):
        raise RuntimeError("No usable pencil end")
    scores = [clearance(joints, local, L, cup) for L in choices]
    length = choices[np.argmax(scores)]
    node.log(
        f"[reach] ends={choices.round(3)} margins={np.round(scores, 3)} selected={length:.3f}m"
    )
    return length


def finish_grip(node, sensors, pub, msg, last):
    """At the end of the placement loop, check the jaws before returning."""
    deadline = time.monotonic() + 3.0
    sent = 0
    while time.monotonic() < deadline and node.context.ok() and pub.get_subscription_count():
        try:
            _, _, state = sensors.observation(min(deadline, time.monotonic() + 0.6))
        except TimeoutError:
            break
        if sensors.observation_stamp <= last:
            time.sleep(0.02)
            continue
        last = sensors.observation_stamp
        gap = abs(state[6] - state[7])
        if not np.isfinite(gap):
            break
        if gap > 0.055:
            node.log(f"[place] Jaws open ({gap*1000:.1f} mm), sent {sent} release commands")
            return True
        if time.monotonic() >= deadline or not node.context.ok() or not pub.get_subscription_count():
            break
        if not sent:
            node.log(f"[place] Final release, gap={gap*1000:.1f} mm")
        pub.publish(msg(data=world_command([0., 0., 0., 0., 0., 0., -1.])))
        sent += 1
        time.sleep(0.1)
    node.log("[place] Final release not confirmed")
    return False


def place(node, sensors, pub, msg, end, box, mask, grasp):
    """Estimate the opening and pencil from RGB, then align, lower, release and retract."""
    cam = yaml.safe_load(Path(__file__).resolve().parents[1].joinpath("robot.yaml").read_text())[
        "sensors"
    ]["panda"]["agentview"]
    eye = np.array(cam["pos"])
    rot = Rotation.from_quat(np.roll(cam["quat"], -1))
    f = 128 / np.tan(np.deg2rad(cam["fovy"]) / 2)

    def ray(x, y):
        return rot.apply(np.stack([(x - 128) / f, (128 - y) / f, -np.ones_like(x)], axis=-1))

    x, y, u, v = box
    base = ray((x + u) / 2, v - (u - x) / 3)
    rim = ray((x + u) / 2, y + (v - y) / 4.5)
    foot = eye - np.multiply(base, eye[2] / base[2])
    cup = eye + np.multiply(rim, (foot[0] - eye[0]) / rim[0])
    # Fit the original pencil pixels at the measured grasp height. Track the
    # fitted axis in the gripper frame, assuming the pencil has not slipped.
    rows, cols = np.nonzero(mask)
    rays = ray(cols + 0.5, rows + 0.5)
    pts = eye + np.multiply(rays, (grasp[2] - eye[2]) / rays[:, 2:])
    _, sv, axes = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    axis = axes[0]
    ends = np.percentile((pts - grasp[:3]) @ axis, [1, 99])
    if not (
        0.10 < cup[2] < 0.20
        and 0.16 < np.ptp(ends) < 0.31
        and ends[0] < 0 < ends[1]
        and sv[0] / 3 > sv[1]
    ):
        raise RuntimeError("Uncertain pencil or rim geometry")
    local = Rotation.from_rotvec(grasp[3:6]).inv().apply(axis)
    length = None
    down = np.array([0.0, 0.0, -1.0])
    stable = opened = 0
    last = -1
    node.log(f"[place] cup={cup.round(3)} ends={ends.round(3)}")
    for i in range(600):
        tick = time.monotonic()
        if tick >= end:
            break
        desk, _, q = sensors.observation(min(end, tick + 2))
        if sensors.observation_stamp <= last:
            continue
        last = sensors.observation_stamp
        hand = q[:3]
        gap = abs(q[6] - q[7])
        if not opened and not 0.014 < gap < 0.05:
            raise RuntimeError("Uncertain grip")
        a = Rotation.from_rotvec(q[3:6]).apply(local)
        if length is None:
            choices = ends[abs(ends) >= 0.10]
            if not len(choices):
                raise RuntimeError("Uncertain end length")
            length = choose_end(node, sensors, local, ends, cup)
        tip = hand + np.multiply(length, a)
        turn = Rotation.align_vectors([down], [np.multiply(np.sign(length), a)])[0].as_rotvec()
        tilt = np.degrees(np.linalg.norm(turn))
        err = np.linalg.norm(tip[:2] - cup[:2])
        depth = cup[2] - tip[2]
        mark = opening_mark(_colors(desk)[2], box)
        # Require consecutive new camera frames showing the pencil in the opening.
        ready = tilt <= 12 and err <= 0.020 and depth >= 0.030 and mark is not None
        stable = stable + 1 if ready else 0
        if i % 10 == 0 and not opened:
            node.log(
                f"[place] tilt={tilt:.1f} xy={err / 0.01:.1f}cm depth={depth / 0.01:.1f}cm visible={mark is not None}"
            )
        if opened or stable >= 3:
            if not opened:
                node.log("[place] Release")
            opened += 1
            step = np.zeros(7)
            step[6] = -1
            if opened > 8 and gap > 0.055:
                step[2] = 0.15
            if opened >= 32:
                if gap <= 0.055:
                    finish_grip(node, sensors, pub, msg, last)
                return
        else:
            target = cup.copy()
            target[2] = 0.38
            if tilt <= 12:
                target[:2] += hand[:2] - tip[:2]
                if err <= 0.018:
                    target[2] = max(cup[2] + 0.065, cup[2] - 0.04 + hand[2] - tip[2])
            xyz = np.clip((target - hand) / 0.085, -0.18, 0.18)
            step = np.r_[xyz, np.clip(turn, -0.14, 0.14), 1.0]
        if time.monotonic() >= end or not pub.get_subscription_count():
            break
        if i % 10 == 0 and not opened:
            j = arm_angles(sensors)
            node.log(
                f"[reach] J7={np.degrees(j[6]):.1f}deg Z={hand[2] / 0.01:.1f}cm requested_dZ={step[2] / 0.02:.1f}mm"
            )
        pub.publish(msg(data=world_command(step)))
        time.sleep(max(0.0, tick + 0.10 - time.monotonic()))
    reason = "time limit" if time.monotonic() >= end else "step limit"
    if not pub.get_subscription_count():
        node.log("[place] Command subscriber disconnected")
        return
    node.log(f"[place] Reached {reason}, checking final grip")
    finish_grip(node, sensors, pub, msg, last)
