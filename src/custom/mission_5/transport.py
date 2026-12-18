"""Guard the learned transport commands using the desk camera and joint feedback."""

import os
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


class Dome:
    """Bound transport near the holder. All distances use the Panda base frame in metres."""

    def __init__(self):
        self.center = None
        self.stalls = 0
        self.recover = False
        self.fix_stamp = None
        self.active = False
        self.blocked = 0
        self.stamp = None
        self.best = np.inf

    def allow(self, m, action):
        if m.phase != "carrying":
            self.stalls = 0
            self.recover = False
            self.active = False
            self.best = np.inf
            self.blocked = 0
            return True
        if self.center is None:
            if m.holder_votes < 3:
                if self.blocked == 0:
                    m.log("[dome] No stable holder. Policy only.")
                self.blocked = -1
                return True
            path = Path(__file__).resolve().parents[1] / "robot.yaml"
            cam = yaml.safe_load(path.read_text())["sensors"]["panda"]["agentview"]
            eye = np.array(cam["pos"])
            rot = Rotation.from_quat(np.roll(cam["quat"], -1))
            f = 128 / np.tan(np.deg2rad(cam["fovy"]) / 2)
            x, _, u, v = m.holder
            ray = rot.apply([((x + u) / 2 - 128) / f, (128 - v + 0.34 * (u - x)) / f, -1])
            if ray[2] >= -0.05:
                return True
            foot = eye - ray * eye[2] / ray[2]
            self.center = np.array([foot[0], foot[1], 0.31])
            self.blocked = 0
            m.log(f"[dome] RGB box={m.holder} estimated XY cm={np.round(foot[:2] * 100, 1)}")
        delta = m.xyz - self.center
        dist = np.linalg.norm(delta[:2])
        if (
            os.getenv("M5_XY_TEST", "1") == "1"
            and m.closed
            and action[6] >= 0
            and 0.045 < dist <= 0.22
            and m.xyz[2] >= 0.28
            and (self.recover or self.blocked > 0)
        ):
            if self.fix_stamp == m.last_stamp:
                return False
            self.fix_stamp = m.last_stamp
            toward = -delta[:2] / dist
            xy = np.clip(action[:2], -1, 1) / 20
            radial = xy @ toward
            if np.linalg.norm(delta[:2] + xy) > dist - 0.002:
                side = xy - np.multiply(radial, toward)
                side /= max(1.0, np.linalg.norm(side) / 0.003)
                inward = np.clip(abs(radial), 0.003, 0.006)
                action[:2] = (np.multiply(inward, toward) + side) / 0.05
                m.log(
                    f"[return] distance {dist / 0.01:.1f} cm, inward {radial / 0.001:.1f}->{inward / 0.001:.1f} mm"
                )

        radius = np.array([0.12, 0.12, 0.18])
        r = np.linalg.norm(delta / radius)
        if not self.active:
            dist = np.linalg.norm(delta[:2])
            if dist < self.best - 0.04:
                self.best = dist
                m.log(f"[dome] Gripper to holder XY {100 * dist:.1f} cm")
            if dist > 0.08 or m.xyz[2] < 0.19:
                return True
            self.active = True
            m.log(f"[dome] Armed at XYZ cm={np.round(m.xyz * 100, 1)}")
        if self.stamp == m.last_stamp:
            return False
        self.stamp = m.last_stamp
        step = 0.05 * np.clip(action[:3], -1, 1)
        nxt = np.linalg.norm((delta + step) / radius)
        if nxt > 1 and nxt >= r:
            self.blocked += 1
            if self.blocked == 1 or self.blocked % 5 == 0:
                m.log(
                    f"[dome] Replan {self.blocked}: r={r:.2f}->{nxt:.2f} XYZ cm={np.round(m.xyz * 100, 1)}"
                )
            return False
        if self.blocked:
            m.log(f"[dome] Accepted policy step r={r:.2f}->{nxt:.2f}")
            self.blocked = 0
        return True

    def track(self, start, current, log):
        """Use measured progress over the last chunk to detect stalling or drift."""
        d0 = np.linalg.norm(start[:2] - self.center[:2])
        d1 = np.linalg.norm(current[:2] - self.center[:2])
        self.stalls = self.stalls + 1 if d0 - d1 < 0.002 else 0
        if d1 <= 0.045:
            self.recover = False
        elif d1 > 0.06 and (d1 - d0 > 0.002 or self.stalls >= 2):
            self.recover = True
        log(f"[range] {d0 / 0.01:.1f}->{d1 / 0.01:.1f} cm Z={current[2] / 0.01:.1f} cm")
