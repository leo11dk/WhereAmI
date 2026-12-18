"""Sensor preprocessing and command mapping for the Team 14 Panda policy."""

import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = ("/panda/agentview/image_raw", "/panda/wrist_camera/image_raw")
JOINTS = tuple(f"robot0_joint{i}" for i in range(1, 8)) + (
    "gripper0_finger_joint1",
    "gripper0_finger_joint2",
)
# Fixed link transforms from the course libero_panda/panda.xml, in base axes.
_OFFSETS = (
    (0, 0, 0.333),
    (0, 0, 0),
    (0, -0.316, 0),
    (0.0825, 0, 0),
    (-0.0825, 0.384, 0),
    (0, 0, 0),
    (0.088, 0, 0),
)
_RX = Rotation.from_euler("x", [0, -90, 90, 90, -90, 90, 90], degrees=True)
_TOOL = Rotation.from_quat([0, 0, -0.383, 0.924]) * Rotation.from_euler("z", -90, degrees=True)


def joint_state(message):
    """Map nine measured joint positions to the demonstrator's eight inputs."""
    positions = dict(zip(message.name, message.position))
    q = np.array([positions[name] for name in JOINTS], dtype=np.float64)
    if not np.isfinite(q).all():
        raise ValueError("Invalid Panda joint readings")
    position, rotation = np.zeros(3), Rotation.identity()
    for offset, rx, rz in zip(_OFFSETS, _RX, Rotation.from_euler("z", q[:7])):
        position += rotation.apply(offset)
        rotation = rotation * rx * rz
    position += rotation.apply([0, 0, 0.1065])
    rotation = rotation * _TOOL
    position += rotation.apply([0, 0, 0.097])
    rotvec = Rotation.from_matrix(rotation.as_matrix()).as_rotvec()
    return np.asarray([*position, *rotvec, q[7], q[8]], dtype=np.float32)


def rgb(message):
    if (message.height, message.width) != (256, 256) or message.encoding not in ("rgb8", "bgr8"):
        raise ValueError(
            f"Unexpected Panda image {message.width}x{message.height} {message.encoding}"
        )
    rows = np.frombuffer(message.data, np.uint8).reshape(256, message.step)
    image = rows[:, :768].reshape(256, 256, 3)
    return np.ascontiguousarray(image if message.encoding == "rgb8" else image[..., ::-1])


def world_command(action):
    """The desk mount has a fixed -90 degree yaw. Keep the model's grip sign."""
    a = np.asarray(action, dtype=np.float64)
    if a.shape != (7,) or not np.isfinite(a).all():
        raise ValueError("Invalid Panda delta")
    x, y, z, rx, ry, rz, grip = np.clip(a, -1.0, 1.0).tolist()
    return [y, -x, z, ry, -rx, rz, grip]


class Sensors:
    """ROS callbacks run on the course executor. Block only the mission thread."""

    def __init__(self):
        self.changed = threading.Condition()
        self.latest = {}
        self.observation_stamp = None

    def update(self, key, message):
        with self.changed:
            self.latest[key] = (time.monotonic(), message)
            self.changed.notify_all()

    def observation(self, deadline):
        start = time.monotonic()
        with self.changed:
            while time.monotonic() < deadline:
                entries = [self.latest.get(key) for key in ("desk", "wrist", "joints")]
                if all(entry and entry[0] >= start for entry in entries):
                    desk, wrist, joints = [entry[1] for entry in entries]
                    stamps = [entry[1].header.stamp for entry in entries]
                    times = [stamp.sec + stamp.nanosec * 1e-9 for stamp in stamps]
                    if max(times) - min(times) <= 0.15:
                        self.observation_stamp = times[0]
                        break
                self.changed.wait(max(0.0, deadline - time.monotonic()))
            else:
                raise TimeoutError("No fresh, aligned Panda cameras and joint states")
        return rgb(desk), rgb(wrist), joint_state(joints)

    def feedback_sample(self, after):
        """Nonblocking snapshot. The inference path still waits for fresh inputs."""
        with self.changed:
            desk, wrist, joints = (self.latest[key][1] for key in ("desk", "wrist", "joints"))
        stamps = [msg.header.stamp for msg in (desk, wrist, joints)]
        times = [stamp.sec + stamp.nanosec * 1e-9 for stamp in stamps]
        if times[0] <= after or max(times) - min(times) > 0.15:
            return None
        return times[0], rgb(desk), rgb(wrist), joint_state(joints)

    def check_live(self):
        with self.changed:
            if (
                len(self.latest) != 3
                or time.monotonic() - min(t for t, _ in self.latest.values()) > 2.0
            ):
                raise TimeoutError("Panda sensor stream stopped")
