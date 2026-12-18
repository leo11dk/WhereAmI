"""The shared G1 walking controller, driven by stamped IMU and encoder samples."""
import json
from collections import Counter

import numpy as np

from .policy import JOINTS, KD, KP, VELOCITY_TOPIC, load_policy


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def xyz(v):
    return v.x, v.y, v.z


class Controller:
    """Single-threaded callbacks. No queued velocity is reused after a handoff."""
    def __init__(self, policy, publish, warn):
        self.policy = policy
        self.publish = publish
        self.warn = warn
        self.holds = set()
        self.stats = Counter()
        self.names = self.indices = self.last_sent = None
        self.max_gap = 0.

    def reset(self):
        self.policy.reset()
        self.last_sent = None

    def fault(self, reason):
        self.reset()
        self.stats["faults"] += 1
        if self.stats["faults"] <= 3 or self.stats["faults"] % 100 == 0:
            self.warn(str(reason))

    def respawn(self, _):
        self.stats["respawns"] += 1
        self.reset()

    def hold(self, owner, paused):
        if paused:
            self.holds.add(owner)
        else:
            self.holds.discard(owner)
        self.reset()

    def kick_state(self, msg):
        try:
            state = json.loads(msg.data)["state"]
        except (ValueError, KeyError, TypeError):
            self.hold("kick", True)
            self.fault("Unreadable kick status")
            return
        self.hold("kick", state not in ("SUCCEEDED", "FAILED"))

    def steady_view(self, _):
        if not self.holds:
            self.policy.steady_view()

    def velocity(self, msg):
        if self.holds:
            return
        try:
            self.policy.set_command(msg.linear.x, msg.linear.y, msg.angular.z)
        except ValueError as exc:
            self.fault(exc)

    def imu(self, msg):
        if not self.holds:
            try:
                self.policy.read_imu(seconds(msg.header.stamp), xyz(msg.angular_velocity),
                                     xyz(msg.linear_acceleration))
            except ValueError as exc:
                self.fault(exc)

    def encoders(self, msg):
        if self.holds:
            return
        try:
            names = tuple(msg.name)
            if self.names != names:
                lookup = {name: index for index, name in enumerate(names)}
                if len(lookup) != len(names):
                    raise ValueError("Duplicate encoder name")
                self.indices = [lookup[name] for name in JOINTS]
                self.names = names
            if len(names) != len(msg.position) or len(names) != len(msg.velocity):
                raise ValueError("Incomplete joint state")
            t = seconds(msg.header.stamp)
            before = self.policy.active
            target = self.policy.read_encoders(t, np.asarray(msg.position)[self.indices],
                                              np.asarray(msg.velocity)[self.indices])
            if target is None:
                if not self.policy.active:
                    self.last_sent = None
                elif self.last_sent is not None and t - self.last_sent > .10:
                    self.fault("Stale IMU during walking")
                return
            if before and self.last_sent is not None:
                gap = t - self.last_sent
                self.max_gap = max(self.max_gap, gap)
                if gap > .10:
                    self.fault("Encoder gap during walking")
                    return
            self.publish(msg.header.stamp, target, not before)
            self.last_sent = t
            self.stats["sent"] += 1
        except (KeyError, IndexError, ValueError, FloatingPointError, RuntimeError) as exc:
            self.fault(exc)


def main():
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, JointState
    from std_msgs.msg import Bool, Empty, String

    policy = load_policy()
    rclpy.init()
    node = rclpy.create_node("haic_sensor_walk")
    logger = node.get_logger()
    targets = node.create_publisher(JointState, "/g1/joint_command", 1)
    gains = node.create_publisher(JointState, "/g1/joint_gains", 1)

    def publish(stamp, target, start):
        if start:
            settings = JointState()
            settings.header.stamp = stamp
            settings.name = list(JOINTS)
            settings.position, settings.velocity = KP.tolist(), KD.tolist()
            gains.publish(settings)
        msg = JointState()
        msg.header.stamp = stamp
        msg.name, msg.position = list(JOINTS), target.tolist()
        targets.publish(msg)

    controller = Controller(policy, publish, logger.warning)
    node.create_subscription(Empty, "/g1/respawned", controller.respawn, 10)
    node.create_subscription(String, "/haic/kick_status", controller.kick_state, 10)
    node.create_subscription(Bool, "/haic/walk/hold",
                             lambda msg: controller.hold("action", msg.data), 1)
    node.create_subscription(Empty, "/haic/walk/steady_view", controller.steady_view, 1)
    node.create_subscription(Twist, VELOCITY_TOPIC, controller.velocity, 1)
    node.create_subscription(Imu, "/imu", controller.imu, qos_profile_sensor_data)
    node.create_subscription(JointState, "/joint_states", controller.encoders, qos_profile_sensor_data)
    logger.info(f"Sensor walker ready on {VELOCITY_TOPIC}")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"Sensor walk: {dict(controller.stats)}, max sensor gap {controller.max_gap:.3f}s",
              flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
