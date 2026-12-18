"""Run a bounded Panda policy trial through the competition ROS simulator."""

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np
import rclpy
from openpi_client import msgpack_numpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray
from websockets.sync.client import connect


CAMERAS = {
    "observation/image": "/panda/agentview/image_raw",
    "observation/wrist_image": "/panda/wrist_camera/image_raw",
}
JOINTS = tuple(f"robot0_joint{i}" for i in range(1, 8)) + (
    "gripper0_finger_joint1", "gripper0_finger_joint2",
)
PANDA_XML = Path("environment/robots/description/franka_description/libero_panda/panda.xml")
PROMPT = "Pick up the wooden pencil and place it inside the gray square pencil holder."


class PandaObservations(Node):
    def __init__(self, src):
        super().__init__("team14_panda_rollout")
        self.model = mujoco.MjModel.from_xml_path(str(src / PANDA_XML))
        self.data = mujoco.MjData(self.model)
        self.joint_addresses = [int(self.model.joint(name).qposadr[0]) for name in JOINTS]
        self.base_id = self.model.body("robot0_base").id
        self.site_id = self.model.site("gripper0_grip_site").id
        self.latest = {}
        for key, topic in CAMERAS.items():
            self.create_subscription(
                Image, topic, lambda message, key=key: self.receive(key, message),
                qos_profile_sensor_data,
            )
        self.create_subscription(
            JointState, "/panda/joint_states", lambda message: self.receive("joints", message),
            qos_profile_sensor_data,
        )
        self.commands = self.create_publisher(Float64MultiArray, "/panda/eef_delta_command", 10)

    def receive(self, key, message):
        self.latest[key] = message

    def observation(self, deadline):
        # Require new samples after each inference and action chunk.
        previous = self.latest.copy()
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=min(0.05, max(0, deadline - time.monotonic())))
            keys = (*CAMERAS, "joints")
            if all(key in self.latest and self.latest[key] is not previous.get(key) for key in keys):
                stamps = [self.latest[key].header.stamp for key in keys]
                times = [stamp.sec + stamp.nanosec * 1e-9 for stamp in stamps]
                if max(times) - min(times) <= 0.15:
                    break
        else:
            raise TimeoutError("Timed out waiting for two Panda images and joint readings")

        joints = self.latest["joints"]
        positions = dict(zip(joints.name, joints.position))
        self.data.qpos[self.joint_addresses] = [positions[name] for name in JOINTS]
        mujoco.mj_kinematics(self.model, self.data)
        base_rotation = self.data.xmat[self.base_id].reshape(3, 3)
        site_rotation = self.data.site_xmat[self.site_id].reshape(3, 3)
        position = base_rotation.T @ (self.data.site_xpos[self.site_id] - self.data.xpos[self.base_id])
        orientation = Rotation.from_matrix(base_rotation.T @ site_rotation).as_rotvec()
        state = np.asarray([*position, *orientation, *self.data.qpos[self.joint_addresses[-2:]]], dtype=np.float32)
        if not np.isfinite(state).all():
            raise ValueError("Panda state contains non-finite values")
        return {
            **{key: decode_image(self.latest[key]) for key in CAMERAS},
            "observation/state": state,
            "prompt": PROMPT,
        }


def decode_image(message):
    if message.encoding not in ("rgb8", "bgr8") or (message.height, message.width) != (256, 256):
        raise ValueError(f"Expected a 256x256 RGB camera, got {message.width}x{message.height} {message.encoding}")
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    pixels = rows[:, :message.width * 3].reshape(message.height, message.width, 3)
    return np.ascontiguousarray(pixels if message.encoding == "rgb8" else pixels[..., ::-1])


class GraspStabilizer:
    def __init__(self):
        self.closed = False
        self.open_votes = 0


    def apply(self, command):
        grip = command[6]
        turning = abs(command[5]) >= 0.08


        if self.closed:
            self.open_votes = self.open_votes + 1 if grip <= -0.60 else 0
            if self.open_votes >= 3:
                self.closed = False
                self.open_votes = 0
        elif turning:
            command[:2] *= 0.25
        elif grip >= 0.60 and command[2] <= 0.0:
            self.closed = True


        command[6] = 1.0 if self.closed else -1.0
        return command




def infer(socket, observation, timeout):
    socket.send(msgpack_numpy.Packer().pack(observation))
    reply = socket.recv(timeout=timeout)
    if isinstance(reply, str):
        raise RuntimeError(reply)
    actions = np.asarray(msgpack_numpy.unpackb(reply)["actions"], dtype=np.float64)
    if actions.shape != (10, 7) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite (10, 7) actions, got {actions.shape}")
    return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("src"))
    parser.add_argument("--url", default="ws://127.0.0.1:8000")
    parser.add_argument("--chunk", type=int, choices=range(1, 11), default=5)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--panda-yaw", type=float, default=-90.0)
    parser.add_argument("--stabilize-grasp", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Publish motion commands after a preview inference")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0 or not np.isfinite(args.panda_yaw):
        parser.error("Use a positive finite duration and a finite Panda yaw")

    rclpy.init()
    node = None
    try:
        node = PandaObservations(args.src)
        base_to_world = Rotation.from_euler("z", args.panda_yaw, degrees=True)
        with connect(args.url, compression=None, max_size=None, open_timeout=10, proxy=None) as socket:
            socket.recv(timeout=10)  # OpenPI sends metadata first.
            observation = node.observation(time.monotonic() + 5)
            actions = infer(socket, observation, timeout=90)
            print(f"Live inference OK: shape={actions.shape}; state={observation['observation/state']}", flush=True)
            if not args.execute:
                return
            discovery_deadline = time.monotonic() + 5.0
            while not node.commands.get_subscription_count() and time.monotonic() < discovery_deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
            if not node.commands.get_subscription_count():
                raise RuntimeError("No simulator subscriber on /panda/eef_delta_command")

            stabilizer = GraspStabilizer() if args.stabilize_grasp else None
            end = time.monotonic() + args.seconds
            sent = 0
            while time.monotonic() < end:
                try:
                    observation = node.observation(min(end, time.monotonic() + 5))
                    actions = infer(socket, observation, timeout=min(15, max(0.01, end - time.monotonic())))
                except TimeoutError:
                    if time.monotonic() < end:
                        raise
                    break
                for action in actions[:args.chunk]:
                    if time.monotonic() >= end:
                        break
                    # Translation and rotation vectors both use Panda base axes during training.
                    command = np.clip(action, -1.0, 1.0)
                    command[:3] = base_to_world.apply(command[:3])
                    command[3:6] = base_to_world.apply(command[3:6])
                    if stabilizer is not None:
                        command = stabilizer.apply(command)
                    node.commands.publish(Float64MultiArray(data=np.clip(command, -1.0, 1.0).tolist()))
                    sent += 1
                    next_step = min(end, time.monotonic() + 0.1)
                    while (remaining := next_step - time.monotonic()) > 0:
                        rclpy.spin_once(node, timeout_sec=remaining)
            print(f"Rollout ended after sending {sent} actions. Check the pencil in the simulator.")
    except KeyboardInterrupt:
        print("Rollout stopped.")
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
