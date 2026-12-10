"""Simulator-only visual pickup and optional placement diagnostic for Team 14."""


import argparse
from pathlib import Path
import time


import cv2
import h5py
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float64MultiArray


from team14_panda_rollout import PandaObservations




def pencil_pose(rgb, camera, quat, fovy):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (18, 105, 170), (39, 255, 255))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < 15:
            continue
        rows, cols = np.where(labels == label)
        pixels = np.column_stack((cols, rows))
        _, spread, _ = np.linalg.svd(pixels - pixels.mean(0), full_matrices=False)
        if spread[0] > 3 * max(spread[1], 1):
            candidates.append((spread[0], pixels))
    if not candidates:
        raise RuntimeError("No elongated yellow pencil found in the live desk image")
    pixels = max(candidates, key=lambda item: item[0])[1]
    h, w = rgb.shape[:2]
    f = (h / 2) / np.tan(np.deg2rad(fovy) / 2)
    rays = np.column_stack(((pixels[:, 0] - (w - 1) / 2) / f,
                            -(pixels[:, 1] - (h - 1) / 2) / f,
                            -np.ones(len(pixels))))
    rays = Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(rays)
    if np.any(rays[:, 2] >= -0.05):
        raise RuntimeError("Pencil rays do not intersect the tabletop")
    xy = (camera + rays * ((0.015 - camera[2]) / rays[:, 2])[:, None])[:, :2]
    center = xy.mean(0)
    _, _, axes = np.linalg.svd(xy - center, full_matrices=False)
    return center, float(np.arctan2(axes[0, 1], axes[0, 0]))




def calibrate(folder):
    heights = []
    for path in sorted(folder.glob("episode_*.h5")):
        with h5py.File(path, "r") as f:
            grip = f["actions"][:, 6]
            z = f["diagnostics/pencil_pose_world"][:, 2]
            sustained = z > np.median(z[:10]) + 0.03
            lifts = np.flatnonzero(sustained[:-2] & sustained[1:-1] & sustained[2:])
            if not len(lifts):
                continue
            closes = np.flatnonzero((grip[:-1] < 0) & (grip[1:] >= 0)) + 1
            close = closes[(closes <= lifts[0]) & (closes >= lifts[0] - 30)]
            if len(close):
                heights.append(float(f["observation/state"][close[-1], 2]))
                camera = np.asarray(f.attrs["agentview_pos_local_xyz"])
                quat = np.asarray(f.attrs["agentview_quat_local_wxyz"])
                fovy = float(f.attrs["agentview_fovy_deg"])
    if not heights:
        raise RuntimeError("No demonstrated closure height found")
    height = float(np.median(heights))
    if not -0.005 <= height <= 0.10:
        raise RuntimeError(f"Unexpected demonstrated grasp height: {height:.3f} m")
    return camera, quat, fovy, height




def holder_center(rgb, camera, quat, fovy):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    mask = (red >= 40) & (red <= 140) & (blue - red >= 7) & (blue - red <= 30)
    mask &= (green >= red) & (blue >= green)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = [row for row in stats[1:] if row[4] >= 150 and 0.45 <= row[2] / row[3] <= 1.35]
    if not candidates:
        raise RuntimeError("No gray holder found in the live desk image")
    x, y, width, height, _ = max(candidates, key=lambda row: row[4])
    u, v = x + (width - 1) / 2, y + 0.22 * (height - 1)
    h, w = rgb.shape[:2]
    f = (h / 2) / np.tan(np.deg2rad(fovy) / 2)
    ray = np.array([(u - (w - 1) / 2) / f, -(v - (h - 1) / 2) / f, -1.0])
    ray = Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(ray)
    if ray[2] >= -0.05:
        raise RuntimeError("Holder camera ray does not intersect the rim plane")
    return (camera + ray * ((0.150 - camera[2]) / ray[2]))[:2]




def upright_orientation(current, held_axis, flip=False):
    axis = current.apply(held_axis)
    down = np.array([0.0, 0.0, -1.0])
    if np.dot(axis, down) < 0:
        axis = -axis
    if flip:
        axis = -axis
    return Rotation.align_vectors(down, axis)[0] * current




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--place", action="store_true", help="also attempt to insert and release in the detected holder")
    parser.add_argument("--flip-placement", action="store_true",
                        help="point the other pencil end down during placement")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    reference_dir = Path("src/custom/mission_5/dataset_grasp_v2_verified")
    camera, quat, fovy, grasp_z = calibrate(reference_dir)
    recorder = None
    if args.record_dir is not None:
        if not args.place or args.seed is None:
            parser.error("Recording requires --place and the simulator's --seed")
        from team14_scripted_recorder import ScriptedRecorder
        recorder = ScriptedRecorder(args.record_dir, sorted(reference_dir.glob("episode_*.h5"))[0], args.seed)


        import yaml
        settings = yaml.safe_load(Path("src/custom/robot.yaml").read_text())["sensors"]["panda"]
        view = settings["agentview"]
        if not (np.allclose(view["pos"], recorder.metadata["agentview_pos_local_xyz"])
                and np.allclose(view["quat"], recorder.metadata["agentview_quat_local_wxyz"])
                and np.isclose(view["fovy"], recorder.metadata["agentview_fovy_deg"])
                and np.isclose(settings["wrist"]["fovy"], recorder.metadata["wrist_fovy_deg"])):
            raise ValueError("Current camera settings differ from the reference dataset")
    rclpy.init()
    node = PandaObservations(Path("src"))
    world_rotation = Rotation.from_euler("z", -90, degrees=True)
    finger_ids = [node.model.jnt_bodyid[node.model.joint(f"gripper0_finger_joint{i}").id] for i in (1, 2)]


    latest_obs = None
    latest_time = None


    def observation():
        nonlocal latest_obs, latest_time
        latest_obs = node.observation(time.monotonic() + 4)
        stamp = node.latest["observation/image"].header.stamp
        latest_time = stamp.sec + stamp.nanosec * 1e-9
        return latest_obs


    def send(translation, yaw, grip):
        send_pose(translation, np.array([0., 0., yaw]), grip)


    def send_pose(translation, rotation, grip):
        xy_z = np.clip(world_rotation.apply(translation) / 0.05, -0.24, 0.24)
        rot = np.clip(world_rotation.apply(rotation) / 0.5, -0.20, 0.20)
        command = [*xy_z.tolist(), *rot.tolist(), grip]
        if recorder is not None:
            if latest_obs is None or latest_time == recorder.last_stamp:
                observation()
            to_base = world_rotation.inv()
            recorder.record(latest_time, latest_obs,
                            [*to_base.apply(xy_z), *to_base.apply(rot), grip])
        node.commands.publish(Float64MultiArray(data=command))
        if recorder is None:
            time.sleep(0.10)


    try:
        start = observation()
        discovery_deadline = time.monotonic() + 5
        while not node.commands.get_subscription_count() and time.monotonic() < discovery_deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not node.commands.get_subscription_count():
            raise RuntimeError("No Panda command subscriber; start the simulator first")
        center, heading = pencil_pose(start["observation/image"], camera, quat, fovy)
        if np.linalg.norm(center) > 0.75:
            raise RuntimeError(f"Vision target outside Panda reach: {center}")
        if args.place:
            cup = holder_center(start["observation/image"], camera, quat, fovy)
            if np.linalg.norm(cup) > 0.75 or not 0.18 <= np.linalg.norm(cup - center) <= 0.60:
                raise RuntimeError(f"Holder detection is inconsistent with the desk layout: {cup}")
            print(f"Detected holder rim XY={cup.round(3)} m", flush=True)
        print(f"Detected pencil XY={center.round(3)} m, grasp Z={grasp_z:.3f} m", flush=True)


        def move(label, z, grip, align=False):
            print(label, flush=True)
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                state = observation()["observation/state"]
                delta = np.r_[center, z] - state[:3]
                yaw = 0.0
                if align:
                    base_rot = node.data.xmat[node.base_id].reshape(3, 3)
                    axis = base_rot.T @ (node.data.xpos[finger_ids[1]] - node.data.xpos[finger_ids[0]])
                    current = np.arctan2(axis[1], axis[0])
                    yaw = (heading + np.pi / 2 - current + np.pi / 2) % np.pi - np.pi / 2
                if np.linalg.norm(delta[:2]) < 0.006 and abs(delta[2]) < 0.004 and abs(yaw) < 0.08:
                    if recorder is not None:
                        send(np.zeros(3), 0.0, grip)
                    return
                send(0.65 * delta, 0.55 * yaw, grip)
            raise TimeoutError(f"Could not settle during {label}")


        hover = max(0.18, float(start["observation/state"][2]))
        move("Center above the pencil", hover, -1.0)
        move("Turn and re-center above the pencil", hover, -1.0, align=True)
        move("Descend while holding XY", grasp_z, -1.0)
        if args.place:
            state = observation()["observation/state"]
            grasp_orientation = Rotation.from_rotvec(state[3:6].astype(float))
            held_axis = grasp_orientation.inv().apply([np.cos(heading), np.sin(heading), 0.0])
            held_offset = grasp_orientation.inv().apply(np.r_[center, 0.015] - state[:3])
        print("Close and hold", flush=True)
        for _ in range(7):
            send(np.zeros(3), 0.0, 1.0)
        move("Lift", grasp_z + 0.10, 1.0)
        if not args.place:
            print("Assisted lift command completed. Check whether the pencil lifted.", flush=True)
            return


        def move_pose(label, target, orientation, grip=1.0):
            print(label, flush=True)
            deadline = time.monotonic() + 22
            while time.monotonic() < deadline:
                state = observation()["observation/state"]
                current = Rotation.from_rotvec(state[3:6].astype(float))
                delta = target - state[:3]
                rotation = (orientation * current.inv()).as_rotvec()
                if np.linalg.norm(delta) < 0.007 and np.linalg.norm(rotation) < 0.10:
                    if recorder is not None:
                        send_pose(np.zeros(3), np.zeros(3), grip)
                    return
                send_pose(0.65 * delta, 0.55 * rotation, grip)
            raise TimeoutError(
                f"Could not settle during {label}: target XYZ={target.round(3)} m, "
                f"actual XYZ={state[:3].round(3)} m, "
                f"orientation error={np.rad2deg(np.linalg.norm(rotation)):.1f} deg"
            )


        held = observation()["observation/state"]
        current = Rotation.from_rotvec(held[3:6].astype(float))
        upright = upright_orientation(current, held_axis, flip=args.flip_placement)
        clearance_z = 0.38
        move_pose("Raise pencil for transport", np.r_[held[:2], clearance_z], current)
        target_above = np.r_[cup, clearance_z] - upright.apply(held_offset)
        move_pose("Move above the detected holder", target_above, current)
        move_pose("Turn the pencil upright above the holder", target_above, upright)
        target_release = np.r_[cup, 0.23] - upright.apply(held_offset)
        move_pose("Lower the pencil into the holder", target_release, upright)
        print("Release pencil", flush=True)
        for _ in range(8):
            send(np.zeros(3), 0.0, -1.0)
        move_pose("Retract empty gripper", target_above, upright, grip=-1.0)
        print("Assisted placement commands completed. Check the pencil in the holder.", flush=True)
        if recorder is not None:
            recorder.finish()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()




if __name__ == "__main__":
    main()