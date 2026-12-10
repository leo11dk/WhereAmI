"""Store successful scripted Panda observations and commands in the course HDF5 schema."""

from pathlib import Path
import time

import h5py
import numpy as np


KEYS = ("observation/image", "observation/wrist_image", "observation/state")
CONTRACT = (
    "schema", "fps", "state_frame", "action_frame", "action_position_scale_m",
    "action_rotation_scale_rad", "agentview_pos_local_xyz", "agentview_quat_local_wxyz",
    "agentview_fovy_deg", "wrist_fovy_deg", "task_instruction",
)


class ScriptedRecorder:
    def __init__(self, folder, reference, seed):
        self.folder = Path(folder)
        self.seed = seed
        self.frames = []
        self.last_stamp = None
        with h5py.File(reference, "r") as file:
            self.metadata = {key: file.attrs[key] for key in CONTRACT}
        if self.metadata["fps"] != 10 or self.metadata["action_frame"] != "panda_base":
            raise ValueError("Expected a 10 Hz course demonstration in the Panda base frame")

    def record(self, timestamp, observation, action):
        if self.last_stamp is not None and timestamp <= self.last_stamp:
            raise RuntimeError("Camera time didn't advance. Restart the simulator before recording.")
        if len(self.frames) >= 1500:
            raise RuntimeError("Recording exceeded 1,500 frames without completing placement")
        arrays = tuple(np.asarray(observation[key]).copy() for key in KEYS)
        if tuple(array.shape for array in arrays) != ((256, 256, 3), (256, 256, 3), (8,)):
            raise ValueError("Unexpected Panda observation dimensions")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected seven finite action values")
        self.frames.append((timestamp, *arrays, action.copy()))
        self.last_stamp = timestamp

    def finish(self):
        if len(self.frames) < 10:
            raise RuntimeError("Too few captured frames to save an episode")
        times = np.asarray([frame[0] for frame in self.frames])
        intervals = np.diff(times)
        print(f"Timing: median={np.median(intervals):.3f}s, longest={intervals.max():.3f}s", flush=True)
        if not 0.085 <= np.median(intervals) <= 0.125 or (intervals > 0.16).mean() > 0.05 or intervals.max() > 0.35:
            raise RuntimeError("Capture timing differs too much from the 10 Hz dataset; no episode saved")
        if input("Did the pencil stay in the holder after release and retraction? [y/N] ").strip().lower() != "y":
            print("Episode discarded")
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"episode_{time.time_ns()}.h5"
        temporary = path.with_suffix(".part")
        try:
            with h5py.File(temporary, "x") as file:
                for key, value in self.metadata.items():
                    file.attrs[key] = value
                file.attrs.update(success=1, frames=len(self.frames), task_seed=self.seed,
                                  finish_reason="human_verified_scripted_insert",
                                  source="team14_camera_assisted_controller")
                file.create_dataset("time", data=times - times[0])
                for column, key in enumerate((*KEYS, "actions"), start=1):
                    sample = self.frames[0][column]
                    dataset = file.create_dataset(key, (len(self.frames), *sample.shape),
                                                  dtype=sample.dtype, compression="lzf")
                    for index, frame in enumerate(self.frames):
                        dataset[index] = frame[column]
            temporary.rename(path)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Saved {path}: {len(self.frames)} frames", flush=True)
