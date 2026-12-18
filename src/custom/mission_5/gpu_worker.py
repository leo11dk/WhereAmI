"""Executed on Team 14's GPU via SSH. The only input is camera and joint-derived data."""

import os
import sys
from dataclasses import replace
from pathlib import Path

PROMPT = "Pick up the wooden pencil and place it inside the gray square pencil holder."
READY = b"TEAM14-PANDA-79999\n"
IMAGE = 256 * 256 * 3
REQUEST = 2 * IMAGE + 8 * 4


def checkpoint():
    root = Path("checkpoints/pi05_team14_panda_final50")
    path = root / "lora_80000_steps" / "79999"
    if not (path / "_CHECKPOINT_METADATA").is_file():
        matches = [p.parent for p in root.glob("*/79999/_CHECKPOINT_METADATA")]
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected a unique finalized final50/79999, found {len(matches)}")
        path = matches[0]
    if not all((path / entry).is_dir() for entry in ("params", "assets")):
        raise FileNotFoundError(f"Missing params or assets in {path}")
    if not path.resolve().is_relative_to(Path.cwd().resolve()):
        raise RuntimeError("Checkpoint escapes the team OpenPI directory")
    return path.resolve()


def load_policy(path):
    from openpi.policies import policy_config
    from team14_grasp_v3 import grasp_v3

    cfg = replace(
        grasp_v3,
        name="pi05_team14_panda_final50",
        data=replace(grasp_v3.data, repo_id="local/team14_panda_final50"),
        exp_name=path.parent.name,
        num_train_steps=80000,
        lr_schedule=replace(grasp_v3.lr_schedule, warmup_steps=100, decay_steps=80000),
    )
    print(f"[Team14] Loading {path.parent.name}/{path.name}", file=sys.stderr, flush=True)
    return policy_config.create_trained_policy(cfg, path)


def serve():
    # Keep Python and native library diagnostics off the binary reply stream.
    pipe = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    import numpy as np

    policy = load_policy(checkpoint())
    pipe.write(READY)
    pipe.flush()
    while True:
        raw = sys.stdin.buffer.read(REQUEST)
        if not raw:
            return
        if len(raw) != REQUEST:
            raise EOFError("Partial Panda observation")
        images = np.frombuffer(raw, np.uint8, count=2 * IMAGE).reshape(2, 256, 256, 3)
        state = np.frombuffer(raw, dtype="<f4", count=8, offset=2 * IMAGE)
        obs = {"observation/image": images[0].copy(), "observation/wrist_image": images[1].copy(),
               "observation/state": state.copy(), "prompt": PROMPT}
        actions = np.asarray(policy.infer(obs)["actions"], dtype="<f8")
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid Panda model output {actions.shape}")
        pipe.write(actions.tobytes())
        pipe.flush()


if __name__ == "__main__":
    serve()
