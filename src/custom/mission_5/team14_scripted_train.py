"""Compute stats, train LoRA, and serve the learned policy for the Team 14 experiment."""

import argparse
from dataclasses import replace
import logging

from openpi.training import config as registry
from team14_grasp_v3 import grasp_v3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stats", "train", "serve"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--checkpoint-step", type=int)
    args = parser.parse_args()
    if args.steps < 100:
        parser.error("--steps must be at least 100")

    config = replace(
        grasp_v3,
        name="pi05_team14_panda_scripted_v1",
        exp_name=f"lora_{args.steps}_steps",
        data=replace(grasp_v3.data, repo_id="local/team14_panda_scripted_v1"),
        lr_schedule=replace(grasp_v3.lr_schedule, warmup_steps=min(100, args.steps // 10), decay_steps=args.steps),
        num_train_steps=args.steps,
    )
    registry._CONFIGS_DICT[config.name] = config
    if args.mode == "stats":
        from scripts import compute_norm_stats
        compute_norm_stats.main(config.name)
    elif args.mode == "train":
        from scripts import train
        train.main(config)
    else:
        from openpi.policies import policy_config
        from openpi.serving.websocket_policy_server import WebsocketPolicyServer

        logging.basicConfig(level=logging.INFO)
        step = args.steps - 1 if args.checkpoint_step is None else args.checkpoint_step
        checkpoint = config.checkpoint_dir / str(step)
        if not (checkpoint / "_CHECKPOINT_METADATA").is_file():
            raise SystemExit(f"Finalized checkpoint not found: {checkpoint}")
        learned = policy_config.create_trained_policy(config, checkpoint)
        WebsocketPolicyServer(learned, host="127.0.0.1", port=0).serve_forever()


if __name__ == "__main__":
    main()
