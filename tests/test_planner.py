"""Exercise the competition command across 1,000 distinct English inputs."""
from __future__ import annotations

import argparse
from itertools import permutations
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from custom.planner import planner


def cases():
    rng = random.Random(14)
    orders = list(permutations(range(1, 7)))
    rng.shuffle(orders)
    for index, order in enumerate(orders + orders[:280]):
        x = (1400 + (index * 241) % 301) / 100
        y = (100 + (index * 907) % 1901) / 100
        color = ("blue", "green", "orange")[index % 3]
        clauses = {1: f"1 at ({x}, {y})", 2: f"2 for the {color} cone"}
        instruction = (
            "Please run mission "
            + ", then run mission ".join(clauses.get(mission, str(mission)) for mission in order)
            + "."
        )
        expected_steps = {1: (1, {"goal": [x, y]}), 2: (2, {"color": color})}
        expected_plan = [expected_steps.get(mission, mission) for mission in order]
        yield instruction, expected_plan, {"order": list(order), "goal": [x, y], "color": color}


def check_invalid_commands(instruction, result):
    invalid_commands = (
        instruction.replace("run mission 3", "run mission 4"),
        instruction.replace("run mission 5", "run mission 7"),
        instruction.replace("for the blue cone", "for the red cone"),
        instruction.replace("1 at (14.0, 1.0)", "1"),
    )
    with patch.object(planner, "_ollama_chat") as chat:
        for command in invalid_commands:
            try:
                planner.plan(command)
            except ValueError:
                continue
            raise AssertionError(f"Accepted invalid competition command {command!r}")
        chat.assert_not_called()

    reversed_goal = {**result, "goal": result["goal"][::-1]}
    with patch.object(planner, "_ollama_chat", return_value=json.dumps(reversed_goal)):
        try:
            planner.plan(instruction)
        except ValueError:
            return
        raise AssertionError("Accepted the model response with swapped coordinates.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Call the configured Ollama model.")
    args = parser.parse_args()
    corpus = list(cases())
    assert len({instruction for instruction, _, _ in corpus}) == 1000
    check_invalid_commands(corpus[0][0], corpus[0][2])
    failures = 0
    for index, (instruction, expected, result) in enumerate(corpus, 1):
        try:
            if args.live:
                actual = planner.plan(instruction)
            else:
                with patch.object(planner, "_ollama_chat", return_value=json.dumps(result)):
                    actual = planner.plan(instruction)
            if actual != expected:
                raise AssertionError(f"expected {expected!r}, got {actual!r}")
        except (ValueError, AssertionError) as exc:
            failures += 1
            print(f"FAIL {index}: {instruction} {exc}", flush=True)
        if index % 100 == 0:
            print(f"{index - failures}/{index} passed", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
