"""Generate competition-style prose and verify the complete planner against Ollama."""

import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations, product
import json
from pathlib import Path
import random
import time


COLORS = ("blue", "green", "orange")
POINTS = ((14.0, 1.0), (17.0, 20.0), (15.5, 18.0), (16.25, 8.75),
          (14.25, 19.9), (16.99, 1.01), (15.125, 10.625), (16.5, 6.5))


def phrases(goal, color, variant):
    x, y = goal
    if variant == 0:
        return {
            1: f"walk to the point ({x}, {y})",
            2: f"stop in front of the {color} cone",
            3: "cross the cliff course",
            4: "identify the rooms and deliver the pencil to the classroom",
            5: "use the Panda arm to place the wooden pencil into its holder",
            6: "kick the soccer ball into the goal",
        }
    return {
        1: f"move the robot to the coordinates ({x}, {y})",
        2: f"find the {color} cone and halt in front of it",
        3: "traverse the gaps from entrance to exit",
        4: "work out the purpose of each room and take a pencil to the classroom",
        5: "have the Panda place the pencil inside the pencil holder",
        6: "score by kicking the ball into the soccer net",
    }


def expected(order, goal, color):
    args = {1: {"goal": list(goal)}, 2: {"color": color}}
    return [[n, args[n]] if n in args else n for n in order]


def corpus():
    cases = []

    def add(group, prompt, want):
        cases.append({"id": f"{group}-{len(cases) + 1:04d}", "group": group,
                      "prompt": prompt, "expected": want})

    for index, (order, color, variant) in enumerate(
        product(permutations(range(1, 7)), COLORS, range(2))
    ):
        goal = POINTS[index % len(POINTS)]
        actions = phrases(goal, color, variant)
        if variant == 0:
            prompt = ". ".join(actions[n].capitalize() for n in order) + "."
        else:
            prompt = actions[order[0]].capitalize()
            prompt += ", then " + "; then ".join(actions[n] for n in order[1:]) + "."
        add("all-six", prompt, expected(order, goal, color))

    for goal, color in product(POINTS, COLORS):
        actions = phrases(goal, color, 0)
        a, b = actions[1], actions[2]
        add("m1-m2-time-order", f"Before you {b}, {a}.", expected((1, 2), goal, color))
        add("m1-m2-time-order", f"After you {a}, {b}.", expected((1, 2), goal, color))
        add("m1-m2-time-order", f"{a.capitalize()} after you {b}.", expected((2, 1), goal, color))
        add("m1-m2-time-order", f"{b.capitalize()} before you {a}.", expected((2, 1), goal, color))
        add("single-action", a.capitalize() + ".", expected((1,), goal, color))
        add("m1-m2-two-actions", f"{b.capitalize()} first, then {a}.", expected((2, 1), goal, color))

    for room_order in permutations(("north", "middle", "south")):
        a, b, c = room_order
        wanted = [[4, {"room_order": list(room_order)}]]
        add("m4-room-order",
            f"Identify the rooms in this order: {a}, {b}, and {c}, and deliver the pencil to the classroom.",
            wanted)
        add("m4-room-order",
            f"Inspect the {a} room, {b} room, then {c} room, and deliver the pencil to the classroom.",
            wanted)
    for start, end in (("north", "south"), ("south", "north")):
        add("m4-room-order",
            f"Inspect the rooms from {start} to {end} and deliver the pencil to the classroom.",
            [[4, {"room_order": [start, "middle", end]}]])

    for colour in ("red", "purple", "yellow", "black", "white", "pink"):
        add("reject", f"Find the {colour} cone and stop in front of it.", None)
        add("reject", f"Stop in front of the {colour} cone, then walk to (15.5, 18.0).", None)
    for request in (
        "What did you have for lunch?",
        "Please tell me the location of the classroom without moving or delivering anything.",
        "Walk to the waypoint.",
        "Walk to (15.5).",
        "Find a cone.",
        "Walk to the point (15.5, 18.0), then find a cone.",
        "Stop in front of the green cone, then walk to the target coordinate.",
        "Inspect the rooms north, north, and south and deliver the pencil to the classroom.",
        "The ball and cone look nice.",
    ):
        add("reject", request, None)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("planner", type=Path)
    parser.add_argument("output", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--sample", type=int, help="Fresh-model stratified sample size.")
    selection.add_argument("--cases", type=Path, help="Run a separate JSON corpus without reuse.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spec = spec_from_file_location("planner_under_test", args.planner)
    planner = module_from_spec(spec)
    spec.loader.exec_module(planner)
    reuse_responses = args.sample is None and args.cases is None
    cases = corpus()
    if args.cases is not None:
        cases = json.loads(args.cases.read_text())
        for case in cases:
            case.setdefault("group", "holdout")
    elif args.sample:
        rng = random.Random(1614)
        selected = []
        for group, count in (
            ("all-six", max(1, args.sample - 25)),
            ("m1-m2-time-order", 7),
            ("m1-m2-two-actions", 4),
            ("single-action", 3),
            ("m4-room-order", 5),
            ("reject", 6),
        ):
            group_cases = [case for case in cases if case["group"] == group]
            selected.extend(rng.sample(group_cases, min(len(group_cases), count)))
        cases = selected
    else:
        # Run the first unique task in each category early. Extended batches
        # then cover all combinations without heating the laptop unnecessarily.
        random.Random(1614).shuffle(cases)

    call_model = planner._ollama_chat
    cache = {}
    stats = Counter()

    def tracked_chat(messages, schema, token_limit):
        key = json.dumps([messages, schema, token_limit], sort_keys=True)
        if reuse_responses and key in cache:
            stats["exact_response_reuses"] += 1
            return cache[key]
        stats["live_requests"] += 1
        response = call_model(messages, schema, token_limit)
        if reuse_responses:
            cache[key] = response
        return response

    planner._ollama_chat = tracked_chat
    groups = {}
    started = time.monotonic()
    with (args.output / "cases.jsonl").open("w") as out:
        for i, case in enumerate(cases, 1):
            error = None
            transport_error = False
            try:
                actual = json.loads(json.dumps(planner.plan(case["prompt"])))
            except ValueError as exc:
                actual, error = None, str(exc)
            except RuntimeError as exc:
                actual, error = None, str(exc)
                transport_error = True
            passed = not transport_error and actual == case["expected"]
            groups.setdefault(case["group"], Counter())[("pass" if passed else "fail")] += 1
            out.write(json.dumps(
                {**case, "actual": actual, "passed": passed, "error": error}, ensure_ascii=False
            ) + "\n")
            if i % 100 == 0 or i == len(cases):
                out.flush()
                print(f"{i}/{len(cases)} cases, {stats['live_requests']} actual Ollama requests",
                      flush=True)

    passed = sum(result["pass"] for result in groups.values())
    summary = {
        "cases": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "seconds": round(time.monotonic() - started, 2),
        "mode": "exact-response reuse" if reuse_responses else "uncached live calls",
        **stats,
        "groups": groups,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return int(passed != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
