from __future__ import annotations

from copy import deepcopy
import json
import math
import os
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from custom.common.team_gpu import chat


COLORS = ("blue", "green", "orange")
PLAN_SCHEMA = {
    "type": "object",
    "required": ["steps"],
    "additionalProperties": False,
    "properties": {
        "steps": {
            "type": "array",
            "maxItems": 6,
            "items": {
                "type": "object",
                "required": ["mission", "goal", "color"],
                "additionalProperties": False,
                "properties": {
                    "mission": {"type": "integer", "enum": [1, 2, 3, 4, 5, 6]},
                    "goal": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "color": {"enum": [*COLORS, None]},
                },
            },
        }
    },
}

SYSTEM_PROMPT = """Extract the exact sequence of robot missions in the instruction.
Return one step for every requested mission, including actions in before/after
clauses. For "A before B" or "Before B, do A", output A then B.
For "A after B" or "After B, do A", output B then A.
Include the final action even when it is introduced by "finish with" or "finally".
Close the steps array immediately after the last requested mission.

1: Walk to the specified world coordinates. Copy both coordinates into goal as [x, y].
2: Go to the cone of the specified color. Copy it into color as blue, green, or orange.
3: Traverse the cliff or gap course from entrance to exit.
4: Identify the rooms and deliver the pencil to the classroom.
5: Use the Panda arm to place the pencil into the pencil holder.
6: Score a soccer goal by putting the ball into the net.

Placing a pencil into a holder with the arm is different from carrying a pencil
to the classroom. Do not report a walk-to-coordinate step for either action.

Use null for goal and color when they do not apply or the instruction omits them.
Use an empty steps array if the requested actions or their order cannot be determined.
Keep every explicitly requested step. Do not infer additional missions, coordinates, or colors.
Some instructions ask for only one or two missions. Mission 6 requires an explicit
request to score in soccer or put the ball in the net.
"""

EXAMPLES = (
    (
        "Before scoring a goal, go to the orange cone. Finally walk to (15.3, 12).",
        [(2, None, "orange"), (6, None, None), (1, [15.3, 12], None)],
    ),
    (
        "Go to the blue cone after delivering a pencil to the classroom.",
        [(4, None, None), (2, None, "blue")],
    ),
    (
        "Start by scoring. Next, have the Panda place the pencil in the holder. "
        "Then visit the green cone and walk to (16.5, 8). "
        "After that, identify the rooms and deliver the pencil to the classroom. "
        "Finish with the cliff course.",
        [
            (6, None, None), (5, None, None), (2, None, "green"),
            (1, [16.5, 8], None), (4, None, None), (3, None, None),
        ],
    ),
    (
        "Use the Panda arm to place the wooden pencil into its holder.",
        [(5, None, None)],
    ),
    (
        "Identify the rooms and deliver a pencil to the classroom.",
        [
            (4, None, None),
        ],
    ),
    (
        "Find the orange cone after walking to (15.8, 7.5).",
        [(1, [15.8, 7.5], None), (2, None, "orange")],
    ),
    (
        "After the Panda places the pencil into its holder, traverse the gaps.",
        [(5, None, None), (3, None, None)],
    ),
)
WORLD_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
NUMBER = re.compile(rf"(?<![\w.]){WORLD_NUMBER}(?!\w|\.[0-9])")
PARENTHESIZED_NUMBER = re.compile(r"\(\s*(?:[+-]?(?:[0-9]|\.[0-9])|,)[^()]*\)")
WORLD_PAIR = re.compile(rf"\(\s*({WORLD_NUMBER})\s*,\s*({WORLD_NUMBER})\s*\)")
ROOM_SURVEY = re.compile(r"\b(?:identify|inspect|classify|survey)\b.*\brooms?\b", re.I)
CLASSROOM_DELIVERY = re.compile(r"\b(?:deliver|carry|take|bring)\b.*\bpencil\b.*\bclassroom\b", re.I)
SEQUENCE_BREAK = re.compile(
    r"(?<=[.!?])\s+|;\s*|(?:,\s*|\s+)(?:and\s+)?"
    r"(?:then|next|finally|after that)\s+(?!(?:north|middle|south)\b)",
    re.I,
)
FRONTED_ORDER = re.compile(r"^(before|after)\s+(.+?),\s*(?=[a-z])(.+)$", re.I)
INFIX_ORDER = re.compile(r"^(.+?)\b(before|after)\s+(.+)$", re.I)
ROOM_DIRECTION = re.compile(r"\b(north|south)\s*-?\s*to\s*-?\s*(north|south)\b", re.I)
ROOM_SEQUENCE = re.compile(
    r"\b(north|middle|south)(?:\s+room)?\s*(?:,\s*|\s+then\s+)"
    r"(north|middle|south)(?:\s+room)?\s*(?:,\s*|\s+and\s+|\s+then\s+)"
    r"(?:and\s+|then\s+)?(north|middle|south)\b",
    re.I,
)
NON_MOVEMENT_REQUEST = re.compile(
    r"\b(?:without\s+(?:moving|walking|delivering|doing anything)|do\s+not|don['’]t|"
    r"skip|skipping|omit|cancel|do\s+nothing|stay\s+(?:still|put)|remain\s+still|"
    r"never|avoid|unless|if|ignore|instead|disregard)\b|"
    r"(?:^|[.!?]\s*)(?:what|where|when is|why|which|how|is there|tell me|describe)\b",
    re.I,
)
ACTION_CUES = {
    1: re.compile(r"\b(?:walk(?:ing|ed|s)?|mov(?:e|es|ed|ing)|point|coordinates?)\b", re.I),
    2: re.compile(r"\bcone\b", re.I),
    3: re.compile(r"\b(?:cliff|gaps?|chasm|ravine)\b", re.I),
    4: re.compile(r"\b(?:classroom|rooms)\b", re.I),
    5: re.compile(r"\b(?:panda|franka|holder|gripper)\b", re.I),
    6: re.compile(r"\b(?:soccer|football|net|score|scoring|kick)\b", re.I),
}
MISSION_NUMBERS = re.compile(
    r"\bmissions?\s*(?:(?:no\.?|number|#)\s*)?(?:[1-6]|one|two|three|four|five|six)\b", re.I
)
ACTION_WORDS = {
    3: {"cliff", "gap", "gaps", "course", "chasm", "ravine", "traverse"},
    4: {"classroom", "deliver", "delivering", "delivery", "room", "rooms"},
    5: {"panda", "franka", "holder", "gripper", "manipulator", "pick", "place", "cup"},
    6: {"score", "scoring", "soccer", "football", "kick", "net"},
}
RETRY_PROMPT = """Convert the robot command to an ordered list of steps.
Walking to (x, y) is mission 1 with goal [x, y]. Finding a colored cone is
mission 2 with color copied from the command. Crossing the gaps is mission 3.
Classroom delivery is mission 4, Panda pencil placement is mission 5, and
scoring a soccer goal is mission 6.
A after B means B then A. A before B means A then B.
Set fields that do not apply to null. Do not guess a missing goal or color.
List only actions named in the command. If it names two actions, return exactly
two steps and close the array. Keep the order and copy every applicable value.
Example input: Find the blue cone after walking to (14.5, 15).
Example output: {"steps":[{"mission":1,"goal":[14.5,15],"color":null},{"mission":2,"goal":null,"color":"blue"}]}
Apply this reasoning to the new command. Copy its own coordinates and color.
"""


def _request_plan(instruction: str, schema: dict = PLAN_SCHEMA) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example, steps in EXAMPLES:
        messages.append({"role": "user", "content": example})
        messages.append({"role": "assistant", "content": json.dumps({
            "steps": [{"mission": mission, "goal": goal, "color": color}
                      for mission, goal, color in steps]
        })})
    messages.append({"role": "user", "content": instruction})
    return _ollama_chat(messages, schema, 512)


def _ollama_chat(messages: list[dict], schema: dict, token_limit: int) -> str:
    model = os.environ.get("HAIC_PLANNER_MODEL", "qwen3.5:4b")
    payload = {
        "model": model,
        "messages": messages,
        "format": schema,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": token_limit},
    }
    return chat(payload, timeout=60, override=os.environ.get("HAIC_PLANNER_URL", ""))


def _parse_steps(content: str, instruction: str) -> list[int | tuple[int, dict]]:
    try:
        result = json.loads(content)
    except (TypeError, ValueError) as exc:
        raise ValueError("The planner did not return valid JSON.") from exc
    steps = result.get("steps") if isinstance(result, dict) else None
    if not isinstance(steps, list) or not steps:
        raise ValueError("No mission steps could be determined from the instruction.")
    if len(steps) > 6:
        raise ValueError("A plan can contain at most six mission steps.")

    instruction_numbers = [float(match.group()) for match in NUMBER.finditer(instruction)]
    world_pairs = [
        [float(value) for value in match.groups()] for match in WORLD_PAIR.finditer(instruction)
    ]
    instruction_words = set(re.findall(r"[a-z]+", instruction.lower()))
    plan_steps = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("The planner returned an invalid mission step.")
        mission = step.get("mission")
        if type(mission) is not int or not 1 <= mission <= 6:
            raise ValueError(f"Invalid mission number: {mission!r}.")
        if mission == 1:
            goal = world_pairs[0] if len(world_pairs) == 1 else step.get("goal")
            if not isinstance(goal, list) or len(goal) != 2 or not all(
                type(value) in (int, float) and math.isfinite(value) for value in goal
            ):
                raise ValueError("Mission 1 requires two finite world coordinates.")
            if not any(
                instruction_numbers[i:i + 2] == goal
                for i in range(len(instruction_numbers) - 1)
            ):
                raise ValueError("Mission 1 coordinates must appear in x, y order in the instruction.")
            plan_steps.append((mission, {"goal": goal}))
        elif mission == 2:
            color = step.get("color")
            if color not in COLORS or color not in instruction_words:
                raise ValueError("Mission 2 requires the cone color blue, green, or orange.")
            plan_steps.append((mission, {"color": color}))
        else:
            if ACTION_WORDS[mission].isdisjoint(instruction_words):
                raise ValueError(f"Mission {mission} is not supported by the instruction.")
            plan_steps.append(mission)
    return plan_steps


def _single_action(instruction: str) -> int | None:
    actions = [
        mission for mission, cue in ACTION_CUES.items()
        if cue.search(instruction)
        and (mission != 1 or len(NUMBER.findall(instruction)) >= 2)
    ]
    return actions[0] if len(actions) == 1 else None


def _order_clause(clause: str) -> tuple[str, ...]:
    fronted = FRONTED_ORDER.fullmatch(clause)
    infix = INFIX_ORDER.fullmatch(clause) if fronted is None else None
    if fronted:
        relation, mentioned_first, mentioned_second = fronted.groups()
        # "After A, B before C" fixes all three positions. "After A, B after C"
        # leaves A vs C open, so ask for separate sentences in that case.
        nested = INFIX_ORDER.fullmatch(mentioned_second)
        if nested:
            middle, inner, last = nested.groups()
            parts = (mentioned_first.strip(), middle.strip(), last.strip())
            if all(_single_action(part) for part in parts):
                if relation.lower() == inner.lower():
                    raise ValueError("Use separate sentences to give the order of all three actions.")
                return parts if relation.lower() == "after" else parts[::-1]
        first, second = (mentioned_second, mentioned_first) if relation.lower() == "before" else (
            mentioned_first, mentioned_second
        )
    elif infix:
        mentioned_first, relation, mentioned_second = infix.groups()
        first, second = (mentioned_first, mentioned_second) if relation.lower() == "before" else (
            mentioned_second, mentioned_first
        )
    else:
        return (clause,)
    if _single_action(first) is None or _single_action(second) is None:
        return (clause,)
    return first.strip(), second.strip()


def _natural_steps(instruction: str) -> list:
    schema = PLAN_SCHEMA
    action = _single_action(instruction)
    if action is not None:
        schema = deepcopy(PLAN_SCHEMA)
        steps = schema["properties"]["steps"]
        steps.update(minItems=1, maxItems=1)
        steps["items"]["properties"]["mission"]["enum"] = [action]

    def validate(content):
        steps = _parse_steps(content, instruction)
        if action is not None:
            if len(steps) != 1 or (steps[0][0] if isinstance(steps[0], tuple) else steps[0]) != action:
                raise ValueError("The planner returned an action that does not match the instruction.")
        return steps

    try:
        return validate(_request_plan(instruction, schema))
    except ValueError:
        messages = [
            {"role": "system", "content": RETRY_PROMPT},
            {"role": "user", "content": instruction},
        ]
        return validate(_ollama_chat(messages, schema, 256))


def _room_visit_order(instruction: str) -> list[str] | None:
    if match := ROOM_SEQUENCE.search(instruction):
        order = [position.lower() for position in match.groups()]
        if len(set(order)) != 3:
            raise ValueError("The room visit order must contain three different room positions.")
        return order
    if match := ROOM_DIRECTION.search(instruction):
        start, end = (position.lower() for position in match.groups())
        if start == end:
            raise ValueError("Choose a room sweep from one end to the other.")
        return [start, "middle", end]
    return None


def plan(instruction: str) -> list:
    """Return ordered mission numbers (1-6) or (number, params) pairs."""

    instruction = instruction.strip()
    if not instruction:
        raise ValueError("Enter an English mission instruction.")
    if NON_MOVEMENT_REQUEST.search(instruction):
        raise ValueError("The instruction does not authorize the requested robot movement.")
    if MISSION_NUMBERS.search(instruction):
        raise ValueError("Describe actions in English without mission numbers.")

    # Bind clear time clauses before asking the model to interpret each action.
    clauses = []
    for fragment in SEQUENCE_BREAK.split(instruction):
        if not fragment.strip():
            continue
        for clause in _order_clause(fragment.strip()):
            if (
                clauses
                and ROOM_SURVEY.search(clauses[-1])
                and not CLASSROOM_DELIVERY.search(clauses[-1])
                and CLASSROOM_DELIVERY.search(clause)
                and _single_action(clauses[-1]) == _single_action(clause) == 4
            ):
                # Room identification and pencil delivery together form mission 4.
                clauses[-1] = f"{clauses[-1].rstrip('.!?')} and {clause}"
            else:
                clauses.append(clause)
    if len(clauses) > 6:
        raise ValueError("A plan can contain at most six mission steps.")
    for clause in clauses:
        if ACTION_CUES[2].search(clause) and _single_action(clause) == 2:
            colors = set(re.findall(r"\b(?:blue|green|orange)\b", clause.lower()))
            if len(colors) != 1:
                raise ValueError("Specify one cone color per action.")
        if ACTION_CUES[1].search(clause) and any(
            WORLD_PAIR.fullmatch(match.group()) is None
            for match in PARENTHESIZED_NUMBER.finditer(clause)
        ):
            raise ValueError("Mission 1 requires a complete (x, y) coordinate pair.")

    steps = []
    for clause in clauses:
        clause_steps = _natural_steps(clause)
        room_order = _room_visit_order(clause) if 4 in clause_steps else None
        if room_order is not None:
            clause_steps = [
                (4, {"room_order": room_order}) if mission == 4 else mission
                for mission in clause_steps
            ]
        steps.extend(clause_steps)
    if len(steps) > 6:
        raise ValueError("A plan can contain at most six mission steps.")
    return steps


if __name__ == "__main__":
    for number, step in enumerate(plan(" ".join(sys.argv[1:])), 1):
        print(f"{number}. {step}")
