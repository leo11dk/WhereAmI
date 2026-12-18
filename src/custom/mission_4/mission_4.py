#!/usr/bin/env python3
"""Observe the three east rooms with the G1 camera, then enter the classroom.

Run from src with python main.py --missions 4 --no-wait --no-step.
Set OPENAI_API_KEY in the terminal for the default VLM. A team server can be
configured with HAIC_M4_VLM_URL, HAIC_M4_VLM_MODEL and, if needed, HAIC_M4_VLM_KEY.
Keep keys in environment variables.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from collections import Counter, deque
from inspect import signature
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image as PILImage
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.common.landmark_routes import RouteWaypoint, plan_coordinate_route
from custom.common.landmarks import ROOM_TYPES, REGION_BOUNDS, Region, get_entrance
from custom.common.navigation_client import NavigationClient
from custom.common.regions import region_at
from mission_api import FAIL, Mission, MissionResult, run_standalone

ROOM_ORDER = (Region.NORTH_ROOM, Region.MIDDLE_ROOM, Region.SOUTH_ROOM)
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
UNKNOWN = "unknown"

PROMPT = """Classify the room beyond the doorway in each labeled group of G1 camera images.
Use visible evidence only. Classroom: blackboard and student desks. Medical: hospital bed,
medical supplies or first-aid furniture. Cafeteria: food, dining tables or a serving counter.
Camera groups may show multiple views of one room. Look past the corridor and doorway.
Return one JSON object with keys north_room, middle_room, south_room. Set each value to
classroom, medical, cafeteria, or unknown if you cannot see identifying evidence. Never
assign a label by elimination. Return only the JSON object."""

OUTSIDE_OFFSET_M = 1.0
INSIDE_OFFSET_M = 0.95
CAMERA_SETTLE_NS = 350_000_000
CAMERA_MAX_AGE_NS = 1_200_000_000


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def image_array(message, dtype, channels):
    """Decode packed pixels while respecting any padding between rows."""
    return np.ndarray(
        (message.height, message.width, channels),
        dtype=dtype,
        buffer=bytes(message.data),
        strides=(message.step, channels * dtype.itemsize, dtype.itemsize),
    )


def parse_room_labels(answer):
    """Validate the model's format, retaining unknowns for a second look."""
    if not isinstance(answer, str):
        raise ValueError("VLM did not return text")
    text = answer.strip()
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0] in ("```", "```json") and lines[-1] == "```":
        text = "\n".join(lines[1:-1])
    labels = json.loads(text)
    if not isinstance(labels, dict) or labels.keys() != {region.value for region in ROOM_ORDER}:
        raise ValueError("VLM must return north_room, middle_room and south_room")
    if any(not isinstance(label, str) or label not in ROOM_TYPES | {UNKNOWN}
           for label in labels.values()):
        raise ValueError("VLM returned an unsupported room label")
    return labels


def rooms_to_reobserve(labels):
    counts = Counter(labels.values())
    return tuple(
        region for region in ROOM_ORDER
        if labels[region.value] == UNKNOWN or counts[labels[region.value]] > 1
    )


class RoomVLM:
    def __init__(self):
        self.url = os.environ.get("HAIC_M4_VLM_URL", OPENAI_URL).strip()
        self.model = os.environ.get("HAIC_M4_VLM_MODEL", "").strip()
        self.key = os.environ.get("HAIC_M4_VLM_KEY", "").strip()
        if self.url == OPENAI_URL:
            self.model = self.model or "gpt-5.4-mini"
            self.key = self.key or os.environ.get("OPENAI_API_KEY", "").strip()
            if not self.key:
                raise RuntimeError("Set OPENAI_API_KEY for Mission 4")
        if not self.model or not self.url.startswith(("https://", "http://")):
            raise RuntimeError("Set HAIC_M4_VLM_MODEL and a valid HAIC_M4_VLM_URL")

    def classify(self, views):
        parts = [{"type": "text", "text": PROMPT}]
        for region in ROOM_ORDER:
            parts.append({"type": "text", "text": f"Images for {region.value}"})
            for jpeg in views[region]:
                encoded = base64.b64encode(jpeg).decode("ascii")
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                })
        payload = {"model": self.model, "messages": [{"role": "user", "content": parts}]}
        if self.url == OPENAI_URL:
            payload.update(store=False, max_completion_tokens=300)
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        request = Request(self.url, data=json.dumps(payload).encode(), headers=headers)
        for attempt in range(2):
            try:
                with urlopen(request, timeout=120.0) as response:
                    reply = json.load(response)
                return parse_room_labels(reply["choices"][0]["message"]["content"])
            except HTTPError as exc:
                if attempt == 0 and 500 <= exc.code < 600:
                    continue
                raise RuntimeError(f"VLM API returned HTTP {exc.code}") from None
            except TimeoutError:
                raise RuntimeError(
                    "Mission 4 VLM response timed out after 120 seconds"
                ) from None
            except URLError:
                if attempt == 0:
                    continue
                raise RuntimeError("Could not reach the Mission 4 VLM endpoint") from None
            except (KeyError, IndexError, TypeError, ValueError):
                if attempt == 0:
                    continue
                raise RuntimeError("The VLM did not return valid room labels") from None


class Mission4(Mission):
    MISSION = 4

    def __init__(self) -> None:
        super().__init__()
        self.navigation = NavigationClient(self)
        self._supports_observation_session = (
            "observation_session" in signature(self.navigation.go_to).parameters
        )
        self._frames = deque(maxlen=6)
        self._frame_lock = Lock()
        self.create_subscription(
            Image, "/camera/color/image_raw", self._on_rgb,
            qos_profile_sensor_data, callback_group=self._api_group,
        )

    def _on_rgb(self, message):
        with self._frame_lock:
            self._frames.append(message)

    def _position(self, session=None, timeout=10.0):
        deadline = monotonic() + timeout
        last_reason = "ROS context stopped"
        while self.context.ok() and monotonic() < deadline:
            position = self.navigation.get_position()
            if position.valid:
                if session is not None and (position.epoch, position.map_id) != session:
                    raise RuntimeError("localization changed during room recognition")
                return position
            last_reason = position.reason
            sleep(0.05)
        raise TimeoutError(f"localization unavailable: {last_reason}")

    def _move_to_view(self, region, *, inside, session):
        door = get_entrance(region)
        x = door.x + INSIDE_OFFSET_M if inside else door.x - OUTSIDE_OFFSET_M
        goal = (x, door.y)
        position = self._position(session)
        route = plan_coordinate_route((position.x, position.y), goal)
        # Room-view points lie in the corridor. Traverse between distant views
        # along the corridor spine instead of cutting diagonally across doors.
        if (region_at(position.x, position.y) == Region.CORRIDOR.value
                and region_at(*goal) == Region.CORRIDOR.value
                and abs(goal[1] - position.y) > 2.0):
            corridor = REGION_BOUNDS[Region.CORRIDOR]
            spine_x = (corridor[0] + corridor[1]) / 2
            spine_route = []
            if abs(position.x - spine_x) > 0.15:
                spine_route.append(RouteWaypoint(
                    'corridor_spine_entry', (spine_x, position.y), Region.CORRIDOR.value
                ))
            spine_route.append(RouteWaypoint(
                'corridor_spine_traverse', (spine_x, goal[1]), Region.CORRIDOR.value
            ))
            if abs(goal[0] - spine_x) > 0.15:
                spine_route.append(RouteWaypoint(
                    'corridor_viewpoint', goal, Region.CORRIDOR.value
                ))
            route = tuple(spine_route)
        # The last two inside waypoints may coincide almost exactly.
        if (len(route) > 1 and route[-2].stage == "enter_destination"
                and abs(route[-2].xy[0] - x) <= 0.15):
            route = (*route[:-2], route[-1])
        self.log(f"[mission 4] {region.value} viewpoint {goal}")
        for index, waypoint in enumerate(route):
            current = self._position(session)
            distance = float(np.hypot(waypoint.xy[0] - current.x,
                                      waypoint.xy[1] - current.y))
            # Long corridor legs need time for the robot's slow, stop-confirmed gait.
            goal_timeout = min(180.0, max(100.0, 45.0 + distance / 0.11))
            # The Mission 2 branch can bind a goal to the observation session.
            session_option = (
                {"observation_session": session} if self._supports_observation_session else {}
            )
            result = self.navigation.go_to(
                *waypoint.xy,
                yaw=0.0 if index == len(route) - 1 else None,
                timeout=goal_timeout,
                max_vx=0.60,
                **session_option,
            )
            if not result.succeeded:
                raise RuntimeError(f"{region.value} {waypoint.stage}: {result.reason}")
            if (result.epoch, result.map_id) != session:
                raise RuntimeError("localization changed during room navigation")

    def _capture(self, region, session):
        after = self.get_clock().now().nanoseconds + CAMERA_SETTLE_NS
        deadline = monotonic() + 8.0
        while self.context.ok() and monotonic() < deadline:
            now = self.get_clock().now().nanoseconds
            with self._frame_lock:
                frames = tuple(self._frames)
            for frame in reversed(frames):
                stamp = stamp_ns(frame)
                if stamp <= after or not 0 <= now - stamp <= CAMERA_MAX_AGE_NS:
                    continue
                if frame.encoding != "rgb8":
                    raise ValueError(f"unexpected G1 color encoding: {frame.encoding}")
                rgb = image_array(frame, np.dtype("u1"), 3)
                with BytesIO() as buffer:
                    PILImage.fromarray(rgb).save(buffer, format="JPEG", quality=90)
                    jpeg = buffer.getvalue()
                self._position(session)
                self.log(f"[mission 4] captured {region.value}")
                return jpeg
            sleep(0.05)
        raise TimeoutError(f"{region.value}: no fresh RGB frame on /camera/color/image_raw")

    def run(self) -> MissionResult:
        try:
            vlm = RoomVLM()
            self.begin_mission(4, timeout=20.0)
            self.navigation.clear_room_semantics()
            initial = self._position(timeout=45.0)
            session = (initial.epoch, initial.map_id)
            # Start at the nearer end of the corridor and make one pass.
            middle_y = get_entrance(Region.MIDDLE_ROOM).y
            visit_order = ROOM_ORDER if initial.y >= middle_y else tuple(reversed(ROOM_ORDER))
            views = {}
            for region in visit_order:
                self._move_to_view(region, inside=False, session=session)
                views[region] = [self._capture(region, session)]

            labels = vlm.classify(views)
            unclear = rooms_to_reobserve(labels)
            if unclear:
                self.log(f"[mission 4] first VLM result {labels}; taking closer views")
                for region in unclear:
                    self._move_to_view(region, inside=True, session=session)
                    views[region].append(self._capture(region, session))
                labels = vlm.classify(views)
            if rooms_to_reobserve(labels):
                raise RuntimeError(f"room labels still ambiguous after a second view: {labels}")

            answer = [labels[region.value] for region in ROOM_ORDER]
            classroom = ROOM_ORDER[answer.index("classroom")]
            self.log(f"[mission 4] north -> south {answer}; classroom: {classroom.value}")
            self._move_to_view(classroom, inside=True, session=session)
            position = self._position(session)
            if region_at(position.x, position.y, margin=0.4) != classroom.value:
                raise RuntimeError("estimated pelvis position is outside the classroom interior")
            self.navigation.set_room_semantics(labels)
            return self.result(rooms=answer)
        except (RuntimeError, TimeoutError, ValueError) as exc:
            self.log(f"[mission 4] {exc}")
            return MissionResult(4, FAIL, str(exc))
        finally:
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission4))
