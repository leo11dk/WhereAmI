#!/usr/bin/env python3
"""Observe the three east rooms with the G1 camera, then enter the classroom.

Use the same team GPU Ollama service as the planner for camera inference.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from collections import Counter, deque
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

import numpy as np
from PIL import Image as PILImage
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.common.team_gpu import chat
from custom.common.landmark_routes import RouteWaypoint, plan_coordinate_route
from custom.common.landmarks import ROOM_TYPES, REGION_BOUNDS, Region, get_entrance
from custom.common.navigation_client import NavigationClient
from custom.common.regions import region_at
from custom.common.walking.mission import WalkingMission as Mission
from mission_api import FAIL, MissionResult, run_standalone

ROOM_ORDER = (Region.NORTH_ROOM, Region.MIDDLE_ROOM, Region.SOUTH_ROOM)
UNKNOWN = "unknown"

PROMPT = """Classify the room beyond the doorway in each labeled group of G1 camera images.
Use visible evidence only, regardless of the room position. Classroom: blackboard and
rows of student desks. Medical: hospital beds, medical supplies or wall cabinets.
Cafeteria: multiple dining tables and a serving counter. A table alone is ambiguous.
Camera groups may show multiple views of one room. Look past the corridor and doorway.
Return one JSON object with keys north_room, middle_room, south_room. Set each value to
classroom, medical, cafeteria, or unknown if you cannot see identifying evidence. Never
assign a label by elimination. Return only the JSON object."""

OUTSIDE_OFFSET_M = 1.0
CLOSER_OFFSET_M = 0.65
INSIDE_OFFSET_M = 0.95
CAMERA_SETTLE_NS = 350_000_000
CAMERA_MAX_AGE_NS = 1_200_000_000


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def image_array(message, dtype, channels):
    """Decode packed pixels while respecting any padding between rows."""
    if (not message.width or not message.height or
            message.step < message.width * channels * dtype.itemsize or
            len(message.data) < message.step * message.height):
        raise ValueError("invalid RGB dimensions or truncated rows")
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
    def classify(self, views):
        images = []
        labels = []
        for region in ROOM_ORDER:
            if not views.get(region):
                raise ValueError(f"No camera image for {region.value}")
            for jpeg in views[region]:
                images.append(base64.b64encode(jpeg).decode("ascii"))
                labels.append(f"Image {len(images)}: {region.value}")
        room_names = [r.value for r in ROOM_ORDER]
        schema = {
            "type": "object", "required": room_names, "additionalProperties": False,
            "properties": {k: {"type": "string", "enum": sorted(ROOM_TYPES | {UNKNOWN})}
                           for k in room_names},
        }
        payload = {
            "model": os.getenv("HAIC_M4_VLM_MODEL") or os.getenv("HAIC_PLANNER_MODEL", "qwen3.5:4b"),
            "format": schema, "stream": False, "think": False,
            "options": {"temperature": 0, "num_predict": 256},
            "messages": [{"role": "user", "content": PROMPT + "\n" + "\n".join(labels),
                          "images": images}],
        }
        url = os.getenv("HAIC_M4_VLM_URL") or os.getenv("HAIC_PLANNER_URL", "")
        for attempt in range(2):
            try:
                return parse_room_labels(chat(payload, timeout=300, override=url))
            except ValueError:
                # Retry malformed JSON only. Do not multiply long transport timeouts.
                if attempt:
                    raise


class Mission4(Mission):
    MISSION = 4

    def __init__(self) -> None:
        super().__init__()
        self.navigation = NavigationClient(self)
        self._frames = deque(maxlen=6)
        self._collecting = False
        self._frame_lock = Lock()
        self.create_subscription(
            Image, "/camera/color/image_raw", self._on_rgb,
            qos_profile_sensor_data, callback_group=self._api_group,
        )

    def _on_rgb(self, message):
        with self._frame_lock:
            if self._collecting:
                self._frames.append(message)

    def _position(self, session=None, timeout=25.0):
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

    def _move_to_view(self, region, *, inside, session, closer=False):
        door = get_entrance(region)
        outside = CLOSER_OFFSET_M if closer else OUTSIDE_OFFSET_M
        x = door.x + INSIDE_OFFSET_M if inside else door.x - outside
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
            goal_timeout = 2.5 * min(180.0, max(100.0, 45.0 + distance / 0.11))
            # Only the final camera stop has to settle both heading and position.
            if not inside and index == len(route) - 1:
                goal_timeout = 1000.0
            result = self.navigation.go_to(
                *waypoint.xy,
                yaw=0.0 if index == len(route) - 1 else None,
                timeout=goal_timeout,
                observation_session=session,
            )
            if not result.succeeded:
                raise RuntimeError(f"{region.value} {waypoint.stage}: {result.reason}")
            if (result.epoch, result.map_id) != session:
                raise RuntimeError("localization changed during room navigation")

    def _capture(self, region, session):
        # Retain frames only during this stop, never while travelling or inferring.
        with self._frame_lock:
            self._frames.clear()
            self._collecting = True
        try:
            return self._fresh_frame(region, session)
        finally:
            with self._frame_lock:
                self._collecting = False
                self._frames.clear()

    def _fresh_frame(self, region, session):
        after = self.get_clock().now().nanoseconds + CAMERA_SETTLE_NS
        deadline = monotonic() + 20.0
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
            initial = self._position(timeout=112.5)
            session = (initial.epoch, initial.map_id)
            requested = self.params.get("room_order")
            if requested is None:
                middle_y = get_entrance(Region.MIDDLE_ROOM).y
                visit_order = ROOM_ORDER if initial.y >= middle_y else tuple(reversed(ROOM_ORDER))
            else:
                rooms = dict(zip(("north", "middle", "south"), ROOM_ORDER))
                if (not isinstance(requested, (list, tuple)) or len(requested) != 3
                        or not all(isinstance(name, str) for name in requested)
                        or set(requested) != set(rooms)):
                    raise ValueError("room_order must contain north, middle and south once each")
                visit_order = tuple(rooms[name] for name in requested)
            views = {}
            for region in visit_order:
                self._move_to_view(region, inside=False, session=session)
                views[region] = [self._capture(region, session)]

            self.log("[mission 4] requesting room labels from team Ollama")
            labels = vlm.classify(views)
            self._position(session)
            unclear = rooms_to_reobserve(labels)
            if unclear:
                self.log(f"[mission 4] first VLM result {labels}; taking closer views")
                # Revisit in reverse from the last stop. Never enter an unidentified
                # room just to get a second image, even if the first labels collide.
                for region in reversed(visit_order):
                    if region not in unclear:
                        continue
                    self._move_to_view(region, inside=False, session=session, closer=True)
                    views[region].append(self._capture(region, session))
                labels = vlm.classify(views)
                self._position(session)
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
            self._position(session)
            return self.result(rooms=answer)
        except (RuntimeError, OSError, ValueError) as exc:
            self.navigation.clear_room_semantics()
            self.log(f"[mission 4] {exc}")
            return MissionResult(4, FAIL, str(exc))
        finally:
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission4))
