"""Published world-coordinate landmarks, independent of ROS and mapping backend.

Source: upstream README coordinate tables, checked 2026-11-30. This is reference
geometry, not an occupancy map or a sensor-derived robot pose. Room functions
(classroom/medical/cafeteria) and cone colors are assigned separately at runtime.
"""

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType


PUBLIC_MAP_SOURCE = (
    'https://github.com/goodhsm2000/HAIC-Humanoid-AI-Challenge/blob/main/README.md'
)
PUBLIC_MAP_README_BLOB_SHA = '9af9018b2c2adde201a24ac0aac68145063ccc5f'
WORLD_FRAME = 'world'
SPAWN_POSE = (16.0, 11.0, 0.0)
BUILDING_BOUNDS = (5.5, 23.0, 0.0, 26.0)


class Region(str, Enum):
    NORTH_ROOM = 'north_room'
    MIDDLE_ROOM = 'middle_room'
    SOUTH_ROOM = 'south_room'
    CORRIDOR = 'corridor'
    CONE_ROOM = 'cone_room'
    CLIFF_COURSE = 'cliff_course'
    SOCCER_FIELD = 'soccer_field'


class RoomType(str, Enum):
    CLASSROOM = 'classroom'
    MEDICAL = 'medical'
    CAFETERIA = 'cafeteria'


class LandmarkId(str, Enum):
    SPAWN = 'spawn'
    NORTH_ROOM_CENTER = 'north_room_center'
    NORTH_ROOM_ENTRANCE = 'north_room_entrance'
    MIDDLE_ROOM_CENTER = 'middle_room_center'
    MIDDLE_ROOM_ENTRANCE = 'middle_room_entrance'
    SOUTH_ROOM_CENTER = 'south_room_center'
    SOUTH_ROOM_ENTRANCE = 'south_room_entrance'
    CONE_ROOM_ENTRANCE = 'cone_room_entrance'
    LEFT_CONE_CENTER = 'left_cone_center'
    MIDDLE_CONE_CENTER = 'middle_cone_center'
    RIGHT_CONE_CENTER = 'right_cone_center'
    CLIFF_ENTRANCE = 'cliff_entrance'
    CLIFF_EXIT = 'cliff_exit'
    SOCCER_FIELD_ENTRANCE = 'soccer_field_entrance'


@dataclass(frozen=True)
class WorldLandmark:
    id: LandmarkId
    x: float
    y: float
    region: Region
    yaw: float | None = None
    approach_offset: tuple[float, float] = (0.0, 0.0)

    @property
    def xy(self):
        return self.x, self.y

    @property
    def navigation_xy(self):
        """Reachable standing target; xy remains the published reference point."""
        return tuple(v + offset for v, offset in zip(self.xy, self.approach_offset))

    @property
    def frame(self):
        return WORLD_FRAME


# Region bounds retain the existing public-geometry classification. Values are
# (xmin, xmax, ymin, ymax); doorway points remain outside strict interior tests.
REGION_BOUNDS = MappingProxyType({
    Region.NORTH_ROOM: (18.0, 23.0, 14.0, 21.0),
    Region.MIDDLE_ROOM: (18.0, 23.0, 7.0, 14.0),
    Region.SOUTH_ROOM: (18.0, 23.0, 0.0, 7.0),
    Region.CORRIDOR: (13.0, 18.0, 0.0, 21.0),
    Region.CONE_ROOM: (13.0, 18.0, 21.0, 26.0),
    Region.CLIFF_COURSE: (5.5, 13.0, 10.5, 21.0),
    Region.SOCCER_FIELD: (5.5, 13.0, 0.0, 10.5),
})
ROOM_SLOTS = frozenset(region.value for region in (
    Region.NORTH_ROOM, Region.MIDDLE_ROOM, Region.SOUTH_ROOM,
))
ROOM_TYPES = frozenset(kind.value for kind in RoomType)

LANDMARKS = MappingProxyType({
    point.id: point for point in (
        WorldLandmark(LandmarkId.SPAWN, *SPAWN_POSE[:2],
                      Region.CORRIDOR, yaw=SPAWN_POSE[2]),
        WorldLandmark(LandmarkId.NORTH_ROOM_CENTER, 20.5, 17.5, Region.NORTH_ROOM),
        WorldLandmark(LandmarkId.NORTH_ROOM_ENTRANCE, 18.0, 17.5, Region.NORTH_ROOM),
        WorldLandmark(LandmarkId.MIDDLE_ROOM_CENTER, 20.5, 10.5, Region.MIDDLE_ROOM),
        WorldLandmark(LandmarkId.MIDDLE_ROOM_ENTRANCE, 18.0, 10.5, Region.MIDDLE_ROOM),
        WorldLandmark(LandmarkId.SOUTH_ROOM_CENTER, 20.5, 3.5, Region.SOUTH_ROOM),
        # Door y differs from the room center: do not round this to 3.5.
        WorldLandmark(LandmarkId.SOUTH_ROOM_ENTRANCE, 18.0, 3.59, Region.SOUTH_ROOM),
        WorldLandmark(LandmarkId.CONE_ROOM_ENTRANCE, 15.5, 21.0, Region.CONE_ROOM),
        WorldLandmark(LandmarkId.LEFT_CONE_CENTER, 14.0, 24.8, Region.CONE_ROOM,
                      approach_offset=(0.0, -0.85)),
        WorldLandmark(LandmarkId.MIDDLE_CONE_CENTER, 15.5, 24.8, Region.CONE_ROOM,
                      approach_offset=(0.0, -0.85)),
        WorldLandmark(LandmarkId.RIGHT_CONE_CENTER, 17.0, 24.8, Region.CONE_ROOM,
                      approach_offset=(0.0, -0.85)),
        WorldLandmark(LandmarkId.CLIFF_ENTRANCE, 13.0, 20.125, Region.CLIFF_COURSE),
        WorldLandmark(LandmarkId.CLIFF_EXIT, 13.0, 11.375, Region.CLIFF_COURSE),
        WorldLandmark(LandmarkId.SOCCER_FIELD_ENTRANCE, 13.0, 9.1, Region.SOCCER_FIELD),
    )
})

ENTRANCES = MappingProxyType({
    Region.NORTH_ROOM: LandmarkId.NORTH_ROOM_ENTRANCE,
    Region.MIDDLE_ROOM: LandmarkId.MIDDLE_ROOM_ENTRANCE,
    Region.SOUTH_ROOM: LandmarkId.SOUTH_ROOM_ENTRANCE,
    Region.CONE_ROOM: LandmarkId.CONE_ROOM_ENTRANCE,
    Region.CLIFF_COURSE: LandmarkId.CLIFF_ENTRANCE,
    Region.SOCCER_FIELD: LandmarkId.SOCCER_FIELD_ENTRANCE,
})


def get_landmark(landmark: LandmarkId | str) -> WorldLandmark:
    try:
        return LANDMARKS[LandmarkId(landmark)]
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f'unknown public landmark: {landmark!r}') from exc


def get_entrance(region: Region | str) -> WorldLandmark:
    """Look up a physical room/area slot, not a randomized semantic room type."""
    try:
        return get_landmark(ENTRANCES[Region(region)])
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f'no published entrance for region: {region!r}') from exc


@dataclass(frozen=True)
class DoorGeometry:
    landmark: LandmarkId
    width_m: float
    normal: tuple[float, float]
    wall_thickness_m: float

    @property
    def observed_face_center(self):
        point = get_landmark(self.landmark)
        return tuple(value - normal * self.wall_thickness_m / 2
                     for value, normal in zip(point.xy, self.normal))


# Published layout.json structural openings, not runtime room assignments.
PUBLIC_DOOR_LAYOUT_BLOB_SHA = '4fec85c684b8515eac8ec9f9fc3f106a75736579'
DOOR_GEOMETRY = (
    DoorGeometry(LandmarkId.NORTH_ROOM_ENTRANCE, 1.6, (1.0, 0.0), 0.005),
    DoorGeometry(LandmarkId.MIDDLE_ROOM_ENTRANCE, 1.6, (1.0, 0.0), 0.005),
    DoorGeometry(LandmarkId.SOUTH_ROOM_ENTRANCE, 1.4689, (1.0, 0.0), 0.005),
    DoorGeometry(LandmarkId.CONE_ROOM_ENTRANCE, 1.4, (0.0, 1.0), 0.08),
    DoorGeometry(LandmarkId.CLIFF_ENTRANCE, 1.2, (-1.0, 0.0), 0.08),
    DoorGeometry(LandmarkId.CLIFF_EXIT, 1.2, (-1.0, 0.0), 0.08),
    DoorGeometry(LandmarkId.SOCCER_FIELD_ENTRANCE, 1.5, (-1.0, 0.0), 0.08),
)
