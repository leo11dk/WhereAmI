"""Short, map-checked steering targets for the cone room in online mapping."""

import numpy as np

from .planning import segment_free
from .public_map import DOOR_GEOMETRY, Region, get_entrance

_DOOR = get_entrance(Region.CONE_ROOM)
_WIDTH = next(d.width_m for d in DOOR_GEOMETRY if d.landmark == _DOOR.id)


def observed_center(points):
    """Estimate the opening only if both jambs are backed by wall returns."""
    xy = np.asarray(points, dtype=float).reshape(-1, 2)
    x = xy[np.abs(xy[:, 1] - _DOOR.y) < 0.18, 0] - _DOOR.x
    left = x[(x < -0.40) & (x > -1.15)]
    right = x[(x > 0.40) & (x < 1.15)]
    if min(left.size, right.size) < 3 or min(np.ptp(left), np.ptp(right)) < 0.10:
        return None
    lo, hi = float(left.max()), float(right.min())
    if abs(hi - lo - _WIDTH) > 0.14 or abs(lo + hi) > 0.36:
        return None
    return _DOOR.x + (lo + hi) / 2


def crossing_target(pose, goal, free, geom, observations):
    """Return a local aim point, or leave the current route untouched."""
    x, y = pose[:2]
    if abs(goal[0] - _DOOR.x) > 0.32 or abs(x - _DOOR.x) > 0.44:
        return None
    direction = 1 if goal[1] > _DOOR.y else -1
    near_goal = direction * (goal[1] - _DOOR.y)
    ahead = direction * (_DOOR.y - y)
    # Limit this to the two door-crossing legs. Don't guide a robot heading
    # to the staging point, already clear, or heading for a cone.
    if not (0.60 <= near_goal <= 1.40 and -0.38 <= ahead <= 2.10):
        return None
    if free is None or geom is None:
        return None
    centers = []
    for sensor in ('scan', 'cloud'):
        if sensor in observations:
            center = observed_center(observations[sensor][0])
            if center is not None:
                centers.append(center)
    if len(centers) == 2 and abs(centers[0] - centers[1]) > 0.08:
        return None
    center = sum(centers) / len(centers) if centers else _DOOR.x
    aim_y = y + direction * min(0.52, abs(goal[1] - y))
    # The nearest traversable column can differ from the measured midpoint
    # after rasterization. Never carve free space into the occupancy map.
    for offset in (0.0, -0.025, 0.025, -0.05, 0.05):
        aim = (center + offset, aim_y)
        if not segment_free(free, geom, pose[:2], aim):
            continue
        if ahead > 0.0 and not segment_free(
            free, geom, (aim[0], _DOOR.y - 0.22), (aim[0], _DOOR.y + 0.22)
        ):
            continue
        return aim
    return None


def exit_stages(pose, goal):
    """Add door waypoints only for a direct request leaving the cone room."""
    from .public_map import REGION_BOUNDS

    left, right, bottom, top = REGION_BOUNDS[Region.CONE_ROOM]
    x, y = pose[:2]
    if not (left < x < right and bottom < y < top and goal[1] <= bottom - 0.6):
        return ()
    # Room-aware clients have already requested the outside waypoint.
    if abs(goal[0] - _DOOR.x) <= 0.32 and bottom - goal[1] <= 1.4:
        return ()
    outside = (_DOOR.x, bottom - 0.85)
    if y <= bottom + 0.60 or (y <= bottom + 1.10 and abs(x - _DOOR.x) <= 0.20):
        return (outside,)
    return ((_DOOR.x, bottom + 0.85), outside)


def reached_stage(pose, stage):
    """Do not release a sideways target before the entire footprint is clear."""
    x, y = pose[:2]
    if stage[1] < _DOOR.y:
        return y <= _DOOR.y - 0.63 and abs(x - _DOOR.x) <= 0.32
    return (x - stage[0]) ** 2 + (y - stage[1]) ** 2 <= 0.20 ** 2
