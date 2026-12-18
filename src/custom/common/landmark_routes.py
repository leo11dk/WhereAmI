"""Room/corridor waypoints from published doors; no occupancy or simulator state."""
from dataclasses import dataclass
import math
from .landmarks import DOOR_GEOMETRY, REGION_BOUNDS, Region, get_landmark
from .regions import region_at


@dataclass(frozen=True)
class RouteWaypoint:
    stage: str
    xy: tuple[float, float]
    expected_region: str | None = None


def start_region(x, y):
    region = region_at(x, y)
    if region != 'unknown':
        return region
    # Door thresholds deliberately have no strict room label. Resolve only
    # actual opening bands; never infer a room through an arbitrary wall.
    for door in DOOR_GEOMETRY:
        point = get_landmark(door.landmark)
        dx, dy = x - point.x, y - point.y
        nx, ny = door.normal
        along = dx * nx + dy * ny
        across = -dx * ny + dy * nx
        if abs(along) <= 0.85 and abs(across) < door.width_m / 2 - 0.15:
            return point.region.value if along > 0 else Region.CORRIDOR.value
    raise ValueError('UNKNOWN_START_REGION')


def _door(region, position, preferred=None):
    candidates = [d for d in DOOR_GEOMETRY
                  if get_landmark(d.landmark).region.value == region]
    if preferred is not None:
        matching = [d for d in candidates if d.landmark == preferred]
        if matching:
            return matching[0]
    if not candidates:
        raise ValueError('NO_PUBLISHED_DOOR_FOR_REGION: ' + region)
    return min(candidates, key=lambda d: math.dist(position, get_landmark(d.landmark).xy))


def door_side(door, inside, clearance):
    point = get_landmark(door.landmark)
    sign = 1 if inside else -1
    return tuple(v + sign * clearance * n for v, n in zip(point.xy, door.normal))


def plan_landmark_route(position, landmark, clearance=0.85, *, inside_goal=None):
    """Leave the current room, traverse the corridor, then approach the target."""
    if not math.isfinite(clearance) or clearance < 0.75:
        raise ValueError('door clearance must be finite and at least 0.75m')
    target = get_landmark(landmark)
    source = start_region(*position)
    destination = target.region.value
    door_ids = {d.landmark for d in DOOR_GEOMETRY}
    if inside_goal is not None and (target.id not in door_ids or region_at(*inside_goal) != destination):
        raise ValueError('inside goal must lie in the room served by the door')
    waypoints = []
    if source != destination:
        if source != Region.CORRIDOR.value:
            door = _door(source, position)
            waypoints.extend([
                RouteWaypoint('exit_room_approach', door_side(door, True, clearance), source),
                RouteWaypoint('exit_to_corridor', door_side(door, False, clearance), Region.CORRIDOR.value),
            ])
        corridor = REGION_BOUNDS[Region.CORRIDOR]
        spine_x = (corridor[0] + corridor[1]) / 2
        departure_y = waypoints[-1].xy[1] if waypoints else position[1]
        departure = (spine_x, departure_y)
        needs_center = (bool(waypoints) or abs(position[0] - spine_x) > 0.75)
        if needs_center and (not waypoints or math.dist(waypoints[-1].xy, departure) > 0.15):
            waypoints.append(RouteWaypoint('corridor_departure', departure, Region.CORRIDOR.value))
        if destination != Region.CORRIDOR.value:
            door = _door(destination, target.xy, target.id)
            outside = door_side(door, False, clearance)
            arrival = (spine_x, outside[1])
            anchor = waypoints[-1].xy if waypoints else position
            if math.dist(anchor, arrival) > 0.15:
                waypoints.append(RouteWaypoint('corridor_arrival', arrival, Region.CORRIDOR.value))
            anchor = waypoints[-1].xy if waypoints else position
            if math.dist(anchor, outside) > 0.15:
                waypoints.append(RouteWaypoint('destination_corridor_approach',
                    outside, Region.CORRIDOR.value))
            if target.id not in door_ids:
                waypoints.append(RouteWaypoint('enter_destination',
                    door_side(door, True, clearance), destination))
    elif target.id in door_ids and inside_goal is None:
        door = _door(destination, position, target.id)
        waypoints.append(RouteWaypoint('destination_room_approach',
            door_side(door, True, clearance), source))
    if inside_goal is not None:
        waypoints.append(RouteWaypoint('room_goal', inside_goal, destination))
    else:
        waypoints.append(RouteWaypoint('landmark', target.navigation_xy,
            None if target.id in door_ids else destination))
    return tuple(waypoints)


def plan_coordinate_route(position, target_xy, clearance=0.85):
    """Route a practice coordinate through public doors when it crosses regions."""
    if (not math.isfinite(clearance) or clearance < 0.75
            or len(position) != 2 or len(target_xy) != 2
            or not all(math.isfinite(v) for v in (*position, *target_xy))):
        raise ValueError('route coordinates and clearance must be finite')
    source = start_region(*position)
    destination = region_at(*target_xy)
    if destination == 'unknown' or source == destination:
        return (RouteWaypoint('coordinate_goal', tuple(target_xy),
                              None if destination == 'unknown' else destination),)

    waypoints = []
    if source != Region.CORRIDOR.value:
        door = _door(source, position)
        waypoints.extend((
            RouteWaypoint('exit_room_approach', door_side(door, True, clearance), source),
            RouteWaypoint('exit_to_corridor', door_side(door, False, clearance),
                          Region.CORRIDOR.value),
        ))

    corridor = REGION_BOUNDS[Region.CORRIDOR]
    spine_x = (corridor[0] + corridor[1]) / 2
    departure_y = waypoints[-1].xy[1] if waypoints else position[1]
    departure = (spine_x, departure_y)
    if ((waypoints or abs(position[0] - spine_x) > 0.75)
            and (not waypoints or math.dist(waypoints[-1].xy, departure) > 0.15)):
        waypoints.append(RouteWaypoint('corridor_departure', departure,
                                       Region.CORRIDOR.value))

    if destination != Region.CORRIDOR.value:
        door = _door(destination, target_xy)
        outside = door_side(door, False, clearance)
        arrival = (spine_x, outside[1])
        anchor = waypoints[-1].xy if waypoints else position
        if math.dist(anchor, arrival) > 0.15:
            waypoints.append(RouteWaypoint('corridor_arrival', arrival,
                                           Region.CORRIDOR.value))
        anchor = waypoints[-1].xy if waypoints else position
        if math.dist(anchor, outside) > 0.15:
            waypoints.append(RouteWaypoint('destination_corridor_approach', outside,
                                           Region.CORRIDOR.value))
        inside = door_side(door, True, clearance)
        waypoints.append(RouteWaypoint('enter_destination', inside, destination))

    waypoints.append(RouteWaypoint('coordinate_goal', tuple(target_xy), destination))
    return tuple(waypoints)
