"""World-coordinate regions from the published building geometry."""

from dataclasses import dataclass
import math
import threading

from .landmarks import REGION_BOUNDS, ROOM_SLOTS, ROOM_TYPES


@dataclass(frozen=True)
class RoomEstimate:
    region: str
    semantic: str
    valid: bool
    reason: str = ''


REGIONS = {region.value: bounds for region, bounds in REGION_BOUNDS.items()}


def region_at(x, y, margin=0.15):
    """Leave boundary points unknown; margin is geometric, not calibrated uncertainty."""
    if (
        not all(
            type(value) in (int, float) and math.isfinite(value)
            for value in (x, y, margin)
        )
        or margin < 0
    ):
        raise ValueError(
            'region coordinates and margin must be finite, with margin >= 0'
        )
    for name, (xmin, xmax, ymin, ymax) in REGIONS.items():
        if xmin + margin < x < xmax - margin and ymin + margin < y < ymax - margin:
            return name
    return 'unknown'


class RoomKnowledge:
    """Share observations within the same map and odometry epoch."""

    def __init__(self):
        self._lock = threading.Lock()
        self._map_id = None
        self._epoch = None
        self._labels = {}

    def update(self, map_id, labels, *, epoch=None):
        if not isinstance(map_id, str) or not map_id:
            raise ValueError('room observations need a current map_id')
        if not isinstance(labels, dict) or not labels:
            raise ValueError(
                'room observations must be a nonempty slot-to-label dictionary'
            )
        if any(
            not isinstance(slot, str)
            or not isinstance(label, str)
            or slot not in ROOM_SLOTS
            or label not in ROOM_TYPES
            for slot, label in labels.items()
        ):
            raise ValueError('unknown room slot or semantic label')
        with self._lock:
            same_scope = (map_id, epoch) == (self._map_id, self._epoch)
            merged = dict(self._labels) if same_scope else {}
            merged.update(labels)
            if len(set(merged.values())) != len(merged):
                raise ValueError('each semantic room must occupy a different slot')
            self._map_id, self._epoch, self._labels = map_id, epoch, merged

    def lookup(self, map_id, region, *, epoch=None):
        with self._lock:
            return (
                self._labels.get(region, 'unknown')
                if (map_id, epoch) == (self._map_id, self._epoch)
                else 'unknown'
            )

    def clear(self):
        with self._lock:
            self._map_id = None
            self._epoch = None
            self._labels.clear()


shared_room_knowledge = RoomKnowledge()
