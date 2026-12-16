"""Locate a compact scan return in the camera-measured goal mouth."""
import numpy as np


def keeper_cluster(across, ahead, width):
    valid = (np.abs(across) < width / 2 + .10) & (ahead > .10) & (ahead < .97)
    coordinates = np.column_stack((across[valid], ahead[valid]))
    if len(coordinates) < 6:
        return None
    coordinates = coordinates[np.argsort(coordinates[:, 0])]
    breaks = np.flatnonzero(np.diff(coordinates[:, 0]) > .15) + 1
    best = None
    for points in np.split(coordinates, breaks):
        if len(points) < 6 or (best is not None and len(points) <= len(best)):
            continue
        span = np.ptp(points, axis=0)
        if not .08 <= span[0] <= .66 or not .07 <= span[1] <= .48:
            continue
        best = points
    if best is None:
        return None
    lateral, longitudinal = np.median(best, axis=0)
    return float(lateral), float(longitudinal), len(best)


def keeper_from_scan(points, pose, goal):
    relative = points @ pose[:2, :2].T + pose[:2, 2] - np.asarray(goal['center'])
    axis, normal = np.asarray(goal['axis']), np.asarray(goal['normal'])
    hit = keeper_cluster(relative @ axis, relative @ normal, goal['width'])
    if hit is None:
        return None
    lateral, ahead, count = hit
    center = np.asarray(goal['center']) + lateral*axis + ahead*normal
    return dict(center=[*center.tolist(), 0.], lateral=lateral, ahead=ahead,
                pixels=count, method='lidar')
