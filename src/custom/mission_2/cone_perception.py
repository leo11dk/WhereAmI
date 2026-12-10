"""Estimate a cone from registered G1 color and depth images."""

import numpy as np
from scipy import ndimage


COLORS = frozenset({"blue", "green", "orange"})


def _color_mask(rgb, color):
    r, g, b = np.moveaxis(rgb.astype(np.float32), -1, 0)
    if color == "green":
        return (g > 45) & (g > 1.20 * r) & (g > 1.14 * b)
    if color == "blue":
        return (b > 45) & (b > 1.30 * r) & (b > 1.18 * g)
    if color == "orange":
        return (r > 60) & (r > 1.19 * g) & (g > 1.25 * b) & (g > 0.22 * r)
    raise ValueError(f"unsupported cone color: {color!r}")


def cone_candidates(rgb, depth, intrinsics, color):
    """Yield sampled optical-frame points, largest color regions first."""
    if rgb.shape != (*depth.shape, 3):
        return
    fx, fy, cx, cy = intrinsics
    if not np.isfinite(intrinsics).all() or min(fx, fy) <= 0:
        return
    mask = _color_mask(rgb, color)
    labels, _ = ndimage.label(mask)
    counts = np.bincount(labels.ravel())[1:]
    boxes = ndimage.find_objects(labels)
    for index in np.argsort(counts)[::-1][:12]:
        if counts[index] < 35:
            break
        y_slice, x_slice = boxes[index]
        # A cropped cone shifts the estimated center toward the image interior.
        if x_slice.start < 4 or x_slice.stop > rgb.shape[1] - 4:
            continue
        height = y_slice.stop - y_slice.start
        width = x_slice.stop - x_slice.start
        if min(height, width) < 6 or not 0.20 <= width / height <= 2.5:
            continue
        v, u = np.nonzero(labels[y_slice, x_slice] == index + 1)
        v += y_slice.start
        u += x_slice.start
        z = depth[v, u]
        valid = np.isfinite(z) & (z >= 0.25) & (z <= 5.0)
        if np.count_nonzero(valid) < 0.55 * len(z):
            continue
        v, u, z = v[valid], u[valid], z[valid]
        near_surface = np.abs(z - np.median(z)) < 0.30
        if np.count_nonzero(near_surface) < 0.60 * len(z):
            continue
        v, u, z = v[near_surface], u[near_surface], z[near_surface]
        yield np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))


def _project_to_world(points, camera_to_world):
    translation = camera_to_world.translation
    rotation = camera_to_world.rotation
    origin = np.array([translation.x, translation.y, translation.z])
    axis = np.array([rotation.x, rotation.y, rotation.z])
    norm = np.linalg.norm([*axis, rotation.w])
    if not np.isfinite(norm) or norm < 1e-8 or not np.isfinite(origin).all():
        return None
    axis /= norm
    cross = 2 * np.cross(axis, points)
    world = points + (rotation.w / norm) * cross + np.cross(axis, cross) + origin
    return world, origin


def floor_z_from_depth(depth, intrinsics, camera_to_world):
    """Estimate the floor in the planar odometry frame from the lower image."""
    fx, fy, cx, cy = intrinsics
    if not np.isfinite(intrinsics).all() or min(fx, fy) <= 0:
        return None
    row_start = depth.shape[0] // 2
    sampled = depth[row_start::6, ::8]
    v, u = np.nonzero(np.isfinite(sampled) & (sampled >= 0.30) & (sampled <= 5.0))
    z = sampled[v, u]
    points = np.column_stack(((u * 8 - cx) * z / fx, (v * 6 + row_start - cy) * z / fy, z))
    projected = _project_to_world(points, camera_to_world)
    if projected is None:
        return None
    world, origin = projected
    dz = world[:, 2] - origin[2]
    points = world[(dz >= -2.0) & (dz <= -0.65)]
    if len(points) < 40:
        return None
    counts, edges = np.histogram(points[:, 2] - origin[2], bins=np.linspace(-2.0, -0.65, 28))
    bin_index = int(np.argmax(counts))
    center = origin[2] + (edges[bin_index] + edges[bin_index + 1]) / 2
    floor = points[np.abs(points[:, 2] - center) <= 0.05]
    if len(floor) < max(40, len(points) * 0.15):
        return None
    if min(np.ptp(floor[:, :2], axis=0)) < 0.30:
        return None
    return float(np.median(floor[:, 2]))


def cone_position(points, camera_to_world, room_bounds, *, floor_z=0.0):
    """Filter by height above the observed floor, then estimate the footprint center."""
    projected = _project_to_world(points, camera_to_world)
    if projected is None:
        return None
    world, origin = projected
    xmin, xmax, ymin, ymax = room_bounds
    inside = (
        (world[:, 0] > xmin + 0.12) & (world[:, 0] < xmax - 0.12)
        & (world[:, 1] > ymin + 0.20) & (world[:, 1] < ymax - 0.12)
        & (world[:, 2] > floor_z + 0.04) & (world[:, 2] < floor_z + 0.80)
    )
    if np.count_nonzero(inside) < 0.70 * len(points):
        return None
    world = world[inside]
    spread = np.percentile(world, 95, axis=0) - np.percentile(world, 5, axis=0)
    if not (0.12 <= spread[2] <= 0.65 and max(spread[:2]) <= 0.50):
        return None
    surface = np.median(world[:, :2], axis=0)
    ray = surface - origin[:2]
    distance = np.linalg.norm(ray)
    if distance < 0.25:
        return None
    # RGB-D sees the near side of the tapered cone rather than its axis.
    return surface + 0.07 * ray / distance
