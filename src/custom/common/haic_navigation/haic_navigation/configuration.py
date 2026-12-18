"""Runtime settings shared by launch and navigation; no ROS imports required."""

import json
import math
from pathlib import Path


MAX_FORWARD_SPEED_MPS = 0.60


NAVIGATION_DEFAULTS = dict(
    online_mapping=False,
    use_slam_toolbox=False,
    door_landmark_correction=True,
    allow_motion=False,
    footprint_verified=False,
    route_verified=False,
    ground_verified=False,
    lidar_floor_z_m=-1.3,
    obstacle_min_height_m=0.10,
    obstacle_max_height_m=1.8,
    robot_radius_m=0.35,
    safety_margin_m=0.15,
    max_vx=0.18,
    max_wz=0.35,
    max_accel=0.15,
    max_angular_accel=0.4,
    goal_tolerance_m=0.20,
    settle_sec=1.0,
    goal_yaw_tolerance_rad=0.10,
    max_pose_age_sec=0.5,
    input_timeout_sec=1.0,
    max_wall_age_sec=3.0,
    goal_timeout_sec=180.0,
    stall_timeout_sec=15.0,
    obstacle_timeout_sec=10.0,
    cloud_point_budget=200000,
    min_scan_hits=20,
)


def navigation_nodes(online_mapping=False, use_slam_toolbox=False):
    """Select a single localization backend and its common navigation nodes."""
    if use_slam_toolbox and not online_mapping:
        raise ValueError('use_slam_toolbox requires online_mapping')
    backend = (['slam_bridge' if use_slam_toolbox else 'online_mapping']
               if online_mapping else ['localization', 'alignment'])
    return ['odometry', *backend, 'navigation']


def load_runtime(path):
    """Reject misspelled keys and JSON coercions before starting any nodes."""
    settings = json.loads(Path(path).expanduser().read_text())
    if not isinstance(settings, dict):
        raise ValueError('navigation.json must contain an object')
    defaults = {'auto_seed_on_start': False, **NAVIGATION_DEFAULTS}
    unknown = set(settings) - defaults.keys()
    if unknown:
        raise ValueError(
            'Unknown navigation.json settings: ' + ', '.join(sorted(unknown))
        )
    for key, value in settings.items():
        expected = type(defaults[key])
        if expected is bool:
            valid = type(value) is bool
        elif expected is int:
            valid = type(value) is int and value > 0
        else:
            valid = type(value) in (int, float) and math.isfinite(value)
        if not valid:
            raise ValueError(f'Invalid navigation.json value for {key}: {value!r}')
        if expected is float:
            settings[key] = float(value)
    result = {**defaults, **settings}
    if result['use_slam_toolbox'] and not result['online_mapping']:
        raise ValueError('use_slam_toolbox requires online_mapping')
    return result


def online_localization_source(use_slam_toolbox):
    return ('documented_spawn_slam_toolbox' if use_slam_toolbox
            else 'documented_spawn_sensor_odometry')
