"""Shared ROS node wiring for production and practice launch files."""

from pathlib import Path

from launch.actions import IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from haic_navigation.configuration import navigation_nodes, load_runtime


def nodes(context, stage=6, practice_dir=None, active=None):
    data_dir = str(Path(LaunchConfiguration('data_dir').perform(context)).expanduser().resolve())
    settings = load_runtime(LaunchConfiguration('runtime_file').perform(context))
    online = stage >= 4 and settings['online_mapping']
    if active is None:
        active = navigation_nodes(online, online and settings['use_slam_toolbox'])
    if (
        stage >= 4
        and not online
        and not (Path(data_dir) / 'map_manifest.json').is_file()
    ):
        raise ValueError(
            f'Saved-map navigation needs a saved map in {data_dir}. '
            'Build a practice map first, then call /haic/save_map.'
        )
    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution(
                    [
                        FindPackageShare('haic_sensors'),
                        'launch',
                        'sensors.launch.py',
                    ]
                ),
            )
        )
    ]
    if online and settings['use_slam_toolbox']:
        # Use the installed Humble defaults, overriding only our frames and rates.
        actions.append(
            Node(
                package='slam_toolbox',
                executable='async_slam_toolbox_node',
                name='slam_toolbox',
                output='screen',
                parameters=[
                    PathJoinSubstitution([
                        FindPackageShare('slam_toolbox'), 'config',
                        'mapper_params_online_async.yaml',
                    ]),
                    {
                        'use_sim_time': True,
                        'map_frame': 'slam_map',
                        'odom_frame': 'odom',
                        # The leveled scan frame avoids assuming a rigid, planar pelvis.
                        'base_frame': 'haic_lidar_level',
                        'scan_topic': '/haic/slam/scan',
                        'map_name': '/haic/slam/map',
                        'use_map_saver': False,
                        'resolution': 0.1,
                        'map_update_interval': 0.5,
                        'minimum_time_interval': 0.1,
                        'minimum_travel_distance': 0.1,
                        'minimum_travel_heading': 0.08,
                        'scan_queue_size': 10,
                        'transform_timeout': 0.2,
                        'transform_publish_period': 0.05,
                        'enable_interactive_mode': False,
                    },
                ],
                remappings=[('pose', '/haic/slam/pose')],
            )
        )
    for executable in active:
        params = {'use_sim_time': True}
        if executable != 'odometry':
            params['data_dir'] = data_dir
        if executable in ('online_mapping', 'slam_bridge'):
            params['door_landmark_correction'] = settings['door_landmark_correction']
        if executable == 'localization':
            params['auto_seed_on_start'] = settings['auto_seed_on_start']
        if executable == 'navigation':
            params.update(
                {
                    key: value
                    for key, value in settings.items()
                    if key != 'auto_seed_on_start'
                }
            )
        actions.append(
            Node(
                package='haic_navigation',
                executable=executable,
                name='haic_' + executable,
                output='screen',
                parameters=[params],
            )
        )
    view_path = (str(practice_dir / 'rviz/sensors.rviz')
                 if stage < 3 and practice_dir else PathJoinSubstitution([
                     FindPackageShare('haic_navigation'), 'rviz', 'navigation.rviz']))
    fixed_frame = 'map' if stage >= 3 else ('odom' if stage == 2 else 'haic_lidar_level')
    actions.append(
        Node(
            package='rviz2',
            executable='rviz2',
            name='haic_map_view',
            output='screen',
            condition=IfCondition(LaunchConfiguration('show_map')),
            arguments=[
                '-d',
                view_path,
                '-f',
                fixed_frame,
            ],
            parameters=[{'use_sim_time': True}],
        )
    )
    return actions
