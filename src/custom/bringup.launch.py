"""Official entry point: shared robot nodes persist across all missions."""
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import SetRemap
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    common = Path(__file__).resolve().parent / 'common'
    return LaunchDescription([
        DeclareLaunchArgument('data_dir', default_value=EnvironmentVariable(
            'HAIC_NAV_DATA_DIR', default_value=str(common / 'data/navigation'))),
        DeclareLaunchArgument('runtime_file', default_value=EnvironmentVariable(
            'HAIC_NAV_CONFIG', default_value=str(common / 'config/navigation.json'))),
        DeclareLaunchArgument('show_map', default_value=EnvironmentVariable(
            'HAIC_NAV_SHOW_MAP', default_value='true'), choices=['true', 'false']),
        ExecuteProcess(
            cmd=['python3', '-u', '-m', 'custom.common.walking.node'],
            cwd=str(common.parents[1]), output='screen',
        ),
        GroupAction(actions=[
            # Also route a previously built navigation package through the sensor walker.
            SetRemap(src='/cmd_vel', dst='/haic/walk/cmd_vel'),
            IncludeLaunchDescription(PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare('haic_navigation'), 'launch', 'navigation.launch.py',
            ])), launch_arguments={name: LaunchConfiguration(name)
                 for name in ('data_dir', 'runtime_file', 'show_map')}.items()),
        ]),
    ])
