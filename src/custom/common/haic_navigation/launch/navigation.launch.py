"""Start shared perception, localization, mapping and navigation."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from haic_navigation.bringup import nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('data_dir', default_value='custom/common/data/navigation'),
        DeclareLaunchArgument('runtime_file', default_value='custom/common/config/navigation.json'),
        DeclareLaunchArgument('show_map', default_value='true', choices=['true', 'false']),
        OpaqueFunction(function=nodes),
    ])
