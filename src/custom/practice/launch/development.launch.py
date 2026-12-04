"""Optional cumulative development stages; never selected by official bringup."""
import importlib.util
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from haic_navigation.bringup import nodes
from haic_navigation.configuration import load_runtime

PRACTICE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('development_modes', PRACTICE / 'launch/development_modes.py')
modes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modes)


def development(context):
    stage = int(LaunchConfiguration('stage').perform(context))
    settings = load_runtime(LaunchConfiguration('runtime_file').perform(context))
    active = modes.chapter_nodes(stage, settings['online_mapping'],
        settings['online_mapping'] and settings['use_slam_toolbox'])
    actions = nodes(context, stage=stage, practice_dir=PRACTICE, active=active)
    if LaunchConfiguration('diagnostics').perform(context) == 'true':
        actions.append(ExecuteProcess(cmd=['python3', str(PRACTICE / 'diagnostics/check_sensors.py'),
            '--ros-args', '--params-file', str(PRACTICE / 'diagnostics/sensors.yaml')], output='screen'))
    return actions


def generate_launch_description():
    common = PRACTICE.parent / 'common'
    return LaunchDescription([
        DeclareLaunchArgument('stage', default_value='6', choices=[str(n) for n in range(1, 7)]),
        DeclareLaunchArgument('data_dir', default_value=str(common / 'data/navigation')),
        DeclareLaunchArgument('runtime_file', default_value=str(common / 'config/navigation.json')),
        DeclareLaunchArgument('show_map', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('diagnostics', default_value='true', choices=['true', 'false']),
        OpaqueFunction(function=development),
    ])
