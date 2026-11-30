from setuptools import setup, find_packages
from glob import glob

setup(
    name='haic_navigation',
    version='0.3.0',
    packages=find_packages(exclude=('tests',)),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/haic_navigation']),
        ('share/haic_navigation', ['package.xml']),
        ('share/haic_navigation/launch', glob('launch/*.launch.py')),
        ('share/haic_navigation/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools', 'numpy', 'scipy', 'PyYAML'],
    zip_safe=True,
    maintainer='HAIC Team',
    maintainer_email='team@example.com',
    license='MIT',
    description='Shared HAIC localization, mapping and navigation',
    entry_points={
        'console_scripts': [
            'odometry = haic_navigation.odometry_node:main',
            'mapping = haic_navigation.manual_mapping_node:main',
            'online_mapping = haic_navigation.online_mapping_node:main',
            'slam_bridge = haic_navigation.slam_bridge_node:main',
            'localization = haic_navigation.saved_map_localization_node:main',
            'alignment = haic_navigation.map_alignment_node:main',
            'navigation = haic_navigation.navigation_node:main',
        ]
    },
)
