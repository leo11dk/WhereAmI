"""Cumulative sensor/navigation stages for practice only."""

def chapter_nodes(chapter, online_mapping=False, use_slam_toolbox=False):
    if type(chapter) is not int or chapter not in range(1, 7):
        raise ValueError('chapter must be an integer from 1 to 6')
    if use_slam_toolbox and not online_mapping:
        raise ValueError('use_slam_toolbox requires online_mapping')
    if online_mapping and chapter >= 4:
        active = ['odometry', 'slam_bridge' if use_slam_toolbox else 'online_mapping']
        if chapter >= 5:
            active.append('navigation')
        return active
    active = [] if chapter == 1 else ['odometry']
    if chapter == 3:
        active.append('mapping')
    if chapter >= 4:
        active.extend(['localization', 'alignment'])
    if chapter >= 5:
        active.append('navigation')
    return active
