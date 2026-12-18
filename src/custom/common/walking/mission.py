"""Route direct mission velocities to the same controller as navigation."""
from mission_api import Mission

from .policy import VELOCITY_TOPIC


class WalkingMission(Mission):
    def __init__(self, *args, **kwargs):
        from geometry_msgs.msg import Twist

        super().__init__(*args, **kwargs)
        self._walk_velocity = self.create_publisher(Twist, VELOCITY_TOPIC, 1)

    def cmd_vel(self, vx=0., vy=0., wz=0.):
        from geometry_msgs.msg import Twist

        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = float(vx), float(vy), float(wz)
        self._walk_velocity.publish(msg)
