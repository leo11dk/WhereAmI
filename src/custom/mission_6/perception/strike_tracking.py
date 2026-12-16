"""Short-horizon ball tracking from RGB-D and the estimated planted foot."""
from collections import deque

import numpy as np


class StrikeTracking:
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.position = np.zeros(2)
        self.history = deque(maxlen=150)
        self.anchor = None

    def update(self, time, feet, lidar):
        if self.previous is not None:
            last_time, last_feet = self.previous
            if time <= last_time:
                return
            if time - last_time > .18:
                self.reset()
            else:
                # With no contact sensor, the lower sole is the likely support.
                # Blend only when both soles are near the same height.
                height = (feet[:, 2] + last_feet[:, 2]) * .5
                weights = np.exp(-(height - height.min()) / .009)
                delta = np.average(last_feet[:, :2] - feet[:, :2], axis=0, weights=weights)
                if np.linalg.norm(delta) > .095:
                    self.reset()
                else:
                    self.position += delta
        self.previous = (time, feet)
        self.history.append((time, self.position.copy(), lidar.copy()))

    def observe(self, time, ball):
        if not self.history:
            self.anchor = None
            return
        sample, feet, lidar = min(self.history, key=lambda row: abs(row[0] - time))
        self.anchor = (time, ball.copy(), feet, lidar) if abs(sample - time) <= .08 else None

    def estimate(self, time, lidar):
        if self.anchor is None or self.previous is None:
            return None
        observed, ball, initial_feet, initial_lidar = self.anchor
        if not 0 <= time - observed <= 42. or not 0 <= time - self.previous[0] <= .10:
            return None
        foot_delta = self.position - initial_feet
        lidar_delta = lidar - initial_lidar
        direction = ball[:2] - initial_lidar
        distance = np.linalg.norm(direction)
        if distance < .12 or np.linalg.norm(lidar_delta) > 2.1:
            return None
        forward = direction / distance
        lateral = np.array([-forward[1], forward[0]])
        discrepancy = lidar_delta - foot_delta
        along = float(discrepancy @ forward)
        across = float(discrepancy @ lateral)
        if abs(across) > .12:
            return None
        # The planted-foot estimate can lag along travel. Give LiDAR more
        # weight on that axis and limit the resulting change in kick range.
        point = ball.copy()
        point[:2] += np.clip(.30 * along, -.075, .075) * forward + .65 * across * lateral
        return point
