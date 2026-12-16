"""Accept consistent RGB-D evidence after a lost ball track."""
import numpy as np


class BallAssociation:
    def __init__(self):
        self.reset()

    def reset(self):
        self.candidate = None

    def accept(self, point, stamp, last_ball, last_seen, release_pending, fit):
        if abs(point[2] - .11) >= .08:
            return False
        radius = .90 if release_pending else .35
        distance = np.linalg.norm(point[:2] - last_ball[:2]) if last_ball is not None else 0.
        if distance < radius:
            self.reset()
            return True
        if stamp - last_seen < 4. or distance > 2. or fit['rmse'] > .004:
            return False
        old = self.candidate
        renewed = (old is not None and 0. < stamp - old[0] <= 1.2
                   and np.linalg.norm(point[:2] - old[1]) <= .12)
        hits = old[2] + 1 if renewed else 1
        self.candidate = (stamp, point[:2].copy(), hits)
        if hits < 3:
            return False
        self.reset()
        return True
