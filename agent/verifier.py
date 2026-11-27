
from collections import deque
import math


class PlacementVerifier:

    def __init__(
        self,
        stable_frames=15,
        max_movement=35
    ):
        self.stable_frames = stable_frames
        self.max_movement = max_movement
        self.history = deque(maxlen=stable_frames)

    def reset(self):
        self.history.clear()

    def update(self, bbox, inside):

        if not inside:
            self.reset()
            return False

        x1, y1, x2, y2 = bbox

        center = (
            (x1 + x2) / 2,
            y2
        )

        self.history.append(center)

        if len(self.history) < self.stable_frames:
            return False

        first = self.history[0]
        last = self.history[-1]

        movement = math.dist(first, last)

        if movement <= self.max_movement:
            return True

        return False
