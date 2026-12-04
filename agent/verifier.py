from collections import deque


class PlacementVerifier:

    def __init__(
        self,
        stable_frames=15
    ):

        self.stable_frames = stable_frames

        self.history = deque(
            maxlen=stable_frames
        )

    def reset(self):

        self.history.clear()

    def update(
        self,
        bbox,
        inside
    ):

        if bbox is None:

            self.history.clear()

            return False

        x1, y1, x2, y2 = bbox

        center_x = int(
            (x1 + x2) / 2
        )

        center_y = int(
            (y1 + y2) / 2
        )

        self.history.append(
            (
                center_x,
                center_y,
                inside
            )
        )

        if len(self.history) < self.stable_frames:

            return False

        # Every frame must be inside
        for _, _, was_inside in self.history:

            if not was_inside:

                return False

        first_x, first_y, _ = (
            self.history[0]
        )

        last_x, last_y, _ = (
            self.history[-1]
        )

        movement = (
            abs(last_x - first_x)
            +
            abs(last_y - first_y)
        )

        # Object should have stopped moving
        if movement > 30:

            return False

        return True