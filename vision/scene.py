import json

import cv2
import numpy as np


class SceneManager:

    def __init__(
        self,
        config_path="config/regions.json"
    ):

        self.config_path = config_path

        self.regions = {}

        self._load()

    def _load(self):

        with open(
            self.config_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        self.regions = data.get(
            "regions",
            {}
        )

    def exists(self, name):

        return name.upper() in self.regions

    def get(self, name):

        return self.regions.get(
            name.upper()
        )

    def draw(self, frame):

        for name, data in self.regions.items():

            polygon = np.array(
                data["polygon"],
                dtype=np.int32
            )

            cv2.polylines(
                frame,
                [polygon],
                True,
                (255, 255, 0),
                3
            )

            x, y = polygon[0]

            cv2.putText(
                frame,
                name,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 0),
                3
            )

        return frame

    def contains_bbox(
        self,
        region_name,
        bbox
    ):

        region = self.get(
            region_name
        )

        if region is None:

            return False

        polygon = np.array(
            region["polygon"],
            dtype=np.int32
        )

        x1, y1, x2, y2 = bbox

        corners = [
            (x1, y1),
            (x2, y1),
            (x1, y2),
            (x2, y2)
        ]

        inside = 0

        for point in corners:

            result = cv2.pointPolygonTest(
                polygon,
                point,
                False
            )

            if result >= 0:

                inside += 1

        # At least 3 of 4 corners
        # must be inside.
        return inside >= 3