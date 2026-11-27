
import json
import cv2
import numpy as np


class SceneManager:

    def __init__(self, config_path="config/regions.json"):

        with open(config_path, "r") as file:
            config = json.load(file)

        self.regions = {}

        for name, points in config["regions"].items():

            self.regions[name.upper()] = np.array(
                points,
                dtype=np.int32
            ).reshape((-1, 1, 2))

    def exists(self, destination):
        return destination.upper() in self.regions

    def draw(self, frame):

        for name, polygon in self.regions.items():

            cv2.polylines(
                frame,
                [polygon],
                True,
                (0, 255, 0),
                2
            )

            x, y = polygon[0][0]

            cv2.putText(
                frame,
                name,
                (int(x), int(y) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    def contains_point(self, destination, point):

        destination = destination.upper()

        if destination not in self.regions:
            return False

        result = cv2.pointPolygonTest(
            self.regions[destination],
            (float(point[0]), float(point[1])),
            False
        )

        return result >= 0

    def placement_point(self, bbox):

        x1, y1, x2, y2 = bbox

        # Bottom-center of the detected object.
        return (
            (x1 + x2) / 2,
            y2
        )

    def contains_bbox(self, destination, bbox):

        point = self.placement_point(bbox)

        return self.contains_point(
            destination,
            point
        )

    def get_polygon(self, destination):
        return self.regions.get(destination.upper())
