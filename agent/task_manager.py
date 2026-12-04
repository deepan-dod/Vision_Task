import math
import time

import cv2


class TaskManager:

    def __init__(
        self,
        detector,
        scene,
        verifier,
        search_timeout=20.0
    ):

        self.detector = detector
        self.scene = scene
        self.verifier = verifier
        self.search_timeout = search_timeout

        self.task = None

        self.finished = False
        self.result = None

        self.object_found = False

        self.missing_since = None

    def start(
        self,
        task
    ):

        self.task = task

        self.finished = False
        self.result = None

        self.object_found = False

        self.missing_since = None

        self.verifier.reset()

        print()
        print("=" * 60)
        print("TASK")
        print("=" * 60)

        print(
            f"Object      : {task['object']}"
        )

        print(
            f"Destination : {task['destination']}"
        )

        print("=" * 60)

    def process(
        self,
        frame,
        detections
    ):

        if self.finished:

            return frame

        target = self._find_target(
            detections
        )

        destination = (
            self.task["destination"]
            .upper()
        )

        # -----------------------------------------------
        # Object not detected
        # -----------------------------------------------

        if target is None:

            if self.missing_since is None:

                self.missing_since = time.monotonic()

            elapsed = time.monotonic() - self.missing_since

            self.verifier.reset()

            # Wait up to search_timeout seconds (default 20s)
            # before declaring the object missing and exiting.
            if elapsed >= self.search_timeout:

                message = (
                    f"No {self.task['object']} "
                    f"found in the camera view."
                )

                self._status(
                    frame,
                    message
                )

                self._fail(
                    "object_not_found",
                    message
                )

                return frame

            remaining = max(
                1,
                math.ceil(self.search_timeout - elapsed)
            )

            self._status(
                frame,
                f"Searching for {self.task['object']}... ({remaining}s)"
            )

            return frame

        self.object_found = True
        self.missing_since = None

        bbox = target["bbox"]

        # -----------------------------------------------
        # Destination occupancy
        # -----------------------------------------------

        occupied = self._destination_occupied(
            detections,
            destination,
            target
        )

        if (
            not self.object_found
            and occupied
        ):

            self._fail(
                "destination_occupied",
                f"Destination {destination} "
                f"is occupied."
            )

            return frame

        # -----------------------------------------------
        # Draw requested object
        # -----------------------------------------------

        x1, y1, x2, y2 = bbox

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            frame,
            (
                f"{target['label']} "
                f"{target['confidence']:.2f}"
            ),
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # -----------------------------------------------
        # Check destination
        # -----------------------------------------------

        inside = self.scene.contains_bbox(
            destination,
            bbox
        )

        if inside:

            verified = self.verifier.update(
                bbox,
                True
            )

            if verified:

                self._success()

            else:

                self._status(
                    frame,
                    (
                        f"{self.task['object']} "
                        f"in {destination} - "
                        f"verifying..."
                    )
                )

        else:

            self.verifier.update(
                bbox,
                False
            )

            self._status(
                frame,
                (
                    f"Move "
                    f"{self.task['object']} "
                    f"to {destination}"
                )
            )

        return frame

    def _find_target(
        self,
        detections
    ):

        requested = (
            self.task["object"]
            .lower()
        )

        matches = []

        for detection in detections:

            label = detection[
                "label"
            ].lower()

            if (
                label == requested
                or requested in label
                or label in requested
            ):

                matches.append(
                    detection
                )

        if not matches:

            return None

        return max(
            matches,
            key=lambda x: x["confidence"]
        )

    def _destination_occupied(
        self,
        detections,
        destination,
        target
    ):

        for detection in detections:

            if detection is target:

                continue

            label = detection[
                "label"
            ].lower()

            if label in [
                "person",
                "human"
            ]:

                continue

            if self.scene.contains_bbox(
                destination,
                detection["bbox"]
            ):

                return True

        return False

    def _status(
        self,
        frame,
        text
    ):

        cv2.rectangle(
            frame,
            (0, 0),
            (frame.shape[1], 60),
            (20, 20, 20),
            -1
        )

        cv2.putText(
            frame,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

    def _success(self):

        self.finished = True

        self.result = {
            "status": "success",
            "action": self.task["action"],
            "object": self.task["object"],
            "destination": self.task["destination"],
            "message": (
                f"{self.task['object'].capitalize()} "
                f"successfully placed in "
                f"{self.task['destination'].upper()}"
            )
        }

        print()
        print("=" * 60)
        print("SUCCESS")
        print("=" * 60)

        print(self.result)

        print("=" * 60)

    def _fail(
        self,
        reason,
        message
    ):

        self.finished = True

        self.result = {
            "status": "failed",
            "reason": reason,
            "object": self.task["object"],
            "destination": self.task["destination"],
            "message": message
        }

        print()
        print("=" * 60)
        print("FAILED")
        print("=" * 60)

        print(self.result)

        print("=" * 60)

    def get_result(self):

        return self.result