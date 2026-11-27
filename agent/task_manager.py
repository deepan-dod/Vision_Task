
import time


class TaskManager:

    def __init__(
        self,
        detector,
        scene,
        verifier,
        object_search_timeout=20
    ):

        self.detector = detector
        self.scene = scene
        self.verifier = verifier

        self.object_search_timeout = object_search_timeout

        self.task = None
        self.search_start_time = None

        self.object_found = False
        self.finished = False
        self.result = None

    def start_task(self, task):

        self.task = task

        self.search_start_time = time.time()

        self.object_found = False
        self.finished = False
        self.result = None

        self.verifier.reset()

    def finish(self, result):

        self.finished = True
        self.result = result

        return result

    def process(self, frame, detections):

        if self.task is None or self.finished:
            return self.result

        target_name = self.task["object"].lower()
        destination = self.task["destination"].upper()

        target_detection = None

        # Find the requested object.
        for detection in detections:

            detected_name = detection["class"].lower()

            if (
                target_name in detected_name
                or detected_name in target_name
            ):
                target_detection = detection
                break

        # Object search stage.
        if not self.object_found:

            if target_detection is None:

                elapsed = time.time() - self.search_start_time

                if elapsed >= self.object_search_timeout:

                    return self.finish({
                        "status": "failed",
                        "reason": "object_not_found",
                        "object": target_name,
                        "destination": destination,
                        "message": f"No {target_name} found in the camera view."
                    })

                return None

            self.object_found = True

            print(f"[FOUND] {target_name}")

        # If target temporarily disappears, wait for it again.
        if target_detection is None:

            self.verifier.reset()
            return None

        target_bbox = target_detection["bbox"]

        # Check if another detected object occupies the destination.
        for detection in detections:

            if detection is target_detection:
                continue

            other_name = detection["class"].lower()

            if other_name in ("person", "human"):
                continue

            other_bbox = detection["bbox"]

            if self.scene.contains_bbox(destination, other_bbox):

                return self.finish({
                    "status": "failed",
                    "reason": "destination_occupied",
                    "object": target_name,
                    "destination": destination,
                    "message": f"Destination {destination} is occupied."
                })

        # Check whether the requested object has entered the polygon.
        inside = self.scene.contains_bbox(
            destination,
            target_bbox
        )

        # Verify that the object remains stable.
        stable = self.verifier.update(
            target_bbox,
            inside
        )

        if stable:

            return self.finish({
                "status": "success",
                "action": "place",
                "object": target_name,
                "destination": destination,
                "message": f"{target_name.capitalize()} successfully placed in {destination}"
            })

        return None
