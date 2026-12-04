import torch

from ultralytics import YOLO


class ObjectDetector:

    def __init__(self):

        print()
        print("=" * 60)
        print("Loading YOLO-World")
        print("=" * 60)

        # --------------------------------------------------
        # Check GPU
        # --------------------------------------------------

        if torch.cuda.is_available():

            self.device = 0

            gpu_name = torch.cuda.get_device_name(0)

            print(
                f"GPU detected: {gpu_name}"
            )

        else:

            self.device = "cpu"

            print(
                "WARNING: CUDA GPU not detected."
            )

            print(
                "Using CPU."
            )

        # --------------------------------------------------
        # Load YOLO-World
        # --------------------------------------------------

        self.model = YOLO(
            "yolov8s-worldv2.pt"
        )

        print(
            "YOLO-World model loaded."
        )

        print(
            f"Using device: {self.device}"
        )

        print("=" * 60)

    def set_classes(self, classes):

        # Remove duplicates
        classes = list(
            dict.fromkeys(
                classes
            )
        )

        print()
        print(
            "Vision vocabulary:"
        )

        for item in classes:

            print(
                f"  - {item}"
            )

        self.model.set_classes(
            classes
        )

    def detect(
        self,
        frame,
        confidence=0.20
    ):

        results = self.model.predict(
            source=frame,
            conf=confidence,
            device=self.device,
            verbose=False
        )

        detections = []

        if not results:

            return detections

        result = results[0]

        if result.boxes is None:

            return detections

        names = result.names

        for box in result.boxes:

            xyxy = (
                box.xyxy[0]
                .detach()
                .cpu()
                .numpy()
            )

            x1, y1, x2, y2 = map(
                int,
                xyxy
            )

            confidence_value = float(
                box.conf[0]
            )

            class_id = int(
                box.cls[0]
            )

            label = names[
                class_id
            ]

            detections.append(
                {
                    "label": label.lower(),
                    "confidence": confidence_value,
                    "bbox": (
                        x1,
                        y1,
                        x2,
                        y2
                    )
                }
            )

        return detections