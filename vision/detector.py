
import torch
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_path="yolov8s-worldv2.pt"):

        self.device = 0 if torch.cuda.is_available() else "cpu"

        print(
            "Using GPU" if self.device == 0 else "Using CPU"
        )

        self.model = YOLO(model_path)

    def set_classes(self, classes):
        self.model.set_classes(classes)

    def detect(self, frame):

        results = self.model.predict(
            frame,
            conf=0.25,
            device=self.device,
            verbose=False
        )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                class_id = int(box.cls[0])

                detections.append({
                    "class": self.model.names[class_id],
                    "confidence": float(box.conf[0]),
                    "bbox": (x1, y1, x2, y2)
                })

        return detections
