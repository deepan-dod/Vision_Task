
import cv2
import time
import torch

from camera.camera_manager import CameraManager
from llm.ollama_client import OllamaClient
from llm.command_parser import CommandParser

from vision.detector import ObjectDetector
from vision.scene import SceneManager

from agent.verifier import PlacementVerifier
from agent.task_manager import TaskManager


def main():

    print("=" * 50)
    print("       VISION TASK AGENT")
    print("=" * 50)

    # Hardware information.
    if torch.cuda.is_available():
        print("[INFO] GPU:", torch.cuda.get_device_name(0))
    else:
        print("[INFO] CUDA unavailable. Using CPU.")

    # Initialize LLM.
    ollama = OllamaClient()
    parser = CommandParser(ollama)

    command = input("\nEnter your task: ")

    try:
        task = parser.parse(command)
    except Exception as error:
        print("[ERROR] Command parsing failed:", error)
        return

    print("\n[PARSED TASK]")
    print(task)

    # Initialize polygon scene.
    scene = SceneManager()

    if not scene.exists(task["destination"]):
        print("[ERROR] Invalid destination:", task["destination"])
        print("Available destinations:", list(scene.regions.keys()))
        return

    # Initialize object detector.
    detector = ObjectDetector()

    classes = list(dict.fromkeys([
        task["object"],
        "person",
        "phone",
        "cell phone",
        "book",
        "pen",
        "pencil",
        "laptop",
        "keyboard",
        "mouse",
        "bottle",
        "cup",
        "notebook",
        "bag",
        "scissors",
        "remote",
        "wire",
        "cable",
        "headphones",
        "wallet"
    ]))

    detector.set_classes(classes)

    # Initialize task manager and verifier.
    verifier = PlacementVerifier(stable_frames=15)

    task_manager = TaskManager(
        detector,
        scene,
        verifier,
        object_search_timeout=20
    )

    task_manager.start_task(task)

    # Initialize camera.
    camera = CameraManager(
        camera_index=0,
        width=1280,
        height=720
    )

    try:

        camera.open()

        print("\n[INFO] Camera started.")
        print("[INFO] Searching for object for up to 20 seconds.")
        print("[INFO] Press Q or ESC to quit.")

        previous_time = time.time()

        while True:

            ret, frame = camera.read()

            if not ret:
                print("[ERROR] Unable to read camera frame.")
                break

            detections = detector.detect(frame)

            # Draw detections.
            for detection in detections:

                x1, y1, x2, y2 = detection["bbox"]

                label = detection["class"]

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

            # Draw polygon destinations.
            scene.draw(frame)

            # Process task.
            result = task_manager.process(
                frame,
                detections
            )

            # FPS.
            current_time = time.time()

            fps = 1 / max(
                current_time - previous_time,
                0.001
            )

            previous_time = current_time

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Task: {task['object']} -> {task['destination']}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            if result:

                print("\n[TASK RESULT]")
                print(result)

                color = (
                    (0, 255, 0)
                    if result["status"] == "success"
                    else (0, 0, 255)
                )

                cv2.putText(
                    frame,
                    result["message"],
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

            cv2.imshow(
                "Vision Task Agent",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

            if task_manager.finished:
                time.sleep(2)
                break

    except Exception as error:
        print("[ERROR]", error)

    finally:

        camera.release()
        cv2.destroyAllWindows()

    if task_manager.result:
        print("\nFINAL RESULT:")
        print(task_manager.result)


if __name__ == "__main__":
    main()
