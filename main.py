import json
import time
import traceback

import cv2
import torch

from camera.camera_manager import CameraManager
from llm.command_parser import CommandParser
from vision.detector import ObjectDetector
from vision.scene import SceneManager
from agent.verifier import PlacementVerifier
from agent.task_manager import TaskManager


def print_result(result):

    print()
    print()
    print("=" * 70)
    print("FINAL RESULT")
    print("=" * 70)

    print(
        json.dumps(
            result,
            indent=4
        )
    )

    print("=" * 70)


def main():

    print()
    print("=" * 70)
    print("                 VISION TASK AGENT")
    print("=" * 70)

    # -----------------------------------------------------
    # Hardware
    # -----------------------------------------------------

    print()

    if torch.cuda.is_available():

        print(
            "CUDA: AVAILABLE"
        )

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    else:

        print(
            "CUDA: NOT AVAILABLE"
        )

    # -----------------------------------------------------
    # Command
    # -----------------------------------------------------

    command = input(
        "\nEnter command: "
    ).strip()

    if not command:

        print(
            "No command entered."
        )

        return

    # -----------------------------------------------------
    # Qwen
    # -----------------------------------------------------

    print()
    print(
        "Sending command to Qwen 3..."
    )

    parser = CommandParser()

    try:

        task = parser.parse(
            command
        )

    except Exception as error:

        print()
        print(
            "Qwen error:"
        )

        print(error)

        return

    print()
    print(
        "Parsed task:"
    )

    print(
        json.dumps(
            task,
            indent=4
        )
    )

    # -----------------------------------------------------
    # Validate
    # -----------------------------------------------------

    if task["action"] != "place":

        print(
            "\nOnly 'place' is supported."
        )

        return

    destination = (
        task["destination"]
        .upper()
    )

    # -----------------------------------------------------
    # Scene
    # -----------------------------------------------------

    scene = SceneManager()

    if not scene.exists(
        destination
    ):

        print(
            f"\nDestination {destination} "
            f"is not configured."
        )

        print(
            "Edit config/regions.json."
        )

        return

    # -----------------------------------------------------
    # Detector
    # -----------------------------------------------------

    try:

        detector = ObjectDetector()

    except Exception as error:

        print()
        print(
            "Could not load vision model."
        )

        print(error)

        traceback.print_exc()

        return

    # -----------------------------------------------------
    # Open vocabulary
    # -----------------------------------------------------

    requested_object = (
        task["object"]
        .lower()
    )

    vocabulary = [

        requested_object,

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
        "cable"
    ]

    detector.set_classes(
        vocabulary
    )

    # -----------------------------------------------------
    # Agent
    # -----------------------------------------------------

    verifier = PlacementVerifier(
        stable_frames=15
    )

    task_manager = TaskManager(
        detector,
        scene,
        verifier,
        search_timeout=20.0
    )

    task_manager.start(
        task
    )

    # -----------------------------------------------------
    # Camera
    # -----------------------------------------------------

    camera = CameraManager(
        camera_index=0
    )

    try:

        camera.open()

    except Exception as error:

        print()
        print(
            "Camera error:"
        )

        print(error)

        return

    print()
    print("=" * 70)
    print("CAMERA STARTED")
    print("=" * 70)

    print()
    print(
        "Move the requested object "
        "toward the destination."
    )

    print(
        "Press Q or ESC to stop."
    )

    print()

    # -----------------------------------------------------
    # FPS calculation
    # -----------------------------------------------------

    previous_time = time.time()

    fps = 0

    # -----------------------------------------------------
    # Main loop
    # -----------------------------------------------------

    try:

        while True:

            frame = camera.read()

            if frame is None:

                print(
                    "Camera frame unavailable."
                )

                break

            # ---------------------------------------------
            # Detection
            # ---------------------------------------------

            detections = detector.detect(
                frame,
                confidence=0.20
            )

            # ---------------------------------------------
            # Draw all detections
            # ---------------------------------------------

            for detection in detections:

                x1, y1, x2, y2 = (
                    detection["bbox"]
                )

                label = detection[
                    "label"
                ]

                confidence = detection[
                    "confidence"
                ]

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (160, 160, 160),
                    1
                )

                cv2.putText(
                    frame,
                    (
                        f"{label} "
                        f"{confidence:.2f}"
                    ),
                    (
                        x1,
                        max(
                            15,
                            y1 - 5
                        )
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (160, 160, 160),
                    1
                )

            # ---------------------------------------------
            # Draw regions
            # ---------------------------------------------

            scene.draw(
                frame
            )

            # ---------------------------------------------
            # Agent
            # ---------------------------------------------

            task_manager.process(
                frame,
                detections
            )

            # ---------------------------------------------
            # FPS
            # ---------------------------------------------

            current_time = time.time()

            delta = (
                current_time
                - previous_time
            )

            previous_time = current_time

            if delta > 0:

                current_fps = 1 / delta

                fps = (
                    0.9 * fps
                    +
                    0.1 * current_fps
                )

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (
                    frame.shape[1] - 150,
                    35
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # ---------------------------------------------
            # Task
            # ---------------------------------------------

            task_text = (
                f"PLACE: "
                f"{task['object']} -> "
                f"{destination}"
            )

            cv2.putText(
                frame,
                task_text,
                (
                    20,
                    frame.shape[0] - 25
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # ---------------------------------------------
            # Display
            # ---------------------------------------------

            cv2.imshow(
                "Vision Task Agent",
                frame
            )

            key = (
                cv2.waitKey(1)
                & 0xFF
            )

            if key == ord("q"):

                break

            if key == 27:

                break

            # ---------------------------------------------
            # Finish
            # ---------------------------------------------

            if task_manager.finished:

                cv2.waitKey(
                    2500
                )

                break

    except KeyboardInterrupt:

        print(
            "\nStopped."
        )

    except Exception as error:

        print()
        print("=" * 70)
        print("RUNTIME ERROR")
        print("=" * 70)

        print(error)

        traceback.print_exc()

    finally:

        camera.release()

    # -----------------------------------------------------
    # Result
    # -----------------------------------------------------

    result = task_manager.get_result()

    if result is not None:

        print_result(
            result
        )

    else:

        print()
        print(
            "No final result."
        )


if __name__ == "__main__":

    main()