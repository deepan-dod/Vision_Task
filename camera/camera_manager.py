import cv2


class CameraManager:

    def __init__(self, camera_index=0):

        self.camera_index = camera_index
        self.cap = None

    def open(self):

        self.cap = cv2.VideoCapture(
            self.camera_index,
            cv2.CAP_DSHOW
        )

        if not self.cap.isOpened():

            raise RuntimeError(
                f"Could not open camera {self.camera_index}"
            )

        self.cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            1280
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            720
        )

        self.cap.set(
            cv2.CAP_PROP_FPS,
            30
        )

        # Reduce camera buffering
        self.cap.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        width = int(
            self.cap.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )

        height = int(
            self.cap.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )

        print(
            f"Camera resolution: {width}x{height}"
        )

    def read(self):

        if self.cap is None:

            raise RuntimeError(
                "Camera is not open."
            )

        success, frame = self.cap.read()

        if not success:

            return None

        return frame

    def release(self):

        if self.cap is not None:

            self.cap.release()

        cv2.destroyAllWindows()