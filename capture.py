import cv2
import time
import numpy as np
from typing import Optional


class CameraCapture:
    """Handles camera initialization and frame capture using OpenCV."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480):
        """Initialize camera capture.

        Args:
            camera_index: Camera device index (default 0 for primary camera)
            width: Frame width in pixels (default 640)
            height: Frame height in pixels (default 480)
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap = None
        self._initialize_camera()

    def _initialize_camera(self) -> None:
        """Initialize the camera with specified resolution."""
        self.cap = cv2.VideoCapture(self.camera_index)
        
        seconds = 5
        for s in range(seconds):
            print(f"Starting in {s+1}")
            time.sleep(1)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Failed to open camera at index {self.camera_index}. "
                "Please check camera connection and permissions."
            )

        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        # Verify actual resolution (may differ from requested)
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if actual_width != self.width or actual_height != self.height:
            print(f"Warning: Requested {self.width}x{self.height}, "
                  f"got {actual_width}x{actual_height}")
            self.width = actual_width
            self.height = actual_height

    def read_frame(self) -> Optional[np.ndarray]:
        """Read a frame from the camera.

        Returns:
            Numpy array (BGR format) if successful, None on failure
        """
        if not self.is_opened():
            return None

        ret, frame = self.cap.read()
        return frame if ret else None

    def is_opened(self) -> bool:
        """Check if camera is opened and ready.

        Returns:
            True if camera is available, False otherwise
        """
        return self.cap is not None and self.cap.isOpened()

    def release(self) -> None:
        """Release camera resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures camera is released."""
        self.release()
        return False

    def __del__(self):
        """Destructor - cleanup camera resources."""
        self.release()
