import cv2
import mediapipe as mp
import numpy as np
from typing import Optional
from models import FacePosition


class FaceDetector:
    """Wraps MediaPipe Face Detection to detect faces in frames."""

    def __init__(self, min_confidence: float = 0.5, model_path: str = "face_detector.tflite"):
        """Initialize face detector.

        Args:
            min_confidence: Minimum detection confidence threshold (0-1)
            model_path: Path to the face detector model file
        """
        self.min_confidence = min_confidence
        self.model_path = model_path

        # Initialize MediaPipe Face Detection using new Tasks API
        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            min_detection_confidence=min_confidence
        )
        self.detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def detect(self, frame: np.ndarray, timestamp_ms: int) -> Optional[FacePosition]:
        """Detect face in frame and return normalized position.

        Args:
            frame: Input frame in BGR format (OpenCV standard)
            timestamp_ms: Frame timestamp in milliseconds (monotonically increasing)

        Returns:
            FacePosition with normalized coordinates if face detected,
            None otherwise
        """
        if frame is None:
            return None

        # Convert BGR to RGB (MediaPipe expects RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect faces for video (with timestamp for temporal tracking)
        detection_result = self.detector.detect_for_video(mp_image, timestamp_ms)

        # Return None if no detections
        if not detection_result.detections:
            return None

        # If multiple faces, get the one with highest confidence
        best_detection = max(detection_result.detections,
                           key=lambda d: d.categories[0].score)

        # Extract bounding box (already normalized by MediaPipe)
        bbox = best_detection.bounding_box

        # Calculate center position (bbox has origin_x, origin_y, width, height)
        # origin is top-left corner, normalized coordinates
        center_x = (bbox.origin_x + bbox.width / 2) / rgb_frame.shape[1]
        center_y = (bbox.origin_y + bbox.height / 2) / rgb_frame.shape[0]
        norm_width = bbox.width / rgb_frame.shape[1]
        norm_height = bbox.height / rgb_frame.shape[0]

        # Get confidence score
        confidence = best_detection.categories[0].score

        return FacePosition(
            x=center_x,
            y=center_y,
            width=norm_width,
            height=norm_height,
            confidence=confidence
        )

    def close(self) -> None:
        """Release MediaPipe resources."""
        if hasattr(self, 'detector') and self.detector:
            self.detector.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup resources."""
        self.close()
        return False

    def __del__(self):
        """Destructor - cleanup resources."""
        self.close()
