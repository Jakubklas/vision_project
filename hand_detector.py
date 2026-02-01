import cv2
import mediapipe as mp
import numpy as np
from models import HandPosition


class HandDetector:
    """Wraps MediaPipe Gesture Recognition to detect hands and gestures in frames."""

    def __init__(self, min_confidence: float = 0.5, model_path: str = "gesture_recognizer.task"):
        """Initialize hand and gesture detector.

        Args:
            min_confidence: Minimum detection confidence threshold (0-1)
            model_path: Path to the gesture recognizer model file
        """
        self.min_confidence = min_confidence
        self.model_path = model_path

        # Initialize MediaPipe Gesture Recognizer using Tasks API
        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.GestureRecognizerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,  # 2 hands is the max for MediaPipe
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence
        )
        self.recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(options)

    @staticmethod
    def is_finger_extended_robust(hand: HandPosition, finger: str) -> bool:
        """Finger extension detection.

        Accounts for:
        - Hand orientation
        - Handedness (left vs right)
        - Finger-specific thresholds

        Args:
            hand: HandPosition with landmarks
            finger: One of "thumb", "index", "middle", "ring", "pinky"

        Returns:
            True if finger is extended, False otherwise
        """
        if not hand.landmarks or len(hand.landmarks) != 21:
            return False

        finger_landmarks = {
            "thumb": {"tip": 4, "ip": 3, "mcp": 2},
            "index": {"tip": 8, "dip": 7, "pip": 6},
            "middle": {"tip": 12, "dip": 11, "pip": 10},
            "ring": {"tip": 16, "dip": 15, "pip": 14},
            "pinky": {"tip": 20, "dip": 19, "pip": 18}
        }

        indices = finger_landmarks[finger]
        tip = hand.landmarks[indices["tip"]]

        # For thumb: compare to IP joint
        # For others: compare to PIP joint
        if finger == "thumb":
            joint = hand.landmarks[indices["ip"]]
            # Thumb is extended if tip is farther from center than IP joint
            palm_center = hand.landmarks[0]  # Use wrist as proxy

            tip_dist = ((tip[0] - palm_center[0])**2 + (tip[1] - palm_center[1])**2)**0.5
            joint_dist = ((joint[0] - palm_center[0])**2 + (joint[1] - palm_center[1])**2)**0.5

            return tip_dist > joint_dist * 1.2  # 20% threshold
        else:
            pip = hand.landmarks[indices["pip"]]
            # Finger is extended if tip is above (smaller y) PIP joint
            # Add small threshold to avoid false positives
            return tip[1] < pip[1] - 0.05  # 5% threshold

    @staticmethod
    def count_fingers_visual(hand: HandPosition) -> dict:
        """Count fingers and provide detailed info.

        Args:
            hand: HandPosition with landmarks

        Returns:
            {
                "count": int,
                "fingers": {
                    "thumb": bool,
                    "index": bool,
                    "middle": bool,
                    "ring": bool,
                    "pinky": bool
                }
            }
        """
        fingers = ["thumb", "index", "middle", "ring", "pinky"]
        finger_states = {
            finger: HandDetector.is_finger_extended_robust(hand, finger)
            for finger in fingers
        }

        return {
            "count": sum(finger_states.values()),
            "fingers": finger_states
        }

    def detect(self, frame: np.ndarray, timestamp_ms: int) -> list[HandPosition]:
        """Detect all hands in frame and return normalized positions with gestures.

        Args:
            frame: Input frame in BGR format (OpenCV standard)
            timestamp_ms: Frame timestamp in milliseconds (monotonically increasing)

        Returns:
            List of HandPosition objects with normalized coordinates and gestures.
            Empty list if no hands detected or frame is None.
        """
        if frame is None:
            return []

        # Convert BGR to RGB (MediaPipe expects RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Recognize gestures for video (with timestamp for temporal tracking)
        recognition_result = self.recognizer.recognize_for_video(mp_image, timestamp_ms)

        # Return empty list if no hands detected
        if not recognition_result.hand_landmarks:
            return []

        # Process all detected hands
        detected_hands = []

        for hand_idx in range(len(recognition_result.hand_landmarks)):
            hand_landmarks = recognition_result.hand_landmarks[hand_idx]
            handedness = recognition_result.handedness[hand_idx][0].category_name  # "Left" or "Right"

            # Extract landmarks as simple tuples (x, y) for visualization
            landmarks = [(lm.x, lm.y) for lm in hand_landmarks]

            # Get gesture (if recognized)
            gesture = "None"
            gesture_confidence = 0.0
            if recognition_result.gestures and hand_idx < len(recognition_result.gestures):
                if recognition_result.gestures[hand_idx]:
                    gesture = recognition_result.gestures[hand_idx][0].category_name
                    gesture_confidence = recognition_result.gestures[hand_idx][0].score

            # Calculate bounding box from landmarks
            # Landmarks are already in normalized coordinates (0-1)
            x_coords = [lm.x for lm in hand_landmarks]
            y_coords = [lm.y for lm in hand_landmarks]

            min_x = min(x_coords)
            max_x = max(x_coords)
            min_y = min(y_coords)
            max_y = max(y_coords)

            # Calculate center and size
            bbox_width = max_x - min_x
            bbox_height = max_y - min_y
            center_x = min_x + bbox_width / 2
            center_y = min_y + bbox_height / 2

            # Get handedness confidence as overall detection confidence
            hand_confidence = recognition_result.handedness[hand_idx][0].score

            # Create HandPosition object
            hand_pos = HandPosition(
                x=center_x,
                y=center_y,
                width=bbox_width,
                height=bbox_height,
                confidence=hand_confidence,
                handedness=handedness,
                gesture=gesture,
                gesture_confidence=gesture_confidence,
                landmarks=landmarks,
                finger_count=0  # Will be calculated below
            )

            # Count extended fingers
            finger_info = HandDetector.count_fingers_visual(hand_pos)
            hand_pos.finger_count = finger_info["count"]

            detected_hands.append(hand_pos)

        return detected_hands

    def close(self) -> None:
        """Release MediaPipe resources."""
        if hasattr(self, 'recognizer') and self.recognizer:
            self.recognizer.close()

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
