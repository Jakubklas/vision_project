import cv2
import numpy as np
from typing import Optional
from models import FacePosition, HandPosition, TrackingError


class Visualizer:
    """Draws debug overlay on frames for face tracking visualization."""

    def __init__(self):
        """Initialize visualizer with default colors."""
        # Colors in BGR format (OpenCV standard)
        self.color_detection = (0, 255, 0)    # Green for face detection
        self.color_error = (0, 0, 255)        # Red for error vector
        self.color_target = (255, 255, 255)   # White for target
        self.color_text = (255, 255, 255)     # White for text

    def draw(
        self,
        frame: np.ndarray,
        face_position: Optional[FacePosition],
        tracking_error: Optional[TrackingError]
    ) -> np.ndarray:
        """Draw debug overlay on frame.

        Args:
            frame: Input frame in BGR format
            face_position: Detected face position (None if no face)
            tracking_error: Tracking error (None if no face)

        Returns:
            Annotated frame with debug overlay
        """
        # Create copy to avoid modifying original
        annotated = frame.copy()
        height, width = frame.shape[:2]

        # Draw target position (center crosshair)
        self._draw_target(annotated, width, height)

        if face_position is None:
            # No face detected - show message
            self._draw_no_face_message(annotated)
        else:
            # Draw face bounding box
            self._draw_face_box(annotated, face_position, width, height)

            # Draw face center point
            self._draw_face_center(annotated, face_position, width, height)

            # Draw error vector
            if tracking_error is not None:
                self._draw_error_vector(annotated, face_position, width, height)

            # Draw text overlay with info
            self._draw_info_text(annotated, face_position, tracking_error)

        return annotated

    def _draw_target(self, frame: np.ndarray, width: int, height: int) -> None:
        """Draw target position crosshair at center.

        Args:
            frame: Frame to draw on
            width: Frame width
            height: Frame height
        """
        center_x = width // 2
        center_y = height // 2
        crosshair_size = 20

        # Horizontal line
        cv2.line(
            frame,
            (center_x - crosshair_size, center_y),
            (center_x + crosshair_size, center_y),
            self.color_target,
            2
        )

        # Vertical line
        cv2.line(
            frame,
            (center_x, center_y - crosshair_size),
            (center_x, center_y + crosshair_size),
            self.color_target,
            2
        )

        # Center circle
        cv2.circle(frame, (center_x, center_y), 5, self.color_target, 2)

    def _draw_face_box(
        self,
        frame: np.ndarray,
        face: FacePosition,
        width: int,
        height: int
    ) -> None:
        """Draw bounding box around detected face.

        Args:
            frame: Frame to draw on
            face: Face position with normalized coordinates
            width: Frame width
            height: Frame height
        """
        # Convert normalized to pixel coordinates
        x_min = int((face.x - face.width / 2) * width)
        y_min = int((face.y - face.height / 2) * height)
        x_max = int((face.x + face.width / 2) * width)
        y_max = int((face.y + face.height / 2) * height)

        # Draw rectangle
        cv2.rectangle(
            frame,
            (x_min, y_min),
            (x_max, y_max),
            self.color_detection,
            2
        )

    def _draw_face_center(
        self,
        frame: np.ndarray,
        face: FacePosition,
        width: int,
        height: int
    ) -> None:
        """Draw center point of detected face.

        Args:
            frame: Frame to draw on
            face: Face position with normalized coordinates
            width: Frame width
            height: Frame height
        """
        center_x = int(face.x * width)
        center_y = int(face.y * height)

        cv2.circle(frame, (center_x, center_y), 5, self.color_detection, -1)

    def _draw_error_vector(
        self,
        frame: np.ndarray,
        face: FacePosition,
        width: int,
        height: int
    ) -> None:
        """Draw error vector from face center to target.

        Args:
            frame: Frame to draw on
            face: Face position with normalized coordinates
            width: Frame width
            height: Frame height
        """
        # Face center in pixels
        face_x = int(face.x * width)
        face_y = int(face.y * height)

        # Target center in pixels
        target_x = width // 2
        target_y = height // 2

        # Draw line from face to target
        cv2.line(
            frame,
            (face_x, face_y),
            (target_x, target_y),
            self.color_error,
            2
        )

        # Draw arrowhead at target end
        cv2.arrowedLine(
            frame,
            (face_x, face_y),
            (target_x, target_y),
            self.color_error,
            2,
            tipLength=0.2
        )

    def _draw_info_text(
        self,
        frame: np.ndarray,
        face: FacePosition,
        error: Optional[TrackingError]
    ) -> None:
        """Draw text overlay with tracking information.

        Args:
            frame: Frame to draw on
            face: Face position
            error: Tracking error
        """
        y_offset = 30
        line_height = 25

        # Confidence
        text = f"Confidence: {face.confidence:.2f}"
        cv2.putText(
            frame,
            text,
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            self.color_text,
            2
        )

        # Error values
        if error is not None:
            y_offset += line_height
            x_sign = '+' if error.x >= 0 else ''
            y_sign = '+' if error.y >= 0 else ''
            text = f"Error X: {x_sign}{error.x:.3f}, Y: {y_sign}{error.y:.3f}"
            cv2.putText(
                frame,
                text,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                self.color_text,
                2
            )

    def _draw_no_face_message(self, frame: np.ndarray) -> None:
        """Draw 'NO FACE DETECTED' message on frame.

        Args:
            frame: Frame to draw on
        """
        height, width = frame.shape[:2]
        text = "NO FACE DETECTED"

        # Get text size for centering
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]

        # Calculate center position
        text_x = (width - text_size[0]) // 2
        text_y = (height + text_size[1]) // 2

        # Draw text
        cv2.putText(
            frame,
            text,
            (text_x, text_y),
            font,
            font_scale,
            self.color_error,
            thickness
        )

    def draw_hands(
        self,
        frame: np.ndarray,
        hands: list[HandPosition],
        tracking_errors: Optional[list[TrackingError]] = None
    ) -> np.ndarray:
        """Draw debug overlay for hand detection and gestures.

        Args:
            frame: Input frame in BGR format
            hands: List of detected hand positions
            tracking_errors: Optional list of tracking errors for each hand

        Returns:
            Annotated frame with hand bounding boxes and gesture labels
        """
        # Create copy to avoid modifying original
        annotated = frame.copy()
        height, width = frame.shape[:2]

        # Draw target position (center crosshair)
        self._draw_target(annotated, width, height)

        if not hands:
            # No hands detected - show message
            self._draw_no_hands_message(annotated)
        else:
            # Draw each detected hand
            for idx, hand in enumerate(hands):
                self._draw_hand_box(annotated, hand, width, height)
                self._draw_hand_center(annotated, hand, width, height)

                # Draw error vector if provided
                if tracking_errors and idx < len(tracking_errors):
                    self._draw_error_vector_hand(annotated, hand, width, height)

        return annotated

    def _draw_hand_box(
        self,
        frame: np.ndarray,
        hand: HandPosition,
        width: int,
        height: int
    ) -> None:
        """Draw bounding box around detected hand with gesture label.

        Args:
            frame: Frame to draw on
            hand: Hand position with normalized coordinates
            width: Frame width
            height: Frame height
        """
        # Convert normalized to pixel coordinates
        x_min = int((hand.x - hand.width / 2) * width)
        y_min = int((hand.y - hand.height / 2) * height)
        x_max = int((hand.x + hand.width / 2) * width)
        y_max = int((hand.y + hand.height / 2) * height)

        # Choose color based on handedness
        color = (255, 0, 255) if hand.handedness == "Left" else (0, 255, 255)  # Magenta for left, Yellow for right

        # Draw rectangle
        cv2.rectangle(
            frame,
            (x_min, y_min),
            (x_max, y_max),
            color,
            2
        )

        # Draw gesture label at upper left corner of bounding box
        label = f"{hand.gesture} ({hand.gesture_confidence:.2f})"
        label_bg_color = (0, 0, 0)  # Black background for text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        # Get text size for background rectangle
        text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]

        # Draw background rectangle for text
        cv2.rectangle(
            frame,
            (x_min, y_min - text_size[1] - 10),
            (x_min + text_size[0] + 5, y_min),
            label_bg_color,
            -1  # Filled rectangle
        )

        # Draw gesture text
        cv2.putText(
            frame,
            label,
            (x_min + 2, y_min - 5),
            font,
            font_scale,
            color,
            thickness
        )

        # Draw handedness label below gesture
        hand_label = hand.handedness
        hand_text_size = cv2.getTextSize(hand_label, font, 0.5, 1)[0]
        cv2.putText(
            frame,
            hand_label,
            (x_min + 2, y_max + 20),
            font,
            0.5,
            color,
            1
        )

    def _draw_hand_center(
        self,
        frame: np.ndarray,
        hand: HandPosition,
        width: int,
        height: int
    ) -> None:
        """Draw center point of detected hand.

        Args:
            frame: Frame to draw on
            hand: Hand position with normalized coordinates
            width: Frame width
            height: Frame height
        """
        center_x = int(hand.x * width)
        center_y = int(hand.y * height)

        # Choose color based on handedness
        color = (255, 0, 255) if hand.handedness == "Left" else (0, 255, 255)

        cv2.circle(frame, (center_x, center_y), 5, color, -1)

    def _draw_error_vector_hand(
        self,
        frame: np.ndarray,
        hand: HandPosition,
        width: int,
        height: int
    ) -> None:
        """Draw error vector from hand center to target.

        Args:
            frame: Frame to draw on
            hand: Hand position with normalized coordinates
            width: Frame width
            height: Frame height
        """
        # Hand center in pixels
        hand_x = int(hand.x * width)
        hand_y = int(hand.y * height)

        # Target center in pixels
        target_x = width // 2
        target_y = height // 2

        # Choose color based on handedness
        color = (255, 0, 255) if hand.handedness == "Left" else (0, 255, 255)

        # Draw arrowhead from hand to target
        cv2.arrowedLine(
            frame,
            (hand_x, hand_y),
            (target_x, target_y),
            color,
            2,
            tipLength=0.2
        )

    def _draw_no_hands_message(self, frame: np.ndarray) -> None:
        """Draw 'NO HANDS DETECTED' message on frame.

        Args:
            frame: Frame to draw on
        """
        height, width = frame.shape[:2]
        text = "NO HANDS DETECTED"

        # Get text size for centering
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]

        # Calculate center position
        text_x = (width - text_size[0]) // 2
        text_y = (height + text_size[1]) // 2

        # Draw text
        cv2.putText(
            frame,
            text,
            (text_x, text_y),
            font,
            font_scale,
            (255, 165, 0),  # Orange color
            thickness
        )
