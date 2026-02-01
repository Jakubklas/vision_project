from dataclasses import dataclass


@dataclass
class FacePosition:
    """Represents a detected face position with normalized coordinates.

    All coordinates are normalized to 0-1 range for resolution independence.
    """
    x: float      # center x, normalized 0-1
    y: float      # center y, normalized 0-1
    width: float  # bounding box width, normalized
    height: float # bounding box height, normalized
    confidence: float  # detection confidence score (0-1)

    def __repr__(self) -> str:
        return (f"FacePosition(x={self.x:.3f}, y={self.y:.3f}, "
                f"w={self.width:.3f}, h={self.height:.3f}, "
                f"conf={self.confidence:.2f})")


@dataclass
class HandPosition:
    """Represents a detected hand position with normalized coordinates.

    All coordinates are normalized to 0-1 range for resolution independence.
    """
    x: float      # center x, normalized 0-1
    y: float      # center y, normalized 0-1
    width: float  # bounding box width, normalized
    height: float # bounding box height, normalized
    confidence: float  # detection confidence score (0-1)
    handedness: str    # "Left" or "Right"
    gesture: str       # recognized gesture name (e.g., "Thumbs_Up", "Open_Palm")
    gesture_confidence: float  # gesture recognition confidence (0-1)
    landmarks: list[tuple[float, float]] = None  # 21 hand landmarks (x, y) normalized 0-1s
    finger_count: int = 0  # number of extended fingers (0-5)

    def __repr__(self) -> str:
        lm_info = f", landmarks={len(self.landmarks)}" if self.landmarks else ""
        return (f"HandPosition(x={self.x:.3f}, y={self.y:.3f}, "
                f"w={self.width:.3f}, h={self.height:.3f}, "
                f"hand={self.handedness}, gesture={self.gesture}, "
                f"conf={self.confidence:.2f}{lm_info})")


@dataclass
class TrackingError:
    """Represents the tracking error from target position.

    Negative x = face left of center, positive = right
    Negative y = face above center, positive = below
    """
    x: float  # horizontal error (negative = left, positive = right)
    y: float  # vertical error (negative = above, positive = below)

    def __repr__(self) -> str:
        x_sign = '+' if self.x >= 0 else ''
        y_sign = '+' if self.y >= 0 else ''
        return f"TrackingError(x={x_sign}{self.x:.3f}, y={y_sign}{self.y:.3f})"
