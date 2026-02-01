from models import FacePosition, TrackingError


class ErrorCalculator:
    """Calculates tracking error from target position."""

    def __init__(self, target_x: float = 0.5, target_y: float = 0.5):
        """Initialize error calculator.

        Args:
            target_x: Target x position (normalized 0-1, default center at 0.5)
            target_y: Target y position (normalized 0-1, default center at 0.5)
        """
        self.target_x = target_x
        self.target_y = target_y

    def calculate_error(self, face_position: FacePosition) -> TrackingError:
        """Calculate tracking error from target position.

        Args:
            face_position: Detected face position

        Returns:
            TrackingError with signed offsets:
                - Negative x = face left of center, positive = right
                - Negative y = face above center, positive = below
        """
        error_x = face_position.x - self.target_x
        error_y = face_position.y - self.target_y

        return TrackingError(x=error_x, y=error_y)

    def set_target(self, x: float, y: float) -> None:
        """Update target position.

        Args:
            x: New target x position (normalized 0-1)
            y: New target y position (normalized 0-1)
        """
        self.target_x = x
        self.target_y = y
