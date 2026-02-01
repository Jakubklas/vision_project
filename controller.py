from abc import ABC, abstractmethod
from models import TrackingError


class Controller(ABC):
    """Abstract base class for controllers.

    Controllers receive tracking errors and produce actuator commands.
    This allows swapping between different control implementations.
    """

    @abstractmethod
    def process_error(self, error: TrackingError) -> None:
        """Process tracking error and execute control action.

        Args:
            error: Tracking error from target position
        """
        pass


class DebugController(Controller):
    """Debug controller that prints error values to console."""

    def __init__(self, threshold: float = 0.05):
        """Initialize debug controller.

        Args:
            threshold: Error threshold for "centered" classification (default 0.05)
        """
        self.threshold = threshold

    def process_error(self, error: TrackingError) -> None:
        """Print tracking error with directional classification.

        Args:
            error: Tracking error from target position
        """
        # Format error with explicit sign
        x_sign = '+' if error.x >= 0 else ''
        y_sign = '+' if error.y >= 0 else ''

        # Classify position
        x_status = self._classify_horizontal(error.x)
        y_status = self._classify_vertical(error.y)

        print(f"Error - X: {x_sign}{error.x:.3f} ({x_status}), "
              f"Y: {y_sign}{error.y:.3f} ({y_status})")

    def _classify_horizontal(self, error_x: float) -> str:
        """Classify horizontal error.

        Args:
            error_x: Horizontal error value

        Returns:
            Classification string
        """
        if abs(error_x) < self.threshold:
            return "CENTERED"
        elif error_x < 0:
            return "TOO FAR LEFT"
        else:
            return "TOO FAR RIGHT"

    def _classify_vertical(self, error_y: float) -> str:
        """Classify vertical error.

        Args:
            error_y: Vertical error value

        Returns:
            Classification string
        """
        if abs(error_y) < self.threshold:
            return "CENTERED"
        elif error_y < 0:
            return "TOO FAR UP"
        else:
            return "TOO FAR DOWN"
