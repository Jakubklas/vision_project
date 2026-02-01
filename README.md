# Face Tracking System

A modular face tracking system using OpenCV and MediaPipe that detects faces, calculates tracking errors from center position, and provides real-time visual feedback.

## Features

- Real-time face detection using MediaPipe
- Normalized coordinate system (resolution independent)
- Tracking error calculation from target position
- Visual debug overlay with:
  - Face bounding box
  - Center point marker
  - Target crosshair
  - Error vector visualization
  - Confidence and error values
  - FPS display
- Swappable controller architecture for easy extensibility

## Architecture

The system follows a clean pipeline architecture:

```
CAPTURE → DETECTOR → ERROR CALCULATOR → CONTROLLER → VISUALIZER
```

### Modules

| Module | Responsibility |
|--------|---------------|
| `models.py` | Data classes (FacePosition, TrackingError) |
| `capture.py` | Camera initialization and frame capture |
| `face_detector.py` | Face detection using MediaPipe |
| `tracker.py` | Error calculation from target position |
| `controller.py` | Abstract controller interface + DebugController |
| `visualizer.py` | Debug overlay rendering |
| `main.py` | Application entry point and main loop |

## Installation

1. Ensure virtual environment is activated:
```bash
source venv/bin/activate
```

2. All dependencies are already installed:
- opencv-python (4.13.0.90)
- mediapipe (0.10.32)
- numpy (2.4.1)

## Usage

Run the face tracking system:

```bash
source venv/bin/activate
python main.py
```

Press **'q'** to quit the application.

## Data Classes

### FacePosition
Normalized face position (0-1 range):
- `x`: Center X coordinate
- `y`: Center Y coordinate
- `width`: Bounding box width
- `height`: Bounding box height
- `confidence`: Detection confidence (0-1)

### TrackingError
Signed error from target position:
- `x`: Horizontal error (negative = left, positive = right)
- `y`: Vertical error (negative = up, positive = down)

## Configuration

Default settings in `main.py`:
- Camera resolution: 640x480
- Detection confidence threshold: 0.5
- Model: Short-range (< 2m)
- Target position: (0.5, 0.5) - center of frame
- Error threshold for "centered": 0.05

## Extending the System

### Adding a New Controller

Create a new controller by inheriting from the `Controller` abstract base class:

```python
from controller import Controller
from models import TrackingError

class MyController(Controller):
    def process_error(self, error: TrackingError) -> None:
        # Your control logic here
        pass
```

Then swap it in `main.py`:

```python
controller = MyController()  # Instead of DebugController()
```

### Example Use Cases

- **DebugController** (current): Prints error values to console
- **ServoController**: Control pan/tilt servos to follow face
- **AudioFeedbackController**: Provide audio cues for centering
- **LoggingController**: Record tracking data for analysis

## System Requirements

- Python 3.11+
- Webcam/camera device
- macOS, Linux, or Windows
- Camera permissions granted

## Troubleshooting

**Camera not found:**
- Check camera connection
- Verify camera permissions
- Ensure no other app is using the camera

**Low FPS:**
- Reduce resolution in `main.py`
- Use `model_selection=0` (short-range, faster)
- Close other applications

**No face detected:**
- Ensure adequate lighting
- Move closer to camera (< 2m for short-range model)
- Check if face is clearly visible

## Technical Details

- **Coordinate System**: All coordinates normalized to 0-1 range
- **Color Conversion**: OpenCV (BGR) ↔ MediaPipe (RGB)
- **Face Selection**: Highest confidence when multiple faces detected
- **Error Convention**: Target at (0.5, 0.5) = center of frame

## Project Structure

```
vibe_hard/
├── venv/              # Virtual environment
├── requirements.txt   # Dependencies
├── models.py         # Data classes
├── capture.py        # Camera handling
├── face_detector.py  # Face detection
├── tracker.py        # Error calculation
├── controller.py     # Controller abstraction
├── visualizer.py     # Debug visualization
├── main.py          # Application entry point
└── README.md        # This file
```

## License

This is a personal project for face tracking experimentation.
# vision_project
