#!/usr/bin/env python3
"""
Hand Gesture Tracking System - Main Application

This application uses OpenCV and MediaPipe to detect hands, recognize gestures,
and calculate tracking errors from a target position (center of frame).

Press 'q' to quit.
"""

import cv2
import time
from capture import CameraCapture
from hand_detector import HandDetector
from tracker import ErrorCalculator
from controller import DebugController
from visualizer import Visualizer


def main():
    """Main application loop."""
    print("Hand Gesture Tracking System")
    print("=" * 50)
    print("Initializing components...")

    # Initialize components
    try:
        camera = CameraCapture(width=640, height=480, camera_index=1)
        print(f"Camera initialized: {camera.width}x{camera.height}")
    except RuntimeError as e:
        print(f"Error: {e}")
        print("\nPlease ensure:")
        print("  1. A camera is connected")
        print("  2. Camera permissions are granted")
        print("  3. No other application is using the camera")
        return

    detector = HandDetector(min_confidence=0.5)
    print("Hand detector initialized with gesture recognition")

    tracker = ErrorCalculator(target_x=0.5, target_y=0.5)
    print("Error calculator initialized (target: center)")

    controller = DebugController(threshold=0.05)
    print("Debug controller initialized")

    visualizer = Visualizer()
    print("Visualizer initialized")

    print("\n" + "=" * 50)
    print("Starting hand gesture tracking...")
    print("Press 'q' to quit")
    print("=" * 50 + "\n")

    # FPS tracking
    fps_start_time = time.time()
    fps_frame_count = 0
    fps_display = 0.0

    try:
        while True:
            # Read frame from camera
            frame = camera.read_frame()
            if frame is None:
                print("Failed to read frame from camera")
                break

            # Detect hands (returns list of HandPosition objects)
            hands = detector.detect(frame)

            # Process hand detections
            tracking_errors = []
            if hands:
                # Calculate tracking error for each hand
                for hand in hands:
                    error = tracker.calculate_error(hand)
                    tracking_errors.append(error)

                    # Send to controller (process first hand for now)
                    if hand == hands[0]:
                        controller.process_error(error)

            # Visualize hands with gestures
            annotated = visualizer.draw_hands(frame, hands, tracking_errors)

            # Calculate FPS
            fps_frame_count += 1
            if fps_frame_count >= 10:
                fps_end_time = time.time()
                fps_display = fps_frame_count / (fps_end_time - fps_start_time)
                fps_start_time = fps_end_time
                fps_frame_count = 0

            # Draw FPS on frame
            cv2.putText(
                annotated,
                f"FPS: {fps_display:.1f}",
                (annotated.shape[1] - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # Display frame
            cv2.imshow('Hand Gesture Tracking', annotated)

            # Check for exit key ('q')
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nExiting...")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        # Cleanup
        print("Cleaning up...")
        camera.release()
        detector.close()
        cv2.destroyAllWindows()
        print("Done!")


if __name__ == "__main__":
    main()
