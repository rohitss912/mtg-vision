"""
Webcam capture module for MTG Vision.
Handles camera initialization, live preview, and frame capture.
"""

import cv2
import numpy as np


class WebcamCapture:
    """Handles webcam initialization and frame capture."""
    
    def __init__(self, camera_index: int = 0):
        """
        Initialize the webcam capture.
        
        Args:
            camera_index: Index of the camera to use (default 0 for primary camera)
        """
        self.camera_index = camera_index
        self.cap = None
        
    def start(self) -> bool:
        """
        Start the webcam capture.
        
        Returns:
            True if camera started successfully, False otherwise
        """
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print(f"Error: Could not open camera at index {self.camera_index}")
            return False
        
        # Set camera properties for better quality
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return True
    
    def read_frame(self) -> tuple[bool, np.ndarray | None]:
        """
        Read a single frame from the webcam.
        
        Returns:
            Tuple of (success, frame). Frame is None if read failed.
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None
        return self.cap.read()
    
    def capture_on_keypress(self, capture_key: int = ord(' '), quit_key: int = ord('q')) -> np.ndarray | None:
        """
        Display live preview and capture frame when user presses the capture key.
        
        Args:
            capture_key: Key code to trigger capture (default: spacebar)
            quit_key: Key code to quit without capture (default: 'q')
            
        Returns:
            Captured frame or None if user quit
        """
        print("Press SPACE to capture, 'q' to quit")
        
        while True:
            ret, frame = self.read_frame()
            if not ret:
                print("Error: Failed to read frame from camera")
                return None
            
            # Display the live preview
            cv2.imshow('MTG Vision - Press SPACE to capture', frame)
            
            # Check for key press
            key = cv2.waitKey(1) & 0xFF
            
            if key == capture_key:
                print("Frame captured!")
                return frame
            elif key == quit_key:
                print("Quitting...")
                return None
    
    def stop(self):
        """Release the webcam and close windows."""
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()


def main():
    """Test the webcam capture functionality."""
    webcam = WebcamCapture()
    
    if not webcam.start():
        return
    
    try:
        frame = webcam.capture_on_keypress()
        if frame is not None:
            print(f"Captured frame shape: {frame.shape}")
    finally:
        webcam.stop()


if __name__ == "__main__":
    main()
