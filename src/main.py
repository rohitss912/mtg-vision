#!/usr/bin/env python3
"""
MTG Vision - Phase 1
Main entry point for MTG card detection and name extraction.

Usage:
    python src/main.py [--debug]

Controls:
    SPACE - Capture frame and analyze
    Q     - Quit application
"""

import sys
import argparse
import cv2
from webcam_capture import WebcamCapture
from card_detector import CardDetector
from ocr_reader import OCRReader


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="MTG Vision - Card Detection")
    parser.add_argument("--debug", action="store_true", 
                        help="Enable debug mode to show detected card and name region")
    return parser.parse_args()


def main():
    """Main application loop."""
    args = parse_args()
    debug = args.debug
    
    print("=" * 50)
    print("MTG Vision - Card Detection")
    if debug:
        print("(Debug mode enabled)")
    print("=" * 50)
    print()
    
    # Initialize components
    webcam = WebcamCapture()
    detector = CardDetector()
    ocr = OCRReader(debug=debug)
    
    # Start webcam
    print("Initializing webcam...")
    if not webcam.start():
        print("Error: Failed to initialize webcam")
        return 1
    
    print("Webcam initialized successfully!")
    print()
    
    try:
        while True:
            print("-" * 50)
            print("Hold an MTG card in front of the camera")
            print("Press SPACE to capture, 'Q' to quit")
            print("-" * 50)
            
            # Capture frame on keypress
            frame = webcam.capture_on_keypress()
            
            if frame is None:
                # User pressed Q to quit
                break
            
            print("\nAnalyzing captured image...")
            
            # Detect card
            is_valid, card_image = detector.detect_card(frame, debug=debug)
            
            if not is_valid:
                print()
                print("❌ No valid MTG card detected!")
                print()
                print("Tips for better detection:")
                print("  • Hold the card flat facing the camera")
                print("  • Ensure good lighting")
                print("  • Make sure the entire card is visible")
                print("  • Avoid glare and reflections")
                print()
                continue
            
            print("✓ Valid MTG card detected!")
            print()
            
            # Show detected card in debug mode
            if debug:
                cv2.imshow("Detected Card (Debug)", card_image)
                print("(Debug: showing detected card - press any key to continue)")
                cv2.waitKey(0)
            
            # Extract card name
            print("Extracting card name...")
            card_name = ocr.extract_card_name(card_image)
            
            if card_name:
                print()
                print("=" * 50)
                print(f"📜 Card Name: {card_name}")
                print("=" * 50)
            else:
                print()
                print("⚠️  Could not extract card name")
                print("Try capturing with better lighting or angle")
            
            # Close all debug windows before next capture
            if debug:
                try:
                    cv2.destroyWindow("Detected Card (Debug)")
                except cv2.error:
                    pass
                try:
                    cv2.destroyWindow("Name Region (Debug)")
                except cv2.error:
                    pass
                try:
                    cv2.destroyWindow("Preprocessed for OCR (Debug)")
                except cv2.error:
                    pass
            
            print()
            
            # Ask if user wants to continue
            print("Scan another card? (Press SPACE to continue, 'Q' to quit)")
            
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        # Cleanup
        webcam.stop()
        print("\nGoodbye!")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
