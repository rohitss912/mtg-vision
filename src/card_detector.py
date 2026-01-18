"""
Card detection module for MTG Vision.
Detects rectangular card-like objects and validates MTG card aspect ratio.
"""

import cv2
import numpy as np


# MTG card dimensions: 63mm x 88mm
# Aspect ratio = width/height = 63/88 ≈ 0.716
MTG_ASPECT_RATIO = 63.0 / 88.0  # ~0.716
ASPECT_RATIO_TOLERANCE = 0.15  # Allow ±15% tolerance for perspective variation


class CardDetector:
    """Detects and validates MTG cards in images."""
    
    def __init__(self, min_card_area: int = 5000, aspect_tolerance: float = ASPECT_RATIO_TOLERANCE):
        """
        Initialize the card detector.
        
        Args:
            min_card_area: Minimum contour area to consider as a card (in pixels)
            aspect_tolerance: Tolerance for aspect ratio matching
        """
        self.min_card_area = min_card_area
        self.aspect_tolerance = aspect_tolerance
        
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for contour detection.
        
        Args:
            image: BGR image from webcam
            
        Returns:
            Edge-detected image
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply Canny edge detection with lower thresholds for better sensitivity
        edges = cv2.Canny(blurred, 30, 100)
        
        # Dilate edges to close small gaps (use less iterations to avoid merging contours)
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)
        
        return dilated
    
    def find_card_contour(self, image: np.ndarray, debug: bool = False) -> np.ndarray | None:
        """
        Find the largest rectangular contour that matches MTG card aspect ratio.
        
        Args:
            image: BGR image from webcam
            debug: If True, print diagnostic info
            
        Returns:
            4-point contour of the card or None if no valid card found
        """
        edges = self.preprocess_image(image)
        
        # Find all contours (including nested ones) using RETR_TREE
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Sort contours by area (largest first)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        if debug:
            print(f"[DEBUG] Found {len(contours)} contours")
        
        for i, contour in enumerate(contours[:10]):  # Check top 10 largest
            area = cv2.contourArea(contour)
            
            # Skip small contours
            if area < self.min_card_area:
                if debug and i < 5:
                    print(f"[DEBUG] Contour {i}: area={area:.0f} - TOO SMALL (min={self.min_card_area})")
                continue
            
            # Use minAreaRect to get the bounding rectangle directly
            # This is more robust than requiring exactly 4 vertices from approximation
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            box = np.int32(box)
            
            width, height = rect[1]
            
            # Ensure width < height (portrait orientation for cards)
            if width > height:
                width, height = height, width
            
            if height == 0:
                continue
            
            if debug:
                print(f"[DEBUG] Contour {i}: area={area:.0f}, rect_size=({width:.0f}x{height:.0f})")
                
            aspect_ratio = width / height
            
            if debug:
                print(f"[DEBUG]   -> aspect_ratio={aspect_ratio:.3f} (target={MTG_ASPECT_RATIO:.3f} ±{self.aspect_tolerance})")
            
            # Check if aspect ratio matches MTG card
            if abs(aspect_ratio - MTG_ASPECT_RATIO) <= self.aspect_tolerance:
                if debug:
                    print(f"[DEBUG]   -> MATCH!")
                return box.reshape(4, 1, 2)
            elif debug:
                print(f"[DEBUG]   -> aspect ratio mismatch")
        
        return None
    
    def order_points(self, pts: np.ndarray) -> np.ndarray:
        """
        Order points in: top-left, top-right, bottom-right, bottom-left order.
        
        Args:
            pts: Array of 4 points
            
        Returns:
            Ordered array of 4 points
        """
        pts = pts.reshape(4, 2)
        rect = np.zeros((4, 2), dtype=np.float32)
        
        # Top-left has smallest sum, bottom-right has largest sum
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        
        # Top-right has smallest difference, bottom-left has largest difference
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        
        return rect
    
    def extract_card(self, image: np.ndarray, contour: np.ndarray) -> np.ndarray:
        """
        Extract and perspective-transform the card to a top-down view.
        
        Args:
            image: Original BGR image
            contour: 4-point contour of the card
            
        Returns:
            Warped card image with top-down view, correctly oriented
        """
        # Order the points
        pts = self.order_points(contour)
        
        # Calculate the dimensions of the output image
        # Use standard MTG card pixel dimensions (scaled up for better OCR)
        card_width = 400
        card_height = int(card_width / MTG_ASPECT_RATIO)  # ~559 pixels
        
        # Define destination points
        dst = np.array([
            [0, 0],
            [card_width - 1, 0],
            [card_width - 1, card_height - 1],
            [0, card_height - 1]
        ], dtype=np.float32)
        
        # Calculate perspective transform matrix
        matrix = cv2.getPerspectiveTransform(pts, dst)
        
        # Apply the transform
        warped = cv2.warpPerspective(image, matrix, (card_width, card_height))
        
        # Crop inward slightly to remove any edge artifacts from contour detection
        # This removes background that may have been included due to imperfect contours
        inset = int(card_width * 0.03)  # 3% inset
        warped = warped[inset:card_height-inset, inset:card_width-inset]
        
        # Resize back to standard dimensions after cropping
        warped = cv2.resize(warped, (card_width, card_height))
        
        # Auto-orient the card (detect if upside down)
        warped = self.auto_orient_card(warped)
        
        return warped
    
    def auto_orient_card(self, card_image: np.ndarray) -> np.ndarray:
        """
        Detect and correct card orientation.
        
        MTG cards have the title bar at the top which is typically lighter/brighter
        than the bottom of the card. We use this to detect if the card is upside down.
        
        Additionally, we check for text in the top region - if we can detect more
        edge content at top vs bottom, it's likely correctly oriented.
        
        Args:
            card_image: Perspective-transformed card image
            
        Returns:
            Correctly oriented card image
        """
        height, width = card_image.shape[:2]
        
        # Sample the top and bottom regions
        top_region = card_image[0:int(height * 0.15), :]
        bottom_region = card_image[int(height * 0.85):, :]
        
        # Convert to grayscale
        top_gray = cv2.cvtColor(top_region, cv2.COLOR_BGR2GRAY)
        bottom_gray = cv2.cvtColor(bottom_region, cv2.COLOR_BGR2GRAY)
        
        # Calculate edge density (text regions have more edges)
        top_edges = cv2.Canny(top_gray, 50, 150)
        bottom_edges = cv2.Canny(bottom_gray, 50, 150)
        
        top_edge_density = np.sum(top_edges) / top_edges.size
        bottom_edge_density = np.sum(bottom_edges) / bottom_edges.size
        
        # Also check brightness - title bars are often lighter
        top_brightness = np.mean(top_gray)
        bottom_brightness = np.mean(bottom_gray)
        
        # Combine heuristics:
        # - Title bar typically has more text (edges)
        # - Title bar is often brighter than bottom text box
        # Use edge density as primary, brightness as tiebreaker
        
        is_upside_down = False
        
        if top_edge_density < bottom_edge_density * 0.7:
            # Significantly more edges at bottom - likely upside down
            is_upside_down = True
        elif abs(top_edge_density - bottom_edge_density) < 0.1:
            # Similar edge density - use brightness (title bar usually lighter)
            if top_brightness < bottom_brightness - 10:
                is_upside_down = True
        
        if is_upside_down:
            # Rotate 180 degrees
            card_image = cv2.rotate(card_image, cv2.ROTATE_180)
        
        return card_image
    
    def detect_card(self, image: np.ndarray, debug: bool = False) -> tuple[bool, np.ndarray | None]:
        """
        Detect and extract an MTG card from the image.
        
        Args:
            image: BGR image from webcam
            debug: If True, print diagnostic info
            
        Returns:
            Tuple of (is_valid_card, extracted_card_image)
        """
        contour = self.find_card_contour(image, debug=debug)
        
        if contour is None:
            return False, None
        
        card_image = self.extract_card(image, contour)
        return True, card_image


def main():
    """Test card detection on a sample image."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python card_detector.py <image_path>")
        return
    
    image = cv2.imread(sys.argv[1])
    if image is None:
        print(f"Error: Could not load image {sys.argv[1]}")
        return
    
    detector = CardDetector()
    is_valid, card = detector.detect_card(image)
    
    if is_valid:
        print("Valid MTG card detected!")
        cv2.imshow("Detected Card", card)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("No valid MTG card detected.")


if __name__ == "__main__":
    main()
