"""
OCR reader module for MTG Vision.
Extracts card name from the top portion of MTG cards using Tesseract OCR.
"""

import cv2
import numpy as np

try:
    import pytesseract
except ImportError:
    print("Error: pytesseract not installed. Run: pip install pytesseract")
    print("Also ensure Tesseract OCR engine is installed on your system.")
    raise


class OCRReader:
    """Extracts text from MTG card images using OCR."""
    
    def __init__(self, name_region_height: float = 0.12, debug: bool = False):
        """
        Initialize the OCR reader.
        
        Args:
            name_region_height: Fraction of card height for name region (default 12%)
            debug: If True, show debug windows for OCR regions
        """
        self.name_region_height = name_region_height
        self.debug = debug
        
    def extract_name_region(self, card_image: np.ndarray) -> np.ndarray:
        """
        Extract the name region from the top of the card.
        
        MTG card names are typically in the top-left portion of the card,
        below the top border and above the card art. The title bar is roughly
        the top 10-12% of the card.
        
        Args:
            card_image: Perspective-corrected card image
            
        Returns:
            Cropped image of the name region
        """
        height, width = card_image.shape[:2]
        
        # Name bar starts after thin top border (~2%) and extends ~10% of card height
        top = int(height * 0.02)  # Skip top border
        bottom = int(height * self.name_region_height)
        
        # Name typically spans left 75% of card (right side has mana cost)
        left = int(width * 0.04)
        right = int(width * 0.75)
        
        name_region = card_image[top:bottom, left:right]
        
        if self.debug:
            cv2.imshow("Name Region (Debug)", name_region)
        
        return name_region
    
    def preprocess_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR accuracy.
        
        Args:
            image: BGR image of the name region
            
        Returns:
            Preprocessed grayscale image
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Scale up for better OCR (3x works better for Beleren font than 4x)
        # Over-scaling can merge thin letter features like 'li' → 'u'
        scale_factor = 3
        scaled = cv2.resize(gray, None, fx=scale_factor, fy=scale_factor, 
                           interpolation=cv2.INTER_CUBIC)
        
        # Apply sharpening to enhance letter edges
        # This helps distinguish similar characters like l/t
        sharpen_kernel = np.array([[-1, -1, -1],
                                   [-1,  9, -1],
                                   [-1, -1, -1]])
        sharpened = cv2.filter2D(scaled, -1, sharpen_kernel)
        
        # Light Gaussian blur to reduce noise after sharpening
        blurred = cv2.GaussianBlur(sharpened, (3, 3), 0)
        
        # Use Otsu's thresholding for automatic threshold selection
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Invert if background is dark (text should be black on white for Tesseract)
        if np.mean(thresh) < 127:
            thresh = cv2.bitwise_not(thresh)
        
        return thresh
    
    def extract_card_name(self, card_image: np.ndarray) -> str:
        """
        Extract the card name from an MTG card image.
        
        Args:
            card_image: Perspective-corrected card image
            
        Returns:
            Extracted card name (may contain OCR errors)
        """
        # Extract name region
        name_region = self.extract_name_region(card_image)
        
        # Preprocess for OCR
        processed = self.preprocess_for_ocr(name_region)
        
        if self.debug:
            cv2.imshow("Preprocessed for OCR (Debug)", processed)
            cv2.waitKey(0)
        
        # Use PSM 13 (raw line) - best for MTG card names
        primary_config = r'--oem 3 --psm 13'
        fallback_config = r'--oem 3 --psm 7'
        
        text = pytesseract.image_to_string(processed, config=primary_config)
        result = self.clean_text(text)
        
        if self.debug:
            print(f"[DEBUG] PSM 13: raw='{text.strip()}' cleaned='{result}'")
        
        # Fallback to PSM 7 only if PSM 13 returned empty
        if not result:
            text = pytesseract.image_to_string(processed, config=fallback_config)
            result = self.clean_text(text)
            
            if self.debug:
                print(f"[DEBUG] PSM 7 fallback: raw='{text.strip()}' cleaned='{result}'")
        
        return result
    
    def clean_text(self, text: str) -> str:
        """
        Clean up OCR output.
        
        Args:
            text: Raw OCR text
            
        Returns:
            Cleaned text
        """
        # Remove leading/trailing whitespace
        text = text.strip()
        
        # Remove common OCR artifacts
        text = text.replace('\n', ' ')
        text = text.replace('|', 'l')  # Common OCR error
        
        # Remove non-alphanumeric characters except spaces, hyphens, and apostrophes
        cleaned = ''.join(c for c in text if c.isalnum() or c in " -',")
        
        # Collapse multiple spaces
        while '  ' in cleaned:
            cleaned = cleaned.replace('  ', ' ')
        
        return cleaned.strip()


def main():
    """Test OCR on a card image."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python ocr_reader.py <card_image_path>")
        return
    
    image = cv2.imread(sys.argv[1])
    if image is None:
        print(f"Error: Could not load image {sys.argv[1]}")
        return
    
    reader = OCRReader()
    name = reader.extract_card_name(image)
    
    print(f"Detected card name: {name}")


if __name__ == "__main__":
    main()
