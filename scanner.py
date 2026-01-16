"""
Document Scanner Module
Handles image preprocessing, document detection, and perspective correction
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List


class DocumentScanner:
    """Advanced document scanner with contour detection and perspective transform"""
    
    def __init__(self, min_area: int = 10000, epsilon_factor: float = 0.02):
        """
        Initialize scanner with configurable parameters
        
        Args:
            min_area: Minimum contour area to consider as document
            epsilon_factor: Contour approximation accuracy (lower = more accurate)
        """
        self.min_area = min_area
        self.epsilon_factor = epsilon_factor
    
    def load_image(self, image_path: str) -> np.ndarray:
        """Load image from file path"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to load image from {image_path}")
        return img
    
    def preprocess_for_contour(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for contour detection
        
        Args:
            image: Input BGR image
            
        Returns:
            Binary edge-detected image
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection using Canny
        edges = cv2.Canny(blurred, 50, 150)
        
        # Dilate edges to close gaps
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=2)
        
        return dilated
    
    def find_document_contour(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Find the largest rectangular contour (document)
        
        Args:
            image: Input BGR image
            
        Returns:
            4-point contour of document or None if not found
        """
        processed = self.preprocess_for_contour(image)
        
        # Find contours
        contours, _ = cv2.findContours(
            processed, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Sort contours by area (largest first)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        # Find first contour that approximates to 4 points
        for cnt in contours[:5]:  # Check top 5 largest contours
            area = cv2.contourArea(cnt)
            
            if area < self.min_area:
                continue
            
            # Approximate contour to polygon
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, self.epsilon_factor * peri, True)
            
            # If 4 corners found, we have a rectangle
            if len(approx) == 4:
                return approx.reshape(4, 2)
        
        return None
    
    def order_points(self, pts: np.ndarray) -> np.ndarray:
        """
        Order points in consistent order: top-left, top-right, bottom-right, bottom-left
        
        Args:
            pts: Array of 4 points
            
        Returns:
            Ordered points array
        """
        rect = np.zeros((4, 2), dtype=np.float32)
        
        # Sum: top-left has smallest sum, bottom-right has largest
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        
        # Diff: top-right has smallest diff, bottom-left has largest
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        
        return rect
    
    def four_point_transform(self, image: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """
        Apply perspective transform to get bird's eye view
        
        Args:
            image: Input image
            pts: 4 corner points of document
            
        Returns:
            Warped/transformed image
        """
        rect = self.order_points(pts)
        (tl, tr, br, bl) = rect
        
        # Compute width of new image
        widthA = np.linalg.norm(br - bl)
        widthB = np.linalg.norm(tr - tl)
        maxWidth = max(int(widthA), int(widthB))
        
        # Compute height of new image
        heightA = np.linalg.norm(tr - br)
        heightB = np.linalg.norm(tl - bl)
        maxHeight = max(int(heightA), int(heightB))
        
        # Destination points for perspective transform
        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]
        ], dtype=np.float32)
        
        # Compute perspective transform matrix and apply it
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
        
        return warped
    
    def enhance_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance image quality for better OCR results
        
        Args:
            image: Input BGR or grayscale image
            
        Returns:
            Enhanced binary image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Adaptive thresholding for varying lighting conditions
        enhanced = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )
        
        # Optional: morphological operations to clean up
        kernel = np.ones((2, 2), np.uint8)
        enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
        
        return enhanced
    
    def scan_document(self, image_path: str, enhance: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Complete document scanning pipeline
        
        Args:
            image_path: Path to input image
            enhance: Whether to apply OCR enhancement
            
        Returns:
            Tuple of (scanned_image, original_image)
        """
        # Load image
        original = self.load_image(image_path)
        
        # Find document contour
        contour = self.find_document_contour(original)
        
        if contour is None:
            # If no document found, use entire image
            print("Warning: No document contour found. Using full image.")
            scanned = original.copy()
        else:
            # Apply perspective transform
            scanned = self.four_point_transform(original, contour)
        
        # Enhance for OCR if requested
        if enhance:
            scanned = self.enhance_for_ocr(scanned)
        
        return scanned, original
    
    def save_image(self, image: np.ndarray, output_path: str) -> None:
        """Save processed image to file"""
        cv2.imwrite(output_path, image)


# Example usage
if __name__ == "__main__":
    scanner = DocumentScanner(min_area=5000)
    
    try:
        scanned, original = scanner.scan_document("input_document.jpg")
        scanner.save_image(scanned, "scanned_output.jpg")
        print("Document scanned successfully!")
    except Exception as e:
        print(f"Error: {e}")