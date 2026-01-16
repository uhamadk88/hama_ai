"""
OCR Engine Module
Multi-language text extraction using PaddleOCR with Kurdish, Arabic, and English support
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from paddleocr import PaddleOCR
import json


class MultiLanguageOCR:
    """Advanced OCR engine with multi-language support and layout preservation"""
    
    def __init__(self, languages: List[str] = ['en', 'ar', 'ku'], use_gpu: bool = False):
        """
        Initialize OCR engine
        
        Args:
            languages: List of language codes to support
            use_gpu: Whether to use GPU acceleration (False for Raspberry Pi)
        """
        self.languages = languages
        self.use_gpu = use_gpu
        
        # Initialize PaddleOCR with multi-language support
        # For Kurdish, we use Arabic model as Kurdish uses similar script
        lang_string = '+'.join(['arabic' if l == 'ku' else l for l in languages])
        
        self.ocr = PaddleOCR(
            use_angle_cls=True, 
            lang='ar'
        )
    
    def extract_text(self, image_path: str) -> List[Dict]:
        """
        Extract text from image with position and confidence
        
        Args:
            image_path: Path to input image or numpy array
            
        Returns:
            List of dictionaries containing text, bounding box, and confidence
        """
        # Handle both file path and numpy array
        if isinstance(image_path, str):
            img = cv2.imread(image_path)
        else:
            img = image_path
        
        # Run OCR
        result = self.ocr.ocr(img, cls=True)
        
        # Parse results
        extracted_data = []
        
        if result and result[0]:
            for line in result[0]:
                box = line[0]  # Bounding box coordinates
                text_info = line[1]  # (text, confidence)
                
                extracted_data.append({
                    'text': text_info[0],
                    'confidence': float(text_info[1]),
                    'bbox': {
                        'top_left': [int(box[0][0]), int(box[0][1])],
                        'top_right': [int(box[1][0]), int(box[1][1])],
                        'bottom_right': [int(box[2][0]), int(box[2][1])],
                        'bottom_left': [int(box[3][0]), int(box[3][1])]
                    },
                    'center': [
                        int((box[0][0] + box[2][0]) / 2),
                        int((box[0][1] + box[2][1]) / 2)
                    ]
                })
        
        return extracted_data
    
    def get_full_text(self, extracted_data: List[Dict], min_confidence: float = 0.5) -> str:
        """
        Combine all extracted text into single string
        
        Args:
            extracted_data: Output from extract_text()
            min_confidence: Minimum confidence threshold
            
        Returns:
            Full text string
        """
        texts = [
            item['text'] 
            for item in extracted_data 
            if item['confidence'] >= min_confidence
        ]
        return '\n'.join(texts)
    
    def preserve_layout(self, extracted_data: List[Dict]) -> str:
        """
        Preserve document layout by sorting text based on position
        
        Args:
            extracted_data: Output from extract_text()
            
        Returns:
            Layout-preserved text
        """
        if not extracted_data:
            return ""
        
        # Sort by vertical position (y-coordinate) first, then horizontal (x-coordinate)
        sorted_data = sorted(
            extracted_data,
            key=lambda x: (x['center'][1] // 20, x['center'][0])  # Group by lines
        )
        
        # Group into lines based on y-coordinate proximity
        lines = []
        current_line = []
        current_y = None
        threshold = 15  # Pixel threshold for same line
        
        for item in sorted_data:
            y = item['center'][1]
            
            if current_y is None or abs(y - current_y) <= threshold:
                current_line.append(item)
                current_y = y if current_y is None else current_y
            else:
                # Sort current line by x-coordinate
                current_line.sort(key=lambda x: x['center'][0])
                lines.append(' '.join([i['text'] for i in current_line]))
                current_line = [item]
                current_y = y
        
        # Add last line
        if current_line:
            current_line.sort(key=lambda x: x['center'][0])
            lines.append(' '.join([i['text'] for i in current_line]))
        
        return '\n'.join(lines)
    
    def extract_with_regions(self, image_path: str) -> Dict[str, any]:
        """
        Extract text and organize by regions (header, body, footer)
        
        Args:
            image_path: Path to input image
            
        Returns:
            Dictionary with organized text regions
        """
        extracted_data = self.extract_text(image_path)
        
        if not extracted_data:
            return {
                'header': '',
                'body': '',
                'footer': '',
                'full_text': '',
                'raw_data': []
            }
        
        # Get image dimensions
        if isinstance(image_path, str):
            img = cv2.imread(image_path)
        else:
            img = image_path
        height = img.shape[0]
        
        # Define regions (top 20%, middle 60%, bottom 20%)
        header_threshold = height * 0.2
        footer_threshold = height * 0.8
        
        header_items = []
        body_items = []
        footer_items = []
        
        for item in extracted_data:
            y = item['center'][1]
            
            if y < header_threshold:
                header_items.append(item)
            elif y > footer_threshold:
                footer_items.append(item)
            else:
                body_items.append(item)
        
        return {
            'header': self.preserve_layout(header_items),
            'body': self.preserve_layout(body_items),
            'footer': self.preserve_layout(footer_items),
            'full_text': self.preserve_layout(extracted_data),
            'raw_data': extracted_data
        }
    
    def visualize_results(self, image_path: str, extracted_data: List[Dict], 
                         output_path: str) -> None:
        """
        Draw bounding boxes on image for visualization
        
        Args:
            image_path: Path to input image
            extracted_data: Output from extract_text()
            output_path: Path to save visualization
        """
        if isinstance(image_path, str):
            img = cv2.imread(image_path)
        else:
            img = image_path.copy()
        
        for item in extracted_data:
            bbox = item['bbox']
            points = np.array([
                bbox['top_left'],
                bbox['top_right'],
                bbox['bottom_right'],
                bbox['bottom_left']
            ], dtype=np.int32)
            
            # Draw bounding box
            cv2.polylines(img, [points], True, (0, 255, 0), 2)
            
            # Add confidence score
            conf_text = f"{item['confidence']:.2f}"
            cv2.putText(
                img, conf_text,
                tuple(bbox['top_left']),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 0, 0), 1
            )
        
        cv2.imwrite(output_path, img)


# Example usage
if __name__ == "__main__":
    ocr = MultiLanguageOCR(languages=['en', 'ar', 'ku'], use_gpu=False)
    
    try:
        # Extract text
        results = ocr.extract_with_regions("scanned_output.jpg")
        
        print("=== Full Text ===")
        print(results['full_text'])
        
        print("\n=== Header ===")
        print(results['header'])
        
        print("\n=== Body ===")
        print(results['body'])
        
        # Visualize
        ocr.visualize_results(
            "scanned_output.jpg",
            results['raw_data'],
            "ocr_visualization.jpg"
        )
        
        print("\nOCR completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")