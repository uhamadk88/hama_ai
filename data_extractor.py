"""
Data Extractor Module
Intelligent parsing of extracted text using Regex and NLP techniques
"""

import re
from typing import Dict, List, Optional, Any
from datetime import datetime
import json


class DataExtractor:
    """Extract structured data from OCR text using pattern matching and NLP"""
    
    def __init__(self):
        """Initialize extractor with common patterns"""
        
        # Date patterns (multiple formats)
        self.date_patterns = [
            r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b',  # DD/MM/YYYY or DD-MM-YYYY
            r'\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b',    # YYYY/MM/DD
            r'\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b',
        ]
        
        # Amount/Price patterns
        self.amount_patterns = [
            r'(?:USD|IQD|EUR|GBP|[$€£])\s*([0-9,]+\.?\d*)',  # With currency symbol
            r'([0-9,]+\.?\d*)\s*(?:USD|IQD|EUR|GBP|Dinar)',  # Amount with currency after
            r'\btotal[:\s]+([0-9,]+\.?\d*)',  # Total: amount
            r'\bamount[:\s]+([0-9,]+\.?\d*)',  # Amount: value
        ]
        
        # ID/Number patterns
        self.id_patterns = [
            r'(?:ID|id)[:\s#]*([A-Z0-9]+)',
            r'(?:Number|No\.?|#)[:\s]*([A-Z0-9-]+)',
            r'(?:Invoice|Receipt)[:\s#]*([A-Z0-9-]+)',
        ]
        
        # Email pattern
        self.email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        
        # Phone patterns (multiple formats)
        self.phone_patterns = [
            r'\b(\+?\d{1,4}[\s-]?\(?\d{1,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4})\b',
            r'\b(07[0-9]{9})\b',  # Iraqi mobile format
        ]
        
        # Name patterns (after keywords)
        self.name_keywords = [
            r'name[:\s]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',
            r'(?:Mr\.|Mrs\.|Ms\.|Dr\.)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
        ]
    
    def extract_dates(self, text: str) -> List[str]:
        """Extract all dates from text"""
        dates = []
        for pattern in self.date_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            dates.extend(matches)
        return list(set(dates))  # Remove duplicates
    
    def extract_amounts(self, text: str) -> List[Dict[str, Any]]:
        """Extract monetary amounts with currency if available"""
        amounts = []
        
        for pattern in self.amount_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                # Try to determine currency from context
                context = text[max(0, match.start()-20):match.end()+20]
                currency = None
                
                for curr in ['USD', 'IQD', 'EUR', 'GBP', 'Dinar', '$', '€', '£']:
                    if curr in context:
                        currency = curr
                        break
                
                amount_str = match.group(1).replace(',', '')
                try:
                    amounts.append({
                        'value': float(amount_str),
                        'currency': currency or 'Unknown',
                        'raw': match.group(0)
                    })
                except ValueError:
                    continue
        
        return amounts
    
    def extract_ids(self, text: str) -> List[Dict[str, str]]:
        """Extract ID numbers with their types"""
        ids = []
        
        for pattern in self.id_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                # Get context to determine ID type
                context = text[max(0, match.start()-15):match.start()]
                id_type = 'Unknown'
                
                if 'invoice' in context.lower():
                    id_type = 'Invoice'
                elif 'receipt' in context.lower():
                    id_type = 'Receipt'
                elif 'id' in context.lower():
                    id_type = 'ID'
                elif 'number' in context.lower() or 'no' in context.lower():
                    id_type = 'Number'
                
                ids.append({
                    'type': id_type,
                    'value': match.group(1),
                    'raw': match.group(0)
                })
        
        return ids
    
    def extract_emails(self, text: str) -> List[str]:
        """Extract email addresses"""
        return re.findall(self.email_pattern, text)
    
    def extract_phones(self, text: str) -> List[str]:
        """Extract phone numbers"""
        phones = []
        for pattern in self.phone_patterns:
            matches = re.findall(pattern, text)
            phones.extend(matches)
        return list(set(phones))
    
    def extract_names(self, text: str) -> List[str]:
        """Extract person names based on patterns"""
        names = []
        for pattern in self.name_keywords:
            matches = re.findall(pattern, text)
            names.extend(matches)
        return list(set(names))
    
    def extract_keywords(self, text: str, keywords: List[str]) -> Dict[str, List[str]]:
        """
        Extract custom keywords and their surrounding context
        
        Args:
            text: Input text
            keywords: List of keywords to search for
            
        Returns:
            Dictionary mapping keywords to found contexts
        """
        results = {}
        
        for keyword in keywords:
            pattern = rf'\b{re.escape(keyword)}\b.{{0,50}}'
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                results[keyword] = matches
        
        return results
    
    def extract_all(self, text: str, custom_keywords: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Extract all available structured data
        
        Args:
            text: Input text from OCR
            custom_keywords: Optional list of custom keywords to search
            
        Returns:
            Dictionary with all extracted data
        """
        extracted = {
            'dates': self.extract_dates(text),
            'amounts': self.extract_amounts(text),
            'ids': self.extract_ids(text),
            'emails': self.extract_emails(text),
            'phones': self.extract_phones(text),
            'names': self.extract_names(text),
            'custom_keywords': {}
        }
        
        if custom_keywords:
            extracted['custom_keywords'] = self.extract_keywords(text, custom_keywords)
        
        # Add summary statistics
        extracted['summary'] = {
            'has_dates': len(extracted['dates']) > 0,
            'has_amounts': len(extracted['amounts']) > 0,
            'has_ids': len(extracted['ids']) > 0,
            'has_contact_info': len(extracted['emails']) > 0 or len(extracted['phones']) > 0,
            'total_entities': sum([
                len(extracted['dates']),
                len(extracted['amounts']),
                len(extracted['ids']),
                len(extracted['emails']),
                len(extracted['phones']),
                len(extracted['names'])
            ])
        }
        
        return extracted
    
    def to_json(self, extracted_data: Dict[str, Any], indent: int = 2) -> str:
        """Convert extracted data to JSON string"""
        return json.dumps(extracted_data, indent=indent, ensure_ascii=False)
    
    def classify_document(self, extracted_data: Dict[str, Any], text: str) -> str:
        """
        Attempt to classify document type based on extracted data
        
        Args:
            extracted_data: Output from extract_all()
            text: Original text
            
        Returns:
            Document type classification
        """
        text_lower = text.lower()
        
        # Check for invoice indicators
        if any(word in text_lower for word in ['invoice', 'bill', 'total', 'subtotal']):
            return 'Invoice'
        
        # Check for receipt indicators
        elif any(word in text_lower for word in ['receipt', 'paid', 'transaction']):
            return 'Receipt'
        
        # Check for ID card indicators
        elif any(word in text_lower for word in ['identification', 'id card', 'nationality']):
            return 'ID Card'
        
        # Check for contract indicators
        elif any(word in text_lower for word in ['contract', 'agreement', 'terms']):
            return 'Contract'
        
        # Check for letter indicators
        elif extracted_data['dates'] and extracted_data['names']:
            return 'Letter'
        
        else:
            return 'General Document'


# Example usage
if __name__ == "__main__":
    extractor = DataExtractor()
    
    # Sample text
    sample_text = """
    INVOICE #INV-2024-001
    Date: 15/01/2024
    
    Bill To: Ahmed Mohammed
    Email: ahmed@example.com
    Phone: 07501234567
    
    Item Description: Consulting Services
    Amount: $1,500.00 USD
    Tax: $150.00
    Total: $1,650.00
    
    Payment Due: 30/01/2024
    """
    
    # Extract all data
    results = extractor.extract_all(sample_text, custom_keywords=['Consulting', 'Payment'])
    
    print("=== Extracted Data ===")
    print(extractor.to_json(results))
    
    print("\n=== Document Classification ===")
    print(f"Type: {extractor.classify_document(results, sample_text)}")