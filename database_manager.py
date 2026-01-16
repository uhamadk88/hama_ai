"""
Database Manager Module
Handles storage of processed documents and extracted data
"""

import sqlite3
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
import os


class DatabaseManager:
    """Manage document storage in SQLite database"""
    
    def __init__(self, db_path: str = "documents.db"):
        """
        Initialize database connection
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.conn = None
        self.cursor = None
        self._connect()
        self._create_tables()
    
    def _connect(self):
        """Establish database connection"""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row  # Enable column access by name
        self.cursor = self.conn.cursor()
    
    def _create_tables(self):
        """Create necessary database tables"""
        
        # Documents table
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_filename VARCHAR(255) NOT NULL,
                original_image_path VARCHAR(500),
                scanned_image_path VARCHAR(500),
                upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                processing_date TIMESTAMP,
                document_type VARCHAR(100),
                status VARCHAR(50) DEFAULT 'pending',
                ocr_confidence FLOAT,
                notes TEXT
            )
        """)
        
        # Extracted text table
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS extracted_text (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                full_text TEXT,
                header_text TEXT,
                body_text TEXT,
                footer_text TEXT,
                language VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            )
        """)
        
        # Extracted entities table
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS extracted_entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                entity_type VARCHAR(50) NOT NULL,
                entity_value TEXT NOT NULL,
                entity_metadata TEXT,
                confidence FLOAT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            )
        """)
        
        # Processing log table
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS processing_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                step VARCHAR(100) NOT NULL,
                status VARCHAR(50) NOT NULL,
                message TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            )
        """)
        
        self.conn.commit()
    
    def insert_document(self, original_filename: str, original_path: str, 
                       scanned_path: Optional[str] = None) -> int:
        """
        Insert new document record
        
        Args:
            original_filename: Original file name
            original_path: Path to original image
            scanned_path: Path to scanned/processed image
            
        Returns:
            Document ID
        """
        self.cursor.execute("""
            INSERT INTO documents (
                original_filename, original_image_path, scanned_image_path, status
            ) VALUES (?, ?, ?, 'processing')
        """, (original_filename, original_path, scanned_path))
        
        self.conn.commit()
        return self.cursor.lastrowid
    
    def insert_extracted_text(self, document_id: int, text_data: Dict[str, str],
                            language: str = 'multi') -> int:
        """
        Insert extracted text data
        
        Args:
            document_id: Reference to document
            text_data: Dictionary with full_text, header, body, footer
            language: Language of text
            
        Returns:
            Text record ID
        """
        self.cursor.execute("""
            INSERT INTO extracted_text (
                document_id, full_text, header_text, body_text, footer_text, language
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, (
            document_id,
            text_data.get('full_text', ''),
            text_data.get('header', ''),
            text_data.get('body', ''),
            text_data.get('footer', ''),
            language
        ))
        
        self.conn.commit()
        return self.cursor.lastrowid
    
    def insert_entities(self, document_id: int, entities: Dict[str, Any]) -> None:
        """
        Insert extracted entities (dates, amounts, IDs, etc.)
        
        Args:
            document_id: Reference to document
            entities: Dictionary of extracted entities
        """
        # Insert dates
        for date in entities.get('dates', []):
            self.cursor.execute("""
                INSERT INTO extracted_entities (
                    document_id, entity_type, entity_value
                ) VALUES (?, 'date', ?)
            """, (document_id, date))
        
        # Insert amounts
        for amount in entities.get('amounts', []):
            self.cursor.execute("""
                INSERT INTO extracted_entities (
                    document_id, entity_type, entity_value, entity_metadata
                ) VALUES (?, 'amount', ?, ?)
            """, (document_id, str(amount['value']), json.dumps(amount)))
        
        # Insert IDs
        for id_data in entities.get('ids', []):
            self.cursor.execute("""
                INSERT INTO extracted_entities (
                    document_id, entity_type, entity_value, entity_metadata
                ) VALUES (?, 'id', ?, ?)
            """, (document_id, id_data['value'], json.dumps(id_data)))
        
        # Insert emails
        for email in entities.get('emails', []):
            self.cursor.execute("""
                INSERT INTO extracted_entities (
                    document_id, entity_type, entity_value
                ) VALUES (?, 'email', ?)
            """, (document_id, email))
        
        # Insert phones
        for phone in entities.get('phones', []):
            self.cursor.execute("""
                INSERT INTO extracted_entities (
                    document_id, entity_type, entity_value
                ) VALUES (?, 'phone', ?)
            """, (document_id, phone))
        
        # Insert names
        for name in entities.get('names', []):
            self.cursor.execute("""
                INSERT INTO extracted_entities (
                    document_id, entity_type, entity_value
                ) VALUES (?, 'name', ?)
            """, (document_id, name))
        
        self.conn.commit()
    
    def update_document_status(self, document_id: int, status: str, 
                              document_type: Optional[str] = None,
                              ocr_confidence: Optional[float] = None) -> None:
        """
        Update document processing status
        
        Args:
            document_id: Document ID
            status: New status (processing, completed, failed)
            document_type: Classified document type
            ocr_confidence: Average OCR confidence
        """
        query = "UPDATE documents SET status = ?, processing_date = ?"
        params = [status, datetime.now()]
        
        if document_type:
            query += ", document_type = ?"
            params.append(document_type)
        
        if ocr_confidence is not None:
            query += ", ocr_confidence = ?"
            params.append(ocr_confidence)
        
        query += " WHERE id = ?"
        params.append(document_id)
        
        self.cursor.execute(query, params)
        self.conn.commit()
    
    def log_processing_step(self, document_id: int, step: str, 
                           status: str, message: Optional[str] = None) -> None:
        """
        Log processing step for debugging and tracking
        
        Args:
            document_id: Document ID
            step: Processing step name
            status: Step status (started, completed, failed)
            message: Optional message
        """
        self.cursor.execute("""
            INSERT INTO processing_log (
                document_id, step, status, message
            ) VALUES (?, ?, ?, ?)
        """, (document_id, step, status, message))
        
        self.conn.commit()
    
    def get_document(self, document_id: int) -> Optional[Dict]:
        """
        Retrieve document by ID
        
        Args:
            document_id: Document ID
            
        Returns:
            Document data as dictionary
        """
        self.cursor.execute("""
            SELECT * FROM documents WHERE id = ?
        """, (document_id,))
        
        row = self.cursor.fetchone()
        return dict(row) if row else None
    
    def get_document_with_data(self, document_id: int) -> Optional[Dict]:
        """
        Retrieve document with all extracted data
        
        Args:
            document_id: Document ID
            
        Returns:
            Complete document data including text and entities
        """
        doc = self.get_document(document_id)
        if not doc:
            return None
        
        # Get extracted text
        self.cursor.execute("""
            SELECT * FROM extracted_text WHERE document_id = ?
        """, (document_id,))
        text_row = self.cursor.fetchone()
        doc['extracted_text'] = dict(text_row) if text_row else None
        
        # Get entities
        self.cursor.execute("""
            SELECT entity_type, entity_value, entity_metadata, confidence
            FROM extracted_entities WHERE document_id = ?
        """, (document_id,))
        
        entities = {}
        for row in self.cursor.fetchall():
            entity_type = row['entity_type']
            if entity_type not in entities:
                entities[entity_type] = []
            
            entity_data = {
                'value': row['entity_value'],
                'confidence': row['confidence']
            }
            
            if row['entity_metadata']:
                entity_data['metadata'] = json.loads(row['entity_metadata'])
            
            entities[entity_type].append(entity_data)
        
        doc['entities'] = entities
        
        return doc
    
    def search_documents(self, query: str, limit: int = 50) -> List[Dict]:
        """
        Search documents by text content
        
        Args:
            query: Search query
            limit: Maximum results
            
        Returns:
            List of matching documents
        """
        self.cursor.execute("""
            SELECT d.*, et.full_text
            FROM documents d
            LEFT JOIN extracted_text et ON d.id = et.document_id
            WHERE et.full_text LIKE ?
            ORDER BY d.upload_date DESC
            LIMIT ?
        """, (f'%{query}%', limit))
        
        return [dict(row) for row in self.cursor.fetchall()]
    
    def get_recent_documents(self, limit: int = 20) -> List[Dict]:
        """Get most recent documents"""
        self.cursor.execute("""
            SELECT * FROM documents
            ORDER BY upload_date DESC
            LIMIT ?
        """, (limit,))
        
        return [dict(row) for row in self.cursor.fetchall()]
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()


# Example usage
if __name__ == "__main__":
    with DatabaseManager("test_documents.db") as db:
        # Insert a document
        doc_id = db.insert_document(
            "invoice_001.jpg",
            "/uploads/invoice_001.jpg",
            "/processed/invoice_001_scanned.jpg"
        )
        print(f"Created document ID: {doc_id}")
        
        # Insert text
        text_data = {
            'full_text': 'Sample invoice text...',
            'header': 'Invoice #001',
            'body': 'Items and amounts...',
            'footer': 'Thank you'
        }
        db.insert_extracted_text(doc_id, text_data)
        
        # Insert entities
        entities = {
            'dates': ['15/01/2024'],
            'amounts': [{'value': 1500.0, 'currency': 'USD'}],
            'emails': ['test@example.com']
        }
        db.insert_entities(doc_id, entities)
        
        # Update status
        db.update_document_status(doc_id, 'completed', 'Invoice', 0.95)
        
        # Retrieve
        result = db.get_document_with_data(doc_id)
        print(json.dumps(result, indent=2, default=str))