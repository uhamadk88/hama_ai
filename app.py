"""
FastAPI Application
REST API for document processing with Laravel integration
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import uuid
import cv2
import numpy as np
from datetime import datetime
import json

# Import our modules
from scanner import DocumentScanner
from ocr_engine import MultiLanguageOCR
from data_extractor import DataExtractor
from database_manager import DatabaseManager


# Initialize FastAPI
app = FastAPI(
    title="Smart Document Scanner API",
    description="AI-powered document scanning and OCR service",
    version="1.0.0"
)

# CORS middleware for Laravel integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure with your Laravel domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
UPLOAD_DIR = "uploads"
PROCESSED_DIR = "processed"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# Initialize components
scanner = DocumentScanner(min_area=5000)
ocr = MultiLanguageOCR(languages=['en', 'ar', 'ku'], use_gpu=False)
extractor = DataExtractor()

# Request/Response models
class ProcessingResponse(BaseModel):
    success: bool
    document_id: int
    message: str
    data: Optional[Dict[str, Any]] = None

class DocumentStatusResponse(BaseModel):
    document_id: int
    status: str
    processing_date: Optional[str]
    document_type: Optional[str]
    data: Optional[Dict[str, Any]] = None

class SearchRequest(BaseModel):
    query: str
    limit: int = 50


def save_upload_file(upload_file: UploadFile) -> str:
    """Save uploaded file and return path"""
    file_ext = os.path.splitext(upload_file.filename)[1]
    unique_filename = f"{uuid.uuid4()}{file_ext}"
    file_path = os.path.join(UPLOAD_DIR, unique_filename)
    
    with open(file_path, "wb") as f:
        f.write(upload_file.file.read())
    
    return file_path


def process_document_task(file_path: str, original_filename: str, 
                         document_id: int, custom_keywords: Optional[List[str]] = None):
    """Background task to process document"""
    
    with DatabaseManager() as db:
        try:
            # Log start
            db.log_processing_step(document_id, "scanning", "started")
            
            # Step 1: Scan document
            scanned_img, original_img = scanner.scan_document(file_path, enhance=True)
            
            # Save scanned image
            scanned_path = os.path.join(PROCESSED_DIR, f"scanned_{document_id}.jpg")
            scanner.save_image(scanned_img, scanned_path)
            
            db.log_processing_step(document_id, "scanning", "completed")
            
            # Step 2: OCR
            db.log_processing_step(document_id, "ocr", "started")
            ocr_results = ocr.extract_with_regions(scanned_img)
            
            # Calculate average confidence
            confidences = [item['confidence'] for item in ocr_results['raw_data']]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
            
            db.log_processing_step(document_id, "ocr", "completed", 
                                 f"Confidence: {avg_confidence:.2f}")
            
            # Step 3: Extract structured data
            db.log_processing_step(document_id, "extraction", "started")
            extracted_entities = extractor.extract_all(
                ocr_results['full_text'],
                custom_keywords=custom_keywords
            )
            
            # Classify document
            doc_type = extractor.classify_document(extracted_entities, ocr_results['full_text'])
            
            db.log_processing_step(document_id, "extraction", "completed")
            
            # Step 4: Save to database
            db.log_processing_step(document_id, "database", "started")
            
            # Update document paths
            db.cursor.execute("""
                UPDATE documents 
                SET scanned_image_path = ? 
                WHERE id = ?
            """, (scanned_path, document_id))
            
            # Insert text data
            db.insert_extracted_text(document_id, ocr_results)
            
            # Insert entities
            db.insert_entities(document_id, extracted_entities)
            
            # Update status
            db.update_document_status(
                document_id, 
                'completed', 
                doc_type, 
                avg_confidence
            )
            
            db.log_processing_step(document_id, "database", "completed")
            db.log_processing_step(document_id, "complete", "completed", 
                                 "Document processed successfully")
            
        except Exception as e:
            db.update_document_status(document_id, 'failed')
            db.log_processing_step(document_id, "error", "failed", str(e))
            raise


@app.get("/")
async def root():
    """API health check"""
    return {
        "status": "online",
        "service": "Smart Document Scanner API",
        "version": "1.0.0"
    }


@app.post("/api/scan", response_model=ProcessingResponse)
async def scan_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    custom_keywords: Optional[str] = None
):
    """
    Main endpoint to scan and process document
    
    Args:
        file: Uploaded image file
        custom_keywords: Comma-separated list of custom keywords to extract
        
    Returns:
        Processing response with document ID
    """
    
    # Validate file type
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(allowed_extensions)}"
        )
    
    try:
        # Save uploaded file
        file_path = save_upload_file(file)
        
        # Parse custom keywords
        keywords_list = None
        if custom_keywords:
            keywords_list = [k.strip() for k in custom_keywords.split(',')]
        
        # Create database entry
        with DatabaseManager() as db:
            document_id = db.insert_document(
                original_filename=file.filename,
                original_path=file_path
            )
        
        # Schedule background processing
        background_tasks.add_task(
            process_document_task,
            file_path,
            file.filename,
            document_id,
            keywords_list
        )
        
        return ProcessingResponse(
            success=True,
            document_id=document_id,
            message="Document uploaded successfully. Processing started.",
            data={
                "filename": file.filename,
                "status": "processing"
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/document/{document_id}", response_model=DocumentStatusResponse)
async def get_document_status(document_id: int):
    """
    Get document processing status and results
    
    Args:
        document_id: Document ID
        
    Returns:
        Document status and extracted data
    """
    
    with DatabaseManager() as db:
        document = db.get_document_with_data(document_id)
        
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        return DocumentStatusResponse(
            document_id=document_id,
            status=document['status'],
            processing_date=document.get('processing_date'),
            document_type=document.get('document_type'),
            data={
                'filename': document['original_filename'],
                'upload_date': document['upload_date'],
                'ocr_confidence': document.get('ocr_confidence'),
                'extracted_text': document.get('extracted_text'),
                'entities': document.get('entities', {}),
                'original_path': document['original_image_path'],
                'scanned_path': document.get('scanned_image_path')
            }
        )


@app.post("/api/process-sync")
async def process_document_sync(file: UploadFile = File(...)):
    """
    Synchronous processing endpoint (returns results immediately)
    Use for small documents or when immediate response is needed
    """
    
    # Validate file
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(allowed_extensions)}"
        )
    
    try:
        # Save file
        file_path = save_upload_file(file)
        
        # Process immediately
        scanned_img, _ = scanner.scan_document(file_path, enhance=True)
        ocr_results = ocr.extract_with_regions(scanned_img)
        extracted_entities = extractor.extract_all(ocr_results['full_text'])
        doc_type = extractor.classify_document(extracted_entities, ocr_results['full_text'])
        
        # Calculate confidence
        confidences = [item['confidence'] for item in ocr_results['raw_data']]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return JSONResponse({
            "success": True,
            "message": "Document processed successfully",
            "data": {
                "filename": file.filename,
                "document_type": doc_type,
                "ocr_confidence": avg_confidence,
                "full_text": ocr_results['full_text'],
                "header": ocr_results['header'],
                "body": ocr_results['body'],
                "footer": ocr_results['footer'],
                "entities": extracted_entities
            }
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/search")
async def search_documents(search: SearchRequest):
    """
    Search documents by text content
    
    Args:
        search: Search parameters
        
    Returns:
        List of matching documents
    """
    
    with DatabaseManager() as db:
        results = db.search_documents(search.query, search.limit)
        
        return JSONResponse({
            "success": True,
            "count": len(results),
            "results": results
        })


@app.get("/api/documents/recent")
async def get_recent_documents(limit: int = 20):
    """Get most recent documents"""
    
    with DatabaseManager() as db:
        documents = db.get_recent_documents(limit)
        
        return JSONResponse({
            "success": True,
            "count": len(documents),
            "documents": documents
        })


@app.get("/api/document/{document_id}/logs")
async def get_processing_logs(document_id: int):
    """Get processing logs for a document"""
    
    with DatabaseManager() as db:
        db.cursor.execute("""
            SELECT step, status, message, timestamp
            FROM processing_log
            WHERE document_id = ?
            ORDER BY timestamp ASC
        """, (document_id,))
        
        logs = [dict(row) for row in db.cursor.fetchall()]
        
        return JSONResponse({
            "success": True,
            "document_id": document_id,
            "logs": logs
        })


# Health check for monitoring
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )