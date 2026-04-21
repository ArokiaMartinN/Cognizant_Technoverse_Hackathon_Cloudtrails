"""
AI Regulatory Compliance Assistant — Main Application.
FastAPI entry point with two core endpoints:
  1. /upload-compliance — Ingest and embed compliance documents
  2. /check-submission — Validate a submission against compliance rules
"""

import os
import logging
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from utils.config import settings
from services.pdf_parser import PDFParserService
from services.vector_db import VectorDBService
from services.embedding import EmbeddingService
from agent.agent import ComplianceAgent
from models.schemas import UploadResponse, ComplianceReport

# ──────────────────────────────────────────────
# Logging Configuration
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)-25s │ %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# FastAPI Application
# ──────────────────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Agentic AI system for validating regulatory documents "
        "against compliance rules using RAG + LLM-powered analysis."
    ),
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS — Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# Static Files & Frontend
# ──────────────────────────────────────────────
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# ──────────────────────────────────────────────
# Service Initialization
# ──────────────────────────────────────────────
pdf_parser = PDFParserService()
vector_db = VectorDBService()
agent = ComplianceAgent()


# ──────────────────────────────────────────────
# Endpoint 1: Upload Compliance Documents
# ──────────────────────────────────────────────
@app.post(
    "/upload-compliance",
    response_model=UploadResponse,
    summary="Upload a compliance/regulatory document",
    description="Extracts text from PDF, splits into intelligent chunks, "
                "generates embeddings, and stores in the vector database."
)
async def upload_compliance(file: UploadFile = File(...), region: str = Form("Global (ICH)")):
    """
    Ingest a compliance document into the knowledge base.

    Workflow:
    1. Validate file type (PDF only)
    2. Extract text from PDF
    3. Detect sections using heading-based splitting
    4. Generate embeddings for each chunk
    5. Store in ChromaDB for later retrieval
    """
    # Validate file type
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported. Please upload a .pdf file."
        )

    try:
        logger.info(f"📥 Uploading compliance document: {file.filename}")

        # Read file content
        content = await file.read()

        # Validate file size
        size_mb = len(content) / (1024 * 1024)
        if size_mb > settings.MAX_UPLOAD_SIZE_MB:
            raise HTTPException(
                status_code=413,
                detail=f"File too large ({size_mb:.1f}MB). Max: {settings.MAX_UPLOAD_SIZE_MB}MB"
            )

        # Extract text
        text = pdf_parser.extract_text(content)
        if not text.strip():
            raise HTTPException(
                status_code=422,
                detail="Could not extract text from PDF. The file may be scanned/image-based."
            )

        # Detect sections and chunk
        sections = pdf_parser.detect_sections(text)
        chunks = pdf_parser.chunk_text(text)

        logger.info(f"📄 Extracted {len(sections)} sections, {len(chunks)} chunks")

        # Store in vector database
        metadatas = [
            {"source": file.filename, "chunk_index": i, "region": region}
            for i in range(len(chunks))
        ]
        stored_count = vector_db.add_documents(
            chunks=chunks,
            source_filename=file.filename,
            metadatas=metadatas
        )

        # Save uploaded file (optional, for audit trail)
        os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
        upload_path = os.path.join(settings.UPLOAD_DIR, file.filename)
        with open(upload_path, "wb") as f:
            f.write(content)

        section_titles = [s.title for s in sections]

        logger.info(
            f"✅ Successfully embedded {stored_count} chunks from {file.filename}"
        )

        return UploadResponse(
            status="success",
            message=f"Successfully processed and embedded {stored_count} chunks "
                    f"from '{file.filename}'",
            filename=file.filename,
            total_chunks=stored_count,
            sections_detected=section_titles
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Upload failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Upload processing failed: {str(e)}")


# ──────────────────────────────────────────────
# Endpoint 2: Check Submission Document
# ──────────────────────────────────────────────
@app.post(
    "/check-submission",
    summary="Validate a submission document against compliance rules",
    description="Uploads a submission PDF, splits it into sections, "
                "retrieves relevant compliance rules, and runs an agentic "
                "AI analysis to identify issues and generate a compliance report."
)
async def check_submission(file: UploadFile = File(...), target_region: str = Form("Global (ICH)")):
    """
    Run a full agentic compliance check on a submission document.

    Workflow:
    1. Validate and extract text from PDF
    2. Detect document sections
    3. For each section, the AI agent:
       a. Decides if the section needs analysis
       b. Retrieves relevant rules from the knowledge base
       c. Analyzes compliance using LLM
       d. Reflects on ambiguous results and retries if needed
    4. Aggregates all section results into a unified report
    5. Generates an executive summary
    """
    # Validate file type
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported. Please upload a .pdf file."
        )

    try:
        logger.info(f"🔍 Starting compliance check for: {file.filename}")

        # Check if knowledge base has rules
        stats = vector_db.get_collection_stats()
        if stats["total_documents"] == 0:
            raise HTTPException(
                status_code=422,
                detail="No compliance rules found in the knowledge base. "
                       "Please upload compliance documents first using /upload-compliance."
            )

        # Read file content
        content = await file.read()

        # Extract text
        text = pdf_parser.extract_text(content)
        if not text.strip():
            raise HTTPException(
                status_code=422,
                detail="Could not extract text from PDF. The file may be scanned/image-based."
            )

        # Detect sections
        sections = pdf_parser.detect_sections(text)
        logger.info(f"📄 Detected {len(sections)} sections in submission")

        # Run the agentic compliance check
        report = await agent.run_compliance_check(
            sections=sections,
            filename=file.filename,
            target_region=target_region
        )

        logger.info(
            f"✅ Compliance check complete for {file.filename}. "
            f"Score: {report['compliance_score']}/100"
        )

        return JSONResponse(content=report)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Compliance check failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Compliance check failed: {str(e)}"
        )


# ──────────────────────────────────────────────
# Frontend Route
# ──────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the HTML frontend."""
    return FileResponse(os.path.join(static_dir, "index.html"))


# ──────────────────────────────────────────────
# Utility Endpoints
# ──────────────────────────────────────────────
@app.get("/health", summary="Health check")
async def health_check():
    """Check if the service is running and dependencies are available."""
    stats = vector_db.get_collection_stats()
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "llm_provider": settings.LLM_PROVIDER,
        "vector_db": stats,
        "timestamp": datetime.utcnow().isoformat()
    }


@app.get("/knowledge-base/stats", summary="Knowledge base statistics")
async def knowledge_base_stats():
    """Get statistics about the compliance knowledge base."""
    return vector_db.get_collection_stats()


@app.delete("/knowledge-base/clear", summary="Clear the knowledge base")
async def clear_knowledge_base():
    """Clear all documents from the knowledge base. Use with caution."""
    vector_db.clear_collection()
    return {"status": "success", "message": "Knowledge base cleared."}


# ──────────────────────────────────────────────
# Document Management Endpoints
# ──────────────────────────────────────────────
@app.get("/documents", summary="List all uploaded documents")
async def list_documents():
    """List all documents in the knowledge base with chunk counts."""
    documents = vector_db.list_documents()

    # Also check for files on disk
    upload_dir = settings.UPLOAD_DIR
    for doc in documents:
        file_path = os.path.join(upload_dir, doc["filename"])
        if os.path.exists(file_path):
            doc["file_size"] = os.path.getsize(file_path)
            doc["uploaded_at"] = datetime.fromtimestamp(
                os.path.getmtime(file_path)
            ).isoformat()
        else:
            doc["file_size"] = 0
            doc["uploaded_at"] = None

    return {
        "total": len(documents),
        "documents": documents
    }


@app.delete("/documents/{filename}", summary="Delete a document and its embeddings")
async def delete_document(filename: str):
    """
    Delete a document from the knowledge base AND remove its embeddings.
    Also removes the uploaded file from disk.
    """
    # Delete embeddings from vector DB
    deleted_count = vector_db.delete_document(filename)

    if deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{filename}' not found in the knowledge base."
        )

    # Delete file from disk
    file_path = os.path.join(settings.UPLOAD_DIR, filename)
    if os.path.exists(file_path):
        os.remove(file_path)
        logger.info(f"🗑️ Deleted file: {file_path}")

    logger.info(
        f"🗑️ Deleted document '{filename}': {deleted_count} chunks removed"
    )

    return {
        "status": "success",
        "message": f"Deleted '{filename}' and {deleted_count} chunks from knowledge base.",
        "chunks_deleted": deleted_count
    }


@app.get("/documents/manage", include_in_schema=False)
async def serve_manage_page():
    """Serve the document management page."""
    return FileResponse(os.path.join(static_dir, "manage.html"))


# ──────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    logger.info(f"🚀 Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"   LLM Provider: {settings.LLM_PROVIDER}")
    logger.info(f"   Embedding Model: {settings.EMBEDDING_MODEL}")
    logger.info(f"   Vector DB: {settings.CHROMA_PERSIST_DIR}")
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
