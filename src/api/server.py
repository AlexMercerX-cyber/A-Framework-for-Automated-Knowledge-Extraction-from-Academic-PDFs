"""
FastAPI Backend Server

Provides REST API endpoints for:
- PDF upload and ingestion
- Q&A queries
- Conversational chat
- Knowledge graph exploration
- Paper management
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import structlog
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.config import settings
from src.pipeline import ScholarPipeline

logger = structlog.get_logger(__name__)

# ── FastAPI App ────────────────────────────────────────────────────────

app = FastAPI(
    title="ScholarPipe API",
    description="Automated PDF-to-Knowledge-Base Pipeline for Academic Papers",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance (lazy-loaded)
_pipeline: ScholarPipeline | None = None


def get_pipeline() -> ScholarPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = ScholarPipeline()
    return _pipeline


# ── Request/Response Models ────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    paper_ids: list[str] | None = None
    n_results: int = 5


class ChatRequest(BaseModel):
    session_id: str
    message: str
    paper_ids: list[str] | None = None


class CreateSessionRequest(BaseModel):
    paper_ids: list[str] | None = None


class EntitySearchRequest(BaseModel):
    query: str
    entity_type: str | None = None


class PathSearchRequest(BaseModel):
    source: str
    target: str
    max_length: int = 4


# ── Health Check ───────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "1.0.0"}


@app.get("/stats")
async def get_stats():
    pipeline = get_pipeline()
    return pipeline.get_stats()


# ── PDF Upload & Ingestion ─────────────────────────────────────────────

@app.post("/api/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    extract_entities: bool = True,
):
    """Upload and ingest a PDF file."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    # Check file size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.max_upload_size_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f}MB). Maximum: {settings.max_upload_size_mb}MB",
        )

    # Save to uploads directory
    settings.ensure_dirs()
    upload_path = Path(settings.upload_dir) / file.filename
    with open(upload_path, "wb") as f:
        f.write(content)

    # Ingest
    try:
        pipeline = get_pipeline()
        result = pipeline.ingest(
            upload_path,
            extract_entities=extract_entities,
            copy_to_uploads=False,
        )
        return {"status": "success", "data": result}
    except Exception as e:
        logger.error("api.upload_failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest-directory")
async def ingest_directory(dir_path: str = ""):
    """Ingest all PDFs in a directory."""
    path = dir_path or settings.upload_dir
    if not Path(path).exists():
        raise HTTPException(status_code=404, detail=f"Directory not found: {path}")

    pipeline = get_pipeline()
    results = pipeline.ingest_directory(path)
    return {"status": "success", "results": results}


# ── Q&A ────────────────────────────────────────────────────────────────

@app.post("/api/query")
async def query(request: QueryRequest):
    """Ask a question using RAG pipeline."""
    pipeline = get_pipeline()
    result = pipeline.ask(
        question=request.question,
        paper_ids=request.paper_ids,
    )
    return result


# ── Chat ───────────────────────────────────────────────────────────────

@app.post("/api/chat/session")
async def create_session(request: CreateSessionRequest):
    """Create a new chat session."""
    pipeline = get_pipeline()
    session_id = pipeline.create_session(paper_ids=request.paper_ids)
    return {"session_id": session_id}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Send a chat message with conversational context."""
    pipeline = get_pipeline()
    result = pipeline.chat(
        session_id=request.session_id,
        message=request.message,
    )
    return result


@app.get("/api/chat/sessions")
async def list_sessions():
    pipeline = get_pipeline()
    return pipeline.copilot.list_sessions()


# ── Papers ─────────────────────────────────────────────────────────────

@app.get("/api/papers")
async def list_papers():
    pipeline = get_pipeline()
    return pipeline.list_papers()


@app.get("/api/papers/{paper_id}")
async def get_paper(paper_id: str):
    pipeline = get_pipeline()
    paper = pipeline.get_paper(paper_id)
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")
    return paper


@app.delete("/api/papers/{paper_id}")
async def delete_paper(paper_id: str):
    pipeline = get_pipeline()
    success = pipeline.delete_paper(paper_id)
    if not success:
        raise HTTPException(status_code=404, detail="Paper not found")
    return {"status": "deleted", "paper_id": paper_id}


# ── Knowledge Graph ────────────────────────────────────────────────────

@app.get("/api/kg/stats")
async def kg_stats():
    pipeline = get_pipeline()
    return pipeline.get_kg_stats()


@app.get("/api/kg/export")
async def kg_export():
    """Export knowledge graph as JSON."""
    pipeline = get_pipeline()
    return pipeline.export_kg_json()


@app.get("/api/kg/visualization")
async def kg_visualization():
    """Get interactive HTML knowledge graph visualization."""
    pipeline = get_pipeline()
    output_path = pipeline.export_kg_html()
    if Path(output_path).exists():
        return FileResponse(output_path, media_type="text/html")
    raise HTTPException(status_code=404, detail="Knowledge graph visualization not available")


@app.post("/api/kg/search")
async def kg_search(request: EntitySearchRequest):
    pipeline = get_pipeline()
    entities = pipeline.search_entities(request.query)
    return {"entities": entities}


@app.post("/api/kg/paths")
async def kg_paths(request: PathSearchRequest):
    pipeline = get_pipeline()
    paths = pipeline.find_entity_paths(request.source, request.target)
    return {"paths": paths}


# ── Serve Streamlit redirect ───────────────────────────────────────────

@app.get("/")
async def root():
    return HTMLResponse("""
    <!DOCTYPE html>
    <html>
    <head><title>ScholarPipe</title></head>
    <body style="font-family: Arial; padding: 40px; background: #1a1a2e; color: white;">
        <h1>ScholarPipe API</h1>
        <p>Academic Paper Analysis Pipeline</p>
        <ul>
            <li><a href="/docs" style="color: #4fc3f7;">API Documentation (Swagger)</a></li>
            <li><a href="/redoc" style="color: #4fc3f7;">API Documentation (ReDoc)</a></li>
            <li><a href="/health" style="color: #4fc3f7;">Health Check</a></li>
        </ul>
    </body>
    </html>
    """)
