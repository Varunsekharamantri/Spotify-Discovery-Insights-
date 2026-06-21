"""
main.py
────────
FastAPI application for Phase 1 — Data Ingestion Layer.

Endpoints:
  POST /api/ingest        — Accept normalized documents from the CLI runner
  GET  /api/stats         — Return ingestion statistics
  GET  /api/documents     — List stored documents (paginated)
  GET  /api/export        — Export documents not yet sent to Phase 3
  POST /api/mark-sent     — Mark documents as sent to the analysis pipeline
  GET  /health            — Health check
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import settings
from database import (
    get_counts_by_sentiment,
    get_counts_by_source,
    get_date_range,
    get_total_count,
    get_unsent_documents,
    insert_documents,
    mark_sent_to_rag,
)
from models import IngestRequest, IngestResponse, IngestionStats, RawDocument

# ─────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Phase 1 Ingestion API starting up…")
    # Force DB initialization on startup
    _ = get_total_count()
    logger.info("Database ready. Total documents: %d", get_total_count())
    yield
    logger.info("Phase 1 Ingestion API shutting down.")


app = FastAPI(
    title="Spotify Discovery Engine — Phase 1 Ingestion API",
    description=(
        "Agentic RAG pipeline: Data ingestion layer for the AI-powered "
        "Spotify Discovery Engine. Accepts, normalises, deduplicates, and "
        "stages user feedback from 5 sources."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """Simple health check — used by n8n and monitoring."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "total_documents": get_total_count(),
    }


@app.post("/api/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_documents(body: IngestRequest):
    """
    Accept a batch of normalised documents from the CLI runner.
    Automatically handles deduplication and language filtering.

    Example body:
    ```json
    {
      "documents": [
        {
          "source": "reddit",
          "external_id": "abc123",
          "text": "I hate how Spotify keeps playing the same 50 songs...",
          "timestamp": "2026-01-15T10:30:00Z",
          "metadata": { "subreddit": "spotify", "upvotes": 142 }
        }
      ]
    }
    ```
    """
    if not body.documents:
        raise HTTPException(status_code=400, detail="No documents provided")

    result = insert_documents(body.documents)
    total = get_total_count()

    logger.info(
        "Ingest: accepted=%d, dupes=%d, non_en=%d | total_in_db=%d",
        result.inserted, result.duplicate, result.non_english, total,
    )

    return IngestResponse(
        accepted=result.inserted,
        duplicates_skipped=result.duplicate,
        non_english_skipped=result.non_english,
        total_in_db=total,
    )


@app.get("/api/stats", response_model=IngestionStats, tags=["Analytics"])
async def get_stats():
    """
    Returns a summary of all ingested documents.
    Useful for the n8n workflow completion notification.
    """
    oldest, newest = get_date_range()
    return IngestionStats(
        total_documents=get_total_count(),
        by_source=get_counts_by_source(),
        by_sentiment=get_counts_by_sentiment(),
        duplicates=0,        # deduped at insert time
        oldest_doc=oldest,
        newest_doc=newest,
    )


class DocumentListResponse(BaseModel):
    items: list[dict]
    total: int
    page: int
    page_size: int


@app.get("/api/documents", tags=["Query"])
async def list_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    source: Optional[str] = Query(None, description="Filter by source"),
    sentiment: Optional[str] = Query(None, description="Filter by sentiment"),
):
    """
    Paginated list of staged documents.
    Useful for manual inspection and debugging.
    """
    from sqlalchemy import select
    from database import DocumentORM, get_session

    session = get_session()
    try:
        query = select(DocumentORM)
        if source:
            query = query.where(DocumentORM.source == source)
        if sentiment:
            query = query.where(DocumentORM.sentiment == sentiment)

        total = session.execute(
            select(DocumentORM.id).where(
                DocumentORM.source == source if source else True,
            )
        ).all()

        offset = (page - 1) * page_size
        rows = session.execute(
            query.order_by(DocumentORM.ingested_at.desc())
            .offset(offset)
            .limit(page_size)
        ).scalars().all()

        items = [
            {
                "id":          r.id,
                "source":      r.source,
                "text":        r.text[:200] + ("…" if len(r.text) > 200 else ""),
                "sentiment":   r.sentiment,
                "timestamp":   r.timestamp.isoformat(),
                "ingested_at": r.ingested_at.isoformat(),
                "sent_to_rag": r.sent_to_rag,
            }
            for r in rows
        ]
        return {"items": items, "total": get_total_count(), "page": page, "page_size": page_size}
    finally:
        session.close()


@app.get("/api/export", tags=["Pipeline"])
async def export_unsent(batch_size: int = Query(500, ge=1, le=2000)):
    """
    Exports documents not yet sent to Phase 2 (RAG pipeline).
    Called by the Phase 2 indexer.
    """
    docs = get_unsent_documents(batch_size)
    return {
        "count": len(docs),
        "documents": docs,
    }


class MarkSentRequest(BaseModel):
    doc_ids: list[int]


@app.post("/api/mark-sent", tags=["Pipeline"])
async def mark_documents_sent(body: MarkSentRequest):
    """
    Marks documents as sent to the RAG pipeline (Phase 2).
    Called by the Phase 2 indexer after successful embedding.
    """
    if not body.doc_ids:
        raise HTTPException(status_code=400, detail="No doc_ids provided")
    mark_sent_to_rag(body.doc_ids)
    return {"marked": len(body.doc_ids), "status": "ok"}


# ─────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level=settings.log_level.lower(),
    )
