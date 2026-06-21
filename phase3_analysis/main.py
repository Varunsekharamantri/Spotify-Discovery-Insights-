"""
Phase 3 — Review Analysis API (demo endpoint)

POST /api/generate-report  — run RAG-backed insight analysis
GET  /api/query-types      — list available query types
GET  /                     — browser demo UI
GET  /health               — health + corpus stats
"""
from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from analyzer import get_analyzer
from config import settings
from queries import ANALYSIS_SPECS, FULL_REPORT_ORDER

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Spotify Review Analysis API starting…")
    yield
    logger.info("Spotify Review Analysis API shutting down.")


app = FastAPI(
    title="Spotify AI Discovery Engine — Review Analysis API",
    description=(
        "Analyzes Spotify user feedback at scale across App Store, Play Store, Reddit, "
        "Community forums, and social media. Synthesizes product insights via Groq (Llama 3.3-70B) "
        "with local TF-IDF retrieval as the evidence layer."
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


class AnalyzeRequest(BaseModel):
    query_type: Literal[
        "discovery_barriers",
        "recommendation_frustrations",
        "listening_behaviors",
        "repeat_listening",
        "user_segments",
        "unmet_needs",
        "full_report",
    ] = Field(default="full_report")
    custom_question: Optional[str] = Field(
        default=None,
        description="Optional override question for single-query modes",
    )


def verify_token(authorization: str | None = Header(default=None)) -> None:
    if not settings.demo_api_token:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    if token != settings.demo_api_token:
        raise HTTPException(status_code=403, detail="Invalid token")


@app.get("/health", tags=["System"])
async def health():
    analyzer = get_analyzer()
    try:
        import sqlite3
        conn = sqlite3.connect(analyzer._local.db_path)
        row = conn.execute("SELECT COUNT(*) FROM staged_documents").fetchone()
        conn.close()
        corpus_size = row[0] if row else 0
    except Exception:
        corpus_size = None

    return {
        "status": "healthy",
        "service": "spotify-review-analysis",
        "corpus_documents": corpus_size,
        "synthesis_model": "groq/llama-3.3-70b-versatile",
        "supported_queries": list(ANALYSIS_SPECS.keys()) + ["full_report"],
    }


@app.get("/api/query-types", tags=["Analysis"])
async def list_query_types():
    items = [
        {
            "query_type": spec.query_type,
            "title": spec.title,
            "research_question": spec.research_question,
        }
        for spec in ANALYSIS_SPECS.values()
    ]
    items.append({
        "query_type": "full_report",
        "title": "Full insight report",
        "research_question": "All six research questions in one report",
    })
    return {"query_types": items}


@app.post("/api/generate-report", tags=["Analysis"])
async def analyze(body: AnalyzeRequest, _: None = Depends(verify_token)):
    try:
        result = get_analyzer().analyze(body.query_type, body.custom_question)
        return {"status": "success", **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/", include_in_schema=False)
async def demo_page():
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Demo UI not found")
    return FileResponse(index)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        log_level=settings.log_level.lower(),
    )
