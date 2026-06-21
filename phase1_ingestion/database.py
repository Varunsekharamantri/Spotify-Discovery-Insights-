"""
database.py
───────────
SQLite staging store via SQLAlchemy (async-compatible).
Handles:
  - Schema creation (auto on first run)
  - Insert with deduplication (content_hash)
  - Query helpers used by the API and CLI
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Integer,
    String,
    Text,
    create_engine,
    func,
    select,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config import settings
from models import RawDocument, SentimentLabel, SourceType, StagedDocument
from normalizer import detect_language, is_english

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# SQLAlchemy ORM model
# ─────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


class DocumentORM(Base):
    __tablename__ = "staged_documents"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    source        = Column(String(20), nullable=False, index=True)
    external_id   = Column(String(256), nullable=False)
    url           = Column(Text, nullable=True)
    text          = Column(Text, nullable=False)
    title         = Column(Text, nullable=True)
    author        = Column(String(256), nullable=True)
    timestamp     = Column(DateTime, nullable=False, index=True)
    sentiment     = Column(String(10), nullable=True, index=True)
    language      = Column(String(10), nullable=True, index=True)
    content_hash  = Column(String(32), nullable=False, unique=True, index=True)
    metadata_json = Column(Text, nullable=True)   # JSON blob
    ingested_at   = Column(DateTime, default=datetime.utcnow, index=True)
    is_duplicate  = Column(Boolean, default=False)
    sent_to_rag   = Column(Boolean, default=False, index=True)


# ─────────────────────────────────────────────────────────────────
# Database engine & session factory
# ─────────────────────────────────────────────────────────────────

def _get_db_url() -> str:
    db_path = Path(settings.database_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path.resolve()}"


def _build_engine():
    engine = create_engine(
        _get_db_url(),
        connect_args={"check_same_thread": False},
        echo=False,
    )
    Base.metadata.create_all(engine)
    return engine


# Lazy singleton engine
_engine = None
_SessionLocal = None


def get_session() -> Session:
    global _engine, _SessionLocal
    if _engine is None:
        _engine = _build_engine()
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _SessionLocal()


# ─────────────────────────────────────────────────────────────────
# Hashing helpers
# ─────────────────────────────────────────────────────────────────

def compute_hash(text: str) -> str:
    """MD5 hash of normalised lowercase text — used for exact dedup."""
    normalised = " ".join(text.lower().split())
    return hashlib.md5(normalised.encode("utf-8")).hexdigest()


# ─────────────────────────────────────────────────────────────────
# Core insert function
# ─────────────────────────────────────────────────────────────────

class InsertResult:
    def __init__(self):
        self.inserted = 0
        self.duplicate = 0
        self.non_english = 0

    def __repr__(self):
        return (
            f"InsertResult(inserted={self.inserted}, "
            f"duplicate={self.duplicate}, non_english={self.non_english})"
        )


def insert_documents(docs: list[RawDocument]) -> InsertResult:
    """
    Batch insert normalised documents into the staging store.
    Silently skips:
      - Exact text duplicates (same content_hash already in DB)
      - Non-English documents
    Returns an InsertResult with counts.
    """
    result = InsertResult()
    session = get_session()

    try:
        for doc in docs:
            # ── Language filter ──────────────────────────────────
            lang = detect_language(doc.text)
            if lang != "en":
                result.non_english += 1
                continue

            # ── Deduplication ────────────────────────────────────
            h = compute_hash(doc.text)
            exists = session.execute(
                select(DocumentORM.id).where(DocumentORM.content_hash == h)
            ).first()
            if exists:
                result.duplicate += 1
                continue

            # ── Build ORM row ────────────────────────────────────
            orm_doc = DocumentORM(
                source=doc.source.value,
                external_id=doc.external_id,
                url=doc.url,
                text=doc.text,
                title=doc.title,
                author=doc.author,
                timestamp=doc.timestamp,
                sentiment=doc.sentiment.value if doc.sentiment else None,
                language=lang,
                content_hash=h,
                metadata_json=doc.metadata.model_dump_json(),
                ingested_at=datetime.utcnow(),
                is_duplicate=False,
                sent_to_rag=False,
            )
            session.add(orm_doc)
            result.inserted += 1

        session.commit()
        logger.info(
            "Batch insert complete — inserted=%d, dupes=%d, non_en=%d",
            result.inserted, result.duplicate, result.non_english,
        )
    except Exception as exc:
        session.rollback()
        logger.error("Insert failed: %s", exc)
        raise
    finally:
        session.close()

    return result


# ─────────────────────────────────────────────────────────────────
# Query helpers
# ─────────────────────────────────────────────────────────────────

def get_total_count() -> int:
    session = get_session()
    try:
        return session.execute(
            select(func.count()).select_from(DocumentORM)
        ).scalar_one()
    finally:
        session.close()


def get_counts_by_source() -> dict[str, int]:
    session = get_session()
    try:
        rows = session.execute(
            select(DocumentORM.source, func.count().label("cnt"))
            .group_by(DocumentORM.source)
        ).all()
        return {r.source: r.cnt for r in rows}
    finally:
        session.close()


def get_counts_by_sentiment() -> dict[str, int]:
    session = get_session()
    try:
        rows = session.execute(
            select(DocumentORM.sentiment, func.count().label("cnt"))
            .group_by(DocumentORM.sentiment)
        ).all()
        return {(r.sentiment or "unknown"): r.cnt for r in rows}
    finally:
        session.close()


def get_date_range() -> tuple[Optional[datetime], Optional[datetime]]:
    session = get_session()
    try:
        row = session.execute(
            select(
                func.min(DocumentORM.timestamp),
                func.max(DocumentORM.timestamp),
            )
        ).first()
        return (row[0], row[1]) if row else (None, None)
    finally:
        session.close()


def get_unsent_documents(batch_size: int = 500) -> list[dict]:
    """
    Fetch documents not yet sent to the RAG pipeline (Phase 2).
    Returns list of dicts (JSON-serialisable).
    """
    session = get_session()
    try:
        rows = session.execute(
            select(DocumentORM)
            .where(DocumentORM.sent_to_rag == False)  # noqa: E712
            .limit(batch_size)
        ).scalars().all()

        docs = []
        for row in rows:
            meta = json.loads(row.metadata_json) if row.metadata_json else {}
            docs.append({
                "id": row.id,
                "source": row.source,
                "external_id": row.external_id,
                "url": row.url,
                "text": row.text,
                "title": row.title,
                "author": row.author,
                "timestamp": row.timestamp.isoformat(),
                "sentiment": row.sentiment,
                "language": row.language,
                "content_hash": row.content_hash,
                "metadata": meta,
                "ingested_at": row.ingested_at.isoformat(),
            })
        return docs
    finally:
        session.close()


def mark_sent_to_rag(doc_ids: list[int]) -> None:
    """Mark documents as sent to RAG (call from Phase 2)."""
    session = get_session()
    try:
        session.execute(
            text("UPDATE staged_documents SET sent_to_rag = 1 WHERE id IN :ids"),
            {"ids": tuple(doc_ids)},
        )
        session.commit()
    finally:
        session.close()
