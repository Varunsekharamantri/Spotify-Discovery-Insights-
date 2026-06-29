"""
models.py
─────────
Pydantic models for the normalised document schema.
Every scraper converts its raw output to a RawDocument,
which is then stored as a StagedDocument in the database.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


# ─────────────────────────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────────────────────────

class SourceType(str, Enum):
    APPSTORE  = "appstore"
    PLAYSTORE = "playstore"
    REDDIT    = "reddit"
    FORUM     = "forum"
    TWITTER   = "twitter"


class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL  = "neutral"


class Platform(str, Enum):
    IOS     = "ios"
    ANDROID = "android"
    WEB     = "web"


# ─────────────────────────────────────────────────────────────────
# Metadata sub-model
# ─────────────────────────────────────────────────────────────────

class DocumentMetadata(BaseModel):
    """Source-specific extra fields — stored as JSON in the DB."""
    # App/Play Store fields
    rating: Optional[int] = Field(None, ge=1, le=5, description="Star rating (1-5)")
    platform: Optional[Platform] = None
    app_version: Optional[str] = None
    helpful_count: Optional[int] = None

    # Reddit fields
    subreddit: Optional[str] = None
    upvotes: Optional[int] = None
    num_comments: Optional[int] = None
    post_type: Optional[str] = None  # "post" | "comment"
    parent_post_title: Optional[str] = None

    # Twitter fields
    likes: Optional[int] = None
    retweets: Optional[int] = None
    reply_count: Optional[int] = None
    is_reply: Optional[bool] = None

    # Forum fields
    forum_name: Optional[str] = None
    thread_title: Optional[str] = None
    post_position: Optional[int] = None   # 1 = OP, 2+ = replies

    # Catch-all for anything else
    extra: Optional[dict[str, Any]] = None


# ─────────────────────────────────────────────────────────────────
# Core document model (raw → normalised)
# ─────────────────────────────────────────────────────────────────

class RawDocument(BaseModel):
    """
    Normalised schema produced by every scraper.
    This is the single contract between scrapers and the rest of the pipeline.
    """
    # Identity
    source: SourceType
    external_id: str = Field(..., description="ID from the original platform")
    url: Optional[str] = None

    # Content
    text: str = Field(..., min_length=10, description="Full review / post text")
    title: Optional[str] = None          # Post title (Reddit/Forum) if available

    # Authorship & time
    author: Optional[str] = None
    timestamp: datetime

    # Inferred sentiment (set by normalizer, not scraper)
    sentiment: Optional[SentimentLabel] = None

    # Source-specific metadata
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)

    @field_validator("text")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()


class StagedDocument(RawDocument):
    """
    Document as stored in the staging database.
    Adds system-generated fields.
    """
    id: Optional[int] = None               # DB primary key
    content_hash: str = ""                 # MD5 of normalised text (for dedup)
    ingested_at: datetime = Field(default_factory=datetime.utcnow)
    language: Optional[str] = None         # ISO 639-1 language code
    is_duplicate: bool = False
    sent_to_rag: bool = False              # True once pushed to Phase 2


# ─────────────────────────────────────────────────────────────────
# API models
# ─────────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    """Body for POST /api/ingest"""
    documents: list[RawDocument]


class IngestResponse(BaseModel):
    """Response from POST /api/ingest"""
    accepted: int
    duplicates_skipped: int
    non_english_skipped: int
    total_in_db: int


class IngestionStats(BaseModel):
    """Summary statistics returned by GET /api/stats"""
    total_documents: int
    by_source: dict[str, int]
    by_sentiment: dict[str, int]
    duplicates: int
    oldest_doc: Optional[datetime]
    newest_doc: Optional[datetime]
