"""
normalizer.py
─────────────
Converts raw scraper output into the standard RawDocument schema.
Also handles:
  - Sentiment classification (rule-based + keyword heuristic)
  - Language detection (keeps only English)
  - Text cleaning (strip HTML, normalize whitespace)
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import Optional

from langdetect import detect, LangDetectException

from models import DocumentMetadata, Platform, RawDocument, SentimentLabel, SourceType


# ─────────────────────────────────────────────────────────────────
# Text cleaning helpers
# ─────────────────────────────────────────────────────────────────

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+")

def clean_text(text: str) -> str:
    """Remove HTML, URLs, normalize whitespace."""
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


# ─────────────────────────────────────────────────────────────────
# Sentiment classifier (fast rule-based, no API cost)
# ─────────────────────────────────────────────────────────────────

_NEGATIVE_KEYWORDS = {
    "hate", "worst", "terrible", "awful", "horrible", "useless",
    "broken", "garbage", "trash", "disgusting", "disappointing",
    "frustrating", "annoying", "pathetic", "scam", "ruined",
    "bad", "fail", "problem", "issue", "bug", "crash", "slow",
    "fix", "doesn't work", "not working", "waste", "quit", "cancel",
    "uninstall", "delete", "repetitive", "same songs", "boring",
}

_POSITIVE_KEYWORDS = {
    "love", "amazing", "excellent", "fantastic", "great", "best",
    "awesome", "perfect", "wonderful", "brilliant", "incredible",
    "outstanding", "superb", "happy", "enjoy", "beautiful",
    "recommended", "helpful", "useful", "impressive", "works",
}

def classify_sentiment(text: str, rating: Optional[int] = None) -> SentimentLabel:
    """
    Fast rule-based sentiment. Uses star rating when available,
    falls back to keyword matching.
    """
    # Star rating is the most reliable signal
    if rating is not None:
        if rating <= 2:
            return SentimentLabel.NEGATIVE
        if rating >= 4:
            return SentimentLabel.POSITIVE
        return SentimentLabel.NEUTRAL

    # Keyword-based fallback
    lower = text.lower()
    neg_hits = sum(1 for kw in _NEGATIVE_KEYWORDS if kw in lower)
    pos_hits = sum(1 for kw in _POSITIVE_KEYWORDS if kw in lower)

    if neg_hits > pos_hits:
        return SentimentLabel.NEGATIVE
    if pos_hits > neg_hits:
        return SentimentLabel.POSITIVE
    return SentimentLabel.NEUTRAL


# ─────────────────────────────────────────────────────────────────
# Language detection
# ─────────────────────────────────────────────────────────────────

def detect_language(text: str) -> str:
    """Returns ISO 639-1 language code. Returns 'unknown' on failure."""
    try:
        return detect(text[:500])  # Only need first 500 chars
    except LangDetectException:
        return "unknown"


def is_english(text: str) -> bool:
    """Returns True only if detected language is English."""
    return detect_language(text) == "en"


# ─────────────────────────────────────────────────────────────────
# Per-source normalizers
# ─────────────────────────────────────────────────────────────────

def normalize_appstore(raw: dict) -> Optional[RawDocument]:
    """
    Normalizes a single review dict from app-store-scraper.
    Expected keys: id, review, title, rating, date, userName, version
    """
    text = clean_text(raw.get("review", "") or raw.get("content", ""))
    if len(text) < 10:
        return None

    rating = raw.get("rating") or raw.get("score")
    try:
        rating = int(rating)
    except (TypeError, ValueError):
        rating = None

    # app-store-scraper returns date as datetime or string
    ts = raw.get("date") or raw.get("at")
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            ts = datetime.now(timezone.utc)
    elif ts is None:
        ts = datetime.now(timezone.utc)

    return RawDocument(
        source=SourceType.APPSTORE,
        external_id=str(raw.get("id", "")),
        url=None,
        text=text,
        title=clean_text(raw.get("title", "") or ""),
        author=raw.get("userName") or raw.get("user_name"),
        timestamp=ts,
        sentiment=classify_sentiment(text, rating),
        metadata=DocumentMetadata(
            rating=rating,
            platform=Platform.IOS,
            app_version=raw.get("version"),
            helpful_count=raw.get("helpful_vote_sum"),
        ),
    )


def normalize_playstore(raw: dict) -> Optional[RawDocument]:
    """
    Normalizes a review dict from google-play-scraper.
    Expected keys: reviewId, content, score, at, userName, appVersion, thumbsUpCount
    """
    text = clean_text(raw.get("content", ""))
    if len(text) < 10:
        return None

    rating = raw.get("score")
    try:
        rating = int(rating)
    except (TypeError, ValueError):
        rating = None

    ts = raw.get("at")
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            ts = datetime.now(timezone.utc)
    elif not isinstance(ts, datetime):
        ts = datetime.now(timezone.utc)

    return RawDocument(
        source=SourceType.PLAYSTORE,
        external_id=str(raw.get("reviewId", "")),
        url=None,
        text=text,
        title=None,
        author=raw.get("userName"),
        timestamp=ts,
        sentiment=classify_sentiment(text, rating),
        metadata=DocumentMetadata(
            rating=rating,
            platform=Platform.ANDROID,
            app_version=raw.get("appVersion"),
            helpful_count=raw.get("thumbsUpCount"),
        ),
    )


def normalize_reddit(raw: dict) -> Optional[RawDocument]:
    """
    Normalizes a Reddit submission or comment dict from PRAW.
    Expected keys: id, title, selftext/body, score, created_utc,
                   author, subreddit, num_comments, post_type
    """
    body = raw.get("selftext") or raw.get("body", "")
    title = raw.get("title", "")
    full_text = clean_text(f"{title} {body}".strip())

    if len(full_text) < 20:
        return None

    ts_raw = raw.get("created_utc", 0)
    try:
        ts = datetime.fromtimestamp(float(ts_raw), tz=timezone.utc)
    except (TypeError, ValueError):
        ts = datetime.now(timezone.utc)

    url = f"https://www.reddit.com{raw.get('permalink', '')}"

    return RawDocument(
        source=SourceType.REDDIT,
        external_id=str(raw.get("id", "")),
        url=url,
        text=full_text,
        title=clean_text(title) if title else None,
        author=str(raw.get("author", "")) or None,
        timestamp=ts,
        sentiment=classify_sentiment(full_text),
        metadata=DocumentMetadata(
            subreddit=str(raw.get("subreddit", "")),
            upvotes=raw.get("score"),
            num_comments=raw.get("num_comments"),
            post_type=raw.get("post_type", "post"),
            parent_post_title=raw.get("parent_post_title"),
        ),
    )


def normalize_forum(raw: dict) -> Optional[RawDocument]:
    """
    Normalizes a Spotify Community / generic forum post dict.
    Expected keys: id, body, title, url, author, timestamp, forum_name,
                   thread_title, post_position
    """
    text = clean_text(raw.get("body", "") or raw.get("content", ""))
    if len(text) < 20:
        return None

    ts = raw.get("timestamp") or raw.get("date")
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            ts = datetime.now(timezone.utc)
    elif not isinstance(ts, datetime):
        ts = datetime.now(timezone.utc)

    return RawDocument(
        source=SourceType.FORUM,
        external_id=str(raw.get("id", "")),
        url=raw.get("url"),
        text=text,
        title=clean_text(raw.get("title", "") or ""),
        author=raw.get("author"),
        timestamp=ts,
        sentiment=classify_sentiment(text),
        metadata=DocumentMetadata(
            forum_name=raw.get("forum_name", "Spotify Community"),
            thread_title=raw.get("thread_title"),
            post_position=raw.get("post_position"),
        ),
    )


def normalize_twitter(raw: dict) -> Optional[RawDocument]:
    """
    Normalizes a tweet dict from Twitter API v2 or Apify.
    Expected keys: id, text, created_at, author_id/username,
                   public_metrics (like_count, retweet_count, reply_count)
    """
    text = clean_text(raw.get("text", "") or raw.get("full_text", ""))
    if len(text) < 15:
        return None

    ts = raw.get("created_at") or raw.get("date")
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            ts = datetime.now(timezone.utc)
    elif not isinstance(ts, datetime):
        ts = datetime.now(timezone.utc)

    metrics = raw.get("public_metrics", {}) or {}
    tweet_id = str(raw.get("id") or raw.get("tweet_id") or "")
    url = raw.get("url") or (
        f"https://twitter.com/i/web/status/{tweet_id}" if tweet_id else None
    )

    return RawDocument(
        source=SourceType.TWITTER,
        external_id=tweet_id,
        url=url,
        text=text,
        title=None,
        author=raw.get("username") or raw.get("author_id"),
        timestamp=ts,
        sentiment=classify_sentiment(text),
        metadata=DocumentMetadata(
            likes=metrics.get("like_count"),
            retweets=metrics.get("retweet_count"),
            reply_count=metrics.get("reply_count"),
            is_reply=raw.get("in_reply_to_user_id") is not None,
        ),
    )


# ─────────────────────────────────────────────────────────────────
# Dispatcher
# ─────────────────────────────────────────────────────────────────

_NORMALIZERS = {
    SourceType.APPSTORE:  normalize_appstore,
    SourceType.PLAYSTORE: normalize_playstore,
    SourceType.REDDIT:    normalize_reddit,
    SourceType.FORUM:     normalize_forum,
    SourceType.TWITTER:   normalize_twitter,
}

def normalize(source: SourceType, raw: dict) -> Optional[RawDocument]:
    """
    Public entry point.
    Returns a normalised RawDocument, or None if the raw item is invalid.
    """
    fn = _NORMALIZERS.get(source)
    if fn is None:
        raise ValueError(f"Unknown source type: {source}")
    return fn(raw)
