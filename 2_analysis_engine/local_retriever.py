"""
Local keyword retriever — fallback when Pinecone/OpenAI embeddings are unavailable.
Searches Phase 1 SQLite directly with TF-IDF-inspired scoring (no API cost).
"""
from __future__ import annotations

import logging
import math
import re
import sqlite3
from pathlib import Path
import random
from typing import Optional

from config import settings

logger = logging.getLogger(__name__)

# Expanded stopwords: common English words + generic terms that match everything
_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "is", "it",
    "that", "this", "with", "my", "i", "me", "you", "your", "we", "our", "they",
    "he", "she", "be", "are", "was", "were", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "may", "might", "can",
    "could", "must", "not", "no", "but", "if", "so", "what", "how", "when",
    "where", "who", "which", "than", "then", "all", "each", "every", "both", "few",
    "more", "most", "other", "some", "any", "such", "only", "just", "very",
    "too", "also", "back", "even", "still", "already", "here", "there", "now",
    "get", "got", "like", "want", "know", "find", "make", "use", "new", "good",
    "much", "well", "way", "its", "one", "two", "out", "about",
    # Domain generic — appear in almost every music review
    "spotify", "music", "app", "song", "songs", "listen", "play", "playing",
    "playlist", "playlists", "really", "think",
}

# High-value Spotify discovery domain terms that should boost relevance
_DOMAIN_BOOST_TERMS = {
    "discover", "discovery", "algorithm", "recommend", "recommendations",
    "shuffle", "repeat", "repeating", "repeats", "loop", "looping",
    "same", "stuck", "boring", "repetitive", "autoplay", "radio",
    "weekly", "mix", "mixes", "daily", "radar", "release",
    "broken", "terrible", "useless", "frustrating", "annoyed", "disappointing",
    "suggestion", "suggestions", "suggested", "explore", "exploring",
    "genre", "genres", "artist", "artists", "mood", "vibe",
}

# Content moderation: filter out adult/explicit/hateful/inappropriate reviews
_ADULT_KEYWORDS = {
    "porn", "xxx", "sex", "nude", "naked", "explicit", "adult content",
    "nsfw", "18+", "sexual", "penetration", "masturbat", "orgas", "cum",
    "slut", "whore", "prostitut", "escort", "stripper",
    # Hate / extremist content — not appropriate for a jury demo
    "nazi", "racist", "racism", "genocide", "supremac", "terrorist",
}


def _is_inappropriate(text: str) -> bool:
    """Check if review contains adult/explicit content."""
    text_lower = text.lower()
    for keyword in _ADULT_KEYWORDS:
        if keyword in text_lower:
            return True
    return False


class LocalChunk:
    def __init__(self, row: dict, score: float):
        self.chunk_id = f"local_{row['id']}"
        self.score = score
        self.text = row["text"][:500]
        self.source = row["source"]
        self.sentiment = row["sentiment"]
        self.doc_id = str(row["id"])
        self.url = row.get("url") or ""
        self.title = row.get("title") or ""
        self.timestamp = row.get("timestamp") or ""
        self.metadata = row

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "score": self.score,
            "text": self.text,
            "source": self.source,
            "sentiment": self.sentiment,
            "doc_id": self.doc_id,
            "url": self.url,
            "title": self.title,
            "timestamp": self.timestamp,
        }


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def _score_row(query_tokens: set[str], text: str, sentiment: str | None,
               want_sentiment: str | None, total_docs: int, doc_freq: dict[str, int]) -> float:
    """TF-IDF-inspired scoring with domain boosting."""
    if want_sentiment and sentiment != want_sentiment:
        return 0.0
    text_tokens = _tokenize(text)
    if not query_tokens or not text_tokens:
        return 0.0

    overlap = query_tokens & text_tokens
    if not overlap:
        return 0.0

    # Compute weighted score: each matching term contributes its IDF weight
    score = 0.0
    for term in overlap:
        # IDF: rarer terms in the corpus are more valuable
        df = doc_freq.get(term, 1)
        idf = math.log((total_docs + 1) / (df + 1)) + 1.0

        # Domain boost: Spotify-specific terms are 2x more valuable
        boost = 2.0 if term in _DOMAIN_BOOST_TERMS else 1.0

        score += idf * boost

    # Normalize by query length to keep scores comparable
    score /= len(query_tokens)

    return score


def _ensure_writable_db(path: str) -> str:
    """Return a DB path that SQLite can open for reads.

    On serverless platforms (Vercel/AWS Lambda) the deployment filesystem is
    read-only, but SQLite needs a writable directory for its lock/journal files
    even to run SELECTs. When we detect that environment, copy the bundled corpus
    into /tmp (the only writable location) once per cold start and read from there.
    Locally this is a no-op.
    """
    import os
    import shutil
    import tempfile

    on_serverless = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
    if not on_serverless:
        return path
    try:
        tmp_path = os.path.join(tempfile.gettempdir(), "staging.db")
        if not os.path.exists(tmp_path) and os.path.exists(path):
            shutil.copy2(path, tmp_path)
            logger.info("Serverless: copied corpus DB to writable %s", tmp_path)
        return tmp_path if os.path.exists(tmp_path) else path
    except OSError as exc:
        logger.warning("Could not stage DB in /tmp (%s) — using original path", exc)
        return path


class LocalRetriever:
    def __init__(self, db_path: str | None = None):
        resolved = db_path or str(
            Path(__file__).resolve().parent / "../1_data_ingestion/data/staging.db"
        )
        self.db_path = _ensure_writable_db(resolved)
        self._doc_freq: dict[str, int] = {}
        self._total_docs: int = 0

    def _fetch_rows(self, sources: Optional[list[str]] = None, limit: int = 5000) -> list[dict]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            # Use ALL short reviews (< 2000 chars) from the entire corpus.
            # This gives us access to all 2711 short reviews instead of just 154 tagged ones.
            # The scoring algorithm will handle relevance ranking.
            # We filter at 2000 chars instead of 1200 to include longer but legitimate reviews
            # while still blocking the 5000-36000 char poisoned dumps.
            #
            # Competitor exclusion: remove reviews primarily about other services.
            # Spotify context: for Reddit/forum, require mention of 'spotify' to stay on topic.
            base_where = (
                "length(text) < 2000 AND length(text) > 15"
                " AND text NOT LIKE '%apple music%' AND text NOT LIKE '%Apple Music%'"
                " AND text NOT LIKE '%deezer%' AND text NOT LIKE '%Deezer%'"
                " AND text NOT LIKE '%tidal%' AND text NOT LIKE '%Tidal%'"
                " AND text NOT LIKE '%youtube music%' AND text NOT LIKE '%YouTube Music%'"
                " AND text NOT LIKE '%character.ai%' AND text NOT LIKE '%C.AI%'"
                " AND text NOT LIKE '%pandora%' AND text NOT LIKE '%Pandora%'"
                " AND text NOT LIKE '%soundcloud%' AND text NOT LIKE '%SoundCloud%'"
                " AND text NOT LIKE '%mario kart%' AND text NOT LIKE '%Mario Kart%'"
                " AND text NOT LIKE '%shipt%' AND text NOT LIKE '%Shipt%'"
                " AND (source IN ('appstore', 'playstore', 'twitter')"
                "   OR text LIKE '%spotify%' OR text LIKE '%Spotify%')"
            )

            if sources:
                placeholders = ",".join("?" for _ in sources)
                sql = (
                    f"SELECT id, source, text, title, url, sentiment, timestamp "
                    f"FROM staged_documents WHERE {base_where} AND source IN ({placeholders}) "
                    f"ORDER BY id DESC LIMIT ?"
                )
                rows = conn.execute(sql, (*sources, limit)).fetchall()
            else:
                sql = (
                    f"SELECT id, source, text, title, url, sentiment, timestamp "
                    f"FROM staged_documents WHERE {base_where} "
                    f"ORDER BY id DESC LIMIT ?"
                )
                rows = conn.execute(sql, (limit,)).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def _build_doc_freq(self, rows: list[dict]) -> None:
        """Build document frequency index for IDF calculation."""
        self._doc_freq = {}
        self._total_docs = len(rows)
        for row in rows:
            unique_tokens = _tokenize(row["text"])
            for token in unique_tokens:
                self._doc_freq[token] = self._doc_freq.get(token, 0) + 1

    def retrieve(
        self,
        query: str,
        sources: Optional[list[str]] = None,
        sentiment: Optional[str] = None,
        top_k: int = 20,
    ) -> list[LocalChunk]:
        query_tokens = _tokenize(query)
        rows = self._fetch_rows(sources=sources, limit=8000)

        # Build IDF index if not yet built or if corpus changed significantly
        if not self._doc_freq or abs(self._total_docs - len(rows)) > 100:
            self._build_doc_freq(rows)

        scored: list[LocalChunk] = []
        filtered_count = 0
        for row in rows:
            score = _score_row(
                query_tokens, row["text"], row.get("sentiment"), sentiment,
                self._total_docs, self._doc_freq
            )
            if score > 0:
                # Content moderation: skip adult/explicit content
                if _is_inappropriate(row["text"]):
                    filtered_count += 1
                    continue
                scored.append(LocalChunk(row, score))

        if filtered_count > 0:
            logger.info(f"Content moderation: filtered {filtered_count} inappropriate reviews from query")

        scored.sort(key=lambda c: c.score, reverse=True)
        
        # For Fresh Analysis: randomize from top candidates (not just top_k)
        # This ensures different reviews selected each time, proving fresh synthesis
        if len(scored) > top_k:
            # Take top 2x and randomly sample to ensure variety in Groq synthesis
            candidates = scored[:min(len(scored), top_k * 3)]
            result = random.sample(candidates, min(top_k, len(candidates)))
            result.sort(key=lambda c: c.score, reverse=True)  # Keep high-relevance first
        else:
            result = scored[:top_k]
            
        logger.info("LocalRetriever: query=%r -> %d hits from %d candidates (pool=%d)", query[:50], len(result), len(scored), len(rows))
        return result

    def retrieve_multi_query(
        self,
        queries: list[str],
        sources: Optional[list[str]] = None,
        top_k: int = 20,
        sentiment: Optional[str] = None,
    ) -> list[LocalChunk]:
        seen: set[str] = set()
        combined: list[LocalChunk] = []
        filtered_count = 0
        per_query = max(top_k // max(len(queries), 1), 8)
        for query in queries:
            for chunk in self.retrieve(query, sources=sources, sentiment=sentiment, top_k=per_query):
                # Content moderation: skip adult/explicit content
                if _is_inappropriate(chunk.text):
                    filtered_count += 1
                    continue
                if chunk.chunk_id not in seen:
                    seen.add(chunk.chunk_id)
                    combined.append(chunk)

        if filtered_count > 0:
            logger.info(f"Content moderation: filtered {filtered_count} inappropriate reviews")

        combined.sort(key=lambda c: c.score, reverse=True)
        return combined[:top_k]


_local: LocalRetriever | None = None


def get_local_retriever() -> LocalRetriever:
    global _local
    if _local is None:
        _local = LocalRetriever()
    return _local
