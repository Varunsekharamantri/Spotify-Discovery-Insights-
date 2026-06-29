"""
pullpush_client.py
──────────────────
Free Reddit archive API (https://pullpush.io) — no API key required.
Used as a fallback when PRAW credentials, Twitter API, or direct forum
scraping are unavailable.
"""

from __future__ import annotations

import logging
import time
from typing import Iterator, Literal

import requests
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

_BASE_URL = "https://api.pullpush.io/reddit/search"
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; SpotifyDiscoveryBot/1.0; "
        "+https://github.com/nl-spotify/discovery-engine)"
    ),
}
_REQUEST_TIMEOUT = 30
_PAGE_SIZE = 100
_SLEEP_BETWEEN = 0.3

Kind = Literal["submission", "comment"]


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=20))
def _fetch_page(kind: Kind, params: dict) -> list[dict]:
    url = f"{_BASE_URL}/{kind}/"
    resp = requests.get(url, params=params, headers=_HEADERS, timeout=_REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json().get("data", []) or []


def iter_pullpush(
    kind: Kind,
    query: str,
    *,
    subreddit: str | None = None,
    max_items: int = 500,
    sort_type: str = "score",
) -> Iterator[dict]:
    """
    Paginate PullPush search results until max_items is reached.
    """
    collected = 0
    before: int | None = None

    while collected < max_items:
        size = min(_PAGE_SIZE, max_items - collected)
        params: dict = {
            "q": query,
            "size": size,
            "sort": "desc",
            "sort_type": sort_type,
        }
        if subreddit:
            params["subreddit"] = subreddit
        if before is not None:
            params["before"] = before

        try:
            batch = _fetch_page(kind, params)
        except Exception as exc:
            logger.warning("PullPush %s search failed for %r: %s", kind, query, exc)
            break

        if not batch:
            break

        for item in batch:
            yield item
            collected += 1
            if collected >= max_items:
                return

        last_created = batch[-1].get("created_utc")
        if last_created is None or len(batch) < size:
            break
        before = int(last_created)
        time.sleep(_SLEEP_BETWEEN)


def submission_to_raw(item: dict, *, default_subreddit: str = "all") -> dict:
    """Convert a PullPush submission to Reddit normalizer input."""
    title = item.get("title") or ""
    body = item.get("selftext") or ""
    return {
        "id": item.get("id") or item.get("name", ""),
        "title": title,
        "selftext": body if body else title,
        "score": item.get("score", 0),
        "created_utc": item.get("created_utc"),
        "author": item.get("author") or "[deleted]",
        "subreddit": item.get("subreddit") or default_subreddit,
        "permalink": item.get("permalink") or item.get("url") or "",
        "num_comments": item.get("num_comments", 0),
        "post_type": "post",
    }


def comment_to_raw(item: dict) -> dict:
    """Convert a PullPush comment to Reddit normalizer input."""
    return {
        "id": item.get("id") or item.get("name", ""),
        "body": item.get("body") or "",
        "score": item.get("score", 0),
        "created_utc": item.get("created_utc"),
        "author": item.get("author") or "[deleted]",
        "subreddit": item.get("subreddit") or "unknown",
        "permalink": item.get("permalink") or "",
        "num_comments": None,
        "post_type": "comment",
        "parent_post_title": item.get("link_title") or item.get("title"),
    }
