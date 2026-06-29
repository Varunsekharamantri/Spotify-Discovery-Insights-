"""
scrapers/reddit_scraper.py
───────────────────────────
Scrapes Spotify-related posts and comments from Reddit using PRAW.

Targets:
  - Submissions (posts) matching music-discovery search terms
  - Top-level comments on those posts
  - Posts from relevant subreddits (r/spotify, r/Music, etc.)

No personal data is collected — only public posts.
"""

from __future__ import annotations

import logging
import time
from typing import Iterator

import praw
from praw.models import Comment, Submission
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from models import RawDocument, SourceType
from normalizer import normalize
from scrapers.pullpush_client import (
    comment_to_raw,
    iter_pullpush,
    submission_to_raw,
)

logger = logging.getLogger(__name__)

# Search queries targeting music-discovery pain points
_SEARCH_QUERIES = [
    "spotify recommendations bad",
    "spotify discover new music",
    "spotify algorithm same songs",
    "spotify discovery weekly",
    "why does spotify recommend same songs",
    "spotify playlist boring",
    "can't find new music spotify",
    "spotify music discovery feature",
]

# Minimum comment/post length to be worth storing
_MIN_TEXT_LEN = 30


class RedditScraper:
    """
    Collects Reddit posts and comments about Spotify music discovery.
    Uses PRAW (Python Reddit API Wrapper).
    """

    def __init__(self, max_per_source: int | None = None):
        self.max_per_source = max_per_source or settings.max_reviews_per_source
        self._reddit: praw.Reddit | None = None

    def _get_reddit(self) -> praw.Reddit:
        if self._reddit is None:
            self._reddit = praw.Reddit(
                client_id=settings.reddit_client_id,
                client_secret=settings.reddit_client_secret,
                user_agent=settings.reddit_user_agent,
                read_only=True,
            )
        return self._reddit

    # ── Post scrapers ────────────────────────────────────────────

    def _iter_subreddit_posts(
        self, subreddit_name: str, limit: int
    ) -> Iterator[dict]:
        """Yields raw dicts for top/hot posts in a subreddit."""
        reddit = self._get_reddit()
        sub = reddit.subreddit(subreddit_name)

        for post in sub.search(
            "spotify music discovery recommendations",
            sort="relevance",
            time_filter="year",
            limit=limit,
        ):
            if len(post.selftext) >= _MIN_TEXT_LEN:
                yield {
                    "id":           post.id,
                    "title":        post.title,
                    "selftext":     post.selftext,
                    "score":        post.score,
                    "created_utc":  post.created_utc,
                    "author":       str(post.author) if post.author else "[deleted]",
                    "subreddit":    subreddit_name,
                    "permalink":    post.permalink,
                    "num_comments": post.num_comments,
                    "post_type":    "post",
                }

    def _iter_search_results(self, query: str, limit: int) -> Iterator[dict]:
        """Yields raw dicts from a cross-subreddit search."""
        reddit = self._get_reddit()
        try:
            for post in reddit.subreddit("all").search(
                query,
                sort="relevance",
                time_filter="year",
                limit=limit,
            ):
                if len(post.selftext) < _MIN_TEXT_LEN:
                    continue
                yield {
                    "id":           post.id,
                    "title":        post.title,
                    "selftext":     post.selftext,
                    "score":        post.score,
                    "created_utc":  post.created_utc,
                    "author":       str(post.author) if post.author else "[deleted]",
                    "subreddit":    post.subreddit.display_name,
                    "permalink":    post.permalink,
                    "num_comments": post.num_comments,
                    "post_type":    "post",
                }
        except Exception as exc:
            logger.warning("Reddit search '%s' failed: %s", query, exc)

    def _iter_comments(
        self, submission: Submission, post_title: str
    ) -> Iterator[dict]:
        """
        Yields top-level comments from a submission.
        Skips 'moreComments' placeholders and very short comments.
        """
        submission.comments.replace_more(limit=0)  # skip MoreComments
        for comment in submission.comments[:20]:    # top 20 comments per post
            if isinstance(comment, Comment) and len(comment.body) >= _MIN_TEXT_LEN:
                yield {
                    "id":                comment.id,
                    "body":              comment.body,
                    "score":             comment.score,
                    "created_utc":       comment.created_utc,
                    "author":            str(comment.author) if comment.author else "[deleted]",
                    "subreddit":         str(comment.subreddit),
                    "permalink":         comment.permalink,
                    "num_comments":      None,
                    "post_type":         "comment",
                    "parent_post_title": post_title,
                }

    # ── PullPush archive fallback (no API key) ───────────────────

    def _scrape_via_pullpush(self) -> list[RawDocument]:
        """Collect Reddit posts/comments via the free PullPush archive API."""
        logger.info("RedditScraper: using PullPush archive (no Reddit API key)")
        raw_items: list[dict] = []
        seen_ids: set[str] = set()

        queries = _SEARCH_QUERIES[:5]
        per_query = max(40, self.max_per_source // max(len(queries), 1))

        for query in queries:
            for item in iter_pullpush("submission", query, max_items=per_query):
                raw = submission_to_raw(item)
                rid = str(raw.get("id", ""))
                if rid and rid not in seen_ids:
                    seen_ids.add(rid)
                    raw_items.append(raw)
            if len(raw_items) >= self.max_per_source:
                break

        if len(raw_items) < self.max_per_source // 2:
            for subreddit in settings.subreddit_list[:3]:
                for item in iter_pullpush(
                    "submission",
                    "spotify discovery recommendations algorithm",
                    subreddit=subreddit,
                    max_items=per_query // 2,
                ):
                    raw = submission_to_raw(item, default_subreddit=subreddit)
                    rid = str(raw.get("id", ""))
                    if rid and rid not in seen_ids:
                        seen_ids.add(rid)
                        raw_items.append(raw)

        comment_budget = min(400, self.max_per_source // 3)
        for query in queries[:3]:
            if comment_budget <= 0:
                break
            take = min(80, comment_budget)
            for item in iter_pullpush("comment", query, max_items=take):
                raw = comment_to_raw(item)
                rid = str(raw.get("id", ""))
                if rid and rid not in seen_ids:
                    seen_ids.add(rid)
                    raw_items.append(raw)
                    comment_budget -= 1

        documents: list[RawDocument] = []
        for raw in raw_items:
            doc = normalize(SourceType.REDDIT, raw)
            if doc is not None:
                documents.append(doc)

        return documents[: self.max_per_source]

    # ── Main entry point ─────────────────────────────────────────

    def scrape(self) -> list[RawDocument]:
        """
        Scrapes posts and comments from configured subreddits and
        search queries. Returns normalised RawDocument list.
        Falls back to PullPush when Reddit API credentials are missing.
        """
        if not settings.reddit_client_id:
            documents = self._scrape_via_pullpush()
            logger.info(
                "RedditScraper: %d valid documents via PullPush",
                len(documents),
            )
            return documents

        logger.info(
            "RedditScraper: starting (subreddits=%s)",
            settings.subreddit_list,
        )

        raw_items: list[dict] = []
        seen_ids: set[str] = set()  # avoid adding same post twice

        # ── Subreddit-level scraping ─────────────────────────────
        posts_per_sub = max(50, self.max_per_source // (len(settings.subreddit_list) * 2))
        for subreddit in settings.subreddit_list:
            try:
                for item in self._iter_subreddit_posts(subreddit, posts_per_sub):
                    if item["id"] not in seen_ids:
                        seen_ids.add(item["id"])
                        raw_items.append(item)
                time.sleep(1)  # rate limit buffer
            except Exception as exc:
                logger.warning("Subreddit %s failed: %s", subreddit, exc)

        # ── Cross-subreddit search ────────────────────────────────
        results_per_query = max(30, self.max_per_source // (len(_SEARCH_QUERIES) * 3))
        for query in _SEARCH_QUERIES:
            for item in self._iter_search_results(query, results_per_query):
                if item["id"] not in seen_ids:
                    seen_ids.add(item["id"])
                    raw_items.append(item)
            time.sleep(1)

        # ── Comment collection on collected posts ─────────────────
        reddit = self._get_reddit()
        comment_count = 0
        for item in raw_items[:200]:           # limit which posts we fetch comments for
            if item["post_type"] != "post":
                continue
            try:
                submission = reddit.submission(id=item["id"])
                for comment in self._iter_comments(submission, item["title"]):
                    if comment["id"] not in seen_ids:
                        seen_ids.add(comment["id"])
                        raw_items.append(comment)
                        comment_count += 1
                time.sleep(0.5)
            except Exception as exc:
                logger.debug("Comment fetch for %s failed: %s", item["id"], exc)

        logger.info(
            "RedditScraper: collected %d posts + %d comments",
            len([i for i in raw_items if i["post_type"] == "post"]),
            comment_count,
        )

        # ── Normalise ─────────────────────────────────────────────
        documents: list[RawDocument] = []
        for raw in raw_items:
            doc = normalize(SourceType.REDDIT, raw)
            if doc is not None:
                documents.append(doc)

        # Respect max limit
        documents = documents[: self.max_per_source]

        if not documents:
            logger.info("RedditScraper: PRAW returned nothing — trying PullPush")
            documents = self._scrape_via_pullpush()

        logger.info(
            "RedditScraper: %d valid documents after normalisation",
            len(documents),
        )
        return documents
