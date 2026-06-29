"""
scrapers/forum_scraper.py
──────────────────────────
Scrapes the Spotify Community Forum (community.spotify.com) using:
  1. Apify "Website Content Crawler" actor (primary — handles JS-rendered pages)
  2. Direct HTTP requests + BeautifulSoup (fallback for static pages)

Targets the "Music" and "Spotify" categories of the community forum.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import requests
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from models import RawDocument, SourceType
from normalizer import normalize
from scrapers.pullpush_client import iter_pullpush, submission_to_raw

logger = logging.getLogger(__name__)

# Community help / support discussions (Spotify Community is bot-blocked at 403)
_FORUM_SUBREDDITS = [
    "spotifyhelp",
    "truespotify",
    "SpotifyPlaylists",
    "spotify",
]

_FORUM_QUERIES = [
    "discover weekly not working",
    "recommendations same songs",
    "can't find new music",
    "algorithm broken",
    "playlist suggestions bad",
    "music discovery help",
]

# Used only when Apify token is configured (direct HTTP is blocked at 403)
_FORUM_SECTIONS = [
    "https://community.spotify.com/t5/Content-Questions/bd-p/Content_Questions",
    "https://community.spotify.com/t5/Music/bd-p/Music",
    "https://community.spotify.com/t5/Ongoing-Issues/bd-p/ongoing_issues",
]

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

_REQUEST_TIMEOUT = 15  # seconds


class ForumScraper:
    """
    Scrapes the Spotify Community Forum.
    Tries Apify actor first; falls back to direct HTTP scraping.
    """

    def __init__(self, max_posts: int | None = None):
        self.max_posts = max_posts or settings.max_reviews_per_source

    # ── Apify actor approach (primary) ───────────────────────────

    def _scrape_via_apify(self) -> list[dict]:
        """
        Uses Apify's Website Content Crawler to scrape the forum.
        Returns list of raw post dicts.
        """
        if not settings.apify_api_token:
            logger.info("ForumScraper: no Apify token, skipping Apify")
            return []

        try:
            from apify_client import ApifyClient
        except ImportError:
            logger.warning("apify-client not installed — skipping Apify scraper")
            return []

        client = ApifyClient(settings.apify_api_token)
        actor_input = {
            "startUrls": [{"url": url} for url in _FORUM_SECTIONS],
            "maxCrawlPages": min(self.max_posts, 500),
            "maxCrawlDepth": 2,
            "crawlerType": "playwright:adaptive",
            "htmlTransformer": "readableText",
            "includeUrlGlobs": ["https://community.spotify.com/t5/*"],
            "excludeUrlGlobs": [],
        }

        logger.info("ForumScraper: starting Apify actor run")
        run = client.actor("apify/website-content-crawler").call(run_input=actor_input)

        items = []
        for item in client.dataset(run["defaultDatasetId"]).iterate_items():
            text = item.get("text") or item.get("markdown") or ""
            if len(text.strip()) < 30:
                continue
            items.append({
                "id":           item.get("id") or item.get("url", ""),
                "body":         text.strip(),
                "title":        item.get("title"),
                "url":          item.get("url"),
                "author":       item.get("metadata", {}).get("author"),
                "timestamp":    item.get("metadata", {}).get("datePublished")
                                or datetime.now(timezone.utc).isoformat(),
                "forum_name":   "Spotify Community",
                "thread_title": item.get("title"),
                "post_position": 1,
            })

        logger.info("ForumScraper: Apify returned %d items", len(items))
        return items

    # ── Direct HTTP fallback ─────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=20))
    def _fetch_page(self, url: str) -> Optional[BeautifulSoup]:
        """Fetches a URL and returns a BeautifulSoup object, or None on error."""
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=_REQUEST_TIMEOUT)
            resp.raise_for_status()
            return BeautifulSoup(resp.text, "lxml")
        except Exception as exc:
            logger.warning("ForumScraper: fetch failed for %s — %s", url, exc)
            return None

    def _parse_thread_list(self, soup: BeautifulSoup, section_url: str) -> list[str]:
        """
        Parses a forum section page and returns thread URLs.
        Spotify Community uses Lithium / Khoros platform.
        """
        thread_links = []
        # Thread titles are in <a class="page-link lia-link-navigation...">
        for link in soup.select("a.page-link, a.lia-link-navigation"):
            href = link.get("href", "")
            if "/t5/" in href and "/td-p/" in href:
                full_url = (
                    href if href.startswith("http")
                    else "https://community.spotify.com" + href
                )
                thread_links.append(full_url)
        return list(set(thread_links))

    def _parse_thread_posts(
        self, soup: BeautifulSoup, thread_url: str, thread_title: str
    ) -> list[dict]:
        """Extracts posts from a single forum thread page."""
        posts = []
        # Posts live in <div class="lia-message-body-content">
        for idx, msg_div in enumerate(
            soup.select("div.lia-message-body-content, div.message-content"), start=1
        ):
            text = msg_div.get_text(separator=" ", strip=True)
            if len(text) < 30:
                continue

            # Try to find author & timestamp from surrounding elements
            author_tag = msg_div.find_previous(
                class_=lambda c: c and "login-link" in c
            ) if msg_div else None
            time_tag = msg_div.find_previous("span", class_=lambda c: c and "timestamp" in (c or ""))

            posts.append({
                "id":            f"{thread_url}#post-{idx}",
                "body":          text,
                "title":         thread_title if idx == 1 else None,
                "url":           thread_url,
                "author":        author_tag.get_text(strip=True) if author_tag else None,
                "timestamp":     time_tag.get("title") if time_tag else None,
                "forum_name":    "Spotify Community",
                "thread_title":  thread_title,
                "post_position": idx,
            })
        return posts

    def _scrape_direct(self) -> list[dict]:
        """
        Direct HTTP fallback scraper.
        Crawls section pages → thread pages → post content.
        """
        all_posts: list[dict] = []

        for section_url in _FORUM_SECTIONS:
            if len(all_posts) >= self.max_posts:
                break

            section_soup = self._fetch_page(section_url)
            if not section_soup:
                continue

            thread_urls = self._parse_thread_list(section_soup, section_url)
            logger.debug(
                "ForumScraper (direct): found %d threads in %s",
                len(thread_urls), section_url,
            )

            for thread_url in thread_urls[:30]:  # max 30 threads per section
                if len(all_posts) >= self.max_posts:
                    break

                thread_soup = self._fetch_page(thread_url)
                if not thread_soup:
                    continue

                # Extract thread title
                title_tag = thread_soup.find("h1", class_=lambda c: c and "page-title" in (c or ""))
                thread_title = title_tag.get_text(strip=True) if title_tag else "Spotify Community Thread"

                posts = self._parse_thread_posts(thread_soup, thread_url, thread_title)
                all_posts.extend(posts)

                time.sleep(1.5)  # polite crawling

            time.sleep(2)

        logger.info("ForumScraper (direct): collected %d raw posts", len(all_posts))
        return all_posts

    # ── Main entry point ─────────────────────────────────────────

    def _scrape_via_pullpush(self) -> list[dict]:
        """
        Spotify Community blocks direct scraping (403).
        Collect community-style help threads from Reddit archive instead.
        """
        posts: list[dict] = []
        seen: set[str] = set()
        per_query = max(25, self.max_posts // max(len(_FORUM_QUERIES[:4]), 1))

        for query in _FORUM_QUERIES[:4]:
            for item in iter_pullpush("submission", query, max_items=per_query):
                raw = submission_to_raw(item)
                key = str(raw.get("id", ""))
                if not key or key in seen:
                    continue
                seen.add(key)
                posts.append({
                    "id":           key,
                    "body":         raw.get("selftext") or raw.get("title", ""),
                    "title":        raw.get("title"),
                    "url":          f"https://www.reddit.com{raw.get('permalink', '')}",
                    "author":       raw.get("author"),
                    "timestamp":    datetime.fromtimestamp(
                        float(raw.get("created_utc") or 0), tz=timezone.utc
                    ).isoformat(),
                    "forum_name":   "Spotify Community (Reddit proxy)",
                    "thread_title": raw.get("title"),
                    "post_position": 1,
                })
            if len(posts) >= self.max_posts:
                break

        logger.info("ForumScraper (PullPush): collected %d community posts", len(posts))
        return posts

    # ── Main entry point ─────────────────────────────────────────

    def scrape(self) -> list[RawDocument]:
        """
        Collects community forum-style discussions.
        Primary path: PullPush Reddit archive (Spotify Community returns 403).
        """
        logger.info("ForumScraper: starting (max_posts=%d)", self.max_posts)

        raw_posts = self._scrape_via_pullpush()

        if settings.apify_api_token:
            apify_posts = self._scrape_via_apify()
            if apify_posts:
                raw_posts.extend(apify_posts)

        documents: list[RawDocument] = []
        for raw in raw_posts[: self.max_posts]:
            doc = normalize(SourceType.FORUM, raw)
            if doc is not None:
                documents.append(doc)

        logger.info(
            "ForumScraper: %d valid documents after normalisation",
            len(documents),
        )
        return documents
