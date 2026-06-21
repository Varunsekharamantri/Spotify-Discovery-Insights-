"""
scrapers/appstore_scraper.py
─────────────────────────────
Scrapes Spotify reviews from the Apple App Store using Apple's
public Review RSS/JSON API — no third-party library or API key required.

Endpoints used (no auth required, public):
  1. iTunes RSS Feed (JSON):
     https://itunes.apple.com/rss/customerreviews/id={app_id}/sortBy=mostRecent/json
     → Returns up to 500 reviews per country (50 per page, 10 pages max)

  2. App Store Review API (unofficial but stable):
     https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json

Spotify iOS App ID: 324684580
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from models import RawDocument, SourceType
from normalizer import normalize

logger = logging.getLogger(__name__)

_BASE_URL = (
    "https://itunes.apple.com/{country}/rss/customerreviews"
    "/page={page}/id={app_id}/sortby=mostrecent/json"
)
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}
_MAX_PAGE = 10           # iTunes RSS only goes to page 10 (500 reviews total)
_PAGE_SLEEP = 1.0        # seconds between page requests


class AppStoreScraper:
    """
    Fetches App Store reviews for Spotify (iOS) via Apple's public
    RSS/JSON feed. No API key required.
    """

    def __init__(
        self,
        app_id: str | None = None,
        country: str | None = None,
        max_reviews: int | None = None,
    ):
        self.app_id      = app_id      or settings.appstore_app_id
        self.country     = country     or settings.appstore_country
        self.max_reviews = max_reviews or settings.max_reviews_per_source

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=2, max=30))
    def _fetch_page(self, page: int) -> list[dict]:
        """
        Fetches a single RSS page from Apple's review endpoint.
        Returns a list of raw review entry dicts.
        """
        url = _BASE_URL.format(
            country=self.country,
            page=page,
            app_id=self.app_id,
        )
        resp = requests.get(url, headers=_HEADERS, timeout=15)
        resp.raise_for_status()

        data = resp.json()
        feed = data.get("feed", {})
        entries = feed.get("entry", [])

        # The first entry is always the app metadata — skip it
        if entries and "im:name" in entries[0]:
            entries = entries[1:]

        return entries

    def _parse_entry(self, entry: dict) -> Optional[dict]:
        """
        Parses a raw iTunes RSS entry dict into our normalizer format.
        iTunes RSS entry structure (relevant fields):
          entry["id"]["label"]                 → review ID
          entry["title"]["label"]              → review title
          entry["content"]["label"]            → review body text
          entry["im:rating"]["label"]          → star rating (1-5)
          entry["updated"]["label"]            → ISO 8601 date
          entry["author"]["name"]["label"]     → username
          entry["im:version"]["label"]         → app version
          entry["im:voteSum"]["label"]         → helpful votes
        """
        try:
            review_id   = str(entry.get("id",          {}).get("label", ""))
            title       = entry.get("title",            {}).get("label", "")
            text_body   = entry.get("content",          {}).get("label", "")
            rating_str  = entry.get("im:rating",        {}).get("label", "")
            date_str    = entry.get("updated",          {}).get("label", "")
            author      = entry.get("author",           {}).get("name", {}).get("label", "")
            version     = entry.get("im:version",       {}).get("label", "")
            helpful     = entry.get("im:voteSum",       {}).get("label", "0")

            # Combine title + body for richer text
            full_text = f"{title}. {text_body}".strip(". ").strip()
            if len(full_text) < 10:
                return None

            try:
                rating = int(rating_str)
            except (ValueError, TypeError):
                rating = None

            try:
                ts = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                ts = datetime.now(timezone.utc)

            try:
                helpful_count = int(helpful)
            except (ValueError, TypeError):
                helpful_count = 0

            return {
                "id":           review_id,
                "review":       full_text,
                "title":        title,
                "rating":       rating,
                "date":         ts,
                "userName":     author,
                "version":      version,
                "helpful_vote_sum": helpful_count,
            }
        except Exception as exc:
            logger.debug("AppStoreScraper: failed to parse entry — %s", exc)
            return None

    def scrape(self) -> list[RawDocument]:
        """
        Paginates through up to 10 pages of App Store reviews
        and returns normalised RawDocument objects.
        """
        logger.info(
            "AppStoreScraper: fetching up to %d reviews via Apple RSS API "
            "(country=%s, app_id=%s)",
            self.max_reviews, self.country, self.app_id,
        )

        all_raw: list[dict] = []
        remaining = min(self.max_reviews, _MAX_PAGE * 50)   # 50 per page max

        for page in range(1, _MAX_PAGE + 1):
            if len(all_raw) >= remaining:
                break

            try:
                entries = self._fetch_page(page)
            except Exception as exc:
                logger.warning("AppStoreScraper: page %d failed — %s", page, exc)
                break

            if not entries:
                logger.info("AppStoreScraper: no more entries at page %d", page)
                break

            for entry in entries:
                parsed = self._parse_entry(entry)
                if parsed:
                    all_raw.append(parsed)

            logger.debug("AppStoreScraper: page %d → %d reviews so far", page, len(all_raw))
            time.sleep(_PAGE_SLEEP)

        # Also try additional countries to get more volume
        extra_countries = ["gb", "au", "ca", "in"]
        for country in extra_countries:
            if len(all_raw) >= self.max_reviews:
                break
            logger.info("AppStoreScraper: fetching extra reviews from country=%s", country)
            for page in range(1, 6):   # 5 pages per extra country
                if len(all_raw) >= self.max_reviews:
                    break
                try:
                    url = _BASE_URL.format(country=country, page=page, app_id=self.app_id)
                    resp = requests.get(url, headers=_HEADERS, timeout=15)
                    resp.raise_for_status()
                    data = resp.json()
                    entries = data.get("feed", {}).get("entry", [])[1:]  # skip metadata
                    for entry in entries:
                        parsed = self._parse_entry(entry)
                        if parsed:
                            # Adjust ID to include country to avoid cross-country dedup collisions
                            parsed["id"] = f"{country}_{parsed['id']}"
                            all_raw.append(parsed)
                    time.sleep(_PAGE_SLEEP)
                except Exception as exc:
                    logger.debug("AppStoreScraper: extra country %s page %d failed — %s", country, page, exc)
                    break

        logger.info("AppStoreScraper: fetched %d raw reviews total", len(all_raw))

        documents: list[RawDocument] = []
        for raw in all_raw[: self.max_reviews]:
            doc = normalize(SourceType.APPSTORE, raw)
            if doc is not None:
                documents.append(doc)

        logger.info(
            "AppStoreScraper: %d valid documents after normalisation",
            len(documents),
        )
        return documents
