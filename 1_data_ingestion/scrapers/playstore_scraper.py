"""
scrapers/playstore_scraper.py
──────────────────────────────
Scrapes Spotify reviews from the Google Play Store using the
`google-play-scraper` Python package (no API key required).

Spotify Play Store ID: com.spotify.music
"""

from __future__ import annotations

import logging
import time

from google_play_scraper import Sort, reviews as gps_reviews
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from models import RawDocument, SourceType
from normalizer import normalize

logger = logging.getLogger(__name__)

# google-play-scraper caps at 200 per request; we paginate with continuation_token
_BATCH_SIZE = 200


class PlayStoreScraper:
    """
    Fetches Play Store reviews for Spotify (Android) and yields
    normalised RawDocument objects.
    Paginates automatically until max_reviews is reached.
    """

    def __init__(
        self,
        app_id: str | None = None,
        lang: str | None = None,
        country: str | None = None,
        max_reviews: int | None = None,
    ):
        self.app_id      = app_id      or settings.playstore_app_id
        self.lang        = lang        or settings.playstore_lang
        self.country     = country     or settings.playstore_country
        self.max_reviews = max_reviews or settings.max_reviews_per_source

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=30))
    def _fetch_page(
        self, count: int, continuation_token=None
    ) -> tuple[list[dict], object]:
        """Returns (reviews_list, next_continuation_token)."""
        result, token = gps_reviews(
            self.app_id,
            lang=self.lang,
            country=self.country,
            sort=Sort.NEWEST,
            count=count,
            continuation_token=continuation_token,
        )
        return result, token

    def scrape(self) -> list[RawDocument]:
        logger.info(
            "PlayStoreScraper: fetching up to %d reviews (lang=%s, country=%s)",
            self.max_reviews, self.lang, self.country,
        )

        all_raw: list[dict] = []
        continuation_token = None
        remaining = self.max_reviews

        while remaining > 0:
            batch_size = min(_BATCH_SIZE, remaining)
            try:
                batch, continuation_token = self._fetch_page(
                    batch_size, continuation_token
                )
            except Exception as exc:
                logger.error("PlayStoreScraper: page fetch failed — %s", exc)
                break

            if not batch:
                logger.info("PlayStoreScraper: no more reviews returned")
                break

            all_raw.extend(batch)
            remaining -= len(batch)
            logger.debug("PlayStoreScraper: fetched %d so far", len(all_raw))

            # Respect rate limits
            if continuation_token and remaining > 0:
                time.sleep(1.5)

        logger.info("PlayStoreScraper: fetched %d raw reviews", len(all_raw))

        documents: list[RawDocument] = []
        for raw in all_raw:
            doc = normalize(SourceType.PLAYSTORE, raw)
            if doc is not None:
                documents.append(doc)

        logger.info(
            "PlayStoreScraper: %d valid documents after normalisation",
            len(documents),
        )
        return documents
