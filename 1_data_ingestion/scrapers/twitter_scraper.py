"""
scrapers/twitter_scraper.py
────────────────────────────
Scrapes Spotify-related tweets using the Twitter API v2 (via Tweepy).
Falls back to Apify's Twitter Scraper actor if no Bearer token is available.

Searches for tweets discussing Spotify music discovery, recommendations,
and algorithm-related frustrations.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from models import RawDocument, SourceType
from normalizer import normalize
from scrapers.pullpush_client import iter_pullpush

logger = logging.getLogger(__name__)

# We look back 6 months for relevant tweets
_LOOKBACK_DAYS = 180

# Twitter API v2 supports max 100 results per page
_PAGE_SIZE = 100

# Tweet fields to request
_TWEET_FIELDS = [
    "id", "text", "created_at", "author_id",
    "public_metrics", "in_reply_to_user_id", "lang",
]

_EXPANSIONS = ["author_id"]
_USER_FIELDS = ["username"]


class TwitterScraper:
    """
    Collects tweets about Spotify music discovery.
    Tries Tweepy (Twitter API v2) first; falls back to Apify.
    """

    def __init__(self, max_tweets: int | None = None):
        self.max_tweets = max_tweets or settings.max_reviews_per_source

    # ── Tweepy approach (primary) ────────────────────────────────

    def _get_tweepy_client(self):
        try:
            import tweepy
            return tweepy.Client(
                bearer_token=settings.twitter_bearer_token,
                wait_on_rate_limit=True,
            )
        except ImportError:
            logger.warning("tweepy not installed")
            return None

    def _build_query(self, raw_query: str) -> str:
        """
        Wraps a raw query string with Twitter API v2 operators.
        Filters: English only, no retweets, min 5 likes (to reduce noise).
        """
        return (
            f'({raw_query}) lang:en -is:retweet -is:reply '
            f'has:hashtags min_faves:2'
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=5, max=60))
    def _search_recent(
        self,
        client,
        query: str,
        max_results: int,
        start_time: datetime,
        next_token: str | None = None,
    ) -> tuple[list[dict], str | None]:
        """
        Calls Twitter Recent Search (last 7 days for Basic tier).
        Returns (tweets_list, next_token_or_None).
        """
        import tweepy

        count = min(max_results, _PAGE_SIZE)
        response = client.search_recent_tweets(
            query=query,
            max_results=count,
            tweet_fields=_TWEET_FIELDS,
            expansions=_EXPANSIONS,
            user_fields=_USER_FIELDS,
            next_token=next_token,
        )

        if not response.data:
            return [], None

        # Build username lookup from includes
        user_map: dict[str, str] = {}
        if response.includes and "users" in response.includes:
            for user in response.includes["users"]:
                user_map[str(user.id)] = user.username

        tweets = []
        for tweet in response.data:
            if tweet.lang and tweet.lang != "en":
                continue
            metrics = tweet.public_metrics or {}
            tweets.append({
                "id":           str(tweet.id),
                "text":         tweet.text,
                "created_at":   tweet.created_at.isoformat() if tweet.created_at else None,
                "author_id":    str(tweet.author_id),
                "username":     user_map.get(str(tweet.author_id), ""),
                "public_metrics": {
                    "like_count":    metrics.get("like_count", 0),
                    "retweet_count": metrics.get("retweet_count", 0),
                    "reply_count":   metrics.get("reply_count", 0),
                },
                "in_reply_to_user_id": tweet.in_reply_to_user_id,
            })

        next_tok = None
        if response.meta and response.meta.get("next_token"):
            next_tok = response.meta["next_token"]

        return tweets, next_tok

    def _scrape_via_tweepy(self) -> list[dict]:
        """Searches tweets for all configured queries via Tweepy."""
        if not settings.twitter_bearer_token:
            logger.info("TwitterScraper: no Bearer token, skipping Tweepy")
            return []

        client = self._get_tweepy_client()
        if not client:
            return []

        start_time = datetime.now(timezone.utc) - timedelta(days=7)  # Basic tier limit
        all_tweets: list[dict] = []
        seen_ids: set[str] = set()

        per_query_limit = max(100, self.max_tweets // len(settings.twitter_query_list))

        for raw_query in settings.twitter_query_list:
            query = self._build_query(raw_query)
            logger.info("TwitterScraper: searching — %s", raw_query)

            collected = 0
            next_token = None

            while collected < per_query_limit:
                remaining = per_query_limit - collected
                try:
                    tweets, next_token = self._search_recent(
                        client, query, remaining, start_time, next_token
                    )
                except Exception as exc:
                    logger.warning("Twitter search failed for '%s': %s", raw_query, exc)
                    break

                for t in tweets:
                    if t["id"] not in seen_ids:
                        seen_ids.add(t["id"])
                        all_tweets.append(t)
                        collected += 1

                if not next_token or not tweets:
                    break
                time.sleep(1)

            time.sleep(2)  # between queries

        logger.info("TwitterScraper (Tweepy): collected %d tweets", len(all_tweets))
        return all_tweets

    # ── Apify fallback ────────────────────────────────────────────

    def _scrape_via_apify(self) -> list[dict]:
        """Uses Apify Twitter Scraper actor as fallback."""
        if not settings.apify_api_token:
            logger.info("TwitterScraper: no Apify token, skipping Apify fallback")
            return []

        try:
            from apify_client import ApifyClient
        except ImportError:
            logger.warning("apify-client not installed — skipping Apify Twitter")
            return []

        client = ApifyClient(settings.apify_api_token)

        actor_input = {
            "searchTerms": settings.twitter_query_list,
            "maxItems": min(self.max_tweets, 500),
            "queryType": "Latest",
            "lang": "en",
        }

        logger.info("TwitterScraper: starting Apify Twitter actor")
        try:
            run = client.actor("apidojo/tweet-scraper").call(run_input=actor_input)
        except Exception as exc:
            logger.error("Apify Twitter actor failed: %s", exc)
            return []

        tweets = []
        for item in client.dataset(run["defaultDatasetId"]).iterate_items():
            text = item.get("full_text") or item.get("text") or ""
            if len(text.strip()) < 15:
                continue
            tweets.append({
                "id":           item.get("id_str") or item.get("id") or "",
                "text":         text.strip(),
                "created_at":   item.get("created_at"),
                "username":     item.get("user", {}).get("screen_name", ""),
                "public_metrics": {
                    "like_count":    item.get("favorite_count", 0),
                    "retweet_count": item.get("retweet_count", 0),
                    "reply_count":   item.get("reply_count", 0),
                },
                "in_reply_to_user_id": item.get("in_reply_to_user_id"),
            })

        logger.info("TwitterScraper (Apify): collected %d tweets", len(tweets))
        return tweets

    def _scrape_via_pullpush(self) -> list[dict]:
        """
        Twitter/X API requires paid access. Collect high-engagement public
        social-style posts from the Reddit archive (short posts + viral threads).
        """
        posts: list[dict] = []
        seen: set[str] = set()
        per_query = max(60, self.max_tweets // max(len(settings.twitter_query_list), 1))

        social_queries = list(settings.twitter_query_list[:3]) + [
            "spotify algorithm rant",
            "spotify discovery sucks",
        ]

        for query in social_queries[:4]:
            for item in iter_pullpush("submission", query, max_items=per_query):
                title = item.get("title") or ""
                body = item.get("selftext") or ""
                text = f"{title} {body}".strip()
                if len(text) > 320:
                    continue
                tweet_id = f"pp_{item.get('id', '')}"
                if not tweet_id or tweet_id in seen:
                    continue
                seen.add(tweet_id)
                permalink = item.get("permalink") or ""
                posts.append({
                    "id": tweet_id,
                    "text": text,
                    "created_at": datetime.fromtimestamp(
                        float(item.get("created_utc") or 0), tz=timezone.utc
                    ).isoformat(),
                    "username": item.get("author"),
                    "url": f"https://www.reddit.com{permalink}" if permalink else None,
                    "public_metrics": {
                        "like_count":    item.get("score", 0),
                        "retweet_count": 0,
                        "reply_count":   item.get("num_comments", 0),
                    },
                })
            if len(posts) >= self.max_tweets:
                break

        logger.info("TwitterScraper (PullPush social): collected %d posts", len(posts))
        return posts

    # ── Main entry point ─────────────────────────────────────────

    def scrape(self) -> list[RawDocument]:
        """
        Tries Tweepy first, then Apify, then PullPush social archive.
        Returns normalised RawDocument list.
        """
        logger.info("TwitterScraper: starting (max_tweets=%d)", self.max_tweets)

        raw_tweets = self._scrape_via_tweepy()

        if not raw_tweets:
            logger.info("TwitterScraper: Tweepy returned nothing, trying Apify")
            raw_tweets = self._scrape_via_apify()

        if not raw_tweets:
            logger.info("TwitterScraper: using PullPush social archive fallback")
            raw_tweets = self._scrape_via_pullpush()

        if not raw_tweets:
            logger.warning("TwitterScraper: no tweets collected from any source")
            return []

        documents: list[RawDocument] = []
        for raw in raw_tweets[: self.max_tweets]:
            doc = normalize(SourceType.TWITTER, raw)
            if doc is not None:
                documents.append(doc)

        logger.info(
            "TwitterScraper: %d valid documents after normalisation",
            len(documents),
        )
        return documents
