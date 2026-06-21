"""
scrapers/__init__.py
─────────────────────
Expose all scraper classes from a single import.
"""

from .appstore_scraper  import AppStoreScraper
from .playstore_scraper import PlayStoreScraper
from .reddit_scraper    import RedditScraper
from .forum_scraper     import ForumScraper
from .twitter_scraper   import TwitterScraper

__all__ = [
    "AppStoreScraper",
    "PlayStoreScraper",
    "RedditScraper",
    "ForumScraper",
    "TwitterScraper",
]
