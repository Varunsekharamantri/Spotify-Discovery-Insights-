"""
config.py
─────────
Centralised settings loaded from environment variables / .env file.
All other modules import from here — never read env vars directly.
"""

from __future__ import annotations

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Reddit ────────────────────────────────────────────────────
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "SpotifyDiscoveryBot/1.0"
    reddit_subreddits: str = "spotify,Music,hiphopheads,ifyoulikeblank,listentothis"

    # ── Twitter ───────────────────────────────────────────────────
    twitter_bearer_token: str = ""
    twitter_queries: str = (
        "spotify recommendations,spotify discovery,"
        "spotify playlist,new music spotify"
    )

    # ── Apify ─────────────────────────────────────────────────────
    apify_api_token: str = ""

    # ── App Store ─────────────────────────────────────────────────
    appstore_app_id: str = "324684580"
    appstore_country: str = "us"

    # ── Play Store ────────────────────────────────────────────────
    playstore_app_id: str = "com.spotify.music"
    playstore_lang: str = "en"
    playstore_country: str = "us"

    # ── Database ──────────────────────────────────────────────────
    database_path: str = "./data/staging.db"

    # ── FastAPI ───────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ── Ingestion limits ──────────────────────────────────────────
    max_reviews_per_source: int = 2000

    # ── Logging ───────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── Computed helpers ─────────────────────────────────────────
    @property
    def subreddit_list(self) -> list[str]:
        return [s.strip() for s in self.reddit_subreddits.split(",") if s.strip()]

    @property
    def twitter_query_list(self) -> list[str]:
        return [q.strip() for q in self.twitter_queries.split(",") if q.strip()]


# Module-level singleton — import this everywhere
settings = Settings()
