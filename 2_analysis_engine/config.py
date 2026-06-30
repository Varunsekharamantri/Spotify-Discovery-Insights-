from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[
            str(Path(__file__).parent / ".env"),
            str(Path(__file__).parent / "../.env"),
        ],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = ""
    demo_api_token: str = ""          # reserved: optional Bearer token for protected endpoints
    api_host: str = "0.0.0.0"
    api_port: int = 8080
    log_level: str = "INFO"


settings = Settings()
