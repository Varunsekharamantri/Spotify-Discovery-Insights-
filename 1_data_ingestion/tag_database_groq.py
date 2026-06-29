"""
tag_database_groq.py
───────────────────
Uses Groq API (llama-3.1-8b-instant) to batch tag reviews in the staging SQLite database.
Requires Groq_API_Key in the .env file.
"""

import os
import json
import sqlite3
import time
import sys
import logging
import requests
from pathlib import Path

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("tag_database_groq")

# Insert current directory to import config
sys.path.append(str(Path(__file__).resolve().parent))
from config import settings

API_URL = "https://api.groq.com/openai/v1/chat/completions"


def get_api_key() -> str:
    # Read from config settings or dotenv
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    key = os.getenv("Groq_API_Key")
    if not key:
        logger.error("Groq_API_Key not set in .env file.")
        sys.exit(1)
    return key


def get_untagged_rows_balanced(conn: sqlite3.Connection) -> list[dict]:
    """Retrieves a balanced set of untagged reviews to build a representative corpus."""
    cursor = conn.cursor()
    
    # We want a sample representing all platforms:
    # - Play Store: 400 rows
    # - Reddit: 400 rows
    # - Forums: 400 rows
    # - Twitter: 59 rows (all available)
    # - App Store: 207 rows (all remaining untagged)
    
    targets = {
        "playstore": 120,
        "reddit": 120,
        "forum": 120,
        "twitter": 59,
        "appstore": 100
    }
    
    all_rows = []
    for source, limit in targets.items():
        cursor.execute(
            "SELECT id, source, text FROM staged_documents WHERE is_tagged = 0 AND source = ? ORDER BY id DESC LIMIT ?",
            (source, limit)
        )
        columns = [col[0] for col in cursor.description]
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
        all_rows.extend(rows)
        logger.info("Found %d untagged rows for source '%s'", len(rows), source)
        
    return all_rows


def update_rows(conn: sqlite3.Connection, results: list[dict]) -> int:
    cursor = conn.cursor()
    updated = 0
    for res in results:
        doc_id = res.get("id")
        theme = res.get("theme")
        frustration = res.get("frustration")
        jtbd = res.get("jtbd")
        segment = res.get("segment")

        if doc_id is None:
            continue

        cursor.execute(
            """
            UPDATE staged_documents 
            SET theme = ?, frustration = ?, jtbd = ?, segment = ?, is_tagged = 1
            WHERE id = ?
            """,
            (theme, frustration, jtbd, segment, doc_id)
        )
        updated += cursor.rowcount
    conn.commit()
    return updated


def call_groq_api(api_key: str, batch: list[dict], retries: int = 3) -> list[dict]:
    schema_desc = """
    Return ONLY a JSON object with a single key "results" containing an array of objects.
    Each object must represent one of the provided reviews and have exactly these keys:
    - id (integer, matching the input id)
    - theme (string, must be one of: "algorithm", "ux", "audio_quality", "pricing", "social", "other")
    - frustration (string, must be one of: "repeating_songs", "shuffle_broken", "irrelevant_recommendations", "interface_bugs", "ad_annoyance", "none", "other")
    - jtbd (string, must be one of: "passive_mood_match", "active_discovery", "routine_listening", "social_sharing", "none", "other")
    - segment (string, must be one of: "passive_seeker", "active_curator", "routine_listener", "trend_follower", "ad_supported_listener", "other")
    """

    reviews_json = json.dumps([{"id": r["id"], "text": r["text"][:350]} for r in batch])

    prompt = f"""
    You are an automated review tagging assistant. Classify these Spotify reviews:
    
    Rules for fields:
    1. theme:
       - "algorithm" (recommendation accuracy, auto-play, daily mixes, radio playlists)
       - "ux" (navigation, app layout, crashing, offline playing bugs, search failure)
       - "audio_quality" (loudness, EQ, HiFi)
       - "pricing" (Premium cost, subscription features, free-tier limitations)
       - "social" (Friend feed, sharing, Blend playlist)
       - "other"
    2. frustration:
       - "repeating_songs" (playing the same tracks or artists too frequently)
       - "shuffle_broken" (shuffle plays same songs or seems non-random)
       - "irrelevant_recommendations" (recommends hated songs or wrong genres)
       - "interface_bugs" (crashing, freezing, offline bugs, search bugs)
       - "ad_annoyance" (too many ads on free tier, intrusive ads)
       - "none" (positive review, no complaints)
       - "other"
    3. jtbd (Job-To-Be-Done):
       - "passive_mood_match" (wants background music for studying/working/driving)
       - "active_discovery" (wants to find new artists or genres)
       - "routine_listening" (comfort listening to own liked tracks without bugs)
       - "social_sharing" (creating shared lists, listening with friends)
       - "none" (not enough detail)
       - "other"
    4. segment:
       - "passive_seeker" (wants discovery without effort, gets annoyed at repeat loops)
       - "active_curator" (power user building own custom lists, wants full control)
       - "routine_listener" (comfort listener playing same list daily, hates bugs)
       - "trend_follower" (listens to hits, new releases, trends)
       - "ad_supported_listener" (free tier user dealing with ads)
       - "other"

    Required JSON Output Schema:
    {schema_desc}

    Input reviews to classify:
    {reviews_json}
    """

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    }
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"}
    }

    for attempt in range(retries):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
            if response.status_code == 429:
                sleep_time = (attempt + 1) * 10
                logger.warning("Groq API rate limited (429). Sleeping for %d seconds...", sleep_time)
                time.sleep(sleep_time)
                continue
            
            response.raise_for_status()
            res_json = response.json()
            text_response = res_json["choices"][0]["message"]["content"]
            parsed = json.loads(text_response)
            
            if "results" in parsed:
                return parsed["results"]
            else:
                if isinstance(parsed, list):
                    return parsed
                raise ValueError("Response lacked 'results' key.")

        except Exception as e:
            logger.error("Attempt %d failed: %s", attempt + 1, e)
            if attempt == retries - 1:
                raise
            time.sleep(3)
    
    return []


def main():
    api_key = get_api_key()
    
    db_path = Path(__file__).resolve().parents[1] / "1_data_ingestion" / "data" / "staging.db"
    if not db_path.exists():
        logger.error("Database does not exist at: %s", db_path.resolve())
        sys.exit(1)

    logger.info("Opening database at %s...", db_path.resolve())
    conn = sqlite3.connect(db_path)
    
    try:
        # Check total remaining
        all_rows = get_untagged_rows_balanced(conn)
        total_remaining = len(all_rows)
        logger.info("Plan to tag %d balanced reviews in this session...", total_remaining)

        if total_remaining == 0:
            logger.info("No reviews left to tag!")
            return

        processed = 0
        batch_size = 15
        delay = 2.5  # 2.5s delay to stay comfortably below Groq's 30 RPM limit

        while processed < total_remaining:
            batch = all_rows[processed : processed + batch_size]
            if not batch:
                break

            logger.info(
                "Processing batch of %d reviews (%d/%d) (IDs %d to %d)...",
                len(batch), processed + len(batch), total_remaining, batch[0]["id"], batch[-1]["id"]
            )
            try:
                results = call_groq_api(api_key, batch)
                updated = update_rows(conn, results)
                processed += len(batch)
                logger.info(
                    "Successfully updated %d rows in SQLite. Total processed: %d/%d",
                    updated, processed, total_remaining
                )
            except Exception as e:
                logger.error("Failed to process batch: %s. Skipping this batch to continue.", e)
                # Skip to next batch
                processed += len(batch)
                time.sleep(5)

            # Rate limit delay
            if processed < total_remaining:
                time.sleep(delay)

    finally:
        conn.close()
        logger.info("Database connection closed.")


if __name__ == "__main__":
    main()
