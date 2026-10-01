"""
tag_database.py
───────────────
Uses Google Gemini API (via HTTP requests) to batch tag reviews in the staging SQLite database.
Requires GEMINI_API_KEY environment variable.
"""

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
from pathlib import Path
import requests

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("tag_database")

# Insert current directory to import config
sys.path.append(str(Path(__file__).resolve().parent))
from config import settings

API_URL = "https://api.groq.com/openai/v1/chat/completions"
# Groq retired llama-3.1-8b-instant on 2026-08-16 (console.groq.com/docs/deprecations).
# Override with the GROQ_MODEL env var if this one is ever retired too.
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def get_api_key() -> str:
    # Check system environment (case-insensitive keys)
    key = os.getenv("Groq_API_Key")
    logger.info("Checked environment. Groq Key found: %s", "Yes" if key else "No")
    
    if not key:
        env_paths = [
            Path(__file__).resolve().parent / ".env",
            Path(__file__).resolve().parent.parent / ".env"
        ]
        for env_path in env_paths:
            logger.info("Checking file path: %s (exists: %s)", env_path.resolve(), env_path.exists())
            if env_path.exists():
                with open(env_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line_num, line in enumerate(f, 1):
                        line_stripped = line.strip()
                        if "=" in line_stripped:
                            k, v = line_stripped.split("=", 1)
                            if k.strip() == "Groq_API_Key":
                                key = v.strip().strip('"').strip("'")
                                logger.info("Found Groq key in %s on line %d", env_path.name, line_num)
                                break
                if key:
                    break

    if not key:
        logger.error("Groq_API_Key is not set. Please add it to your .env file.")
        sys.exit(1)
    return key


def get_untagged_rows(conn: sqlite3.Connection, limit: int) -> list[dict]:
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, source, text FROM staged_documents WHERE is_tagged = 0 LIMIT ?",
        (limit,)
    )
    columns = [col[0] for col in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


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
    # Construct the instruction and inputs
    schema_desc = """
    Return a JSON object with a single key "results" containing an array of objects.
    Each object must represent one of the provided reviews and have exactly these keys:
    - id (integer, matching the input id)
    - theme (string, must be one of: "algorithm", "ux", "audio_quality", "pricing", "social", "other")
    - frustration (string, must be one of: "repeating_songs", "shuffle_broken", "irrelevant_recommendations", "interface_bugs", "ad_annoyance", "none", "other")
    - jtbd (string, must be one of: "passive_mood_match", "active_discovery", "routine_listening", "social_sharing", "none", "other")
    - segment (string, must be one of: "passive_seeker", "active_curator", "routine_listener", "trend_follower", "ad_supported_listener", "other")
    """

    reviews_json = json.dumps([{"id": r["id"], "text": r["text"][:350]} for r in batch])

    prompt = f"""
    You are a classification system. Analyze the following Spotify reviews and classify them according to the rules below.
    
    Rules for fields:
    1. theme: What is the general topic?
       - "algorithm" (recommendations, playlist generation, autoplay, mixes)
       - "ux" (crashing, navigation, app layout, button behavior, offline sync, UI clutter)
       - "audio_quality" (loudness, EQ, HiFi)
       - "pricing" (Premium subscription, free ads, cost)
       - "social" (Blend, sharing, Friend Activity)
       - "other"
    2. frustration: What is their main complaint (if any)?
       - "repeating_songs" (playing/recommending the same songs or artists too frequently, loop/stuck behavior in recommendations, smart shuffle, autoplay, or radio playlists, lack of variety in recommendations)
       - "shuffle_broken" (normal library/playlist shuffle plays the same order or isn't random, excluding smart shuffle repetitive recommendation issues)
       - "irrelevant_recommendations" (recommends songs they hate or wrong genre, unrelated to repetition)
       - "interface_bugs" (app crashes, won't load, search is broken, offline sync fails)
       - "ad_annoyance" (too many ads on free tier, intrusive ads)
       - "none" (review is positive, or has no frustration/complaint)
       - "other"
    3. jtbd: What job is the user trying to get done?
       - "passive_mood_match" (wants easy music for studying/working/driving matching a general vibe)
       - "active_discovery" (wants to actively find new artists, deep cuts, new genres)
       - "routine_listening" (wants to listen to their own library/liked songs without disruptions)
       - "social_sharing" (wants to share lists or listen with others)
       - "none" (not enough detail in review)
       - "other"
    4. segment: What user segment is this user?
       - "passive_seeker" (wants discovery but doesn't want to work for it, hates repeating loops)
       - "active_curator" (power user who builds custom playlists, wants total control over settings)
       - "routine_listener" (comfort listener, plays the same albums/artists daily, hates bugs)
       - "trend_follower" (listens to hits, new releases, TikTok trends)
       - "ad_supported_listener" (free tier user dealing with ads)
       - "other"

    IMPORTANT HEURISTIC:
    If a review mentions multiple issues and one of them is repeating/same songs, loop behavior, autoplay repetition, or smart shuffle repetition loops, you MUST classify the frustration as "repeating_songs". This takes precedence over other categories like "ux", "interface_bugs", "shuffle_broken", "irrelevant_recommendations", or "none".

    Required JSON Output Schema:
    {schema_desc}

    Input reviews to classify:
    {reviews_json}
    """

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"}
    }
    if MODEL.startswith("openai/gpt-oss"):
        payload["reasoning_effort"] = "low"  # keep the token budget for the answer

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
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
                logger.warning("Response lacked 'results' key. Attempting to parse raw list.")
                if isinstance(parsed, list):
                    return parsed
                raise ValueError("Could not parse results from response")

        except Exception as e:
            logger.error("Attempt %d failed: %s", attempt + 1, e)
            if attempt == retries - 1:
                raise
            time.sleep(3)
    
    return []


def main():
    parser = argparse.ArgumentParser(description="Tag staging database reviews using Gemini")
    parser.add_argument("--batch-size", type=int, default=35, help="Number of reviews per API request")
    parser.add_argument("--limit", type=int, default=0, help="Total maximum reviews to tag in this run (0 for all)")
    parser.add_argument("--delay", type=float, default=4.0, help="Delay in seconds between API requests (to avoid rate limits)")
    parser.add_argument("--force", action="store_true", help="Force retagging of all reviews by resetting is_tagged = 0 first")
    args = parser.parse_args()

    api_key = get_api_key()
    
    # Resolve DB path absolutely based on this file's location to avoid CWD bugs
    db_path = Path(__file__).resolve().parent / "data" / "staging.db"
    if not db_path.exists():
        logger.error("Staging database does not exist at: %s", db_path.resolve())
        sys.exit(1)

    logger.info("Opening database at %s...", db_path.resolve())
    conn = sqlite3.connect(db_path)
    
    try:
        cursor = conn.cursor()
        
        if args.force:
            logger.info("Force flag set. Resetting is_tagged = 0 for all reviews...")
            cursor.execute("UPDATE staged_documents SET theme = NULL, frustration = NULL, jtbd = NULL, segment = NULL, is_tagged = 0")
            conn.commit()
            
        # Check total remaining
        cursor.execute("SELECT COUNT(*) FROM staged_documents WHERE is_tagged = 0")
        total_remaining = cursor.fetchone()[0]
        logger.info("Total untagged reviews in database: %d", total_remaining)

        if total_remaining == 0:
            logger.info("No reviews left to tag!")
            return

        to_process = total_remaining if args.limit <= 0 else min(args.limit, total_remaining)
        logger.info("Plan to tag %d reviews in this session...", to_process)

        processed = 0
        while processed < to_process:
            batch_limit = min(args.batch_size, to_process - processed)
            batch = get_untagged_rows(conn, batch_limit)
            if not batch:
                break

            logger.info("Processing batch of %d reviews (IDs %d to %d)...", len(batch), batch[0]["id"], batch[-1]["id"])
            try:
                results = call_groq_api(api_key, batch)
                updated = update_rows(conn, results)
                processed += len(batch)
                logger.info("Successfully updated %d rows in SQLite. Total processed: %d/%d", updated, processed, to_process)
            except Exception as e:
                logger.error("Failed to process batch: %s. Skipping this batch to continue.", e)
                # Mark as skipped or just pass (we can try again next run)
                # To prevent infinite loop on persistent failure:
                # We can mark them as processed with 'error' tags if needed, or simply break.
                # For safety, let's sleep and break.
                time.sleep(5)
                break

            # Rate limit mitigation
            if processed < to_process:
                time.sleep(args.delay)

    finally:
        conn.close()
        logger.info("Database connection closed.")


if __name__ == "__main__":
    main()
