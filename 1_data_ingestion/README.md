# Phase 1 — Data Ingestion Layer

> **Part of**: NL Spotify — AI-Powered Discovery Engine (Agentic RAG)  
> **Goal**: Collect ~8,000–10,000 normalised user feedback documents from 5 sources and stage them for RAG indexing in Phase 2.

---

## Architecture

```
5 Raw Sources
  ├── 🍎 Apple App Store (app-store-scraper)
  ├── 🤖 Google Play Store (google-play-scraper)
  ├── 👽 Reddit (PRAW)
  ├── 💬 Spotify Community Forum (Apify + BeautifulSoup fallback)
  └── 🐦 Twitter/X (Tweepy API v2 + Apify fallback)
            │
            ▼ (per-source normalizer)
  Standardised JSON Schema → Deduplication (MD5 hash) → Language Filter (EN only)
            │
            ▼
  SQLite Staging DB (./data/staging.db)
            │
            ▼
  FastAPI REST API (GET /api/export → Phase 2)
```

---

## File Structure

```
1_data_ingestion/
├── .env.example            ← Copy to .env and fill in API keys
├── requirements.txt        ← All Python dependencies
├── config.py               ← Centralised settings (pydantic-settings)
├── models.py               ← Pydantic data models (RawDocument, StagedDocument, etc.)
├── normalizer.py           ← Per-source normalisation + sentiment + language detection
├── database.py             ← SQLite staging store (SQLAlchemy)
├── main.py                 ← FastAPI server (ingestion API)
├── run_ingestion.py        ← CLI runner (runs all scrapers, shows rich progress UI)
├── n8n_workflow.json       ← Import into n8n for scheduled + webhook-triggered ingestion
├── scrapers/
│   ├── __init__.py
│   ├── appstore_scraper.py   ← Apple App Store
│   ├── playstore_scraper.py  ← Google Play Store
│   ├── reddit_scraper.py     ← Reddit (PRAW)
│   ├── forum_scraper.py      ← Spotify Community Forum
│   └── twitter_scraper.py    ← Twitter/X
└── data/                   ← Created automatically (SQLite DB + logs)
```

---

## Quick Start

### 1. Install dependencies

```powershell
cd "c:\Users\admin\OneDrive\Desktop\Varun Files\NL Spotify\1_data_ingestion"
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API keys

```powershell
Copy-Item .env.example .env
# Now edit .env with your credentials:
#   - REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET  (from reddit.com/prefs/apps)
#   - TWITTER_BEARER_TOKEN                    (from developer.twitter.com)
#   - APIFY_API_TOKEN                         (from console.apify.com — optional but recommended)
```

> **Note**: App Store and Play Store scrapers require **no API key**.  
> Reddit is essential. Twitter + Apify are optional but increase coverage.

### 3. Run scrapers (CLI — simplest approach)

```powershell
# Run all 5 sources
python run_ingestion.py

# Run specific sources only
python run_ingestion.py --sources reddit appstore playstore

# Dry run (scrape but don't save)
python run_ingestion.py --dry-run
```

### 4. Start the API server (for n8n integration)

```powershell
python main.py
# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 5. Import n8n workflow

1. Open your n8n instance
2. Go to **Workflows → Import**
3. Upload `n8n_workflow.json`
4. Set the env var `SLACK_WEBHOOK_URL` (optional notification)
5. Activate the workflow — it will run every 6 hours automatically

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check, returns total doc count |
| `POST` | `/api/ingest` | Accept batch of normalised documents |
| `GET` | `/api/stats` | Ingestion statistics (by source, sentiment, date range) |
| `GET` | `/api/documents` | Paginated document list (filter by source/sentiment) |
| `GET` | `/api/export` | Export documents not yet sent to Phase 2 |
| `POST` | `/api/mark-sent` | Mark documents as processed by Phase 2 |

**Interactive docs**: http://localhost:8000/docs

---

## Normalised Document Schema

Every document, regardless of source, is stored in this format:

```json
{
  "id": 42,
  "source": "reddit",
  "external_id": "abc123",
  "url": "https://reddit.com/r/spotify/...",
  "text": "I hate how Spotify keeps playing the same 50 songs...",
  "title": "Why is Spotify's algorithm so bad?",
  "author": "user123",
  "timestamp": "2026-01-15T10:30:00Z",
  "sentiment": "negative",
  "language": "en",
  "content_hash": "d41d8cd98f00b204e9800998ecf8427e",
  "metadata": {
    "subreddit": "spotify",
    "upvotes": 142,
    "num_comments": 38,
    "post_type": "post"
  },
  "ingested_at": "2026-06-17T08:00:00Z",
  "sent_to_rag": false
}
```

---

## Expected Output Volume

| Source | Target | Notes |
|---|---|---|
| App Store | ~2,000 reviews | iOS only, English |
| Play Store | ~2,000 reviews | Android, paginated |
| Reddit | ~2,000 posts+comments | 5 subreddits + search |
| Forums | ~1,000 posts | Spotify Community |
| Twitter | ~1,000 tweets | API v2 Basic tier |
| **Total** | **~8,000–10,000** | After dedup + EN filter |

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `reddit_client_id` not set | Create an app at reddit.com/prefs/apps (Script type) |
| Twitter returns 0 tweets | Basic tier = 7-day lookback. Try Apify token as fallback |
| Forum scraper returns nothing | Apify token missing; direct HTTP fallback activates automatically |
| `langdetect` gives wrong language | Install `langdetect` with `pip install langdetect` |
| SQLite locked | Only one process should write at a time; stop the API server before running CLI |

---

## Next Steps → Phase 2 / 3

Once the reviews are in `./data/staging.db`:

1. **Categorize (Phase 2)** — `tag_database_groq.py` batch-tags each review with
   theme, segment, frustration, and JTBD (this step used Groq Llama-3.1-8b).
2. **Analyze (Phase 3)** — `2_analysis_engine/` retrieves relevant reviews with
   local **TF-IDF** (no embeddings / vector DB) and the dashboard serves the
   **Claude (Opus 4.8)** insight reports.

No OpenAI embeddings or Pinecone are used — retrieval is local TF-IDF over SQLite.
