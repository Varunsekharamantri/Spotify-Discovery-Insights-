# Spotify Discovery Engine — AI Review Analysis

**Next Leap Fellowship · Part 1 Submission**

An AI system that ingests 4,225+ Spotify user reviews from 5 sources, retrieves relevant evidence via TF-IDF, and synthesises product insights using Groq (Llama 3.3-70B) — answering all 6 Part 1 research questions.

---

## How to Test the Workflow (Jury)

Visit the live URL → the dashboard shows **4,225 reviews already analyzed** from 5 platforms.

### Testing Flow

**1. Verify data sources are real** (sidebar → scroll down)
- Click **▶ RUN LIVE APP STORE FETCH** → 9 real reviews appear in ~3s from 3 live scrapers
- This proves the scrapers work and connect to actual platforms

**2. Review scraper definitions**
- Open GitHub repo → `/phase1_ingestion/scrapers/` 
- See all 5 dedicated scraper files (Python)
- Or hit `/api/scrapers` endpoint for a summary of what was collected

**3. Click each of the 6 tabs** to get fresh AI-generated insight reports:

| Tab | Research Question Answered |
|-----|---------------------------|
| **Discovery Barriers** | Why do users struggle to discover new music? |
| **Recommendation Pains** | What are the most common frustrations with recommendations? |
| **Listening Behaviors** | What listening behaviors are users trying to achieve? |
| **Repeat Listening** | What causes users to repeatedly listen to the same content? |
| **User Segments** | Which user segments experience different discovery challenges? |
| **Unmet Needs** | What unmet needs emerge consistently across reviews? |

Each tab runs the full AI pipeline in real time:
1. TF-IDF retrieval pulls the most relevant reviews from the 4,225-review corpus
2. Groq (Llama 3.3-70B) synthesises a structured insight report
3. Quantitative stats, key findings, and real user verbatims are returned

> **First tab may take 15–20 seconds** — the AI is reading thousands of reviews live. Subsequent tabs load faster.

---

## Data Flow & FAQ

### Q: Does live fetch data add to the database?
**No.** Live fetch (`/api/live-fetch`) is a demo showing real scrapers working **right now**. The data is not persisted. The **corpus** (4,225 reviews) was collected earlier and is the source of truth for all AI analysis.

### Q: Can I test individual scrapers?
**Yes, two ways:**

1. **Code review**: GitHub → `/phase1_ingestion/scrapers/` → inspect Python files
2. **Live fetch**: Hit `/api/live-fetch` endpoint to see 9 real reviews from the 3 key-free scrapers (App Store, Play Store, Reddit)
3. **Scraper summary**: Hit `/api/scrapers` endpoint to see what each of the 5 scrapers collected

```
┌─────────────────────────────────────────────────────────┐
│ 5 Scrapers (dedicated Python files)                     │
│  • appstore_scraper.py    → 521 reviews                 │
│  • playstore_scraper.py   → 1,334 reviews               │
│  • reddit_scraper.py      → 1,398 reviews               │
│  • forum_scraper.py       → 913 reviews                 │
│  • twitter_scraper.py     → 59 reviews                  │
└─────────────────────────────────────────────────────────┘
                           ↓
        [SQLite: phase1_ingestion/data/staging.db]
                  4,225 total reviews
                           ↓
        [TF-IDF + Groq Synthesis]
                           ↓
        [6 AI-Generated Insight Reports]
```

---

## Scraper Code & Evidence

Each scraper is a dedicated file. Jury can inspect:

| Source | File | Auth | Live Demo | Collected |
|--------|------|------|---|---|
| 🍎 Apple App Store | `appstore_scraper.py` | None | ✓ | 521 |
| ▶️ Google Play Store | `playstore_scraper.py` | None | ✓ | 1,334 |
| 🔴 Reddit | `reddit_scraper.py` + `pullpush_client.py` | Optional | ✓ | 1,398 |
| 💬 Spotify Community | `forum_scraper.py` | None | — | 913 |
| 🐦 Twitter / X | `twitter_scraper.py` | Yes | — | 59 |

**All in:** `phase1_ingestion/scrapers/`

---

## System Architecture

```
5 Sources → Phase 1 Ingestion → SQLite (19MB, 4,225 reviews)
                                       ↓
                              TF-IDF Retrieval (local, no vector DB)
                                       ↓
                           Groq · Llama 3.3-70B Synthesis
                                       ↓
                     6-Question AI Dashboard (FastAPI + HTML)
```

### Phase 1 — Data Ingestion
- 5 scrapers (App Store, Play Store, Reddit, Community Forum, Twitter)
- 4,225 reviews with metadata: source, sentiment, theme, segment, JTBD, frustration
- Deduplication via content hash at ingest time

### Phase 3 — AI Analysis Engine
- **Retrieval**: Local TF-IDF with domain-boosted terms
- **Synthesis**: Groq Llama 3.3-70B + extractive fallback
- **Verbatims**: Category-matched, de-duplicated, full-text quotes
- **Stats**: Live quantitative breakdowns from SQLite

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API | FastAPI + Uvicorn |
| Data store | SQLite — 19MB, 4,225 reviews |
| Retrieval | Local TF-IDF (no Pinecone / OpenAI needed) |
| LLM | Groq · Llama 3.3-70B Versatile |
| Deployment | Render.com (persistent Python server) |

---

## Local Setup

```bash
git clone <repo-url>
cd NL-Spotify

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

echo "GROQ_API_KEY=your_key_here" > .env

cd phase3_analysis
uvicorn main:app --host 0.0.0.0 --port 8080

# Open http://localhost:8080
```

## API Endpoints

```
GET  /                    → Dashboard UI
GET  /health              → Corpus size + model info
GET  /api/sources         → Per-source review counts + samples
GET  /api/live-fetch      → 9 reviews from 3 key-free sources
GET  /api/scrapers        → Evidence of all 5 scrapers + corpus
GET  /api/query-types     → List all 6 research questions
POST /api/generate-report → Run AI analysis
```

**Query types:** `discovery_barriers` · `recommendation_frustrations` · `listening_behaviors` · `repeat_listening` · `user_segments` · `unmet_needs` · `full_report`
