# Spotify Discovery Engine — AI Review Analysis

**Next Leap Fellowship · Part 1 Submission**

An AI system that ingests 4,225+ Spotify user reviews from 5 sources, retrieves relevant evidence via TF-IDF, and synthesises product insights using Groq (Llama 3.3-70B) — answering all 6 Part 1 research questions.

---

## How to Test the Workflow (Jury)

Visit the live URL → the dashboard shows **4,225 reviews already analyzed** from 5 platforms.

**Click each of the 6 tabs** to get a fresh AI-generated insight report:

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
- App Store (Apple RSS API), Play Store (google-play-scraper), Reddit (PRAW + PullPush fallback), Community Forum (community.spotify.com), Twitter (Tweepy/Apify fallback)
- 4,225 reviews stored with: source, sentiment, theme, segment, JTBD, frustration category
- Deduplication via content hash at ingest time

### Phase 3 — AI Analysis Engine
- **Retrieval**: Local TF-IDF with domain-boosted terms (algorithm, discover, shuffle, repeat…)
- **Synthesis**: Groq Llama 3.3-70B with JSON output + extractive fallback if quota exceeded
- **Verbatims**: Category-matched, de-duplicated, full-text quotes per research question
- **Stats**: Every report embeds live quantitative breakdowns from SQLite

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

# Add Groq API key
echo "GROQ_API_KEY=your_key_here" > .env

# Start the server
cd phase3_analysis
uvicorn main:app --host 0.0.0.0 --port 8080

# Open http://localhost:8080
```

## API Reference

```
GET  /                    → Dashboard UI
GET  /health              → Corpus size + model info
GET  /api/query-types     → List all 6 research questions
POST /api/generate-report → Run AI analysis

Body: { "query_type": "discovery_barriers" }
```

**Query types:** `discovery_barriers` · `recommendation_frustrations` · `listening_behaviors` · `repeat_listening` · `user_segments` · `unmet_needs` · `full_report`
