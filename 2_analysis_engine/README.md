# Phase 3 — Review Analysis API (Jury Demo)

Public demo endpoint for Deliverable #1.

## Quick start (local)

```powershell
cd "2_analysis_engine"
pip install -r requirements.txt
python main.py
```

Open **http://localhost:8080** — the jury demo UI.

API token (default): `demo-spotify-2026`

## How it works

1. **Retrieval** — tries Pinecone vectors first; falls back to SQLite keyword search (no OpenAI needed)
2. **Synthesis** — tries OpenAI GPT; falls back to extractive report if quota/billing blocked
3. **Output** — markdown report + structured JSON with quotes and source breakdown

## API

```http
POST /api/analyze
Authorization: Bearer demo-spotify-2026
Content-Type: application/json

{"query_type": "full_report"}
```

Supported `query_type` values:
- `discovery_barriers`
- `recommendation_frustrations`
- `listening_behaviors`
- `repeat_listening`
- `user_segments`
- `unmet_needs`
- `full_report`

## Deploy to Railway (jury link)

1. Push repo to GitHub
2. Railway → New Project → Deploy from repo
3. Set root directory / Dockerfile: `2_analysis_engine/Dockerfile`
4. Environment variables:
   - `OPENAI_API_KEY` (optional — enables LLM synthesis)
   - `PINECONE_API_KEY` + `PINECONE_INDEX_NAME` (optional — enables vector retrieval)
   - `DEMO_API_TOKEN=demo-spotify-2026`
5. Copy the public URL → **submission link**

The demo works even without OpenAI/Pinecone using local SQLite retrieval.

## OpenAI billing note

If indexing fails with `insufficient_quota`, add billing at platform.openai.com, then run:

```powershell
cd 2_analysis_engine
python run_indexing.py
```

Until then, the analysis API still works via local retrieval + extractive synthesis.
