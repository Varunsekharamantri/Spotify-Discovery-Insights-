# Phase 3 — Review Analysis API

Serves the 6-question insight dashboard for Deliverable #1.

## Quick start (local)

```bash
# from the repo root
bash start_server.sh
```

Open **http://localhost:8080** — the dashboard UI.

## How it works

1. **Retrieval** — local TF-IDF keyword search over the SQLite corpus (no vector DB / external embeddings needed), with Spotify-domain term boosting and content moderation.
2. **Synthesis** — **Claude (Opus 4.8)** analyzes the retrieved reviews plus full-corpus SQL stats and writes each structured insight report. The six reports are precomputed into `data/baseline_reports.json` and served instantly.
3. **Output** — markdown report + structured JSON with key findings, quotes, stats, and source breakdown.

## API

```http
GET /api/baseline?query_type=discovery_barriers
```

Supported `query_type` values:
- `discovery_barriers`
- `recommendation_frustrations`
- `listening_behaviors`
- `repeat_listening`
- `user_segments`
- `unmet_needs`

Other endpoints: `GET /health`, `GET /api/sources`, `GET /api/live-fetch`, `GET /api/scrapers`, `GET /api/query-types`.

## The served reports

The dashboard serves `data/baseline_reports.json`, which holds the **Claude
(Opus 4.8) analysis** — the source of truth. It is precomputed, so the dashboard
needs no API key at runtime.

> ⚠️ `generate_baseline.py` produces the older *extractive* scaffold and would
> **overwrite** the Claude analysis in `data/baseline_reports.json`. Don't run it
> unless you intend to rebuild that extractive version from scratch.

## Deploy

Deployable to Render or Vercel (see `render.yaml` / `vercel.json` at the repo root).
No API key is required for the dashboard to serve the Claude analysis.
