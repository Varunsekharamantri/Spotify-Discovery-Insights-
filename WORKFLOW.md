# Spotify Discovery Insights — How the Dashboard Works & How It Was Built

A single-page dashboard that analyzes real Spotify user reviews to surface why users struggle to discover new music. This document explains what the dashboard does and how the system behind it is built.

## What the dashboard does

The dashboard answers 6 research questions about music discovery on Spotify, backed by a corpus of real user reviews.

- **Executive summary banner + KPIs** — headline insight plus review counts (4,225 ingested / 3,445 analyzed).
- **User-segment pie chart** — breakdown of user segments, always visible.
- **4 research tabs** — each shows a full insight report (executive summary, key findings, narrative) for its question.
- **Right sidebar story arc** — Data Credibility → Top Pain Points → Frustrations by Segment → Root Causes → User Verbatims.
- **Two analysis modes:**
  - On load → **Baseline analysis** (precomputed, instant, stable) — blue badge.
  - **"Fresh Analysis" button** → live LLM run with a confirmation dialog → green "Live AI synthesis" badge with timestamp + model.
- **Copy buttons** on every tile.

### The 6 research questions
1. Why do users struggle to discover new music on Spotify? (Discovery Barriers)
2. What are the most common frustrations with recommendations? (Recommendation Pains)
3. What listening behaviors are users trying to achieve? (Listening Behaviors)
4. What causes users to repeatedly listen to the same content? (Repeat Listening)
5. Which user segments experience different discovery challenges? (User Segments)
6. What unmet needs emerge consistently across reviews? (Unmet Needs)

## How it was built — the 3-phase pipeline

**Phase 1 — Ingestion (data collection)**
- 5 dedicated scrapers pull reviews: Reddit (1,398), Google Play Store (1,334), Spotify Community Forum (913), Apple App Store (521), Twitter/X (59) = **4,225 total**.
- Each review is stored in SQLite with metadata: source, sentiment, theme, user segment, job-to-be-done (JTBD), frustration type.
- Reviews are deduplicated by content hash; competitor reviews (Apple Music, YouTube, etc.) are excluded.

**Phase 2 — Categorization (enrichment)**
- **3,445 reviews** are AI-categorized into themes, segments, and frustrations.
- **1,077 reviews** contain explicit frustrations — pain-point percentages are computed on this frustrated subset, not diluted by neutral reviews.

**Phase 3 — Analysis engine (retrieval + synthesis)**
1. **Retrieve** — Local TF-IDF keyword search with Spotify-domain term boosting and content moderation (filters adult/hate content). Pulls the 25 most relevant reviews per question.
2. **Synthesize** — Groq LLM generates a structured insight report. Model fallback chain: Llama 3.3-70B → Llama 3.1-8B if the daily token budget is exhausted.
3. **Quantify** — All statistics (percentages, segments, pain points) are computed by SQL over the full 3,445-review corpus and passed to the LLM as aggregate context.
4. **Evidence** — Topically-relevant, deduplicated verbatim user quotes are attached to each finding.

## Tech stack
- **API:** FastAPI + Uvicorn
- **Data store:** SQLite (4,225 reviews)
- **Retrieval:** Local TF-IDF (no vector DB / external embeddings needed)
- **LLM:** Groq — Llama 3.3-70B → Llama 3.1-8B fallback chain
- **Frontend:** Single-page HTML/JS dashboard

## Architecture (text diagram)
```
5 Sources (App Store, Play Store, Reddit, Forum, Twitter)
        │   Phase 1: Scrapers
        ▼
SQLite corpus — 4,225 reviews (source, sentiment, theme, segment, JTBD, frustration)
        │   Phase 2: AI categorization → 3,445 categorized, 1,077 with explicit frustrations
        ▼
Phase 3 Analysis Engine
   ├─ TF-IDF retrieval (domain-boosted, content-moderated) → 25 relevant reviews
   ├─ SQL aggregate stats over full 3,445 corpus
   ├─ Groq LLM synthesis (Llama 3.3-70B → 3.1-8B fallback)
   └─ Relevant, de-duplicated verbatim quotes
        ▼
6-Question AI Dashboard (FastAPI + HTML)
   • Baseline mode (instant) + Fresh Analysis mode (live)
```
