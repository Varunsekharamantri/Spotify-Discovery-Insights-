# Spotify Discovery Insights — AI Review Analysis Engine

> **Use this document as a prompt to generate a slide deck explaining the project.**

## One-line summary
An end-to-end AI engine that ingests **4,225 real Spotify user reviews** from **5 sources**, retrieves the most relevant evidence with TF-IDF, and synthesizes product insights with an LLM (Groq / Llama) — answering 6 research questions about why users struggle to discover new music.

## The 3-phase pipeline

**Phase 1 — Ingestion (data collection)**
- 5 dedicated scrapers pull reviews: Reddit (1,398), Google Play Store (1,334), Spotify Community Forum (913), Apple App Store (521), Twitter/X (59) = **4,225 total**.
- Each review stored in SQLite with metadata: source, sentiment, theme, user segment, job-to-be-done (JTBD), frustration type.
- Deduplicated by content hash; competitor reviews (Apple Music, YouTube, etc.) excluded.

**Phase 2 — Categorization (enrichment)**
- **3,445 reviews** AI-categorized into themes, segments, and frustrations.
- **1,077 reviews** contain explicit frustrations — all pain-point percentages are computed on this frustrated subset (not diluted by neutral reviews).

**Phase 3 — Analysis engine (retrieval + synthesis)**
1. **Retrieve** — Local TF-IDF keyword search with Spotify-domain term boosting + content moderation (filters adult/hate content). Pulls the 25 most relevant reviews per question.
2. **Synthesize** — Groq LLM generates a structured insight report (executive summary, key findings, narrative). Model fallback chain: Llama 3.3-70B → Llama 3.1-8B if the daily token budget is exhausted.
3. **Quantify** — All statistics (percentages, segments, pain points) computed by SQL over the full 3,445-review corpus and passed to the LLM as aggregate context.
4. **Evidence** — Topically-relevant, deduplicated, jury-safe verbatim user quotes attached to each finding.

## The 6 research questions answered
1. Why do users struggle to discover new music on Spotify? (Discovery Barriers)
2. What are the most common frustrations with recommendations? (Recommendation Pains)
3. What listening behaviors are users trying to achieve? (Listening Behaviors)
4. What causes users to repeatedly listen to the same content? (Repeat Listening)
5. Which user segments experience different discovery challenges? (User Segments)
6. What unmet needs emerge consistently across reviews? (Unmet Needs)

## Key findings (headline insights)
- **31% of users struggle with music discovery** — algorithmic loops keep them in a comfort bubble.
- **Top barrier — Algorithmic Comfort Loops:** collaborative filtering repeatedly resurfaces known artists/tracks.
- **Smart Shuffle bias:** perceived as predictable, replays the same subset rather than true randomization.
- **Irrelevant recommendations:** taste profiles corrupted by accidental listens / forced genre pushes.

## User segments (% of categorized corpus)
- Passive Seeker **31.2%** (wants music found for them — most blocked)
- Ad-Supported Listener **18.1%** (limited skips, forced shuffle)
- Active Curator **16.9%** (builds playlists, wants control)
- Comfort/Routine Listener **13.6%**
- Trend Follower **4.0%**

## The dashboard
- **Executive summary** banner + KPIs (4,225 reviews / 3,445 analyzed).
- **User-segment pie chart** (top-right, always visible).
- **4 research tabs** with full insight reports.
- **Two analysis modes (transparency for jury):**
  - On load → **Baseline analysis** (precomputed, instant, stable) — blue badge.
  - **"Fresh Analysis" button** → live LLM run with confirmation dialog → green "Live AI synthesis" badge with timestamp + model, proving real-time generation.
- **Right sidebar story arc:** Data Credibility → Top Pain Points → Frustrations by Segment → Root Causes → User Verbatims.
- Copy buttons on every tile.

## Tech stack
- **API:** FastAPI + Uvicorn
- **Data store:** SQLite (4,225 reviews)
- **Retrieval:** Local TF-IDF (no vector DB / external embeddings needed)
- **LLM:** Groq — Llama 3.3-70B → Llama 3.1-8B fallback chain
- **Frontend:** Single-page HTML/JS dashboard

## What makes it credible (jury talking points)
- Real reviews from 5 independent platforms, not synthetic data.
- Statistics from the full corpus; narrative from a relevant evidence sample (scales as token limits grow).
- Transparent baseline-vs-live modes prove the AI runs in real time, not pre-baked.
- Content moderation keeps verbatims relevant and safe.

## Architecture diagram (text)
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
   └─ Relevant, de-duplicated, safe verbatim quotes
        ▼
6-Question AI Dashboard (FastAPI + HTML)
   • Baseline mode (instant) + Fresh Analysis mode (live, verifiable)
```

## Suggested slide structure
Title → Problem → Data Sources (5 scrapers, 4,225) → 3-Phase Pipeline (diagram) → How Retrieval + Synthesis Works → 6 Research Questions → Key Findings → User Segments → Dashboard Walkthrough → Tech Stack → Why It's Credible.
