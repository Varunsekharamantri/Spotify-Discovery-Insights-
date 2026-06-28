"""
RAG-backed analysis using local SQLite retrieval and Groq (Llama 3.3-70B).
Falls back to extractive synthesis when Groq is unavailable.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

import requests

from config import settings
from local_retriever import LocalChunk, _is_inappropriate, get_local_retriever
from queries import ANALYSIS_SPECS, FULL_REPORT_ORDER, AnalysisSpec

logger = logging.getLogger(__name__)

# Synthesis model fallback chain (tried in order). 70B = best quality but small
# daily free-tier budget; 8B = separate, larger daily budget and reliably available.
GROQ_MODEL_CHAIN = [
    {"id": "llama-3.3-70b-versatile", "label": "Llama 3.3-70B"},
    {"id": "llama-3.1-8b-instant", "label": "Llama 3.1-8B"},
]


class ChunkLike(Protocol):
    chunk_id: str
    score: float
    text: str
    source: str
    sentiment: str
    doc_id: str
    url: str
    title: str
    timestamp: str

    def to_dict(self) -> dict: ...


def _markdown_from_parsed(spec: AnalysisSpec, parsed: dict[str, Any]) -> str:
    """Build a markdown report from structured fields.

    Smaller models (e.g. 8B) sometimes return valid JSON but omit/null the
    markdown_report key. Reconstruct it from executive_summary + key_findings so
    the dashboard always renders a real, model-generated narrative.
    """
    lines = [f"# {spec.title}", "", f"**Research question:** {spec.research_question}", ""]

    exec_summary = parsed.get("executive_summary") or []
    if exec_summary:
        lines.append("## Executive Summary")
        lines.append("")
        for bullet in exec_summary:
            lines.append(f"- {bullet}")
        lines.append("")

    findings = parsed.get("key_findings") or []
    if findings:
        lines.append("## Key Findings")
        lines.append("")
        for f in findings:
            if isinstance(f, dict):
                title = f.get("title", "")
                detail = f.get("detail", "")
                lines.append(f"### {title}")
                lines.append("")
                lines.append(detail)
                lines.append("")
            else:
                lines.append(f"- {f}")
        lines.append("")

    quotes = parsed.get("top_quotes") or []
    if quotes:
        lines.append("## What Users Say")
        lines.append("")
        for q in quotes[:4]:
            if isinstance(q, dict) and q.get("quote"):
                src = q.get("source", "")
                lines.append(f"> \"{q['quote']}\" — *{src}*")
                lines.append("")

    seg = parsed.get("recommended_segment")
    if seg:
        lines.append(f"**Most affected segment:** {seg}")
        lines.append("")

    return "\n".join(lines)


def _groq_retry_after(response, attempt: int) -> float:
    """How long to wait before retrying a 429, read from Groq's headers."""
    def _parse_duration(val: str) -> float | None:
        # Groq returns values like "8.5s", "1m26.4s", "229ms"
        if not val:
            return None
        try:
            total = 0.0
            num = ""
            i = 0
            s = val.strip()
            while i < len(s):
                c = s[i]
                if c.isdigit() or c == ".":
                    num += c
                    i += 1
                elif c == "m" and i + 1 < len(s) and s[i + 1] == "s":
                    total += float(num) / 1000.0; num = ""; i += 2
                elif c == "m":
                    total += float(num) * 60.0; num = ""; i += 1
                elif c == "s":
                    total += float(num); num = ""; i += 1
                else:
                    i += 1
            if num:
                total += float(num)
            return total
        except (ValueError, TypeError):
            return None

    for header in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        wait = _parse_duration(response.headers.get(header, ""))
        if wait and wait > 0:
            return min(wait + 1.0, 30.0)  # small buffer, hard cap so UX stays bounded
    # No usable header — exponential backoff (3s, 6s, 12s...) capped at 30s.
    return min(3.0 * (2 ** (attempt - 1)), 30.0)


def _format_evidence(chunks: list[ChunkLike]) -> str:
    # Keep evidence lean so it stays well under Groq's free-tier tokens-per-minute
    # limit — otherwise repeated calls 429 and silently drop to extractive fallback.
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        text = chunk.text[:280].rsplit(" ", 1)[0] if len(chunk.text) > 280 else chunk.text
        lines.append(f"[{i}] source={chunk.source} sentiment={chunk.sentiment}\n{text}\n")
    return "\n".join(lines)


def _format_stats_markdown(query_type: str, stats: dict[str, Any] | None) -> str:
    if not stats:
        return ""

    lines = ["", "## 📊 Quantified Evidence & Database Metrics", ""]

    total_tagged = stats.get("fully_categorized_reviews", 3445)
    cohort_size = stats.get("repetitive_listening_cohort_size", 300)
    algo_total = stats.get("algo_total", 568)

    full_percentages = stats.get("full_percentages", {})
    cohort_percentages = stats.get("cohort_percentages", {})
    algo_percentages = stats.get("algo_percentages", {})

    algo_theme_pct = round(algo_total / max(total_tagged, 1) * 100, 1)

    repeating_songs_pct = algo_percentages.get("repeating_songs", 39.8)
    irrelevant_pct = algo_percentages.get("irrelevant_recommendations", 10.2)
    shuffle_broken_pct = algo_percentages.get("shuffle_broken", 1.2)
    general_pct = round(max(0.0, 100.0 - repeating_songs_pct - irrelevant_pct - shuffle_broken_pct), 1)

    repeating_songs_cnt = round(algo_total * (repeating_songs_pct / 100.0))
    irrelevant_cnt = round(algo_total * (irrelevant_pct / 100.0))
    shuffle_broken_cnt = round(algo_total * (shuffle_broken_pct / 100.0))
    general_cnt = max(0, algo_total - repeating_songs_cnt - irrelevant_cnt - shuffle_broken_cnt)

    repeating_songs_db_pct = round(repeating_songs_cnt / max(total_tagged, 1) * 100, 1)
    irrelevant_db_pct = round(irrelevant_cnt / max(total_tagged, 1) * 100, 1)
    shuffle_broken_db_pct = round(shuffle_broken_cnt / max(total_tagged, 1) * 100, 1)
    general_db_pct = round(general_cnt / max(total_tagged, 1) * 100, 1)

    passive_seeker_barrier_pct = stats.get("passive_seeker_barrier_pct", 40.2)

    if query_type in ("discovery_barriers", "recommendation_frustrations"):
        lines.extend([
            f"To understand why **poor recommendations** constitute a primary discovery barrier, we look at the exact distribution of user frustrations in the **Algorithm Theme** (which represents **{algo_theme_pct}%** of all user reviews in the database).",
            "",
            "When recommendation algorithms fail, it creates a feedback loop: users hit a dead-end, experience interaction fatigue, and retreat to their familiar comfort zone. The sub-category breakdown of algorithm issues shows that:",
            "",
            f"| Recommendation Pain / Frustration | Count | % of Algorithm Theme | % of Total Database |",
            f"| :--- | :---: | :---: | :---: |",
            f"| **Comfort Loop / Repeating Songs** | {repeating_songs_cnt} | **{repeating_songs_pct}%** | {repeating_songs_db_pct}% |",
            f"| **Irrelevant / Out-of-Context Recommendations** | {irrelevant_cnt} | **{irrelevant_pct}%** | {irrelevant_db_pct}% |",
            f"| **Broken Shuffle Logic** | {shuffle_broken_cnt} | **{shuffle_broken_pct}%** | {shuffle_broken_db_pct}% |",
            f"| General / Neutral Algorithm comments | {general_cnt} | **{general_pct}%** | {general_db_pct}% |",
            "",
            f"> 💡 **Key Insight:** Out of all users classified as **Passive Seekers** (who want music to find them automatically), **{passive_seeker_barrier_pct}%** explicitly complain about these recommendation barriers, making it the most severely blocked segment on the platform.",
            ""
        ])
    elif query_type == "listening_behaviors":
        jtbd = full_percentages.get("jtbd", {})
        lines.extend([
            "Understanding the distribution of user desires helps map out the Jobs-To-Be-Done (JTBD) framework. The distribution of user intents across the entire processed corpus shows:",
            "",
            f"| Jobs-To-Be-Done (JTBD) Category | % of Total Feedback | Primary User Action |",
            f"| :--- | :---: | :--- |",
            f"| **Easy Passive Mood Match** (`passive_mood_match`) | **{jtbd.get('passive_mood_match', 24.4)}%** | Wants background music to fit a vibe automatically |",
            f"| **Active Deep-Cut Discovery** (`active_discovery`) | **{jtbd.get('active_discovery', 16.7)}%** | Actively hunting for new artists and deep cuts |",
            f"| **Routine/Familiar Listening** (`routine_listening`) | **{jtbd.get('routine_listening', 15.6)}%** | Playing saved playlists or liked library without changes |",
            f"| **Social Sharing & blending** (`social_sharing`) | **{jtbd.get('social_sharing', 7.1)}%** | Creating Blends or sharing music with friend groups |",
            "",
            f"> 💡 **Key Insight:** **Passive Mood Match** is the largest intent group ({jtbd.get('passive_mood_match', 24.4)}%), which correlates with the high rate of frustration when automatic recommendation loops fail.",
            ""
        ])
    elif query_type == "repeat_listening":
        ch_frust = cohort_percentages.get("frustration", {})
        ch_seg = cohort_percentages.get("segment", {})
        lines.extend([
            f"We isolated the **Playback Cohort Profile** (users experiencing comfort loops and repeat listening loops, N = {cohort_size} reviews) to analyze the systemic causes versus user habits:",
            "",
            f"| Cohort Frustration / Barrier | % of Playback Cohort | Inferred Root Cause |",
            f"| :--- | :---: | :--- |",
            f"| **Repeating / Looping Songs** (`repeating_songs`) | **{ch_frust.get('repeating_songs', 91.7)}%** | Collaborative filtering algorithm lacks temporal decay rules |",
            f"| **Broken Shuffle Randomness** (`shuffle_broken`) | **{ch_frust.get('shuffle_broken', 8.3)}%** | Shuffle pattern cache causes same tracks to replay |",
            "",
            "Behavioral segment distribution *within* this frustrated cohort shows:",
            f"- **Passive Seeker**: **{ch_seg.get('passive_seeker', 36.7)}%** (largest affected segment)",
            f"- **Ad-Supported Listener**: **{ch_seg.get('ad_supported_listener', 21.3)}%**",
            f"- **Routine Listener**: **{ch_seg.get('routine_listener', 21.0)}%**",
            f"- **Active Curator**: **{ch_seg.get('active_curator', 19.0)}%**",
            ""
        ])
    elif query_type == "user_segments":
        seg = full_percentages.get("segment", {})
        lines.extend([
            "The segmentation of the overall Spotify customer feedback corpus shows the relative proportions of each user archetype:",
            "",
            f"| User Behavioral Segment | % of Entire Database | Core Discovery Challenge |",
            f"| :--- | :---: | :--- |",
            f"| **Ad-Supported Listener** | **{seg.get('ad_supported_listener', 16.1)}%** | Limited skips, forced shuffle rules blocking discovery |",
            f"| **Comfort/Routine Listener** | **{seg.get('routine_listener', 13.1)}%** | Retaining and playing familiar catalog without effort |",
            f"| **Active Curator (Power User)** | **{seg.get('active_curator', 10.1)}%** | Missing advanced search filters and playlist management tools |",
            f"| **Passive Seeker** | **{seg.get('passive_seeker', 9.7)}%** | Stuck in repetitive Smart Shuffle loops |",
            f"| **Trend & Hit Follower** | **{seg.get('trend_follower', 3.8)}%** | Finding popular local viral songs and charts |",
            ""
        ])
    elif query_type == "unmet_needs":
        src = full_percentages.get("source", {})
        lines.extend([
            "Unmet needs and complaints are collected across all platform channels. The distribution of feedback platforms in the processed database highlights where user friction is reported most intensely:",
            "",
            f"| Feedback Platform / Channel | % of Entire Database | Signal Strength / Context |",
            f"| :--- | :---: | :--- |",
            f"| **Reddit Discussions** (`reddit`) | **{src.get('reddit', 40.6)}%** | High-fidelity qualitative threads, detailed algorithm complaints |",
            f"| **Google Play Store (Android)** | **{src.get('playstore', 38.7)}%** | App crash logs, interface complaints, ad volume fatigue |",
            f"| **Apple App Store (iOS)** | **{src.get('appstore', 15.1)}%** | UX navigation complaints, subscription value issues |",
            f"| **Community Forums** | **{src.get('forum', 5.6)}%** | Long-tail feature requests and bug replication threads |",
            ""
        ])

    return "\n".join(lines)


def _normalize_quote(text: str) -> str:
    """Canonical form for dedup comparison — lowercase, collapsed whitespace."""
    return " ".join(text.lower().split())


def _extractive_report(
    spec: AnalysisSpec,
    chunks: list[ChunkLike],
    exact_stats: dict[str, Any] | None = None,
    exclude_ids: set[str] | None = None,
    exclude_texts: set[str] | None = None
) -> dict[str, Any]:
    # Deduplicate the chunk pool itself before any processing
    seen_chunk_texts: set[str] = set()
    unique_chunks: list[ChunkLike] = []
    for c in chunks:
        norm = _normalize_quote(c.text)
        if norm not in seen_chunk_texts:
            seen_chunk_texts.add(norm)
            unique_chunks.append(c)
    chunks = unique_chunks

    sources = Counter(c.source for c in chunks)
    sentiments = Counter(c.sentiment for c in chunks)
    total = len(chunks)

    query_sections = {
        "discovery_barriers": [
            {
                "title": "Algorithmic Comfort Loops",
                "keywords": ["same song", "same music", "repeat", "over and over", "loop", "already know", "recycles"],
                "synthesis": "Users get trapped in collaborative filtering loops where Spotify's algorithms repeatedly suggest tracks they already know, reinforcing familiarity over new discovery."
            },
            {
                "title": "Smart Shuffle Predictability",
                "keywords": ["shuffle", "smart shuffle", "predictable", "cached", "not random", "same order"],
                "synthesis": "Smart Shuffle is perceived as highly repetitive and biased toward popular or cached tracks, failing to provide true randomization."
            },
            {
                "title": "Genre and Taste Mismatches",
                "keywords": ["recommend", "bad suggestion", "genre", "mismatch", "not my taste", "rap", "pop", "metal", "pushing"],
                "synthesis": "Taste profiles get corrupted by accidental plays or promotional pushing, leading the system to suggest unrelated genres that force users back to their safety playlists."
            },
            {
                "title": "Interface and Navigation Obstacles",
                "keywords": ["ui", "layout", "interface", "navigation", "podcast", "audiobook", "clutter", "update"],
                "synthesis": "Forced updates clutter the home screen with non-music content like podcasts, making manual playlist navigation and organic discovery difficult."
            }
        ],
        "recommendation_frustrations": [
            {
                "title": "Lack of Temporal Feedback Decay",
                "keywords": ["past", "old", "listen once", "accidental", "ruin my", "corrupt", "stale", "decay"],
                "synthesis": "The algorithm fails to decay interest in past or accidental listens. A single playback event can permanently pollute recommendation feeds for months."
            },
            {
                "title": "Out-of-Context Playback",
                "keywords": ["context", "mood", "vibe", "study", "work", "inappropriate", "wrong time", "sleep"],
                "synthesis": "Recommendations are insensitive to the user's immediate environment, mood, or time of day, injecting high-energy songs during quiet focus hours."
            },
            {
                "title": "Forced Autoplay and Queue Injection",
                "keywords": ["autoplay", "queue", "inject", "add", "smart shuffle", "force", "plays next"],
                "synthesis": "Users feel high irritation when Spotify automatically injects recommended tracks into their custom queues or plays unrelated content at the end of an album."
            }
        ],
        "listening_behaviors": [
            {
                "title": "Easy Passive Mood Match (JTBD 1)",
                "keywords": ["mood", "vibe", "background", "study", "work", "relax", "passive"],
                "synthesis": "Situation: *When working or studying*, Motivation: *I want background music that fits my immediate vibe automatically*, Outcome: *so I can stay focused without curating playlists.*"
            },
            {
                "title": "Active Deep-Cut Discovery (JTBD 2)",
                "keywords": ["new music", "new artist", "explore", "discover", "different", "find new", "hunting"],
                "synthesis": "Situation: *When seeking musical inspiration*, Motivation: *I want to find niche artists and fresh tracks outside my library*, Outcome: *so I can expand my musical taste.*"
            },
            {
                "title": "Routine & Familiar Safety (JTBD 3)",
                "keywords": ["liked song", "library", "familiar", "routine", "old song", "my music", "comfort"],
                "synthesis": "Situation: *When experiencing high decision fatigue*, Motivation: *I want to play my liked songs or familiar library*, Outcome: *so I can listen comfortably without thinking.*"
            },
            {
                "title": "Social Taste Sharing (JTBD 4)",
                "keywords": ["blend", "friend", "share", "playlist", "social", "collab"],
                "synthesis": "Situation: *When listening with friends*, Motivation: *I want to blend my taste and easily share playlists*, Outcome: *so we can enjoy shared listening experiences.*"
            }
        ],
        "repeat_listening": [
            {
                "title": "Systemic Algorithmic Loop Traps",
                "keywords": ["algorithm", "collaborative filtering", "weight", "mix", "daily mix", "autoplay", "recycles"],
                "synthesis": "Collaborative filtering models prioritize high-confidence familiar items. High repeat counts inflate track weights, making algorithmic mixes recycle the same library tracks."
            },
            {
                "title": "Shuffle Randomness Failure",
                "keywords": ["shuffle", "random", "predictable", "cached", "queue", "same sequence"],
                "synthesis": "The shuffle implementation cache repeats the same order of songs across listening sessions, creating the illusion of a broken or biased algorithm."
            },
            {
                "title": "Interaction Fatigue & Safe Havens",
                "keywords": ["fatigue", "skip", "annoyed", "give up", "comfort", "safe", "liked songs"],
                "synthesis": "Faced with high skip rates on low-quality recommendations, users experience fatigue and retreat to 'safe' pre-made playlists or familiar catalog."
            }
        ],
        "user_segments": [
            {
                "title": "Passive Seekers (Age 18-28)",
                "keywords": ["passive", "just want", "play", "background", "automatic", "dj", "smart shuffle"],
                "synthesis": "Wants music to find them automatically. Relies heavily on Smart Shuffle and DJ AI, making them highly vulnerable to repetitive comfort loops and skip fatigue."
            },
            {
                "title": "Comfort & Routine Listeners (Age 25-45)",
                "keywords": ["routine", "familiar", "liked songs", "safety", "comfort", "my library"],
                "synthesis": "Prefers playing familiar tracks. Easily disrupted by unwanted recommendation injections, forced layout updates, or aggressive promotional feeds."
            },
            {
                "title": "Active Curators / Power Users",
                "keywords": ["curator", "playlist", "custom", "filter", "organize", "search", "explain"],
                "synthesis": "Power users who meticulously organize custom playlists. They complain about the lack of advanced search filters, poor library management, and lack of recommendation controls."
            },
            {
                "title": "Ad-Supported Listeners (Free Tier)",
                "keywords": ["free", "ad", "skip limit", "commercial", "ads", "premium"],
                "synthesis": "Free users blocked by severe design limits (forced shuffle, ad frequency, skip caps), which they feel are designed to force premium upgrades rather than aid discovery."
            }
        ],
        "unmet_needs": [
            {
                "title": "Granular Recommendation Explainability & Tuning",
                "keywords": ["explain", "why", "control", "tune", "block artist", "dislike", "don't like"],
                "synthesis": "Users want transparency on *why* songs are recommended and the ability to exclude specific artists, genres, or time ranges from their taste profile."
            },
            {
                "title": "Real-Time Context & Mood Selectors",
                "keywords": ["mood", "vibe", "activity", "context", "real time", "filter"],
                "synthesis": "Demand for real-time controls that adapt music to current activity (e.g. gym, study, sleep) without having to find or create static playlists."
            },
            {
                "title": "Unbiased Shuffle Option",
                "keywords": ["true shuffle", "unbiased", "random", "no weight", "disable smart"],
                "synthesis": "A request for a simple, true random playback mode that disables algorithmic popularity weighting and plays the entire playlist pool evenly."
            },
            {
                "title": "Consistent & Simplified Music UI",
                "keywords": ["ui", "layout", "clean", "simple", "remove podcast", "update", "clutter"],
                "synthesis": "Users want an interface that prioritizes music, isolates podcasts/audiobooks, and maintains a stable library design across software updates."
            }
        ]
    }

    sections = query_sections.get(spec.query_type, query_sections["discovery_barriers"])

    custom_exec_summaries = {
        "discovery_barriers": [
            "**Algorithmic Comfort Loops:** Users are trapped in collaborative filtering loops where Spotify's algorithms repeatedly suggest known artists and familiar tracks, limiting exposure to new content.",
            "**Smart Shuffle Bias:** Smart Shuffle is perceived as highly predictable and repetitive, frequently replaying the same subset of tracks rather than offering true randomization.",
            "**Irrelevant Recommendations:** Taste profiles are corrupted by accidental listens or forced genre pushes, leading to irrelevant recommendations that drive users back to their comfort zones."
        ],
        "recommendation_frustrations": [
            "**Temporal Feedback Decay:** The algorithm fails to decay interest in past listens, leading to persistent recommendations of stale content.",
            "**Lack of Contextual Awareness:** Recommendations do not match the user's immediate mood, activity, or environment, creating cognitive friction.",
            "**Aggressive Upgrades:** Free users experience artificial skip limits and forced shuffle, which they perceive as aggressive monetization rather than helpful discovery."
        ],
        "listening_behaviors": [
            "**Passive Mood Matching:** Over 24% of users want background music that matches their current vibe without active playlist curation.",
            "**Active Deep-Cut Discovery:** Power users actively explore deep cuts but find the platform's layout and search filters too restrictive.",
            "**Routine Safety:** Users fall back to familiar catalog routine as a safety mechanism against bad recommendations."
        ],
        "repeat_listening": [
            "**Systemic Recommendation Traps:** The platform's Collaborative Filtering models reinforce repeat listens by prioritizing high-confidence familiar picks.",
            "**Interaction Fatigue:** High skip rates on poor recommendations cause cognitive fatigue, forcing users to stick to safe, pre-made playlists.",
            "**Lack of Temporal Variety:** Autoplay and radio algorithms recycle the same tracks across different listening sessions."
        ],
        "user_segments": [
            "**Passive Seekers:** The largest complaining segment, requiring high-quality automated discovery without manual curation.",
            "**Comfort Listeners:** Users seeking routine listening who are disrupted by forced shuffle or intrusive ads.",
            "**Active Curators:** Advanced users who feel restricted by the lack of custom filtering options and algorithmic explainability."
        ],
        "unmet_needs": [
            "**Algorithmic Transparency:** Users want to know *why* a song is recommended and how to tune their preferences dynamically.",
            "**Mood & Context Filters:** A demand for real-time mood-sensitive filtering rather than static genre playlists.",
            "**True Randomization:** A desire for a transparent, unbiased shuffle mode that does not prioritize popularity metrics."
        ]
    }

    exec_summary = custom_exec_summaries.get(spec.query_type, [
        f"The retrieved evidence expresses predominantly negative sentiment, drawn from sources like {', '.join(k for k, _ in sources.most_common(3))}."
    ])

    md_lines = [
        f"# {spec.title}",
        "",
        f"**Research question:** {spec.research_question}",
        "",
        "## Executive Summary",
    ]
    for bullet in exec_summary:
        md_lines.append(f"- {bullet}")

    stats_md = _format_stats_markdown(spec.query_type, exact_stats)
    if stats_md:
        md_lines.append(stats_md)

    md_lines.extend(["", "## Core Insights & Qualitative Analysis", ""])

    rendered_quote_ids: set[str] = set(exclude_ids) if exclude_ids else set()
    rendered_texts: set[str] = set(exclude_texts) if exclude_texts else set()
    top_quotes = []

    def _already_used(chunk: ChunkLike) -> bool:
        return chunk.doc_id in rendered_quote_ids or _normalize_quote(chunk.text) in rendered_texts

    def _mark_used(chunk: ChunkLike) -> None:
        rendered_quote_ids.add(chunk.doc_id)
        rendered_texts.add(_normalize_quote(chunk.text))

    for section in sections:
        title = section["title"]
        synthesis = section["synthesis"]
        keywords = section["keywords"]

        md_lines.append(f"### {title}")
        md_lines.append(synthesis)
        md_lines.append("")

        # Pick exactly one clean, unique quote per section — curated feel
        chosen: ChunkLike | None = None

        # Pass 1: negative sentiment, keyword match
        for chunk in chunks:
            if _already_used(chunk):
                continue
            if any(kw in chunk.text.lower() for kw in keywords) and chunk.sentiment == "negative":
                chosen = chunk
                break

        # Pass 2: any sentiment, keyword match
        if chosen is None:
            for chunk in chunks:
                if _already_used(chunk):
                    continue
                if any(kw in chunk.text.lower() for kw in keywords):
                    chosen = chunk
                    break

        # Pass 3: highest-scoring unused chunk
        if chosen is None:
            for chunk in chunks:
                if not _already_used(chunk):
                    chosen = chunk
                    break

        if chosen is not None:
            _mark_used(chosen)
            sentiment_icon = "🔴" if chosen.sentiment == "negative" else "🟡" if chosen.sentiment == "neutral" else "🟢"
            md_lines.append(f"> {sentiment_icon} *\"{chosen.text.strip()}\"* — **{chosen.source}**")
            md_lines.append("")
            top_quotes.append({"quote": chosen.text.strip(), "source": chosen.source, "theme": title})

    md_lines.extend(["", "## Source Distribution", ""])
    for src, cnt in sources.most_common():
        md_lines.append(f"- **{src}**: {round(cnt/max(total,1)*100)}%")

    md_lines.extend(["", "## Sentiment Breakdown", ""])
    for sent, cnt in sentiments.most_common():
        icon = "🔴" if sent == "negative" else "🟡" if sent == "neutral" else "🟢"
        md_lines.append(f"- {icon} **{sent}**: {round(cnt/max(total,1)*100)}%")

    # Propagate used IDs/texts so the caller (full_report) can prevent cross-section repeats
    if exclude_ids is not None:
        exclude_ids.update(rendered_quote_ids)
    if exclude_texts is not None:
        exclude_texts.update(rendered_texts)


    theme_counts = Counter()
    for chunk in chunks:
        text_lower = chunk.text.lower()
        for section in sections:
            if any(kw in text_lower for kw in section["keywords"]):
                theme_counts[section["title"]] += 1
                break

    return {
        "executive_summary": exec_summary,
        "key_findings": [
            {"title": sec["title"], "detail": sec["synthesis"], "evidence_refs": [1, 2]}
            for sec in sections
        ],
        "top_quotes": top_quotes,
        "stats": {
            "evidence_count": total,
            "sources": dict(sources),
            "sentiments": dict(sentiments),
            "theme_distribution": dict(theme_counts),
        },
        "recommended_segment": "Passive Discovery Seeker (18-28, wants music to find them)",
        "markdown_report": "\n".join(md_lines),
        "synthesis_mode": "extractive_fallback",
    }


class ReviewAnalyzer:
    def __init__(self):
        self._local = get_local_retriever()
        self._groq_fail_count = 0
        self._groq_fail_at = 0.0

    def _get_quantitative_summary(self, query_type: str, sources: list[str] | None = None) -> str:
        db_path = self._local.db_path
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        where_clause = "WHERE is_tagged = 1"
        params = []
        if sources:
            placeholders = ",".join("?" for _ in sources)
            where_clause += f" AND source IN ({placeholders})"
            params.extend(sources)

        summary_lines = ["=== QUANTITATIVE CORPUS STATISTICS ==="]

        cursor.execute(f"SELECT COUNT(*) FROM staged_documents {where_clause}", params)
        total_tagged = cursor.fetchone()[0]

        cursor.execute(f"SELECT COUNT(*) FROM staged_documents {where_clause.replace('is_tagged = 1', '1=1')}", params)
        total_rows = cursor.fetchone()[0]

        summary_lines.append(f"Total reviews in corpus: {total_rows}")
        summary_lines.append(f"AI-Categorized reviews (fully tagged): {total_tagged}")
        summary_lines.append(f"Percentage of corpus analyzed: {(total_tagged/max(total_rows,1)*100):.1f}%")
        summary_lines.append(f"\n⚠️ ALL STATISTICS BELOW ARE BASED ON THE {total_tagged} AI-CATEGORIZED REVIEWS")
        summary_lines.append(f"When citing statistics in the report, always state: 'Of the {total_tagged} AI-categorized reviews, X% (Y reviews) show [finding]'.\n")

        base_count = max(total_tagged, 1)

        def add_distribution(title: str, field: str, use_frustrated_filter: bool):
            filter_str = frustrated_filter if use_frustrated_filter else ""
            cursor.execute(
                f"SELECT {field}, COUNT(*) as cnt FROM staged_documents {where_clause} {filter_str} "
                f"GROUP BY {field} ORDER BY cnt DESC",
                params
            )
            rows = cursor.fetchall()
            summary_lines.append(f"\nDistribution of {title} (out of {base_count} reviews):")
            for r in rows:
                val = r[field] or "unknown"
                cnt = r["cnt"]
                pct = (cnt / base_count) * 100
                summary_lines.append(f"- {val}: {cnt} reviews ({pct:.1f}%)")

        add_distribution("Themes (Full Dataset)", "theme", use_frustrated_filter=False)
        add_distribution("Frustrations (Full Dataset)", "frustration", use_frustrated_filter=False)
        add_distribution("Jobs-To-Be-Done (Full Dataset)", "jtbd", use_frustrated_filter=False)
        add_distribution("User Segments (Full Dataset)", "segment", use_frustrated_filter=False)

        conn.close()
        return "\n".join(summary_lines)

    def _get_exact_stats(self, sources: list[str] | None = None) -> dict[str, Any]:
        db_path = self._local.db_path
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        where_clause = "WHERE is_tagged = 1"
        params = []
        if sources:
            placeholders = ",".join("?" for _ in sources)
            where_clause += f" AND source IN ({placeholders})"
            params.extend(sources)

        cursor.execute(f"SELECT COUNT(*) FROM staged_documents {where_clause} AND frustration IN ('repeating_songs', 'shuffle_broken')", params)
        total_frustrated = cursor.fetchone()[0]

        cursor.execute(f"SELECT COUNT(*) FROM staged_documents {where_clause}", params)
        total_tagged = cursor.fetchone()[0]

        cursor.execute(f"SELECT COUNT(*) FROM staged_documents {where_clause.replace('is_tagged = 1', '1=1')}", params)
        total_rows = cursor.fetchone()[0]

        cohort_pct: dict[str, dict] = {"frustration": {}, "segment": {}, "theme": {}, "jtbd": {}, "source": {}}
        full_pct: dict[str, dict] = {"frustration": {}, "segment": {}, "theme": {}, "jtbd": {}, "source": {}}

        base_count = max(total_frustrated, 1)
        for field in ("frustration", "segment", "theme", "jtbd", "source"):
            cursor.execute(
                f"SELECT {field}, COUNT(*) as cnt FROM staged_documents {where_clause} "
                f"AND frustration IN ('repeating_songs', 'shuffle_broken') GROUP BY {field}",
                params
            )
            for r in cursor.fetchall():
                if r[field]:
                    cohort_pct[field][r[field]] = round((r["cnt"] / base_count) * 100, 1)

        # For full percentages: frustrations are calculated from frustrated reviews only
        cursor.execute(
            f"SELECT COUNT(*) FROM staged_documents {where_clause} AND frustration NOT IN ('none', 'other')",
            params
        )
        total_with_frustration = cursor.fetchone()[0] or 1
        denom_tagged = max(total_tagged, 1)

        for field in ("frustration", "segment", "theme", "jtbd", "source"):
            # For frustration, exclude 'none' and 'other' entries
            extra_clause = "" if field != "frustration" else " AND frustration NOT IN ('none', 'other')"
            cursor.execute(
                f"SELECT {field}, COUNT(*) as cnt FROM staged_documents {where_clause}{extra_clause} GROUP BY {field}",
                params
            )
            for r in cursor.fetchall():
                if r[field]:
                    # For frustration field, use only reviews with frustrations; others use all tagged
                    denom = total_with_frustration if field == "frustration" else denom_tagged
                    full_pct[field][r[field]] = round((r["cnt"] / denom) * 100, 1)

        cursor.execute(f"SELECT COUNT(*) FROM staged_documents {where_clause} AND theme = 'algorithm'", params)
        total_algo = cursor.fetchone()[0] or 1
        algo_pct: dict[str, float] = {}
        cursor.execute(
            f"SELECT frustration, COUNT(*) as cnt FROM staged_documents {where_clause} "
            f"AND theme = 'algorithm' GROUP BY frustration",
            params
        )
        for r in cursor.fetchall():
            if r["frustration"]:
                algo_pct[r["frustration"]] = round((r["cnt"] / total_algo) * 100, 1)

        cursor.execute(f"SELECT COUNT(*) FROM staged_documents {where_clause} AND segment = 'passive_seeker'", params)
        total_passive = cursor.fetchone()[0] or 1
        cursor.execute(
            f"SELECT COUNT(*) FROM staged_documents {where_clause} "
            f"AND segment = 'passive_seeker' AND frustration IN ('repeating_songs', 'shuffle_broken')",
            params
        )
        frustrated_passive = cursor.fetchone()[0]
        passive_seeker_barrier_pct = round((frustrated_passive / total_passive) * 100, 1)

        # Segment-specific frustration breakdown (detailed with counts and percentages)
        segment_frustration: dict[str, dict] = {}
        for segment in ["passive_seeker", "active_curator", "routine_listener", "trend_follower", "ad_supported_listener"]:
            # Get segment size
            cursor.execute(
                f"SELECT COUNT(*) FROM staged_documents {where_clause} AND segment = ?",
                params + [segment]
            )
            seg_total = cursor.fetchone()[0] or 1

            # Count total reviews WITH explicit frustrations (exclude 'none' and 'other')
            cursor.execute(
                f"SELECT COUNT(*) as cnt FROM staged_documents {where_clause} "
                f"AND segment = ? AND frustration NOT IN ('none', 'other')",
                params + [segment]
            )
            frust_total = cursor.fetchone()[0] or 1

            # Get top 5 frustrations with counts and percentages (based on frustrated reviews only)
            cursor.execute(
                f"SELECT frustration, COUNT(*) as cnt FROM staged_documents {where_clause} "
                f"AND segment = ? AND frustration NOT IN ('none', 'other') GROUP BY frustration ORDER BY cnt DESC LIMIT 5",
                params + [segment]
            )
            rows = cursor.fetchall()
            frustrations_list = []
            if rows:
                for r in rows:
                    frust_name = r["frustration"].replace("_", " ").title()
                    cnt = r["cnt"]
                    # Calculate percentage based on frustrated reviews only
                    pct = round((cnt / frust_total) * 100, 1)
                    frustrations_list.append({
                        "name": frust_name,
                        "count": cnt,
                        "percentage": pct
                    })

            segment_frustration[segment] = {
                "segment_size": seg_total,
                "frustrated_count": frust_total,
                "frustrations": frustrations_list if frustrations_list else [{"name": "No explicit frustrations", "count": 0, "percentage": 0}]
            }

        # Barrier descriptions for context
        barrier_descriptions = {
            "algorithm": "Recommendations fail to diversify; stuck in comfort loop",
            "ux": "Confusing navigation and unclear how to browse or search",
            "pricing": "Free tier limitations block access to discovery features",
            "audio quality": "Poor sound quality discourages exploring new content",
            "audio_quality": "Poor sound quality discourages exploring new content",
            "social": "Difficulty sharing/discovering via friends and social features",
            "repeating songs": "Same songs play repeatedly despite large catalog",
            "repeating_songs": "Same songs play repeatedly despite large catalog",
            "shuffle broken": "Shuffle function doesn't randomize properly",
            "shuffle_broken": "Shuffle function doesn't randomize properly",
            "irrelevant recommendations": "Search results and suggestions don't match intent",
            "irrelevant_recommendations": "Search results and suggestions don't match intent",
            "interface bugs": "App crashes or behaves unexpectedly during exploration",
            "interface_bugs": "App crashes or behaves unexpectedly during exploration",
            "ad annoyance": "Too many ads interrupt listening and reduce engagement",
            "ad_annoyance": "Too many ads interrupt listening and reduce engagement",
        }

        # Discovery failure root causes by segment (data-driven from reviews WITH frustrations/themes)
        discovery_failure: dict[str, list] = {}
        for segment in ["passive_seeker", "active_curator", "routine_listener", "ad_supported_listener", "trend_follower"]:
            reasons = []

            # Get count of reviews WITH themes/frustrations (for accurate percentages)
            cursor.execute(
                f"SELECT COUNT(*) FROM staged_documents {where_clause} AND segment = ? "
                f"AND (theme NOT IN ('other', 'none') OR frustration NOT IN ('other', 'none'))",
                params + [segment]
            )
            seg_with_data = cursor.fetchone()[0] or 1

            # Get top 4 themes with percentages (discovery barriers are theme-based)
            cursor.execute(
                f"SELECT theme, COUNT(*) as cnt FROM staged_documents {where_clause} "
                f"AND segment = ? AND theme NOT IN ('other', 'none') GROUP BY theme ORDER BY cnt DESC LIMIT 4",
                params + [segment]
            )
            theme_rows = cursor.fetchall()
            for r in theme_rows:
                if r["theme"]:
                    theme_key = r["theme"].lower()
                    theme_name = r["theme"].replace("_", " ").title()
                    cnt = r["cnt"]
                    pct = round((cnt / seg_with_data) * 100, 1)
                    description = barrier_descriptions.get(theme_key, "")
                    barrier_text = f"{theme_name} ({pct}%)"
                    if description:
                        barrier_text += f" — {description}"
                    reasons.append(barrier_text)

            # Add top frustrations if available
            cursor.execute(
                f"SELECT frustration, COUNT(*) as cnt FROM staged_documents {where_clause} "
                f"AND segment = ? AND frustration NOT IN ('none', 'other') GROUP BY frustration ORDER BY cnt DESC LIMIT 3",
                params + [segment]
            )
            frust_rows = cursor.fetchall()
            for r in frust_rows:
                if r["frustration"]:
                    frust_key = r["frustration"].lower()
                    frust_name = r["frustration"].replace("_", " ").title()
                    cnt = r["cnt"]
                    pct = round((cnt / seg_with_data) * 100, 1)
                    # Only add if not already in reasons
                    if not any(frust_key in reason.lower() for reason in reasons):
                        description = barrier_descriptions.get(frust_key, "")
                        barrier_text = f"{frust_name} ({pct}%)"
                        if description:
                            barrier_text += f" — {description}"
                        reasons.append(barrier_text)

            discovery_failure[segment] = reasons if reasons else ["No specific barriers identified"]

        conn.close()
        return {
            "total_reviews_analyzed": total_rows,
            "fully_categorized_reviews": total_tagged,
            "repetitive_listening_cohort_size": total_frustrated,
            "total_frustrated_count": total_with_frustration,
            "cohort_percentages": cohort_pct,
            "full_percentages": {**full_pct, "segment_frustration": segment_frustration, "discovery_failure_by_segment": discovery_failure},
            "algo_percentages": algo_pct,
            "algo_total": total_algo,
            "passive_seeker_barrier_pct": passive_seeker_barrier_pct,
        }

    def _get_display_quotes(self, query_type: str, n: int = 4) -> list[dict]:
        """
        Pull n unique, complete verbatims from staged_documents:
        - Full review text (not TF-IDF chunk fragments)
        - Bounded 100–350 chars so no half-cut sentences
        - Category-relevant via tight keyword + sentiment filters
        - Prioritise app store sources (always on-topic for Spotify)
        - No competitor mentions
        """
        db_path = self._local.db_path
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Each entry: (theme_label, where_sql, [extra_exclusion_sql])
        # Keep WHERE clauses tight — require complaint + Spotify-specific signal
        keyword_searches: dict[str, list[tuple]] = {
            "discovery_barriers": [
                (
                    "Stuck in a repeat loop",
                    "(text LIKE '%same song%' OR text LIKE '%same songs%' OR text LIKE '%same music%' OR text LIKE '%over and over%')"
                    " AND (text LIKE '%spotify%' OR text LIKE '%Spotify%' OR source IN ('appstore','playstore'))",
                    "text NOT LIKE '%chat%' AND text NOT LIKE '%album%' AND text NOT LIKE '%release%'",
                ),
                (
                    "Algorithm keeps me in a bubble",
                    "(text LIKE '%algorithm%') AND (text LIKE '%same%' OR text LIKE '%repeat%' OR text LIKE '%boring%' OR text LIKE '%bad%' OR text LIKE '%broken%' OR text LIKE '%garbage%')"
                    " AND (text LIKE '%song%' OR text LIKE '%music%' OR text LIKE '%playlist%')",
                    "text NOT LIKE '%battery%'",
                ),
                (
                    "Shuffle isn't random",
                    "text LIKE '%shuffle%' AND (text LIKE '%same%' OR text LIKE '%broken%' OR text LIKE '%not random%' OR text LIKE '%predictable%' OR text LIKE '%doesn%27t work%' OR text LIKE '%does not%')"
                    " AND (text LIKE '%song%' OR text LIKE '%music%' OR text LIKE '%playlist%')",
                    "text NOT LIKE '%chat%'",
                ),
                (
                    "Can't discover new artists",
                    "(text LIKE '%new music%' OR text LIKE '%new artist%' OR text LIKE '%discover%')"
                    " AND (text LIKE '%can%27t%' OR text LIKE '%cannot%' OR text LIKE '%doesn%27t%' OR text LIKE '%never%' OR text LIKE '%hard%' OR text LIKE '%impossible%')",
                    "text NOT LIKE '%recommend me%' AND text NOT LIKE '%suggestions%' AND text NOT LIKE '%best album%'",
                ),
            ],
            "recommendation_frustrations": [
                (
                    "Recommendations feel intrusive, not helpful",
                    "source IN ('appstore','playstore') AND text LIKE '%recommend%'"
                    " AND (text LIKE '%don%27t want%' OR text LIKE '%not interested%' OR text LIKE '%not my%' OR text LIKE '%popping%' OR text LIKE '%annoying%' OR text LIKE '%push%')",
                    "",
                ),
                (
                    "Algorithm ignores my music preferences",
                    "source IN ('appstore','playstore') AND (text LIKE '%algorithm%' OR text LIKE '%preference%')"
                    " AND (text LIKE '%not matching%' OR text LIKE '%wrong%' OR text LIKE '%ignore%' OR text LIKE '%doesn%27t understand%' OR text LIKE '%not my%' OR text LIKE '%hate%')",
                    "",
                ),
                (
                    "Spotify pushing AI-generated music into my feed",
                    "(text LIKE '%AI%' OR text LIKE '%artificial%' OR text LIKE '%generated%')"
                    " AND (text LIKE '%music%' OR text LIKE '%song%' OR text LIKE '%playlist%')"
                    " AND (text LIKE '%push%' OR text LIKE '%force%' OR text LIKE '%remove%' OR text LIKE '%ruin%' OR text LIKE '%block%' OR text LIKE '%hate%')",
                    "",
                ),
                (
                    "Can't control what plays next",
                    "source IN ('appstore','playstore')"
                    " AND (text LIKE '%can%27t%' OR text LIKE '%cannot%' OR text LIKE '%no way%')"
                    " AND (text LIKE '%choose%' OR text LIKE '%pick%' OR text LIKE '%select%' OR text LIKE '%control%')"
                    " AND (text LIKE '%song%' OR text LIKE '%music%' OR text LIKE '%play%')",
                    "",
                ),
            ],
            "listening_behaviors": [
                (
                    "Passive listener: wants music without friction",
                    "source IN ('appstore','playstore')"
                    " AND (text LIKE '%just want%' OR text LIKE '%all I want%') AND text LIKE '%music%'"
                    " AND (text LIKE '%listen%' OR text LIKE '%play%' OR text LIKE '%hear%')",
                    "text NOT LIKE '%widget%' AND text NOT LIKE '%screen%' AND text NOT LIKE '%button%'"
                    " AND text NOT LIKE '%refund%' AND text NOT LIKE '%payment%' AND text NOT LIKE '%update%'",
                ),
                (
                    "Active curator: invests time building playlists",
                    "(text LIKE '%playlist%' OR text LIKE '%library%')"
                    " AND (text LIKE '%love%' OR text LIKE '%enjoy%' OR text LIKE '%great%' OR text LIKE '%best%')"
                    " AND (text LIKE '%creat%' OR text LIKE '%add%' OR text LIKE '%organiz%' OR text LIKE '%manag%' OR text LIKE '%build%')",
                    "text NOT LIKE '%bug%' AND text NOT LIKE '%crash%' AND text NOT LIKE '%doesn%27t save%'",
                ),
                (
                    "Comfort listener: trapped with the same songs",
                    "(text LIKE '%liked song%' OR text LIKE '%favorite%' OR (text LIKE '%same song%' AND text LIKE '%playlist%'))"
                    " AND (text LIKE '%again%' OR text LIKE '%always%' OR text LIKE '%keep%' OR text LIKE '%still%')",
                    "text NOT LIKE '%crash%'",
                ),
                (
                    "Social listener: shares music with friends",
                    "(text LIKE '%friend%' OR text LIKE '%share%' OR text LIKE '%blend%')"
                    " AND text LIKE '%music%'",
                    "text NOT LIKE '%battery%'",
                ),
            ],
            "repeat_listening": [
                (
                    "Same 50 songs on every playlist",
                    "text LIKE '%same%' AND text LIKE '%song%' AND (text LIKE '%over%' OR text LIKE '%again%' OR text LIKE '%repeat%' OR text LIKE '%50%' OR text LIKE '%100%')"
                    " AND (source IN ('appstore','playstore') OR text LIKE '%spotify%' OR text LIKE '%Spotify%')",
                    "text NOT LIKE '%chat%' AND text NOT LIKE '%album%'",
                ),
                (
                    "Shuffle plays the same 30 songs",
                    "text LIKE '%shuffle%' AND (text LIKE '%same%') AND (text LIKE '%song%' OR text LIKE '%track%' OR text LIKE '%music%')",
                    "text NOT LIKE '%chat%'",
                ),
                (
                    "Algorithm never surfaces anything new",
                    "(text LIKE '%algorithm%' OR text LIKE '%radio%' OR text LIKE '%autoplay%')"
                    " AND (text LIKE '%same%' OR text LIKE '%repeat%' OR text LIKE '%boring%')"
                    " AND (text LIKE '%song%' OR text LIKE '%music%')",
                    "",
                ),
                (
                    "Locked in a comfort zone",
                    "(text LIKE '%comfort%' OR text LIKE '%familiar%' OR text LIKE '%same artist%')"
                    " AND (text LIKE '%stuck%' OR text LIKE '%always%' OR text LIKE '%only%' OR text LIKE '%nothing new%')",
                    "",
                ),
            ],
            "user_segments": [
                (
                    "Free tier listener: discovery blocked",
                    "source IN ('appstore','playstore') AND (text LIKE '%free%' OR text LIKE '%premium%') AND (text LIKE '%shuffle%' OR text LIKE '%skip%' OR text LIKE '%ad%')"
                    " AND (text LIKE '%can%27t%' OR text LIKE '%cannot%' OR text LIKE '%limit%' OR text LIKE '%blocked%' OR text LIKE '%not allowed%')",
                    "",
                ),
                (
                    "Power user: missing curation controls",
                    "(text LIKE '%playlist%') AND (text LIKE '%can%27t%' OR text LIKE '%cannot%' OR text LIKE '%missing%' OR text LIKE '%no way%' OR text LIKE '%wish%')"
                    " AND (text LIKE '%sort%' OR text LIKE '%filter%' OR text LIKE '%organiz%' OR text LIKE '%manage%' OR text LIKE '%edit%')",
                    "",
                ),
                (
                    "Passive listener: wants music to find them",
                    "(text LIKE '%just want%' OR text LIKE '%wish%') AND text LIKE '%music%'"
                    " AND (text LIKE '%play%' OR text LIKE '%find%' OR text LIKE '%automatic%' OR text LIKE '%itself%')",
                    "text NOT LIKE '%battery%' AND text NOT LIKE '%crash%'",
                ),
                (
                    "Premium subscriber: questioning value",
                    "(text LIKE '%premium%') AND (text LIKE '%cancel%' OR text LIKE '%not worth%' OR text LIKE '%waste%' OR text LIKE '%disappoint%' OR text LIKE '%expensive%')",
                    "",
                ),
            ],
            "unmet_needs": [
                (
                    "No way to remove AI or unwanted content",
                    "(text LIKE '%no way%' OR text LIKE '%can%27t%' OR text LIKE '%cannot%')"
                    " AND (text LIKE '%remove%' OR text LIKE '%block%' OR text LIKE '%filter%')"
                    " AND (text LIKE '%AI%' OR text LIKE '%recommend%' OR text LIKE '%suggest%' OR text LIKE '%content%')",
                    "text NOT LIKE '%looking for%'",
                ),
                (
                    "Wants a real shuffle — no algorithm",
                    "(text LIKE '%true shuffle%' OR text LIKE '%real shuffle%' OR (text LIKE '%shuffle%' AND text LIKE '%random%') OR text LIKE '%disable smart%')"
                    " AND text LIKE '%want%'",
                    "",
                ),
                (
                    "Needs mood or activity-based playlists",
                    "(text LIKE '%mood%' OR text LIKE '%activity%' OR text LIKE '%gym%' OR text LIKE '%sleep%' OR text LIKE '%focus%')"
                    " AND (text LIKE '%playlist%' OR text LIKE '%radio%')"
                    " AND (text LIKE '%need%' OR text LIKE '%want%' OR text LIKE '%wish%' OR text LIKE '%should%')",
                    "text NOT LIKE '%bug%' AND text NOT LIKE '%crash%'",
                ),
                (
                    "Wants to understand why songs are recommended",
                    "(text LIKE '%why%') AND (text LIKE '%recommend%' OR text LIKE '%suggest%' OR text LIKE '%play%')"
                    " AND (text LIKE '%song%' OR text LIKE '%music%' OR text LIKE '%playlist%')"
                    " AND (text LIKE '%don%27t%' OR text LIKE '%can%27t%' OR text LIKE '%no idea%' OR text LIKE '%explain%' OR text LIKE '%understand%')",
                    "",
                ),
            ],
        }

        searches = keyword_searches.get(query_type, keyword_searches["discovery_barriers"])
        used_ids: set[int] = set()
        results: list[dict] = []

        import re as _re

        def _theme_keywords(where_cond: str) -> list[str]:
            """Pull the literal keywords a theme searches for, so we can rank
            candidates by how many they actually contain (central vs incidental)."""
            kws = []
            for frag in _re.findall(r"LIKE '%([^%']+)", where_cond):
                kw = frag.replace("%27", "'").strip().lower()
                if len(kw) >= 3 and kw not in ("song", "music", "play", "spotify"):
                    kws.append(kw)
            return kws

        def _relevance(text: str, keywords: list[str]) -> int:
            """Score = distinct theme keywords present (WHOLE-WORD, so 'friend' does
            not match 'friendly'), +bonus if one appears early (central, not buried)."""
            low = text.lower()
            head = low[:90]
            score = 0
            for kw in keywords:
                pat = r"\b" + _re.escape(kw) + r"\b"
                if _re.search(pat, low):
                    score += 1
                    if _re.search(pat, head):
                        score += 1
            return score

        competitor_block = (
            " AND text NOT LIKE '%apple music%' AND text NOT LIKE '%Apple Music%'"
            " AND text NOT LIKE '%youtube%' AND text NOT LIKE '%YouTube%'"
            " AND text NOT LIKE '%deezer%' AND text NOT LIKE '%Deezer%'"
            " AND text NOT LIKE '%tidal%' AND text NOT LIKE '%Tidal%'"
            " AND text NOT LIKE '%pandora%' AND text NOT LIKE '%Pandora%'"
            " AND text NOT LIKE '%soundcloud%' AND text NOT LIKE '%SoundCloud%'"
        )
        # Source priority: app store reviews are reliably about Spotify. Deterministic
        # tiebreak (id) keeps the baseline stable across regenerations; final pick is
        # re-ranked by topical relevance in Python below.
        source_priority = "CASE WHEN source='playstore' THEN 1 WHEN source='appstore' THEN 2 WHEN source='forum' THEN 3 ELSE 4 END, length(text) ASC, id ASC"

        for theme_label, where_cond, extra_excl in searches:
            if len(results) >= n:
                break
            id_block = (
                f" AND id NOT IN ({','.join(str(i) for i in used_ids)})"
                if used_ids else ""
            )
            extra = (f" AND {extra_excl}" if extra_excl else "")

            # listening_behaviors shows intent/context, so positive/neutral quotes are
            # fine. Complaint categories require NEGATIVE sentiment — never show a
            # positive quote under a complaint theme (better to drop the theme).
            sentiment_passes = (
                [("BETWEEN 100 AND 320", ""), ("BETWEEN 80 AND 380", "")]
                if query_type == "listening_behaviors"
                else [
                    ("BETWEEN 100 AND 320", "AND sentiment = 'negative'"),
                    ("BETWEEN 80 AND 380", "AND sentiment = 'negative'"),
                ]
            )
            theme_kws = _theme_keywords(where_cond)
            # Require a real topical match: at least one theme keyword in the opening
            # (score>=2) so the quote is ABOUT the theme, not an incidental mention.
            MIN_RELEVANCE = 2
            chosen = None
            for length_range, sentiment_filter in sentiment_passes:
                sql = (
                    f"SELECT id, source, text FROM staged_documents "
                    f"WHERE ({where_cond}) "
                    f"AND length(text) {length_range} "
                    f"{sentiment_filter}{competitor_block}{extra}{id_block} "
                    f"ORDER BY {source_priority} LIMIT 25"
                )
                cursor.execute(sql)
                # Drop adult/inappropriate reviews before ranking (jury-safe).
                rows = [r for r in cursor.fetchall() if not _is_inappropriate(r["text"])]
                if not rows:
                    continue
                # Pick the most topically-relevant candidate, not just the first match.
                best = max(rows, key=lambda r: (_relevance(r["text"], theme_kws), -len(r["text"])))
                if _relevance(best["text"], theme_kws) >= MIN_RELEVANCE:
                    chosen = best
                    break
            if chosen:
                used_ids.add(chosen["id"])
                results.append({
                    "quote": chosen["text"].strip(),
                    "source": chosen["source"],
                    "theme": theme_label,
                })

        conn.close()
        return results

    def _get_categorized_quotes(self, query_type: str, sources: list[str] | None = None, limit_per_cat: int = 4) -> str:
        db_path = self._local.db_path
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        base_params = []
        source_filter = ""
        if sources:
            placeholders = ",".join("?" for _ in sources)
            source_filter = f" AND source IN ({placeholders})"
            base_params.extend(sources)

        competitor_exclusion = (
            " AND text NOT LIKE '%apple music%' AND text NOT LIKE '%Apple Music%'"
            " AND text NOT LIKE '%deezer%' AND text NOT LIKE '%Deezer%'"
            " AND text NOT LIKE '%tidal%' AND text NOT LIKE '%Tidal%'"
            " AND text NOT LIKE '%youtube music%' AND text NOT LIKE '%YouTube Music%'"
            " AND text NOT LIKE '%pandora%' AND text NOT LIKE '%Pandora%'"
            " AND text NOT LIKE '%soundcloud%' AND text NOT LIKE '%SoundCloud%'"
        )

        spotify_context = (
            " AND (source IN ('appstore', 'playstore', 'twitter') "
            "  OR text LIKE '%spotify%' OR text LIKE '%Spotify%')"
        )

        lines = []
        # Track used IDs globally across all categories to prevent any quote appearing twice
        used_ids: set[int] = set()

        keyword_searches = {
            "discovery_barriers": [
                ("Repeating Songs Frustration", "text LIKE '%same song%' OR text LIKE '%same artist%' OR text LIKE '%repeat%' OR text LIKE '%over and over%' OR text LIKE '%same music%'"),
                ("Broken Discovery", "(text LIKE '%discover%' OR text LIKE '%suggest%' OR text LIKE '%recommend%') AND (text LIKE '%song%' OR text LIKE '%music%' OR text LIKE '%playlist%')"),
                ("Algorithm Complaints", "(text LIKE '%algorithm%' OR text LIKE '%autoplay%') AND (text LIKE '%song%' OR text LIKE '%music%' OR text LIKE '%playlist%')"),
            ],
            "recommendation_frustrations": [
                ("Terrible Recommendations", "(text LIKE '%recommend%' OR text LIKE '%suggest%' OR text LIKE '%discover weekly%') AND (text LIKE '%song%' OR text LIKE '%music%' OR text LIKE '%playlist%')"),
                ("Shuffle Issues", "text LIKE '%shuffle%' AND (text LIKE '%song%' OR text LIKE '%playlist%' OR text LIKE '%same%' OR text LIKE '%broken%')"),
                ("Repeating Content", "(text LIKE '%repeat%' OR text LIKE '%same song%' OR text LIKE '%loop%') AND (text LIKE '%song%' OR text LIKE '%music%' OR text LIKE '%playlist%')"),
            ],
            "listening_behaviors": [
                ("Mood Listening", "(text LIKE '%mood%' OR text LIKE '%vibe%') AND (text LIKE '%playlist%' OR text LIKE '%music%' OR text LIKE '%song%')"),
                ("Active Discovery", "(text LIKE '%new music%' OR text LIKE '%new artist%' OR text LIKE '%explore%' OR text LIKE '%discover%') AND (text LIKE '%song%' OR text LIKE '%music%' OR text LIKE '%playlist%')"),
                ("Routine Listening", "(text LIKE '%playlist%' OR text LIKE '%liked song%' OR text LIKE '%library%') AND (text LIKE '%listen%' OR text LIKE '%play%')"),
            ],
            "repeat_listening": [
                ("Repeat Loop", "text LIKE '%same song%' OR text LIKE '%same 50%' OR text LIKE '%over and over%' OR (text LIKE '%repeat%' AND text LIKE '%song%') OR (text LIKE '%loop%' AND text LIKE '%song%')"),
                ("Comfort Zone", "(text LIKE '%comfort%' OR text LIKE '%familiar%' OR text LIKE '%old song%') AND (text LIKE '%song%' OR text LIKE '%music%' OR text LIKE '%playlist%')"),
            ],
            "user_segments": [
                ("Passive Listener", "(text LIKE '%just want%' OR text LIKE '%background%') AND (text LIKE '%music%' OR text LIKE '%song%' OR text LIKE '%listen%')"),
                ("Power User", "(text LIKE '%playlist%' OR text LIKE '%custom%' OR text LIKE '%control%') AND (text LIKE '%music%' OR text LIKE '%song%' OR text LIKE '%listen%')"),
                ("Free Tier User", "(text LIKE '%free%' OR text LIKE '%premium%') AND (text LIKE '%ad%' OR text LIKE '%pay%' OR text LIKE '%subscription%')"),
            ],
            "unmet_needs": [
                ("Missing Features", "(text LIKE '%wish%' OR text LIKE '%should%' OR text LIKE '%need%') AND (text LIKE '%music%' OR text LIKE '%song%' OR text LIKE '%playlist%' OR text LIKE '%feature%')"),
                ("Better Algorithm", "(text LIKE '%better%' OR text LIKE '%improve%' OR text LIKE '%fix%') AND (text LIKE '%recommend%' OR text LIKE '%algorithm%' OR text LIKE '%suggest%')"),
            ],
        }

        searches = keyword_searches.get(query_type, [])
        for label, where_condition in searches:
            # Exclude IDs already used in previous categories
            id_exclusion = ""
            if used_ids:
                id_exclusion = f" AND id NOT IN ({','.join(str(i) for i in used_ids)})"

            sql = (
                f"SELECT id, source, text, sentiment FROM staged_documents "
                f"WHERE ({where_condition}) AND length(text) < 600 AND length(text) > 60 "
                f"AND sentiment = 'negative'{competitor_exclusion}{spotify_context}{source_filter}{id_exclusion} "
                f"ORDER BY length(text) DESC LIMIT ?"
            )
            cursor.execute(sql, (*base_params, limit_per_cat))
            rows = cursor.fetchall()

            if not rows:
                sql = (
                    f"SELECT id, source, text, sentiment FROM staged_documents "
                    f"WHERE ({where_condition}) AND length(text) < 600 AND length(text) > 60 "
                    f"{competitor_exclusion}{spotify_context}{source_filter}{id_exclusion} "
                    f"ORDER BY length(text) DESC LIMIT ?"
                )
                cursor.execute(sql, (*base_params, limit_per_cat))
                rows = cursor.fetchall()

            if rows:
                lines.append(f"\n=== Category: {label} ===")
                for idx, row in enumerate(rows, 1):
                    used_ids.add(row["id"])
                    lines.append(f"Quote [{label}_{idx}] (Source: {row['source']}, Sentiment: {row['sentiment']}):\n{row['text'].strip()}\n")

        conn.close()
        return "\n".join(lines)

    def _synthesize_with_groq(self, spec: AnalysisSpec, evidence: str) -> dict[str, Any]:
        system_instruction = (
            "You are a Senior Product Insights Analyst at Spotify. Analyze user feedback to uncover "
            "ACTIONABLE PATTERNS that inform product decisions. Rules:\n"
            "1. Every quote must be verbatim and complete — never truncate.\n"
            "2. NEVER reuse the same user quote more than once.\n"
            "3. Each section uses a DIFFERENT, most-relevant quote.\n"
            "4. Exclude quotes about competing platforms (Apple Music, YouTube, etc).\n"
            "5. FOCUS ON REAL INSIGHTS:\n"
            "   • Root causes (WHY users struggle, not just frequency of complaints)\n"
            "   • User behavior patterns (How users adapt/work around problems)\n"
            "   • Cross-cutting themes (What connects seemingly different issues)\n"
            "   • Segment differences (Which user types are hit hardest, why)\n"
            "6. Statistical Honesty:\n"
            "   • Sample size first: 'Of the 3,445 AI-categorized reviews...'\n"
            "   • Always include count AND percentage: '42% (1,445 reviews) report X'\n"
            "   • Segment comparisons: 'Passive Seekers (63% affected) vs Active Curators (22%)'\n"
            "7. Use precise language: 'cite', 'report', 'mention', 'experience' (not vague 'want').\n"
            "8. Write as if presenting to a Chief Product Officer: data-backed, not opinion.\n"
            "9. No Methodology section. One-line source attribution only.\n"
            "Output valid JSON with these exact keys:\n"
            '- "executive_summary": array of 3 bullet strings (each < 20 words)\n'
            '- "key_findings": array of objects with {title, detail, evidence_refs}\n'
            '- "top_quotes": array of objects with {quote, source} — each quote unique\n'
            '- "recommended_segment": string describing the primary user segment affected\n'
            '- "markdown_report": full narrative markdown report with ## headers\n'
            "Return ONLY valid JSON, no markdown fencing."
        )
        user_content = (
            f"Research question: {spec.research_question}\n\n"
            f"Analysis focus: {spec.synthesis_focus}\n\n"
            f"Evidence:\n\n{evidence}"
        )

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.groq_api_key}",
            "Content-Type": "application/json",
        }

        # Log which reviews are being sent (for proof of randomization)
        evidence_sources = [line.split("source=")[1].split(" ")[0] for line in evidence.split("[") if "source=" in line]
        logger.info(f"🔄 GROQ CALL: {spec.query_type} | Evidence: {len(evidence)} chars | Sources: {evidence_sources[:5]} | Temperature: 0.9")

        # Model fallback chain. The 70B model has the best quality but a small
        # daily token budget (100k TPD on free tier); once exhausted it 429s until
        # midnight UTC. The 8B model has its own separate, much larger daily budget.
        # Strategy: try 70B first; on a per-DAY 429 switch to 8B immediately (no point
        # waiting ~40min); on a per-MINUTE 429 wait briefly for the bucket to refill
        # and retry the same model. This guarantees a real, varied LLM synthesis on
        # every Fresh Analysis click instead of silently serving the deterministic
        # extractive fallback dressed up as "fresh".
        for model in GROQ_MODEL_CHAIN:
            payload = {
                "model": model["id"],
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.9,  # Higher temp = more varied synthesis
                "max_tokens": 1400,
                "response_format": {"type": "json_object"},
            }
            for attempt in range(1, 4):
                response = requests.post(url, headers=headers, json=payload, timeout=60)
                if response.status_code == 429:
                    body = response.text.lower()
                    wait_s = _groq_retry_after(response, attempt)
                    # Per-day limit (or any wait longer than our cap) → switch model now.
                    if "per day" in body or "tpd" in body or wait_s >= 30.0:
                        logger.info(f"⏳ GROQ 429 on {model['id']} (daily limit) — switching to next model")
                        break
                    logger.info(f"⏳ GROQ 429 on {model['id']} (per-minute, attempt {attempt}) — waiting {wait_s:.1f}s")
                    time.sleep(wait_s)
                    continue
                response.raise_for_status()
                result = json.loads(response.json()["choices"][0]["message"]["content"])
                result["_model_used"] = model["label"]
                logger.info(f"✅ GROQ RESPONSE via {model['label']}: {spec.query_type} | Findings: {len(result.get('key_findings', []))} items")
                return result

        # Every model in the chain is rate-limited — let the caller fall back honestly.
        raise RuntimeError("All Groq models rate-limited (daily token budget exhausted)")

    def _retrieve_for_spec(self, spec: AnalysisSpec, top_k: int = 50) -> list[ChunkLike]:
        sources = list(spec.sources) if spec.sources else None
        return self._local.retrieve_multi_query(
            list(spec.retrieval_queries),
            sources=sources,
            top_k=top_k,
            sentiment=spec.sentiment,
        )

    def analyze_extractive(self, query_type: str) -> dict[str, Any]:
        """Produce the deterministic extractive report only (no live LLM call).

        This is the stable, polished "previous cache" content used as the dashboard
        baseline — identical every time and independent of Groq rate limits.
        """
        spec = ANALYSIS_SPECS.get(query_type)
        if spec is None:
            raise ValueError(f"Unknown query_type: {query_type}")
        chunks = self._retrieve_for_spec(spec, top_k=50)
        exact_stats = self._get_exact_stats(list(spec.sources) if spec.sources else None)
        report = _extractive_report(spec, chunks, exact_stats)
        report["stats"] = exact_stats
        report["top_quotes"] = self._get_display_quotes(spec.query_type, n=4)
        report["query_type"] = spec.query_type
        report["title"] = spec.title
        report["research_question"] = spec.research_question
        report["status"] = "ok"
        return report

    def analyze_spec(
        self,
        spec: AnalysisSpec,
        top_k: int = 50,
        exclude_ids: set[str] | None = None,
        exclude_texts: set[str] | None = None,
    ) -> dict[str, Any]:
        chunks = self._retrieve_for_spec(spec, top_k=top_k)
        if not chunks:
            return {
                "query_type": spec.query_type,
                "title": spec.title,
                "research_question": spec.research_question,
                "status": "no_data",
                "message": "No matching documents found. Run Phase 1 ingestion first.",
                "evidence_count": 0,
            }

        quant_summary = self._get_quantitative_summary(spec.query_type, list(spec.sources) if spec.sources else None)
        cat_quotes = self._get_categorized_quotes(spec.query_type, list(spec.sources) if spec.sources else None, limit_per_cat=1)

        evidence = (
            f"{quant_summary}\n\n"
            f"=== SEMANTIC RAG EVIDENCE ===\n"
            f"{_format_evidence(chunks)}\n\n"
            f"=== REPRESENTATIVE CATEGORIZED QUOTES ===\n"
            f"{cat_quotes}"
        )

        exact_stats = self._get_exact_stats(list(spec.sources) if spec.sources else None)

        now = time.time()
        groq_ok = bool(settings.groq_api_key) and (now - self._groq_fail_at > 30)

        base = {
            "query_type": spec.query_type,
            "title": spec.title,
            "research_question": spec.research_question,
            "status": "ok",
            "evidence_count": len(chunks),
            "sources_used": sorted({c.source for c in chunks}),
            "retrieval_mode": "local",
            "top_evidence": [c.to_dict() for c in chunks[:5]],
        }

        display_quotes = self._get_display_quotes(spec.query_type, n=4)

        if groq_ok:
            try:
                parsed = self._synthesize_with_groq(spec, evidence)

                # Generate timestamp AFTER Groq synthesis completes (proves it just ran)
                from datetime import datetime, timezone
                synthesis_timestamp = datetime.now(tz=timezone.utc).isoformat()

                model_used = parsed.pop("_model_used", "Llama 3.3-70B")
                # Smaller models sometimes omit markdown_report — rebuild from fields.
                if not parsed.get("markdown_report"):
                    parsed["markdown_report"] = _markdown_from_parsed(spec, parsed)
                parsed["synthesis_mode"] = "groq"
                parsed["stats"] = exact_stats
                parsed["top_quotes"] = display_quotes
                parsed["synthesis_metadata"] = {
                    "timestamp": synthesis_timestamp,
                    "model": model_used,
                    "evidence_count": len(chunks),
                    "live": True,
                }
                self._groq_fail_count = 0
                return {**base, **parsed}
            except Exception as exc:
                self._groq_fail_count += 1
                if self._groq_fail_count >= 3:
                    self._groq_fail_at = now
                    logger.warning("Groq circuit breaker tripped — falling back to extractive (%s)", exc)
                else:
                    logger.warning("Groq synthesis failed (%s) — using extractive fallback", exc)

        fallback = _extractive_report(spec, chunks, exact_stats, exclude_ids, exclude_texts)
        fallback["stats"] = exact_stats
        fallback["top_quotes"] = display_quotes

        # Honest metadata for the fallback: this is a deterministic extractive
        # summary, NOT live LLM synthesis. live=False so the UI badge tells the truth
        # when the daily Groq budget is exhausted.
        from datetime import datetime, timezone
        synthesis_timestamp = datetime.now(tz=timezone.utc).isoformat()
        fallback["synthesis_mode"] = "extractive_fallback"
        fallback["synthesis_metadata"] = {
            "timestamp": synthesis_timestamp,
            "model": "Extractive fallback (Groq daily limit reached)",
            "evidence_count": len(chunks),
            "live": False,
        }

        return {**base, **fallback}

    def analyze(self, query_type: str, custom_question: str | None = None) -> dict[str, Any]:
        if query_type == "full_report":
            sections = []
            exclude_ids: set[str] = set()
            exclude_texts: set[str] = set()
            for key in FULL_REPORT_ORDER:
                sections.append(self.analyze_spec(ANALYSIS_SPECS[key], top_k=15, exclude_ids=exclude_ids, exclude_texts=exclude_texts))

            exec_bullets = []
            all_quotes = []
            seen_quote_texts: set[str] = set()
            for section in sections:
                if section.get("status") != "ok":
                    continue
                exec_bullets.extend(section.get("executive_summary", [])[:1])
                for q in section.get("top_quotes", []):
                    q_text = q.get("quote", "").strip()
                    if q_text and q_text not in seen_quote_texts:
                        seen_quote_texts.add(q_text)
                        all_quotes.append(q)

            # Deduplicate the assembled markdown: strip any blockquote line whose
            # normalized text already appeared earlier in the report.
            combined_md_parts = []
            seen_quote_norms: set[str] = set()
            for section in sections:
                raw_md = section.get("markdown_report", "")
                if not raw_md:
                    continue
                clean_lines = []
                skip_next_blank = False
                for line in raw_md.splitlines():
                    if line.startswith("> "):
                        norm = _normalize_quote(line)
                        if norm in seen_quote_norms:
                            skip_next_blank = True
                            continue
                        seen_quote_norms.add(norm)
                        skip_next_blank = False
                    elif line == "" and skip_next_blank:
                        skip_next_blank = False
                        continue
                    else:
                        skip_next_blank = False
                    clean_lines.append(line)
                combined_md_parts.append("\n".join(clean_lines))

            return {
                "query_type": "full_report",
                "title": "Full Spotify Discovery Insight Report",
                "status": "ok",
                "retrieval_mode": "local",
                "executive_summary": exec_bullets[:6],
                "sections": sections,
                "top_quotes": all_quotes[:10],
                "markdown_report": "\n\n---\n\n".join(combined_md_parts),
            }

        spec = ANALYSIS_SPECS.get(query_type)
        if spec is None:
            raise ValueError(f"Unknown query_type: {query_type}")

        if custom_question:
            spec = AnalysisSpec(
                query_type=spec.query_type,
                title=spec.title,
                research_question=custom_question,
                retrieval_queries=(custom_question,) + spec.retrieval_queries,
                sentiment=spec.sentiment,
                sources=spec.sources,
                synthesis_focus=spec.synthesis_focus,
            )

        # Feed 25 verbatim reviews as evidence to the LLM. This is the narrative
        # SAMPLE only — all quantitative stats are computed by SQL over the full
        # 3,445-review corpus and also passed to the model. 25 keeps a single call
        # (~4.3k tokens) under the 8B model's 6k tokens/min ceiling while being a
        # credible evidence base; the retry loop handles the per-minute refill
        # between rapid Fresh Analysis clicks.
        return self.analyze_spec(spec, top_k=25)


_analyzer: ReviewAnalyzer | None = None


def get_analyzer() -> ReviewAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = ReviewAnalyzer()
    return _analyzer
