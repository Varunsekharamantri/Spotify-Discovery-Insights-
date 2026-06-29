"""
Predefined research questions mapped to retrieval + synthesis prompts.
These align with Part 1 of the Spotify assignment.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AnalysisSpec:
    query_type: str
    title: str
    research_question: str
    retrieval_queries: tuple[str, ...]
    sentiment: str | None = None
    sources: tuple[str, ...] | None = None
    synthesis_focus: str = ""


ANALYSIS_SPECS: dict[str, AnalysisSpec] = {
    "discovery_barriers": AnalysisSpec(
        query_type="discovery_barriers",
        title="Why users struggle to discover new music",
        research_question="Why do users struggle to discover new music on Spotify?",
        retrieval_queries=(
            "can't discover new music spotify stuck same artists",
            "spotify discovery not working hard to find new songs",
            "spotify only recommends what I already know",
        ),
        synthesis_focus=(
            "Identify root barriers (algorithm, UX, library, habit). "
            "Rank top 5 barriers with estimated frequency and evidence quotes."
        ),
    ),
    "recommendation_frustrations": AnalysisSpec(
        query_type="recommendation_frustrations",
        title="Frustrations with Spotify recommendations",
        research_question="What are the most common frustrations with Spotify recommendations?",
        retrieval_queries=(
            "spotify recommendations terrible useless bad algorithm",
            "discover weekly disappointing same songs repeat",
            "spotify radio plays same songs autoplay boring",
        ),
        sentiment="negative",
        synthesis_focus=(
            "Build a frustration taxonomy. For each frustration give root cause, "
            "frequency signal, and 2 verbatim quotes."
        ),
    ),
    "listening_behaviors": AnalysisSpec(
        query_type="listening_behaviors",
        title="Listening behaviors users are trying to achieve",
        research_question="What listening behaviors are users trying to achieve?",
        retrieval_queries=(
            "I want spotify to find new music for me",
            "I wish spotify would recommend something different",
            "when studying working mood playlist spotify",
            "I keep going back to same playlist spotify",
        ),
        synthesis_focus=(
            "Extract Jobs-To-Be-Done statements: When [situation], I want [motivation], "
            "so I can [outcome]. Provide 4-6 JTBD with confidence scores."
        ),
    ),
    "repeat_listening": AnalysisSpec(
        query_type="repeat_listening",
        title="Why users repeat the same content",
        research_question="What causes users to repeatedly listen to the same content?",
        retrieval_queries=(
            "spotify same 50 songs over and over",
            "repeat listening familiar playlist comfort zone",
            "spotify algorithm loop same artists daily mix",
        ),
        synthesis_focus=(
            "Separate system causes vs user habit causes. "
            "Explain why repeat listening persists despite wanting discovery."
        ),
    ),
    "user_segments": AnalysisSpec(
        query_type="user_segments",
        title="User segments with different discovery challenges",
        research_question="Which user segments experience different discovery challenges?",
        retrieval_queries=(
            "casual listener spotify discovery passive",
            "power user spotify recommendations advanced",
            "student study focus music spotify discovery",
            "new music fan spotify algorithm distrust",
        ),
        synthesis_focus=(
            "Define 4-5 personas with age skew, core pain, discovery behavior, "
            "and recommended product angle for each."
        ),
    ),
    "unmet_needs": AnalysisSpec(
        query_type="unmet_needs",
        title="Cross-source unmet needs",
        research_question="What unmet needs emerge consistently across reviews?",
        retrieval_queries=(
            "spotify should add feature wish discovery",
            "spotify missing mood context playlist",
            "what I want spotify to do better music discovery",
            "spotify needs better recommendation explainability",
        ),
        synthesis_focus=(
            "List top 5 unmet needs ranked by cross-source frequency. "
            "Each need needs business impact and supporting quotes from multiple sources."
        ),
    ),
}

FULL_REPORT_ORDER = [
    "discovery_barriers",
    "recommendation_frustrations",
    "listening_behaviors",
    "repeat_listening",
    "user_segments",
    "unmet_needs",
]
