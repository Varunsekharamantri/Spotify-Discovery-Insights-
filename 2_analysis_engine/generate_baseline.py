"""
Generate the deterministic extractive scaffold for the dashboard reports.

The dashboard serves data/baseline_reports.json instantly on every load. In the
current design that file holds the **Claude (Opus 4.8) analysis**, authored over
the corpus — it is the source of truth for the live dashboard.

⚠️  This script produces the older *extractive* report (retrieval + SQL stats,
no LLM prose). Running it OVERWRITES data/baseline_reports.json and would replace
the Claude analysis with extractive text. Only run it if you intend to rebuild
the extractive scaffold from scratch; otherwise leave the Claude reports in place.

Usage:
    python generate_baseline.py
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from analyzer import get_analyzer
from queries import ANALYSIS_SPECS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASELINE_PATH = Path(__file__).parent / "data" / "baseline_reports.json"


def main() -> None:
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    analyzer = get_analyzer()

    reports: dict[str, dict] = {}
    query_types = list(ANALYSIS_SPECS.keys())
    logger.info("Generating baseline for %d query types: %s", len(query_types), query_types)

    for i, qt in enumerate(query_types, start=1):
        logger.info("[%d/%d] Generating baseline: %s", i, len(query_types), qt)
        # Use the deterministic extractive report — this is the stable, polished
        # "previous cache" content (full 50-review retrieval + quantified stats),
        # identical every load and independent of Groq rate limits.
        result = analyzer.analyze_extractive(qt)
        # Tag as baseline so the UI badge is honest about what it's showing.
        meta = result.setdefault("synthesis_metadata", {})
        meta["baseline"] = True
        meta["generated_at"] = datetime.now(tz=timezone.utc).isoformat()
        reports[qt] = result

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "reports": reports,
    }
    BASELINE_PATH.write_text(json.dumps(payload, indent=2))
    logger.info("✅ Wrote %d baseline reports to %s", len(reports), BASELINE_PATH)


if __name__ == "__main__":
    main()
