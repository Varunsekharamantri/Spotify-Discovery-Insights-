"""
run_ingestion.py
----------------
CLI runner for Phase 1 -- runs all 5 scrapers in sequence,
normalises the output, and either:
  A. POSTs to the local FastAPI server (if --api mode)
  B. Inserts directly into the SQLite database (default)

Usage:
  python run_ingestion.py                    # Run all scrapers, insert to DB
  python run_ingestion.py --sources reddit appstore
  python run_ingestion.py --api-url http://localhost:8000
  python run_ingestion.py --dry-run          # Scrape but don't save

Progress is displayed via a rich terminal UI.
"""

from __future__ import annotations

# Force UTF-8 on Windows to avoid cp1252 UnicodeEncodeError
import sys
import io
if hasattr(sys.stdout, 'buffer') and sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'buffer') and sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import argparse
import json
import logging
import os
import time
from datetime import datetime, timezone

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from config import settings
from database import insert_documents, get_total_count, get_counts_by_source
from models import SourceType
from scrapers import (
    AppStoreScraper,
    PlayStoreScraper,
    RedditScraper,
    ForumScraper,
    TwitterScraper,
)

console = Console()

# ─────────────────────────────────────────────────────────────────
# Source registry
# ─────────────────────────────────────────────────────────────────

ALL_SOURCES = {
    "appstore":  lambda: AppStoreScraper().scrape(),
    "playstore": lambda: PlayStoreScraper().scrape(),
    "reddit":    lambda: RedditScraper().scrape(),
    "forum":     lambda: ForumScraper().scrape(),
    "twitter":   lambda: TwitterScraper().scrape(),
}

SOURCE_LABELS = {
    "appstore":  "[AppStore] ",
    "playstore": "[Play]     ",
    "reddit":    "[Reddit]   ",
    "forum":     "[Forum]    ",
    "twitter":   "[Twitter]  ",
}


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def post_to_api(documents: list, api_url: str) -> dict:
    """POSTs normalised documents to the FastAPI ingest endpoint."""
    payload = {
        "documents": [json.loads(doc.model_dump_json()) for doc in documents]
    }
    with httpx.Client(timeout=60) as client:
        resp = client.post(f"{api_url}/api/ingest", json=payload)
        resp.raise_for_status()
        return resp.json()


def print_summary_table(results: dict[str, dict]) -> None:
    """Prints a rich table summarising per-source results."""
    table = Table(
        title="Phase 1 Ingestion Summary",
        show_header=True,
        header_style="bold cyan",
        border_style="bright_blue",
    )
    table.add_column("Source",   style="bold white", width=14)
    table.add_column("Scraped",  justify="right")
    table.add_column("Inserted", justify="right", style="green")
    table.add_column("Dupes",    justify="right", style="yellow")
    table.add_column("Non-EN",   justify="right", style="dim")
    table.add_column("Time (s)", justify="right", style="dim")

    total_scraped  = 0
    total_inserted = 0
    total_dupes    = 0
    total_non_en   = 0

    for source, data in results.items():
        label = SOURCE_LABELS.get(source, source)
        table.add_row(
            label,
            str(data.get("scraped",   0)),
            str(data.get("inserted",  0)),
            str(data.get("dupes",     0)),
            str(data.get("non_en",    0)),
            f"{data.get('time_s', 0):.1f}",
        )
        total_scraped  += data.get("scraped",   0)
        total_inserted += data.get("inserted",  0)
        total_dupes    += data.get("dupes",     0)
        total_non_en   += data.get("non_en",    0)

    table.add_section()
    table.add_row(
        "[bold]TOTAL[/bold]",
        f"[bold]{total_scraped}[/bold]",
        f"[bold green]{total_inserted}[/bold green]",
        f"[bold yellow]{total_dupes}[/bold yellow]",
        f"[bold dim]{total_non_en}[/bold dim]",
        "",
    )

    console.print(table)
    console.print(
        f"\n[bold green]Total documents in DB: {get_total_count()}[/bold green]"
    )


# ─────────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────────

def run(sources: list[str], api_url: str | None, dry_run: bool) -> None:
    console.print(
        Panel.fit(
            "[bold cyan]Spotify Discovery Engine -- Phase 1 Ingestion[/bold cyan]\n"
            f"Sources: {', '.join(sources)}\n"
            f"Mode:    {'DRY RUN' if dry_run else ('API -> ' + api_url) if api_url else 'Direct DB'}",
            border_style="cyan",
        )
    )

    results: dict[str, dict] = {}

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    ) as progress:

        overall = progress.add_task("[white]Overall progress", total=len(sources))

        for source_name in sources:
            scrape_fn = ALL_SOURCES.get(source_name)
            if scrape_fn is None:
                console.print(f"[red]Unknown source: {source_name}[/red]")
                continue

            label = SOURCE_LABELS.get(source_name, source_name)
            task = progress.add_task(f"{label}", total=None)

            start = time.time()
            try:
                documents = scrape_fn()
                elapsed = time.time() - start

                scraped = len(documents)
                inserted = dupes = non_en = 0

                if not dry_run and documents:
                    if api_url:
                        resp = post_to_api(documents, api_url)
                        inserted = resp.get("accepted",              0)
                        dupes    = resp.get("duplicates_skipped",    0)
                        non_en   = resp.get("non_english_skipped",   0)
                    else:
                        result   = insert_documents(documents)
                        inserted = result.inserted
                        dupes    = result.duplicate
                        non_en   = result.non_english

                results[source_name] = {
                    "scraped":  scraped,
                    "inserted": inserted,
                    "dupes":    dupes,
                    "non_en":   non_en,
                    "time_s":   elapsed,
                }

                progress.update(
                    task,
                    description=(
                        f"[green]OK {label} -- "
                        f"{scraped} scraped / {inserted} inserted[/green]"
                    ),
                    completed=1,
                    total=1,
                )

            except Exception as exc:
                elapsed = time.time() - start
                console.print(
                    f"[red]FAIL {source_name} after {elapsed:.1f}s: {exc}[/red]"
                )
                results[source_name] = {
                    "scraped": 0, "inserted": 0,
                    "dupes":   0, "non_en":   0,
                    "time_s":  elapsed,
                    "error":   str(exc),
                }
                progress.update(
                    task,
                    description=f"[red]FAIL {label} -- FAILED[/red]",
                    completed=1, total=1,
                )

            progress.advance(overall)

    # Final summary
    console.rule("[bold cyan]Ingestion Complete[/bold cyan]")
    print_summary_table(results)

    # Write results to JSON log
    os.makedirs("./data", exist_ok=True)
    log_path = f"./data/ingestion_log_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    try:
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(
                {"timestamp": datetime.now(timezone.utc).isoformat(), "results": results},
                f, indent=2, default=str,
            )
        console.print(f"[dim]Log saved to: {log_path}[/dim]")
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 - Spotify Discovery Engine Ingestion Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_ingestion.py
  python run_ingestion.py --sources appstore playstore
  python run_ingestion.py --api-url http://localhost:8000
  python run_ingestion.py --dry-run
        """,
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=list(ALL_SOURCES.keys()),
        default=list(ALL_SOURCES.keys()),
        help="Which sources to scrape (default: all)",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=None,
        help="POST to FastAPI instead of direct DB insert",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scrape but do not save anything",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=settings.log_level,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    run(
        sources=args.sources,
        api_url=args.api_url,
        dry_run=args.dry_run,
    )
