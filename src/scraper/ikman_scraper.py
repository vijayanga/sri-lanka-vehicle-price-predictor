"""Polite, resumable web scraper for Sri Lankan used vehicles on ikman.lk.

Respects robots.txt (only crawls allowed `/en/ads/sri-lanka/<category>?page=N`
and `/en/ad/<slug>` pages), uses thread-local sessions, applies polite pacing,
halts cleanly if HTTP 429/403 rate limiting occurs, excludes PII, and checkpoints
progress atomically to CSV.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scraper.ikman_parser import parse_ad_detail, parse_serp_page

DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "sri_lanka_vehicles_raw.csv"
DEFAULT_CLEAN_OUTPUT = PROJECT_ROOT / "data" / "processed" / "sri_lanka_vehicles_clean.csv"

CATEGORY_URLS = {
    "Car": "https://ikman.lk/en/ads/sri-lanka/cars",
    "Van": "https://ikman.lk/en/ads/sri-lanka/vans",
    "Three-Wheeler": "https://ikman.lk/en/ads/sri-lanka/three-wheelers",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_thread_local = threading.local()


def get_thread_session() -> requests.Session:
    """Return a thread-local requests.Session (safe for multi-threaded use)."""
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update(HEADERS)
        retry = Retry(
            total=2,
            backoff_factor=1.0,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _thread_local.session = session
    return session


def fetch_serp_page(
    vehicle_type: str,
    page: int,
    delay: float,
    stop_event: threading.Event,
) -> Tuple[str, int, List[Dict[str, Any]]]:
    """Fetch and parse a single SERP page."""
    if stop_event.is_set():
        return "stopped", page, []
    time.sleep(delay + random.uniform(0.05, 0.2))
    if stop_event.is_set():
        return "stopped", page, []

    base_url = CATEGORY_URLS[vehicle_type]
    url = base_url if page == 1 else f"{base_url}?page={page}"
    session = get_thread_session()
    try:
        resp = session.get(url, timeout=(10, 20))
        if resp.status_code in {403, 429}:
            return f"http_{resp.status_code}", page, []
        if resp.status_code != 200:
            return f"http_{resp.status_code}", page, []
        cards = parse_serp_page(resp.text, vehicle_type=vehicle_type)
        return "ok", page, cards
    except Exception as exc:
        return f"err_{type(exc).__name__}", page, []


def collect_listing_cards(
    category_ranges: Dict[str, Tuple[int, int]],
    delay: float,
    workers: int = 4,
) -> List[Dict[str, Any]]:
    """Crawl search result page ranges across categories and return unique listing cards."""
    all_cards: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    stop_event = threading.Event()
    consecutive_blocks = 0

    for vehicle_type, (start_page, end_page) in category_ranges.items():
        if end_page < start_page or stop_event.is_set():
            continue
        pages = list(range(start_page, end_page + 1))
        cat_count = 0
        done_pages = 0
        print(
            f"\n[Search] Category={vehicle_type} | pages {start_page}..{end_page} "
            f"({len(pages)} pages, {workers} workers)"
        )

        with ThreadPoolExecutor(max_workers=min(workers, 4)) as executor:
            futures = {
                executor.submit(fetch_serp_page, vehicle_type, p, delay, stop_event): p
                for p in pages
            }
            for future in as_completed(futures):
                done_pages += 1
                status, page_num, cards = future.result()
                if status == "ok":
                    consecutive_blocks = 0
                    for card in cards:
                        if card["ad_id"] not in seen_ids:
                            seen_ids.add(card["ad_id"])
                            all_cards.append(card)
                            cat_count += 1
                elif status in {"http_429", "http_403"}:
                    consecutive_blocks += 1
                    print(f"  Page {page_num}: {status}")
                    if consecutive_blocks >= 4 and not stop_event.is_set():
                        print("  [Circuit Breaker] Stopping search crawl due to rate limit.")
                        stop_event.set()
                elif status != "stopped":
                    print(f"  Page {page_num}: {status}")

                if done_pages % 20 == 0 or done_pages == len(pages):
                    print(
                        f"  Search progress: {done_pages}/{len(pages)} pages "
                        f"| unique category ads: {cat_count}"
                    )

    print(f"\n[Search] Total unique listing URLs discovered: {len(all_cards)}")
    return all_cards


def fetch_single_ad(
    card: Dict[str, Any],
    delay: float,
    stop_event: threading.Event,
) -> Tuple[str, Dict[str, Any] | None]:
    """Fetch and parse a single listing detail page. Returns (status, record)."""
    if stop_event.is_set():
        return "stopped", None

    time.sleep(delay + random.uniform(0.03, 0.12))
    if stop_event.is_set():
        return "stopped", None

    session = get_thread_session()
    try:
        resp = session.get(card["url"], timeout=(10, 20))
        if resp.status_code in {403, 429}:
            return f"http_{resp.status_code}", None
        if resp.status_code != 200:
            return f"http_{resp.status_code}", None

        record = parse_ad_detail(
            html=resp.text,
            url=card["url"],
            vehicle_type=card["vehicle_type"],
            card_meta=card,
        )
        if record is None:
            return "parse_empty", None
        record["scraped_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return "ok", record
    except Exception as exc:
        return f"err_{type(exc).__name__}", None


def clean_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Create a cleaned ML-ready dataset while keeping raw scraped data preserved."""
    df = raw_df.copy()
    df = df.drop_duplicates(subset=["ad_id"], keep="first")

    str_cols = [
        "make",
        "model",
        "trim_edition",
        "condition",
        "transmission",
        "body_type",
        "fuel_type",
        "district",
        "city",
        "vehicle_type",
        "membership_level",
    ]
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
            df.loc[df[col].isin(["", "-", "N/A", "None", "nan"]), col] = pd.NA

    for num_col in ["price_lkr", "year", "mileage_km", "engine_cc", "latitude", "longitude", "views"]:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    # Filter realistic Sri Lankan passenger vehicle ranges (drops missing prices & obvious typos)
    df = df[df["price_lkr"].notna()].copy()
    df = df[df["price_lkr"].between(300_000, 250_000_000)]
    df = df[df["year"].notna() & df["year"].between(1970, 2027)]
    df = df[df["mileage_km"].isna() | df["mileage_km"].between(0, 1_500_000)]
    df = df[df["engine_cc"].isna() | df["engine_cc"].between(50, 8_000)]
    df = df[df["make"].notna() & df["model"].notna()]

    # Clean mojibake / standardize body_type
    if "body_type" in df.columns:
        df["body_type"] = (
            df["body_type"]
            .str.replace("CoupÃ©", "Coupe", regex=False)
            .str.replace("Coupé", "Coupe", regex=False)
        )
        df.loc[df["vehicle_type"].eq("Van") & df["body_type"].isna(), "body_type"] = "Van"

    # Feature: approximate vehicle age at scrape year
    df["vehicle_age"] = (2026 - df["year"]).clip(lower=0)

    return df.reset_index(drop=True)


def save_records(records: List[Dict[str, Any]], output_path: Path, is_final: bool = False) -> pd.DataFrame:
    """Persist collected records safely to CSV (tolerant of Windows/OneDrive file locks)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    if not df.empty and "ad_id" in df.columns:
        df = df.drop_duplicates(subset=["ad_id"], keep="last")

    tmp_path = output_path.with_suffix(".tmp.csv")
    df.to_csv(tmp_path, index=False, encoding="utf-8-sig")

    for attempt in range(3):
        try:
            os.replace(tmp_path, output_path)
            return df
        except PermissionError:
            time.sleep(0.5 * (attempt + 1))

    fallback_path = output_path.with_name(f"{output_path.stem}_latest.csv")
    os.replace(tmp_path, fallback_path)
    if is_final:
        print(f"  [Warning] {output_path.name} was locked; wrote final data to {fallback_path}")
    else:
        print(f"  [Warning] {output_path.name} locked by OneDrive/Excel; checkpointed to {fallback_path.name}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scrape Sri Lankan used vehicle listings from ikman.lk"
    )
    parser.add_argument("--cars-start-page", type=int, default=1, help="First search page for Cars")
    parser.add_argument("--cars-pages", type=int, default=45, help="Last search page for Cars (~25 ads/page)")
    parser.add_argument("--vans-start-page", type=int, default=1, help="First search page for Vans")
    parser.add_argument("--vans-pages", type=int, default=10, help="Last search page for Vans (~25 ads/page)")
    parser.add_argument("--workers", type=int, default=5, help="Concurrent worker threads (polite: 3-6)")
    parser.add_argument("--search-delay", type=float, default=0.25, help="Delay per worker on search pages (s)")
    parser.add_argument("--detail-delay", type=float, default=0.15, help="Delay per worker on ad pages (s)")
    parser.add_argument("--checkpoint-every", type=int, default=200, help="Save CSV every N ads")
    parser.add_argument("--max-ads", type=int, default=0, help="Optional cap on new detail ads (0 = no cap)")
    parser.add_argument("--target-total", type=int, default=0, help="Stop once total records reach N (0 = no cap)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Raw CSV output path")
    parser.add_argument("--clean-output", type=Path, default=DEFAULT_CLEAN_OUTPUT, help="Clean CSV output path")
    parser.add_argument("--seed-csv", type=Path, default=None, help="Optional existing CSV to preload & deduplicate")
    parser.add_argument("--resume", action="store_true", help="Skip ad IDs already present in output/seed CSV")
    parser.add_argument("--refresh-cards", action="store_true", help="Force fresh search page crawl instead of cache")
    parser.add_argument(
        "--cards-cache",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "discovered_cards.json",
        help="Path to cache discovered listing URLs",
    )
    args = parser.parse_args()

    existing_records: List[Dict[str, Any]] = []
    scraped_ids: Set[str] = set()

    # Load existing records from seed CSV and/or output CSV
    candidate_paths: List[Path] = []
    if args.seed_csv and args.seed_csv.exists():
        candidate_paths.append(args.seed_csv)
    if args.resume and args.output.exists() and args.output not in candidate_paths:
        candidate_paths.append(args.output)

    for p in candidate_paths:
        df_existing = pd.read_csv(p)
        for rec in df_existing.to_dict(orient="records"):
            aid = str(rec.get("ad_id", ""))
            if aid and aid not in scraped_ids:
                scraped_ids.add(aid)
                existing_records.append(rec)
        print(f"[Resume] Loaded records from {p.name} (total unique preloaded: {len(existing_records):,})")

    category_ranges = {
        "Car": (args.cars_start_page, args.cars_pages),
        "Van": (args.vans_start_page, args.vans_pages),
    }

    if args.resume and not args.refresh_cards and args.cards_cache.exists():
        cards = json.loads(args.cards_cache.read_text(encoding="utf-8"))
        print(f"[Cache] Loaded {len(cards):,} discovered listing URLs from {args.cards_cache}")
    else:
        cards = collect_listing_cards(category_ranges, delay=args.search_delay, workers=min(args.workers, 4))
        # Merge with existing cached cards if present
        if args.cards_cache.exists():
            old_cards = json.loads(args.cards_cache.read_text(encoding="utf-8"))
            seen = {c["ad_id"] for c in cards}
            for c in old_cards:
                if c.get("ad_id") not in seen:
                    cards.append(c)
                    seen.add(c["ad_id"])
        args.cards_cache.parent.mkdir(parents=True, exist_ok=True)
        args.cards_cache.write_text(json.dumps(cards, indent=2), encoding="utf-8")
        print(f"[Cache] Saved {len(cards):,} total unique listing URLs to {args.cards_cache}")

    pending_cards = [c for c in cards if c["ad_id"] not in scraped_ids]
    if args.target_total > 0:
        needed = max(0, args.target_total - len(existing_records))
        # Add small buffer (~3%) for occasional failed/dropped ads
        pending_cards = pending_cards[: int(needed * 1.03) + 20]
    if args.max_ads > 0:
        pending_cards = pending_cards[: args.max_ads]

    print(
        f"[Details] Preloaded={len(existing_records):,} | Fetching {len(pending_cards):,} new ad detail pages "
        f"using {args.workers} workers..."
    )
    start_time = time.time()
    records = list(existing_records)
    completed = 0
    failed = 0
    consecutive_blocks = 0
    stop_event = threading.Event()
    batch_size = max(args.checkpoint_every, 100)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for batch_start in range(0, len(pending_cards), batch_size):
            if stop_event.is_set():
                break
            batch = pending_cards[batch_start : batch_start + batch_size]
            futures = {
                executor.submit(fetch_single_ad, card, args.detail_delay, stop_event): card
                for card in batch
            }
            for future in as_completed(futures):
                completed += 1
                status, rec = future.result()
                if status == "ok" and rec is not None:
                    records.append(rec)
                    consecutive_blocks = 0
                elif status in {"http_429", "http_403"}:
                    failed += 1
                    consecutive_blocks += 1
                    if consecutive_blocks >= 6 and not stop_event.is_set():
                        print(
                            f"  [Circuit Breaker] Detected {consecutive_blocks} consecutive "
                            f"{status} responses; stopping cleanly."
                        )
                        stop_event.set()
                elif status != "stopped":
                    failed += 1

                if completed % 50 == 0 and completed % batch_size != 0:
                    elapsed = time.time() - start_time
                    rate = completed / max(elapsed, 0.1)
                    print(
                        f"  ... {completed}/{len(pending_cards)} "
                        f"| total_saved={len(records):,} | failed={failed} "
                        f"| {rate:.1f} ads/s"
                    )

            save_records(records, args.output)
            elapsed = time.time() - start_time
            rate = completed / max(elapsed, 0.1)
            print(
                f"  Checkpoint: {completed}/{len(pending_cards)} "
                f"| total_saved={len(records):,} | failed={failed} "
                f"| elapsed={elapsed:.1f}s ({rate:.1f} ads/s)"
            )

    raw_df = save_records(records, args.output, is_final=True)
    clean_df = clean_dataset(raw_df)
    args.clean_output.parent.mkdir(parents=True, exist_ok=True)
    tmp_clean = args.clean_output.with_suffix(".tmp.csv")
    clean_df.to_csv(tmp_clean, index=False, encoding="utf-8-sig")
    try:
        os.replace(tmp_clean, args.clean_output)
    except PermissionError:
        fallback_clean = args.clean_output.with_name(f"{args.clean_output.stem}_latest.csv")
        os.replace(tmp_clean, fallback_clean)
        print(f"  [Warning] {args.clean_output.name} was locked; wrote clean data to {fallback_clean}")

    print("\n" + "=" * 65)
    print(f"DONE! Raw records:   {len(raw_df):,} -> {args.output}")
    print(f"DONE! Clean records: {len(clean_df):,} -> {args.clean_output}")
    print("=" * 65)


if __name__ == "__main__":
    main()
