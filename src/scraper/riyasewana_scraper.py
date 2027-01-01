"""Polite, resumable web scraper for Sri Lankan used vehicles on riyasewana.com.

Respects robots.txt (only accesses public /search/* and /buy/* pages),
applies request rate limiting, excludes PII (seller names and phone numbers),
and saves incremental checkpoints to CSV.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Allow running directly as `python src/scraper/riyasewana_scraper.py`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scraper.parser import parse_ad_detail, parse_search_page

DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "riyasewana_vehicles_raw.csv"
DEFAULT_CLEAN_OUTPUT = PROJECT_ROOT / "data" / "processed" / "riyasewana_vehicles_clean.csv"

CATEGORY_URLS = {
    "Car": "https://riyasewana.com/search/cars",
    "SUV": "https://riyasewana.com/search/suvs",
    "Van": "https://riyasewana.com/search/vans",
    "Pickup": "https://riyasewana.com/search/pickups",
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


def build_session() -> requests.Session:
    """Create a requests.Session with automatic retry on 5xx server errors only."""
    session = requests.Session()
    session.headers.update(HEADERS)
    retry = Retry(
        total=2,
        backoff_factor=1.0,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def collect_listing_cards(
    session: requests.Session,
    category_pages: Dict[str, int],
    delay: float,
) -> List[Dict[str, Any]]:
    """Crawl search result pages across categories and collect unique listing URLs."""
    all_cards: List[Dict[str, Any]] = []
    seen_urls: Set[str] = set()

    for vehicle_type, num_pages in category_pages.items():
        if num_pages <= 0:
            continue
        base_url = CATEGORY_URLS[vehicle_type]
        cat_count = 0
        print(f"\n[Search] Category={vehicle_type} | target pages={num_pages}")

        for page in range(1, num_pages + 1):
            url = base_url if page == 1 else f"{base_url}?page={page}"
            try:
                resp = session.get(url, timeout=20)
                if resp.status_code != 200:
                    print(f"  Page {page}: HTTP {resp.status_code} - skipping")
                    continue
                cards = parse_search_page(resp.text, vehicle_type=vehicle_type)
                if not cards:
                    print(f"  Page {page}: 0 cards found - stopping category")
                    break
                new_in_page = 0
                for card in cards:
                    if card["url"] not in seen_urls:
                        seen_urls.add(card["url"])
                        all_cards.append(card)
                        new_in_page += 1
                        cat_count += 1
                if page == 1 or page % 5 == 0 or page == num_pages:
                    print(
                        f"  Page {page}/{num_pages}: +{new_in_page} unique ads "
                        f"(category total: {cat_count})"
                    )
            except Exception as exc:
                print(f"  Page {page}: error {type(exc).__name__}: {exc}")

            time.sleep(delay + random.uniform(0.05, 0.2))

    print(f"\n[Search] Total unique listing URLs discovered: {len(all_cards)}")
    return all_cards


def fetch_single_ad(
    session: requests.Session,
    card: Dict[str, Any],
    delay: float,
) -> Dict[str, Any] | None:
    """Fetch and parse a single listing detail page."""
    time.sleep(delay + random.uniform(0.05, 0.15))
    try:
        resp = session.get(card["url"], timeout=20)
        if resp.status_code != 200:
            return None
        record = parse_ad_detail(
            html=resp.text,
            url=card["url"],
            vehicle_type=card["vehicle_type"],
            is_promoted=card["is_promoted"],
        )
        record["scraped_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return record
    except Exception:
        return None


def clean_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Produce a cleaned ML-ready dataset while preserving raw data untouched."""
    df = raw_df.copy()

    # Drop exact duplicate ads
    df = df.drop_duplicates(subset=["ad_id"], keep="first")

    # Strip whitespace on key categorical strings
    str_cols = ["make", "model", "condition", "transmission", "fuel_type", "location", "vehicle_type"]
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
            df.loc[df[col].isin(["", "-", "N/A", "None", "nan"]), col] = pd.NA

    # Keep listings with a valid numeric price (exclude 'Negotiable' / missing price)
    df = df[df["price_lkr"].notna()].copy()

    # Convert numeric columns cleanly
    for num_col in ["price_lkr", "year", "mileage_km", "engine_cc"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    # Filter realistic Sri Lankan passenger vehicle bounds (removes obvious typos like Rs. 100 or Year 1900)
    # 300,000 LKR to 250,000,000 LKR; Year 1970 to 2027
    df = df[df["price_lkr"].between(300_000, 250_000_000)]
    df = df[df["year"].isna() | df["year"].between(1970, 2027)]
    df = df[df["mileage_km"].isna() | df["mileage_km"].between(0, 1_500_000)]
    df = df[df["engine_cc"].isna() | df["engine_cc"].between(50, 8_000)]

    # Must have core vehicle identifiers
    df = df[df["make"].notna() & df["model"].notna() & df["year"].notna()]

    # Standardize Make casing
    df["make"] = df["make"].str.title()

    return df.reset_index(drop=True)


def save_records(records: List[Dict[str, Any]], output_path: Path) -> pd.DataFrame:
    """Write collected records to CSV safely."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    if "ad_id" in df.columns:
        df = df.drop_duplicates(subset=["ad_id"], keep="last")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scrape Sri Lankan used vehicle listings from riyasewana.com"
    )
    parser.add_argument("--cars-pages", type=int, default=35, help="Search pages for Cars")
    parser.add_argument("--suvs-pages", type=int, default=15, help="Search pages for SUVs")
    parser.add_argument("--vans-pages", type=int, default=8, help="Search pages for Vans")
    parser.add_argument("--pickups-pages", type=int, default=4, help="Search pages for Pickups")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent worker threads (keep 1 to avoid 429)")
    parser.add_argument("--search-delay", type=float, default=1.5, help="Delay between search pages (s)")
    parser.add_argument("--detail-delay", type=float, default=2.0, help="Delay per worker on ad pages (s)")
    parser.add_argument("--checkpoint-every", type=int, default=150, help="Save CSV every N ads")
    parser.add_argument("--max-ads", type=int, default=0, help="Optional cap on detail ads (0 = no cap)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Raw CSV output path")
    parser.add_argument("--clean-output", type=Path, default=DEFAULT_CLEAN_OUTPUT, help="Cleaned CSV output path")
    parser.add_argument("--resume", action="store_true", help="Skip ad URLs already present in output CSV")
    args = parser.parse_args()

    existing_records: List[Dict[str, Any]] = []
    scraped_urls: Set[str] = set()
    if args.resume and args.output.exists():
        existing_df = pd.read_csv(args.output)
        existing_records = existing_df.to_dict(orient="records")
        scraped_urls = set(existing_df["url"].dropna().astype(str).tolist())
        print(f"[Resume] Loaded {len(existing_records)} existing records from {args.output}")

    session = build_session()
    category_pages = {
        "Car": args.cars_pages,
        "SUV": args.suvs_pages,
        "Van": args.vans_pages,
        "Pickup": args.pickups_pages,
    }

    cards = collect_listing_cards(session, category_pages, delay=args.search_delay)
    pending_cards = [c for c in cards if c["url"] not in scraped_urls]
    if args.max_ads > 0:
        pending_cards = pending_cards[: args.max_ads]

    print(f"[Details] Fetching {len(pending_cards)} ad detail pages using {args.workers} workers...")
    start_time = time.time()
    records = list(existing_records)
    completed = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(fetch_single_ad, session, card, args.detail_delay): card
            for card in pending_cards
        }
        for future in as_completed(futures):
            completed += 1
            rec = future.result()
            if rec is not None:
                records.append(rec)
            else:
                failed += 1

            if completed % args.checkpoint_every == 0 or completed == len(pending_cards):
                save_records(records, args.output)
                elapsed = time.time() - start_time
                rate = completed / max(elapsed, 0.1)
                print(
                    f"  Progress: {completed}/{len(pending_cards)} "
                    f"| saved={len(records)} | failed={failed} "
                    f"| elapsed={elapsed:.1f}s ({rate:.1f} ads/s)"
                )

    raw_df = save_records(records, args.output)
    clean_df = clean_dataset(raw_df)
    args.clean_output.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(args.clean_output, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print(f"DONE! Raw records:   {len(raw_df):,} -> {args.output}")
    print(f"DONE! Clean records: {len(clean_df):,} -> {args.clean_output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
