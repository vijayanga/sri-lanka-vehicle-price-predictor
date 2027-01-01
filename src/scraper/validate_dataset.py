"""Validate and summarize the scraped Sri Lankan vehicle dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "sri_lanka_vehicles_5k_raw.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "sri_lanka_vehicles_5k_clean.csv"


def summarize(raw_path: Path, clean_path: Path) -> None:
    raw_df = pd.read_csv(raw_path)
    clean_df = pd.read_csv(clean_path)

    print("=" * 68)
    print("SRI LANKA USED VEHICLE DATASET - VALIDATION REPORT")
    print("=" * 68)
    print(f"Raw records:   {len(raw_df):,} rows x {raw_df.shape[1]} columns")
    print(f"Clean records: {len(clean_df):,} rows x {clean_df.shape[1]} columns")
    print(f"Dropped rows:  {len(raw_df) - len(clean_df):,} (duplicates / invalid prices / missing core fields)")

    for title, col, top_n in [
        ("Vehicle Types", "vehicle_type", 10),
        ("Body Types", "body_type", 10),
        ("Top 12 Makes", "make", 12),
        ("Fuel Types", "fuel_type", 10),
        ("Transmission", "transmission", 10),
        ("Condition", "condition", 10),
        ("Top 12 Districts", "district", 12),
    ]:
        if col in clean_df.columns:
            print(f"\n--- {title} (Clean) ---")
            print(clean_df[col].value_counts(dropna=False).head(top_n).to_string())

    print("\n--- Numeric Summary (Clean) ---")
    num_cols = [c for c in ["price_lkr", "year", "vehicle_age", "mileage_km", "engine_cc", "views"] if c in clean_df.columns]
    print(clean_df[num_cols].describe().round(1).to_string())

    print("\n--- Missing Values (%) in Clean Dataset ---")
    missing_pct = (clean_df.isna().mean() * 100).round(2)
    print(missing_pct[missing_pct > 0].to_string() if (missing_pct > 0).any() else "None")

    print("\n--- Sample 5 Clean Rows ---")
    sample_cols = [
        c
        for c in [
            "vehicle_type",
            "make",
            "model",
            "year",
            "body_type",
            "fuel_type",
            "transmission",
            "engine_cc",
            "mileage_km",
            "district",
            "price_lkr",
        ]
        if c in clean_df.columns
    ]
    print(clean_df[sample_cols].head(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=RAW_PATH)
    parser.add_argument("--clean", type=Path, default=CLEAN_PATH)
    args = parser.parse_args()
    summarize(args.raw, args.clean)
