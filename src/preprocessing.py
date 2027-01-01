"""ML preprocessing and final dataset packaging for Sri Lankan used vehicles.

Reads the scraped cleaned CSV, recovers missing van fuel/transmission tags from
listing text, removes obvious listing-price typos, adds Sri Lankan domain
features (vehicle_age, km_per_year, distance_from_colombo_km), and exports a
spotless, PII-free dataset ready for public publishing (Kaggle / HF / GitHub)
and ML model training.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "sri_lanka_vehicles_5k_clean.csv"
DEFAULT_PUBLISH_CSV = PROJECT_ROOT / "dataset_publish" / "sri_lanka_used_vehicles_2026.csv"
DEFAULT_ML_CSV = PROJECT_ROOT / "data" / "processed" / "sri_lanka_vehicles_ml_ready.csv"

# Colombo Fort coordinates (primary commercial & automotive hub of Sri Lanka)
COLOMBO_LAT = 6.9271
COLOMBO_LON = 79.8612

LUXURY_MAKES = {
    "Mercedes Benz",
    "Mercedes-Benz",
    "BMW",
    "Audi",
    "Land Rover",
    "Porsche",
    "Lexus",
    "Jaguar",
    "Volvo",
    "Mini",
    "Alfa Romeo",
    "Maserati",
    "Tesla",
}

JAPANESE_MAKES = {
    "Toyota",
    "Suzuki",
    "Honda",
    "Nissan",
    "Mitsubishi",
    "Daihatsu",
    "Mazda",
    "Subaru",
    "Isuzu",
    "Lexus",
    "Hino",
}

_DIESEL_RE = re.compile(r"\bdiesel\b", re.I)
_PETROL_RE = re.compile(r"\bpetrol\b", re.I)
_HYBRID_RE = re.compile(r"\bhybrid\b", re.I)
_ELECTRIC_RE = re.compile(r"\belectric\b|\bev\b", re.I)
_AUTO_RE = re.compile(r"\b(auto|automatic|cvt|tiptronic)\b", re.I)
_MANUAL_RE = re.compile(r"\bmanual\b", re.I)


def haversine_km(lat: float, lon: float, ref_lat: float = COLOMBO_LAT, ref_lon: float = COLOMBO_LON) -> float:
    """Compute great-circle distance in kilometers from Colombo."""
    if pd.isna(lat) or pd.isna(lon):
        return np.nan
    r = 6371.0
    phi1, phi2 = math.radians(ref_lat), math.radians(float(lat))
    dphi = math.radians(float(lat) - ref_lat)
    dlambda = math.radians(float(lon) - ref_lon)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)


def infer_fuel_from_text(text: str) -> str | None:
    has_d = bool(_DIESEL_RE.search(text))
    has_p = bool(_PETROL_RE.search(text))
    has_h = bool(_HYBRID_RE.search(text))
    has_e = bool(_ELECTRIC_RE.search(text))
    if has_h and not has_d:
        return "Hybrid"
    if has_d and not has_p:
        return "Diesel"
    if has_p and not has_d:
        return "Petrol"
    if has_e and not (has_d or has_p):
        return "Electric"
    return None


def infer_transmission_from_text(text: str) -> str | None:
    has_a = bool(_AUTO_RE.search(text))
    has_m = bool(_MANUAL_RE.search(text))
    if has_a and not has_m:
        return "Automatic"
    if has_m and not has_a:
        return "Manual"
    return None


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run deterministic cleaning, text recovery, anomaly removal, and feature engineering."""
    stats = {"input_rows": len(df)}
    out = df.copy()

    # 1. Deduplicate strictly by ad_id
    out = out.drop_duplicates(subset=["ad_id"], keep="first").reset_index(drop=True)

    # 2. Recover missing fuel_type and transmission from title/details_text (mainly Vans)
    combined_text = (out["title"].fillna("") + " " + out["details_text"].fillna("")).astype(str)

    fuel_missing_mask = out["fuel_type"].isna()
    inferred_fuel = combined_text[fuel_missing_mask].apply(infer_fuel_from_text)
    out.loc[fuel_missing_mask, "fuel_type"] = inferred_fuel
    stats["fuel_recovered"] = int(inferred_fuel.notna().sum())

    trans_missing_mask = out["transmission"].isna()
    inferred_trans = combined_text[trans_missing_mask].apply(infer_transmission_from_text)
    out.loc[trans_missing_mask, "transmission"] = inferred_trans
    stats["transmission_recovered"] = int(inferred_trans.notna().sum())

    # Fill remaining missing categoricals cleanly
    out["fuel_type"] = out["fuel_type"].fillna("Unknown")
    out["transmission"] = out["transmission"].fillna("Unknown")
    out["body_type"] = out["body_type"].fillna("Other / Unspecified")
    out["trim_edition"] = out["trim_edition"].fillna("Standard / Unspecified")

    # 3. Remove obvious listing-price typos (e.g., Brand New car listed at < Rs. 3M)
    typo_mask = (out["condition"] == "Brand New") & (out["price_lkr"] < 3_000_000)
    stats["brand_new_price_typos_dropped"] = int(typo_mask.sum())
    out = out[~typo_mask].copy()

    # Cap future model year typos (2027 listings are pre-orders/next-MY)
    out["year"] = out["year"].astype(int)
    out["price_lkr"] = out["price_lkr"].astype(int)
    out["mileage_km"] = out["mileage_km"].round().astype("Int64")
    out["engine_cc"] = out["engine_cc"].round().astype("Int64")

    # 4. Domain feature engineering (Sri Lankan automotive context)
    out["vehicle_age"] = (2026 - out["year"]).clip(lower=0).astype(int)
    out["km_per_year"] = (out["mileage_km"].astype(float) / (out["vehicle_age"] + 1.0)).round(1)
    out["distance_from_colombo_km"] = [
        haversine_km(lat, lon) for lat, lon in zip(out["latitude"], out["longitude"])
    ]
    out["is_luxury_brand"] = out["make"].isin(LUXURY_MAKES).astype(int)
    out["is_japanese_brand"] = out["make"].isin(JAPANESE_MAKES).astype(int)
    out["make_model"] = out["make"].astype(str) + "_" + out["model"].astype(str)

    # 5. Select clean, well-ordered columns for the public dataset (no PII)
    publish_cols = [
        "ad_id",
        "source",
        "vehicle_type",
        "make",
        "model",
        "trim_edition",
        "year",
        "vehicle_age",
        "condition",
        "transmission",
        "body_type",
        "fuel_type",
        "engine_cc",
        "mileage_km",
        "km_per_year",
        "district",
        "city",
        "latitude",
        "longitude",
        "distance_from_colombo_km",
        "is_luxury_brand",
        "is_japanese_brand",
        "is_negotiable",
        "is_member",
        "is_auth_dealer",
        "is_verified",
        "membership_level",
        "is_promoted",
        "image_count",
        "views",
        "ad_date",
        "price_lkr",
    ]
    publish_df = out[[c for c in publish_cols if c in out.columns]].reset_index(drop=True)
    stats["final_rows"] = len(publish_df)
    stats["final_cols"] = publish_df.shape[1]
    return publish_df, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and package Sri Lankan vehicle dataset")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--publish-output", type=Path, default=DEFAULT_PUBLISH_CSV)
    parser.add_argument("--ml-output", type=Path, default=DEFAULT_ML_CSV)
    args = parser.parse_args()

    raw_df = pd.read_csv(args.input)
    final_df, stats = preprocess(raw_df)

    args.publish_output.parent.mkdir(parents=True, exist_ok=True)
    args.ml_output.parent.mkdir(parents=True, exist_ok=True)

    final_df.to_csv(args.publish_output, index=False, encoding="utf-8")
    final_df.to_csv(args.ml_output, index=False, encoding="utf-8")

    print("=" * 64)
    print("PREPROCESSING & DATASET PACKAGING SUMMARY")
    print("=" * 64)
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print("\nMissing values (%):")
    miss = (final_df.isna().mean() * 100).round(2)
    print(miss[miss > 0].to_string() if (miss > 0).any() else "  None")
    print(f"\nSaved publishable CSV: {args.publish_output}")
    print(f"Saved ML-ready CSV:    {args.ml_output}")


if __name__ == "__main__":
    main()
