"""Inference, Fair-Deal classification, local SHAP explanation, and comparable search."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import Pool

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PKL_PATH = PROJECT_ROOT / "models" / "vehicle_price_model.pkl"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
UI_META_PATH = PROJECT_ROOT / "models" / "ui_metadata.json"
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "sri_lanka_vehicles_ml_ready.csv"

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

FEATURE_LABELS = {
    "vehicle_type": "Vehicle Type",
    "make": "Make / Brand",
    "model": "Model",
    "make_model": "Make + Model",
    "condition": "Condition",
    "transmission": "Transmission",
    "body_type": "Body Type",
    "fuel_type": "Fuel Type",
    "district": "District",
    "city": "City / Suburb",
    "year": "Manufacture Year",
    "vehicle_age": "Vehicle Age (yrs)",
    "engine_cc": "Engine Capacity (cc)",
    "mileage_km": "Mileage (km)",
    "km_per_year": "Usage (km/year)",
    "distance_from_colombo_km": "Distance from Colombo",
    "is_luxury_brand": "Luxury Brand Tier",
    "is_japanese_brand": "Japanese Brand Tier",
}


def load_artifacts() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """Load saved CatBoost .pkl bundle, metrics, UI metadata, and cleaned dataset."""
    with open(MODEL_PKL_PATH, "rb") as f:
        bundle = pickle.load(f)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    ui_meta = json.loads(UI_META_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(DATASET_PATH)
    return bundle, metrics, ui_meta, df


def build_feature_row(
    inputs: Dict[str, Any],
    ui_meta: Dict[str, Any],
    all_features: List[str],
) -> pd.DataFrame:
    """Convert user form inputs into a model-ready 1-row DataFrame."""
    make = str(inputs["make"])
    model = str(inputs["model"])
    year = int(inputs["year"])
    mileage_km = float(inputs["mileage_km"])
    engine_cc = float(inputs["engine_cc"])
    district = str(inputs["district"])
    city = str(inputs["city"])

    vehicle_age = max(0, 2026 - year)
    km_per_year = round(mileage_km / (vehicle_age + 1.0), 1)

    dist_key = f"{district}||{city}"
    distance_km = ui_meta["city_distance_map"].get(
        dist_key,
        ui_meta["district_distance_map"].get(district, 15.0),
    )

    row = {
        "vehicle_type": str(inputs["vehicle_type"]),
        "make": make,
        "model": model,
        "make_model": f"{make}_{model}",
        "condition": str(inputs["condition"]),
        "transmission": str(inputs["transmission"]),
        "body_type": str(inputs["body_type"]),
        "fuel_type": str(inputs["fuel_type"]),
        "district": district,
        "city": city,
        "year": year,
        "vehicle_age": vehicle_age,
        "engine_cc": engine_cc,
        "mileage_km": mileage_km,
        "km_per_year": km_per_year,
        "distance_from_colombo_km": float(distance_km),
        "is_luxury_brand": int(make in LUXURY_MAKES),
        "is_japanese_brand": int(make in JAPANESE_MAKES),
    }
    return pd.DataFrame([[row[col] for col in all_features]], columns=all_features)


def predict_vehicle(
    inputs: Dict[str, Any],
    bundle: Dict[str, Any],
    ui_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Predict fair market price, uncertainty band, Fair-Deal verdict, and local SHAP contributions."""
    feature_df = build_feature_row(inputs, ui_meta, bundle["all_features"])
    pool = Pool(feature_df, cat_features=bundle["cat_features"])
    model = bundle["model"]

    pred_log = float(model.predict(pool)[0])
    pred_lkr = float(np.expm1(pred_log))

    q15 = float(bundle["log_interval_quantiles"]["q15"])
    q85 = float(bundle["log_interval_quantiles"]["q85"])
    low_lkr = float(np.expm1(pred_log + q15))
    high_lkr = float(np.expm1(pred_log + q85))

    # Native exact TreeSHAP values for this single vehicle
    shap_row = model.get_feature_importance(pool, type="ShapValues")[0]
    shap_vals = shap_row[:-1]
    base_log = float(shap_row[-1])

    # Approximate LKR contribution proportional to log-SHAP share
    total_log_shift = pred_log - base_log
    total_lkr_shift = pred_lkr - float(np.expm1(base_log))
    shap_records = []
    for feat, val, s_val in zip(bundle["all_features"], feature_df.iloc[0].values, shap_vals):
        approx_lkr = (
            (float(s_val) / total_log_shift) * total_lkr_shift
            if abs(total_log_shift) > 1e-6
            else 0.0
        )
        shap_records.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "value": str(val),
                "shap_log": float(s_val),
                "approx_lkr_impact": float(approx_lkr),
                "pct_multiplier": (float(np.exp(s_val)) - 1.0) * 100.0,
            }
        )
    shap_df = (
        pd.DataFrame(shap_records)
        .assign(abs_shap=lambda d: d["shap_log"].abs())
        .sort_values("abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Fair-Deal Detector evaluation if asking price is supplied
    asking_price = inputs.get("asking_price_lkr")
    deal_info = None
    if asking_price and float(asking_price) > 0:
        ask = float(asking_price)
        diff_lkr = ask - pred_lkr
        diff_pct = (diff_lkr / pred_lkr) * 100.0
        great_thr = float(bundle["fair_deal_thresholds_pct"]["great_deal"])
        over_thr = float(bundle["fair_deal_thresholds_pct"]["overpriced"])

        if diff_pct < great_thr:
            verdict = "Great Deal (Underpriced)"
            badge = "great"
            summary = f"Asking price is {abs(diff_pct):.1f}% (Rs. {abs(diff_lkr):,.0f}) below predicted market value."
        elif diff_pct <= over_thr:
            verdict = "Fair Market Price"
            badge = "fair"
            summary = f"Asking price is within +-10% of estimated fair market value ({diff_pct:+.1f}%)."
        else:
            verdict = "Overpriced"
            badge = "overpriced"
            summary = f"Asking price is {diff_pct:.1f}% (Rs. {diff_lkr:,.0f}) above predicted market value."

        deal_info = {
            "asking_price_lkr": ask,
            "diff_lkr": diff_lkr,
            "diff_pct": diff_pct,
            "verdict": verdict,
            "badge": badge,
            "summary": summary,
        }

    return {
        "predicted_lkr": pred_lkr,
        "low_lkr": low_lkr,
        "high_lkr": high_lkr,
        "base_market_lkr": float(np.expm1(base_log)),
        "deal": deal_info,
        "shap_df": shap_df,
        "feature_row": feature_df,
    }


def find_comparable_listings(
    inputs: Dict[str, Any],
    df: pd.DataFrame,
    top_k: int = 6,
) -> pd.DataFrame:
    """Return top-k most similar real Sri Lankan listings from the dataset."""
    make = str(inputs["make"])
    model = str(inputs["model"])
    year = int(inputs["year"])
    mileage = float(inputs["mileage_km"])

    sub = df[(df["make"] == make) & (df["model"] == model)].copy()
    if len(sub) < top_k:
        sub = df[df["make"] == make].copy()
    if sub.empty:
        sub = df[df["vehicle_type"] == str(inputs["vehicle_type"])].copy()

    sub["sim_score"] = (
        (sub["model"] != model).astype(float) * 8.0
        + (sub["year"] - year).abs() * 1.2
        + ((sub["mileage_km"].fillna(mileage) - mileage).abs() / 50_000.0)
        + (sub["fuel_type"] != str(inputs["fuel_type"])).astype(float) * 2.0
    )
    cols = [
        "make",
        "model",
        "year",
        "condition",
        "fuel_type",
        "transmission",
        "engine_cc",
        "mileage_km",
        "district",
        "price_lkr",
    ]
    return sub.sort_values("sim_score").head(top_k)[cols].reset_index(drop=True)
