"""Sri Lanka Used Vehicle Price Predictor & Fair-Deal Detector — Streamlit Web App.

CM4371 — Machine Learning & Pattern Recognition
Built on 5,067 real Sri Lankan vehicle listings and a 3-Fold CV Tuned CatBoost Regressor.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.predictor import find_comparable_listings, load_artifacts, predict_vehicle

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
KAGGLE_URL = "https://www.kaggle.com/datasets/vijayangadissanayaka/sri-lanka-vehicle-prices-dataset-2026-2027"
GITHUB_URL = "https://github.com/vijayanga/sri-lanka-vehicle-price-predictor"

st.set_page_config(
    page_title="Sri Lanka Vehicle Price Predictor & Fair-Deal Detector",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom subtle CSS for clean presentation-ready cards
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1f6feb 100%);
        color: white;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .hero-banner h1 { color: white; margin: 0 0 0.3rem 0; font-size: 1.85rem; }
    .hero-banner p { color: #dbeafe; margin: 0; font-size: 0.98rem; }
    .verdict-great {
        background: #dcfce7; border-left: 6px solid #16a34a; color: #14532d;
        padding: 1rem 1.2rem; border-radius: 10px; font-weight: 600;
    }
    .verdict-fair {
        background: #fef9c3; border-left: 6px solid #ca8a04; color: #713f12;
        padding: 1rem 1.2rem; border-radius: 10px; font-weight: 600;
    }
    .verdict-overpriced {
        background: #fee2e2; border-left: 6px solid #dc2626; color: #7f1d1d;
        padding: 1rem 1.2rem; border-radius: 10px; font-weight: 600;
    }
    .metric-box {
        background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px;
        padding: 1rem 1.2rem; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_loaded_artifacts():
    return load_artifacts()


bundle, metrics, ui_meta, df = get_loaded_artifacts()

# Quick presets for fast live Viva demonstrations
PRESETS = {
    "Custom Input": None,
    "2018 Suzuki Wagon R Hybrid (Maharagama)": {
        "make": "Suzuki",
        "model": "Wagon R",
        "year": 2018,
        "condition": "Used",
        "fuel_type": "Hybrid",
        "transmission": "Automatic",
        "vehicle_type": "Car",
        "body_type": "Hatchback",
        "engine_cc": 660,
        "mileage_km": 85000,
        "district": "Colombo",
        "city": "Maharagama",
        "asking_price_lkr": 6100000,
    },
    "2025 Toyota Raize Hybrid (Kohuwala)": {
        "make": "Toyota",
        "model": "Raize",
        "year": 2025,
        "condition": "Brand New",
        "fuel_type": "Hybrid",
        "transmission": "Automatic",
        "vehicle_type": "SUV / 4x4",
        "body_type": "SUV / 4x4",
        "engine_cc": 1200,
        "mileage_km": 100,
        "district": "Colombo",
        "city": "Kohuwala",
        "asking_price_lkr": 13500000,
    },
    "2016 Toyota Aqua Hybrid (Kandy)": {
        "make": "Toyota",
        "model": "Aqua",
        "year": 2016,
        "condition": "Used",
        "fuel_type": "Hybrid",
        "transmission": "Automatic",
        "vehicle_type": "Car",
        "body_type": "Hatchback",
        "engine_cc": 1500,
        "mileage_km": 115000,
        "district": "Kandy",
        "city": "Kandy",
        "asking_price_lkr": 9800000,
    },
    "2015 Honda Vezel Hybrid (Gampaha)": {
        "make": "Honda",
        "model": "Vezel",
        "year": 2015,
        "condition": "Used",
        "fuel_type": "Hybrid",
        "transmission": "Automatic",
        "vehicle_type": "SUV / 4x4",
        "body_type": "SUV / 4x4",
        "engine_cc": 1500,
        "mileage_km": 110000,
        "district": "Gampaha",
        "city": "Negombo",
        "asking_price_lkr": 9500000,
    },
}


def safe_index(options: list, target: str, fallback: int = 0) -> int:
    try:
        return options.index(target)
    except ValueError:
        return fallback


# Hero header
st.markdown(
    """
    <div class="hero-banner">
        <h1>Sri Lanka Used Vehicle Price Predictor & Fair-Deal Detector</h1>
        <p>Powered by a 3-Fold CV Tuned CatBoost Regressor trained on 5,067 real Sri Lankan vehicle listings (R² = 0.894 | Median Error = Rs. 550k)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Inputs
with st.sidebar:
    st.header("Vehicle Details")
    preset_name = st.selectbox("Quick Demo Preset", list(PRESETS.keys()), index=1)
    preset = PRESETS[preset_name]

    makes = ui_meta["makes"]
    default_make = preset["make"] if preset else "Toyota"
    selected_make = st.selectbox("Make / Brand", makes, index=safe_index(makes, default_make))

    models_for_make = ui_meta["make_to_models"].get(selected_make, [])
    default_model = preset["model"] if (preset and preset["make"] == selected_make) else (models_for_make[0] if models_for_make else "")
    selected_model = st.selectbox("Model", models_for_make, index=safe_index(models_for_make, default_model))

    # Smart defaults for selected make + model
    mm_defaults = ui_meta["model_defaults"].get(f"{selected_make}||{selected_model}", {})

    col_y, col_cc = st.columns(2)
    with col_y:
        year = st.number_input(
            "Manufacture Year",
            min_value=1975,
            max_value=2027,
            value=int(preset["year"]) if preset else 2018,
            step=1,
        )
    with col_cc:
        default_cc = int(preset["engine_cc"]) if preset else int(mm_defaults.get("engine_cc", 1500))
        default_cc = min(max(default_cc, 100), 6500)
        engine_cc = st.number_input("Engine (cc)", min_value=100, max_value=6500, value=default_cc, step=50)

    mileage_km = st.number_input(
        "Mileage (km)",
        min_value=0,
        max_value=800000,
        value=int(preset["mileage_km"]) if preset else 75000,
        step=5000,
    )

    conditions = ui_meta["conditions"]
    default_cond = preset["condition"] if preset else "Used"
    condition = st.selectbox("Condition", conditions, index=safe_index(conditions, default_cond))

    fuel_types = ui_meta["fuel_types"]
    default_fuel = preset["fuel_type"] if preset else mm_defaults.get("fuel_type", "Petrol")
    fuel_type = st.selectbox("Fuel Type", fuel_types, index=safe_index(fuel_types, default_fuel))

    transmissions = ui_meta["transmissions"]
    default_trans = preset["transmission"] if preset else mm_defaults.get("transmission", "Automatic")
    transmission = st.selectbox("Transmission", transmissions, index=safe_index(transmissions, default_trans))

    vehicle_types = ui_meta["vehicle_types"]
    default_vtype = preset["vehicle_type"] if preset else mm_defaults.get("vehicle_type", "Car")
    vehicle_type = st.selectbox("Vehicle Type", vehicle_types, index=safe_index(vehicle_types, default_vtype))

    body_types = ui_meta["body_types"]
    default_btype = preset["body_type"] if preset else mm_defaults.get("body_type", "Hatchback")
    body_type = st.selectbox("Body Type", body_types, index=safe_index(body_types, default_btype))

    districts = ui_meta["districts"]
    default_dist = preset["district"] if preset else "Colombo"
    district = st.selectbox("District", districts, index=safe_index(districts, default_dist))

    cities = ui_meta["district_to_cities"].get(district, [district])
    default_city = preset["city"] if (preset and preset["district"] == district) else cities[0]
    city = st.selectbox("City / Suburb", cities, index=safe_index(cities, default_city))

    st.divider()
    st.subheader("Fair-Deal Detector (Optional)")
    check_deal = st.checkbox("Compare with Seller Asking Price", value=True)
    asking_price = 0
    if check_deal:
        asking_price = st.number_input(
            "Seller Asking Price (LKR)",
            min_value=300000,
            max_value=250000000,
            value=int(preset["asking_price_lkr"]) if preset else 8500000,
            step=100000,
        )

    st.divider()
    st.caption(f"[Kaggle Dataset]({KAGGLE_URL}) | [GitHub Repo]({GITHUB_URL})")

user_inputs = {
    "vehicle_type": vehicle_type,
    "make": selected_make,
    "model": selected_model,
    "year": year,
    "condition": condition,
    "transmission": transmission,
    "body_type": body_type,
    "fuel_type": fuel_type,
    "engine_cc": engine_cc,
    "mileage_km": mileage_km,
    "district": district,
    "city": city,
    "asking_price_lkr": asking_price if check_deal else None,
}

result = predict_vehicle(user_inputs, bundle, ui_meta)

# Main Navigation Tabs
tab1, tab2, tab3 = st.tabs(
    ["Price Estimator & Fair-Deal Detector", "Sri Lankan Market Explorer", "Model Performance & Methodology"]
)

# ==================== TAB 1: PRICE ESTIMATOR ====================
with tab1:
    st.subheader(f"{year} {selected_make} {selected_model} — {condition} | {fuel_type} | {engine_cc:,}cc | {mileage_km:,} km | {city}, {district}")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            label="Predicted Fair Market Price",
            value=f"Rs. {result['predicted_lkr']:,.0f}",
            delta=f"{result['predicted_lkr'] / 1e6:.2f} Million LKR",
            delta_color="off",
        )
    with c2:
        st.metric(
            label="Estimated Fair Range (LKR)",
            value=f"{result['low_lkr'] / 1e6:.2f}M – {result['high_lkr'] / 1e6:.2f}M",
            delta="Empirical 70% prediction band",
            delta_color="off",
        )
    with c3:
        if result["deal"]:
            deal = result["deal"]
            st.metric(
                label="Seller Asking Price vs. Fair Value",
                value=f"Rs. {deal['asking_price_lkr']:,.0f}",
                delta=f"{deal['diff_pct']:+.1f}% ({deal['diff_lkr']:+,.0f} LKR)",
                delta_color="inverse",
            )
        else:
            st.metric(
                label="Sri Lankan Market Baseline",
                value=f"Rs. {result['base_market_lkr'] / 1e6:.2f}M",
                delta="Geometric mean dataset baseline",
                delta_color="off",
            )

    if result["deal"]:
        deal = result["deal"]
        css_cls = {
            "great": "verdict-great",
            "fair": "verdict-fair",
            "overpriced": "verdict-overpriced",
        }[deal["badge"]]
        icon = {"great": "✅", "fair": "⚖️", "overpriced": "⚠️"}[deal["badge"]]
        st.markdown(
            f'<div class="{css_cls}">{icon} Verdict: {deal["verdict"]} — {deal["summary"]}</div>',
            unsafe_allow_html=True,
        )

    st.write("")
    left_col, right_col = st.columns([1.25, 1.0])

    # Local SHAP Explanation Bar Chart
    with left_col:
        st.markdown("#### Why Did the Model Predict This Price? (Local SHAP Impact)")
        top_local = result["shap_df"].head(8).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        bar_colors = ["#16a34a" if v >= 0 else "#dc2626" for v in top_local["pct_multiplier"]]
        labels = [f"{lbl}: {val}" for lbl, val in zip(top_local["label"], top_local["value"])]
        ax.barh(labels, top_local["pct_multiplier"], color=bar_colors)
        ax.axvline(0, color="#334155", linewidth=1)
        ax.set_xlabel("Relative Price Impact vs. Market Baseline (%)")
        ax.set_title("Top 8 Feature Drivers for This Vehicle (Native CatBoost SHAP)")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Price Positioning Visual
    with right_col:
        st.markdown("#### Valuation Positioning (Million LKR)")
        fig2, ax2 = plt.subplots(figsize=(6.2, 4.2))
        pred_m = result["predicted_lkr"] / 1e6
        low_m = result["low_lkr"] / 1e6
        high_m = result["high_lkr"] / 1e6

        ax2.barh(["Fair Market\nBand"], [high_m - low_m], left=[low_m], height=0.35, color="#bfdbfe", edgecolor="#2563eb", label="Expected Fair Range")
        ax2.scatter([pred_m], [0], color="#1d4ed8", s=160, zorder=5, label=f"Predicted: Rs. {pred_m:.2f}M")

        if result["deal"]:
            ask_m = result["deal"]["asking_price_lkr"] / 1e6
            ask_color = {"great": "#16a34a", "fair": "#ca8a04", "overpriced": "#dc2626"}[result["deal"]["badge"]]
            ax2.scatter([ask_m], [0], color=ask_color, marker="D", s=160, zorder=6, label=f"Asking: Rs. {ask_m:.2f}M")
            x_min = min(low_m, ask_m) * 0.85
            x_max = max(high_m, ask_m) * 1.15
        else:
            x_min = low_m * 0.85
            x_max = high_m * 1.15

        ax2.set_xlim(max(0, x_min), x_max)
        ax2.set_xlabel("Price (Million LKR)")
        ax2.set_title("Predicted Price vs. Seller Asking Price")
        ax2.legend(loc="upper right")
        ax2.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("#### Comparable Real Sri Lankan Listings in Dataset")
    comps = find_comparable_listings(user_inputs, df, top_k=6)
    comps_display = comps.rename(
        columns={
            "make": "Make",
            "model": "Model",
            "year": "Year",
            "condition": "Condition",
            "fuel_type": "Fuel",
            "transmission": "Gear",
            "engine_cc": "Engine (cc)",
            "mileage_km": "Mileage (km)",
            "district": "District",
            "price_lkr": "Listed Price (LKR)",
        }
    )
    comps_display["Listed Price (LKR)"] = comps_display["Listed Price (LKR)"].map(lambda x: f"Rs. {int(x):,}")
    comps_display["Mileage (km)"] = comps_display["Mileage (km)"].map(lambda x: f"{int(x):,}")
    st.dataframe(comps_display, use_container_width=True, hide_index=True)

# ==================== TAB 2: MARKET EXPLORER ====================
with tab2:
    st.subheader("Sri Lankan Used Vehicle Market Explorer (5,067 Listings)")

    f1, f2, f3 = st.columns(3)
    with f1:
        exp_vtype = st.multiselect("Filter Vehicle Type", ui_meta["vehicle_types"], default=ui_meta["vehicle_types"])
    with f2:
        exp_fuel = st.multiselect("Filter Fuel Type", ui_meta["fuel_types"], default=ui_meta["fuel_types"])
    with f3:
        exp_cond = st.multiselect("Filter Condition", ui_meta["conditions"], default=ui_meta["conditions"])

    filtered = df[
        df["vehicle_type"].isin(exp_vtype)
        & df["fuel_type"].isin(exp_fuel)
        & df["condition"].isin(exp_cond)
    ]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Matching Listings", f"{len(filtered):,}")
    if len(filtered) > 0:
        k2.metric("Median Price", f"Rs. {filtered['price_lkr'].median() / 1e6:.2f}M")
        k3.metric("Median Year", f"{int(filtered['year'].median())}")
        k4.metric("Median Mileage", f"{int(filtered['mileage_km'].median()):,} km")

        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("##### Median Price by Top 10 Makes (Million LKR)")
            top10 = filtered["make"].value_counts().head(10).index
            make_med = (
                filtered[filtered["make"].isin(top10)]
                .groupby("make")["price_lkr"]
                .median()
                .sort_values(ascending=True) / 1e6
            )
            fig_m, ax_m = plt.subplots(figsize=(6.5, 4.2))
            ax_m.barh(make_med.index, make_med.values, color="#1f6feb")
            ax_m.set_xlabel("Median Price (Million LKR)")
            ax_m.grid(axis="x", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig_m)
            plt.close(fig_m)

        with ch2:
            st.markdown("##### Median Price by Manufacture Year (2005–2026)")
            yr_sub = filtered[(filtered["year"] >= 2005) & (filtered["year"] <= 2026)]
            yr_med = yr_sub.groupby("year")["price_lkr"].median() / 1e6
            fig_y, ax_y = plt.subplots(figsize=(6.5, 4.2))
            ax_y.plot(yr_med.index, yr_med.values, marker="o", color="#0f766e", linewidth=2)
            ax_y.set_xlabel("Manufacture Year")
            ax_y.set_ylabel("Median Price (Million LKR)")
            ax_y.grid(linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig_y)
            plt.close(fig_y)
    else:
        st.info("Select at least one filter option to view market insights.")

# ==================== TAB 3: MODEL PERFORMANCE ====================
with tab3:
    st.subheader("Model Evaluation: Lecture Baselines vs. Tuned CatBoost Regressor")
    st.write(
        f"Evaluated on a held-out **20% price-stratified test set ({metrics['test_rows']:,} vehicles)** "
        f"from **{metrics['dataset_rows']:,} Sri Lankan listings** (trained on `log1p(price_lkr)` and evaluated in real LKR)."
    )

    comp_df = pd.DataFrame(metrics["models"])
    comp_display = comp_df.copy()
    for col in ["MAE (LKR)", "Median AE (LKR)", "RMSE (LKR)"]:
        comp_display[col] = comp_display[col].map(lambda v: f"Rs. {int(v):,}")
    st.dataframe(comp_display, use_container_width=True, hide_index=True)

    st.markdown("#### Best 3-Fold Cross-Validation Hyperparameters (CatBoost)")
    bp = metrics["best_params"]
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Tree Depth", bp["depth"])
    b2.metric("Learning Rate", bp["learning_rate"])
    b3.metric("L2 Leaf Reg", bp["l2_leaf_reg"])
    b4.metric("Iterations", bp["iterations"])

    p1, p2 = st.columns(2)
    with p1:
        if (FIG_DIR / "model_comparison.png").exists():
            st.image(str(FIG_DIR / "model_comparison.png"), caption="Baselines vs. CatBoost Comparison")
        if (FIG_DIR / "shap_importance.png").exists():
            st.image(str(FIG_DIR / "shap_importance.png"), caption="Global SHAP Feature Importance")
    with p2:
        if (FIG_DIR / "actual_vs_predicted.png").exists():
            st.image(str(FIG_DIR / "actual_vs_predicted.png"), caption="Actual vs. Predicted & Fair-Deal Error Band")
        st.markdown("##### 3-Fold CV Tuning Log")
        st.dataframe(pd.DataFrame(metrics["cv_tuning_results"]), use_container_width=True, hide_index=True)
