# Sri Lanka Used Vehicle Price Predictor & Fair-Deal Detector

An end-to-end Machine Learning web application trained on **5,067 real-world Sri Lankan passenger vehicle listings** collected via polite web scraping from `ikman.lk`. Given any vehicle's specifications and location, the app predicts its **fair market price (LKR)**, provides an empirical **70% price range**, classifies a seller's asking price (**Great Deal / Fair Market Price / Overpriced**), explains the prediction locally via **native CatBoost SHAP values**, and displays comparable real Sri Lankan listings.

Developed for **CM4371 — Machine Learning & Pattern Recognition**.

---

## Key Links
- **Public Kaggle Dataset:** https://www.kaggle.com/datasets/vijayangadissanayaka/sri-lanka-vehicle-prices-dataset-2026-2027
- **GitHub Repository:** https://github.com/vijayanga/sri-lanka-vehicle-price-predictor
- **Dataset Data Card:** [data/DATA_CARD.md](data/DATA_CARD.md) | [dataset_publish/README.md](dataset_publish/README.md)

---

## Dataset Overview
- **Source:** Public vehicle listings on `ikman.lk` (Cars, SUVs / 4x4s, Vans) collected between 31 Dec 2026 and 1 Jan 2027 following `robots.txt` rules and polite rate limiting.
- **Size:** `5,120` raw scraped → `5,072` cleaned → **`5,067` final preprocessed rows × `32` columns**.
- **Coverage:** `59` makes, `467` models, `24` districts across Sri Lanka (`3,196` Cars, `1,619` SUVs / 4x4s, `252` Vans).
- **Price Range:** Rs. `300,000` – Rs. `245,000,000` (Median: Rs. `9,500,000`; Mean: Rs. `16,486,438`).
- **Privacy (PII-Free):** Seller names, phone numbers, listing URLs, and raw free-text ad descriptions are excluded.
- **Preprocessing Highlights ([src/preprocessing.py](src/preprocessing.py)):**
  - Recovered `77` missing `fuel_type` and `154` missing `transmission` values for Van listings from text before dropping raw descriptions.
  - Removed `5` Brand-New listing price typos (`< Rs. 3,000,000`).
  - Engineered Sri Lankan domain features: `vehicle_age`, `km_per_year`, `distance_from_colombo_km` (Haversine distance from Colombo Fort), `is_luxury_brand`, `is_japanese_brand`, and `make_model`.

---

## Model Evaluation & Comparison (Held-Out 20% Stratified Test Set, `n = 1,014`)

Models were trained on `log1p(price_lkr)` using **18 leak-free user-enterable features** (excluding marketplace-only columns like `views` or `is_promoted`) and evaluated in **real LKR**:

| Model | Role | $R^2$ (LKR) | $R^2$ (Log) | MAE (LKR) | Median AE (LKR) | RMSE (LKR) | MAPE (%) | Within ±15% | Within ±20% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Linear Regression** | Baseline 1 *(Lab 1)* | `0.8033` | `0.9336` | Rs. 2,840,356 | Rs. 881,849 | Rs. 9,093,972 | 15.94% | 66.96% | 75.64% |
| **Decision Tree Regressor** | Baseline 2 *(Lab 4)* | `0.8259` | `0.9137` | Rs. 2,736,412 | Rs. 640,940 | Rs. 8,555,148 | 16.47% | 70.32% | 77.81% |
| **CatBoost Regressor (Default)** | New Complex Model | `0.8938` | `0.9506` | Rs. 2,240,889 | Rs. 596,422 | Rs. 6,680,777 | 12.81% | 75.84% | 82.05% |
| **CatBoost Regressor (3-Fold CV Tuned)** | **Final Deployed Model** | **`0.8942`** | **`0.9535`** | **Rs. 2,083,594** | **Rs. 549,587** | **Rs. 6,671,195** | **12.26%** | **76.92%** | **83.04%** |

### Hyperparameter Tuning Summary
- Tuned via **3-Fold Cross-Validation** on the 80% training split (`4,053` records) with early stopping (`early_stopping_rounds=50`).
- **Best Hyperparameters:** `depth=7`, `learning_rate=0.05`, `l2_leaf_reg=5.0`, `iterations=1373`, `boosting_type='Plain'`, `max_ctr_complexity=2` (3-Fold CV Log-RMSE: `0.22946 ± 0.00453`).
- **Improvement over Lab 1 Linear Regression Baseline:** **$R^2$ +0.091**, **MAE reduced by Rs. 756,762 (-26.6%)**, **Median AE reduced by 37.7%**, and **MAPE lowered from 15.94% to 12.26%**.

![Model Comparison](reports/figures/model_comparison.png)

---

## Explainability Insights (Native CatBoost SHAP)
Exact TreeSHAP values computed on the held-out test set reveal key pricing drivers in the Sri Lankan vehicle market:

1. **`engine_cc` (`0.275` mean |SHAP|)** — #1 price driver, directly reflecting Sri Lanka's engine-capacity-based import excise duty structure.
2. **`year` (`0.174`) & `vehicle_age` (`0.149`)** — Strong nonlinear depreciation across the first 10 years.
3. **`make` (`0.111`) & `is_luxury_brand` (`0.098`)** — Premium European marques vs. high-liquidity Japanese brands.
4. **`transmission` (`0.072`), `vehicle_type` (`0.062`), `mileage_km` (`0.061`), `make_model` (`0.059`), and `body_type` (`0.050`)**.

![SHAP Global Feature Importance](reports/figures/shap_importance.png)

![Actual vs Predicted and Fair-Deal Distribution](reports/figures/actual_vs_predicted.png)

---

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml                         # Streamlit UI theme & server config
├── app/
│   ├── __init__.py
│   ├── predictor.py                        # Model loading (.pkl), Fair-Deal logic, local SHAP & comparables
│   └── streamlit_app.py                    # Interactive 3-tab Streamlit web application
├── data/
│   ├── DATA_CARD.md                        # Dataset summary & Kaggle link
│   └── processed/
│       └── sri_lanka_vehicles_ml_ready.csv # Final preprocessed dataset (5,067 x 32)
├── dataset_publish/
│   ├── sri_lanka_used_vehicles_2026.csv    # Public Kaggle release CSV
│   ├── KAGGLE_DESCRIPTION.md               # Kaggle About Dataset Data Card
│   ├── README.md                           # Full Data Card (HF/GitHub format)
│   └── dataset-metadata.json               # Kaggle metadata template
├── models/
│   ├── vehicle_price_model.pkl             # Saved tuned CatBoost model bundle (.pkl)
│   ├── metrics.json                        # Model comparison & CV tuning metrics
│   └── ui_metadata.json                    # Make->Model, District->City & distance lookups
├── notebooks/
│   └── 01_eda_and_model_training.ipynb     # Executed EDA, baseline vs CatBoost training & SHAP notebook
├── reports/
│   └── figures/                            # Saved EDA, comparison, residual & SHAP PNG charts
├── src/
│   ├── scraper/
│   │   ├── __init__.py
│   │   ├── ikman_parser.py                 # Embedded JSON extraction & PII sanitization
│   │   ├── ikman_scraper.py                # Polite, resumable, checkpointed scraper
│   │   └── validate_dataset.py             # Dataset validation & summary statistics
│   └── preprocessing.py                    # Van text recovery, anomaly filtering & feature engineering
├── requirements.txt
└── README.md
```

---

## Setup & Local Deployment

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/vijayanga/sri-lanka-vehicle-price-predictor.git
cd sri-lanka-vehicle-price-predictor

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Streamlit Web Application Locally
```bash
python -m streamlit run app/streamlit_app.py
```
Open **`http://localhost:8501`** in your browser to use:
- **Tab 1 — Price Estimator & Fair-Deal Detector:** Enter vehicle specs (or select a Sri Lankan preset) + optional asking price to get fair market price, 70% prediction range, deal verdict, live local SHAP explanation, and 6 comparable local listings.
- **Tab 2 — Sri Lankan Market Explorer:** Interactive filters and price trends across `5,067` listings.
- **Tab 3 — Model Performance & Methodology:** Baseline vs. Tuned CatBoost metrics table, 3-Fold CV log, and SHAP figures.

### 3. Reproducing Data Collection, Preprocessing & Training *(Optional)*
```bash
# 1. Scrape listings politely from ikman.lk
python src/scraper/ikman_scraper.py --cars-pages 220 --vans-pages 35 --target-total 5200 --resume

# 2. Preprocess & engineer domain features
python src/preprocessing.py

# 3. Re-execute EDA, model training & tuning notebook
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda_and_model_training.ipynb
```

---

## Limitations & Future Improvements
- **Asking vs. Transaction Prices:** Listings reflect seller asking prices rather than final negotiated sale values.
- **Geographic Concentration:** ~80% of listings are from the Western Province (Colombo & Gampaha), mirroring Sri Lanka's online automotive volume.
- **Macroeconomic Sensitivity:** Future versions could incorporate live USD/LKR exchange rates, import tax policy updates, and multi-portal aggregation (`riyasewana.com`, `lankapropertyweb.com`).
