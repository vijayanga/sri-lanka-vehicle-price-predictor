# Sri Lanka Used Vehicle Price Predictor & Fair-Deal Detector

An end-to-end Machine Learning application built on real-world Sri Lankan automotive market data (**5,067 passenger vehicle listings** collected via polite web scraping from `ikman.lk`) to predict fair market prices (LKR) and detect underpriced/overpriced listings across Sri Lanka.

Developed for **CM4371 — Machine Learning & Pattern Recognition**.

---

## Published Dataset
- **Kaggle Dataset:** https://www.kaggle.com/datasets/vijayangadissanayaka/sri-lanka-vehicle-prices-dataset-2026-2027
- **Local Data Card:** [data/DATA_CARD.md](data/DATA_CARD.md) | [dataset_publish/README.md](dataset_publish/README.md)
- **Records:** `5,067` cleaned & preprocessed Sri Lankan vehicle listings (`5,120` raw → `5,072` cleaned → `5,067` final)
- **Coverage:** `59` makes, `467` models, `24` districts (Cars: `3,196`, SUVs / 4x4s: `1,619`, Vans: `252`)
- **Privacy:** PII-free (seller names, phone numbers, listing URLs, and raw ad descriptions excluded)

---

## Project Structure

```text
.
├── data/
│   ├── DATA_CARD.md                        # Dataset summary & verified Kaggle link
│   └── processed/
│       └── sri_lanka_vehicles_ml_ready.csv # Final preprocessed dataset (5,067 x 32)
├── dataset_publish/
│   ├── sri_lanka_used_vehicles_2026.csv    # Public Kaggle release CSV
│   ├── README.md                           # Full Data Card (HF/GitHub format)
│   ├── KAGGLE_DESCRIPTION.md               # Kaggle About Dataset copy
│   └── dataset-metadata.json               # Kaggle metadata template
├── src/
│   ├── scraper/
│   │   ├── ikman_parser.py                 # Embedded JSON extraction & PII sanitization
│   │   ├── ikman_scraper.py                # Polite, resumable, checkpointed scraper
│   │   ├── parser.py                       # Reusable HTML parser (riyasewana.com)
│   │   ├── riyasewana_scraper.py           # Low-rate secondary scraper (riyasewana.com)
│   │   └── validate_dataset.py             # Dataset validation & summary statistics
│   └── preprocessing.py                    # Text recovery, anomaly removal & feature engineering
├── requirements.txt
└── README.md
```

---

## Setup & Installation

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproducing Data Collection & Preprocessing

```bash
# 1. Collect listings politely from ikman.lk (supports --resume and checkpointing)
python src/scraper/ikman_scraper.py --cars-pages 220 --vans-pages 35 --target-total 5200 --resume

# 2. Validate collected data
python src/scraper/validate_dataset.py

# 3. Run preprocessing & domain feature engineering
python src/preprocessing.py
```

---

## Project Roadmap
- [x] **Phase 1:** Topic selection & Sri Lankan website verification
- [x] **Phase 2:** Polite web scraping (`5,120` raw → `5,067` clean), preprocessing & public Kaggle dataset release
- [ ] **Phase 3:** Baseline models (Linear/Ridge, Decision Tree) vs. tuned complex ensembles (CatBoost, LightGBM, XGBoost, Stacking) + SHAP explainability
- [ ] **Phase 4:** Interactive Streamlit Web App (Price Estimator & Fair-Deal Detector) + local/cloud deployment
- [ ] **Phase 5:** Final report & 3-minute Viva presentation
