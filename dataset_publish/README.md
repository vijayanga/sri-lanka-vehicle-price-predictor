---
license: cc-by-4.0
language:
  - en
task_categories:
  - tabular-regression
  - tabular-classification
tags:
  - sri-lanka
  - used-cars
  - vehicles
  - price-prediction
  - web-scraping
  - real-world-data
pretty_name: Sri Lanka Used Vehicle Prices Dataset (2026–2027)
size_categories:
  - 1K<n<10K
---

# Sri Lanka Used Vehicle Prices Dataset (2026–2027)

## Overview
A real-world, PII-free tabular dataset of **5,067 Sri Lankan passenger vehicle listings** (Cars, SUVs / 4x4s, and Vans) covering **59 makes**, **467 models**, and **24 districts across Sri Lanka**. Collected via polite web scraping from **ikman.lk** between **31 December 2026 and 1 January 2027**.

This dataset supports **vehicle fair-market price prediction (LKR)**, **underpriced/overpriced deal detection**, and **Sri Lankan automotive market analysis**.

## Source & Collection Methodology
- **Source:** Publicly accessible vehicle classifieds on `ikman.lk` (`/en/ads/sri-lanka/cars`, `/en/ads/sri-lanka/vans`, and `/en/ad/<slug>`).
- **Compliance & Ethics:**
  - Verified `robots.txt` prior to scraping; crawled only allowed public listing pages with polite rate limiting and retry caps.
  - **Privacy / PII Removal:** Seller names, phone numbers, contact cards, and raw free-text ad descriptions are excluded from the published file.
- **Preprocessing Applied:**
  - Deduplicated by unique listing ID (`5,120` raw → `5,072` cleaned → `5,067` final records after dropping 5 obvious Brand-New listing price typos below Rs. 3,000,000).
  - Recovered `77` missing `fuel_type` values and `154` missing `transmission` values for Van listings from their listing descriptions before dropping raw text.
  - Added Sri Lankan domain features: `vehicle_age`, `km_per_year`, `distance_from_colombo_km` (Haversine distance from Colombo Fort), `is_luxury_brand`, and `is_japanese_brand`.

## Dataset Statistics
- **Records:** `5,067` rows × `32` columns
- **Missing Values:** Only `views` (`4.28%`); all other `31` columns have `0%` missing values.
- **Vehicle Types:** Car (`3,196`), SUV / 4x4 (`1,619`), Van (`252`)
- **Fuel Types:** Petrol (`3,231`), Hybrid (`1,145`), Diesel (`475`), Electric (`41`), Unknown (`175`)
- **Transmission:** Automatic (`4,161`), Manual (`617`), Tiptronic (`191`), Unknown (`98`)
- **Condition:** Used (`2,863`), Brand New (`1,200`), Reconditioned (`862`), Import (`142`)
- **Price (LKR):** Min Rs. `300,000` | Median Rs. `9,500,000` | Mean Rs. `16,486,438` | Max Rs. `245,000,000`
- **Year of Manufacture:** `1970` – `2027` (Median: `2021`)

## Column Descriptions

| Column | Type | Description |
|---|---|---|
| `ad_id` | string | Unique listing identifier |
| `source` | string | Source marketplace (`ikman.lk`) |
| `vehicle_type` | category | High-level vehicle class (`Car`, `SUV / 4x4`, `Van`) |
| `make` | category | Manufacturer / brand (59 unique makes, e.g., `Toyota`, `Suzuki`, `Honda`) |
| `model` | category | Model name (467 unique models, e.g., `Wagon R`, `Vitz`, `Prius`, `Raize`) |
| `trim_edition` | string | Trim or special edition (`Standard / Unspecified` when omitted) |
| `year` | integer | Year of manufacture (`1970`–`2027`) |
| `vehicle_age` | integer | Derived vehicle age (`max(0, 2026 - year)`) |
| `condition` | category | `Used`, `Brand New`, `Reconditioned`, or `Import` |
| `transmission` | category | `Automatic`, `Manual`, `Tiptronic`, or `Unknown` |
| `body_type` | category | `Hatchback`, `SUV / 4x4`, `Saloon`, `Van`, `MPV`, `Station wagon`, `Coupe/Sports`, `Convertible`, `Other / Unspecified` |
| `fuel_type` | category | `Petrol`, `Hybrid`, `Diesel`, `Electric`, or `Unknown` |
| `engine_cc` | integer | Engine capacity in cubic centimeters (cc) |
| `mileage_km` | integer | Odometer reading in kilometers |
| `km_per_year` | float | Derived usage intensity (`mileage_km / (vehicle_age + 1)`) |
| `district` | category | Sri Lankan district (24 districts represented) |
| `city` | category | Local town / suburb (e.g., `Kohuwala`, `Maharagama`, `Kandy`) |
| `latitude` | float | Approximate city centroid latitude |
| `longitude` | float | Approximate city centroid longitude |
| `distance_from_colombo_km` | float | Great-circle distance from Colombo Fort (km) |
| `is_luxury_brand` | binary | `1` for luxury European/premium brands (`Mercedes Benz`, `BMW`, `Audi`, `Land Rover`, etc.) |
| `is_japanese_brand` | binary | `1` for major Japanese makes (`Toyota`, `Suzuki`, `Honda`, `Nissan`, etc.) |
| `is_negotiable` | binary | `1` if seller marked price negotiable |
| `is_member` | binary | `1` if seller holds a paid dealer/member account |
| `is_auth_dealer` | binary | `1` if verified authorized dealer |
| `is_verified` | binary | `1` if verified seller account |
| `membership_level` | category | Seller membership tier (`free`, `plus`, `premium`, etc.) |
| `is_promoted` | binary | `1` if listing was promoted/featured |
| `image_count` | integer | Number of photos attached to listing |
| `views` | float | Listing view count at scrape time (`4.28%` missing) |
| `ad_date` | datetime | Listing publish timestamp (`+05:30` Sri Lanka Time) |
| `price_lkr` | integer | **Target variable** — Listed asking price in Sri Lankan Rupees (LKR) |

## Known Limitations
1. **Asking Price vs. Sold Price:** Values in `price_lkr` reflect seller asking prices rather than final negotiated transaction prices (though `is_negotiable` captures whether negotiation is explicitly invited).
2. **Van Category Schema:** Structured `fuel_type` and `transmission` dropdowns are absent for Van listings on `ikman.lk`. Where stated in text, values were recovered; remaining Van listings are labeled `Unknown` (`175` for fuel type, `98` for transmission).
3. **Regional Concentration:** ~80% of listings originate from the Western Province (Colombo and Gampaha), mirroring Sri Lanka's actual online vehicle trading density.
4. **Temporal Market Sensitivity:** Sri Lankan vehicle prices respond strongly to import policy, excise duties, and USD/LKR exchange rates; this dataset represents a late-2026 / early-2027 market snapshot.
5. **Marketplace-Only Columns:** Columns such as `views`, `is_promoted`, and `ad_date` describe marketplace activity and should be excluded when training models intended to predict prices for unseen offline vehicles.
