"""Embedded JSON parsing and normalization helpers for ikman.lk vehicle listings."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

BASE_URL = "https://ikman.lk"

_NUMBER_RE = re.compile(r"(\d[\d,]*)")
_PHONE_RE = re.compile(
    r"(?:\+?94[\s\-]?|0)(?:7\d|1\d|2\d|3\d|4\d|5\d|6\d|8\d|9\d)[\s\-]?\d{3}[\s\-]?\d{4}"
)
_JSON_DECODER = json.JSONDecoder()


def extract_initial_data(html: str) -> Optional[Dict[str, Any]]:
    """Extract and parse `window.initialData` JSON safely without regex backtracking."""
    marker = "window.initialData"
    idx = html.find(marker)
    if idx == -1:
        return None
    brace_idx = html.find("{", idx + len(marker))
    if brace_idx == -1:
        return None
    try:
        obj, _ = _JSON_DECODER.raw_decode(html, brace_idx)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def parse_int(text: Optional[Any]) -> Optional[int]:
    """Parse first integer from text like 'Rs 13,490,000', '1,200 cc', or '45,000 km'."""
    if text is None:
        return None
    s = str(text).strip()
    if not s or s in {"-", "N/A", "Negotiable"}:
        return None
    match = _NUMBER_RE.search(s)
    if not match:
        return None
    try:
        return int(match.group(1).replace(",", ""))
    except ValueError:
        return None


def fix_mojibake(text: Optional[str]) -> Optional[str]:
    """Clean UTF-8 double-encoded emojis/symbols sometimes present in ikman JSON strings."""
    if not text:
        return None
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def sanitize_details(text: Optional[str]) -> Optional[str]:
    """Strip phone numbers and normalize whitespace to keep descriptions PII-free."""
    if not text:
        return None
    cleaned = fix_mojibake(text) or text
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or None


def compute_centroid(location_obj: Optional[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    """Compute approximate (latitude, longitude) centroid from ikman location polygon."""
    if not isinstance(location_obj, dict):
        return None, None
    geo = location_obj.get("geography")
    if not isinstance(geo, dict):
        return None, None
    polygons = geo.get("simple_polygons") or []
    lats: List[float] = []
    lons: List[float] = []
    for poly in polygons:
        for pt in poly.get("coordinates") or []:
            lat = pt.get("latitude")
            lon = pt.get("longitude")
            if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
                lats.append(float(lat))
                lons.append(float(lon))
    if not lats:
        return None, None
    return round(sum(lats) / len(lats), 6), round(sum(lons) / len(lons), 6)


def parse_serp_page(html: str, vehicle_type: str) -> List[Dict[str, Any]]:
    """Parse an ikman.lk search results page and return listing slugs/URLs + card metadata."""
    data = extract_initial_data(html)
    if not data:
        return []
    serp_data = data.get("serp", {}).get("ads", {}).get("data", {})
    ads_list = list(serp_data.get("ads") or []) + list(serp_data.get("topAds") or [])

    results: List[Dict[str, Any]] = []
    seen_ids = set()

    for item in ads_list:
        ad_id = item.get("id")
        slug = item.get("slug")
        if not ad_id or not slug or ad_id in seen_ids:
            continue
        seen_ids.add(ad_id)

        img_ids = (item.get("images") or {}).get("ids") or []
        results.append(
            {
                "ad_id": str(ad_id),
                "slug": str(slug),
                "url": f"{BASE_URL}/en/ad/{slug}",
                "vehicle_type": vehicle_type,
                "card_image_count": len(img_ids),
                "is_top_ad": bool(item.get("isTopAd", False)),
                "is_urgent_ad": bool(item.get("isUrgentAd", False)),
                "is_featured_ad": bool(item.get("isFeaturedAd", False)),
            }
        )

    return results


def parse_ad_detail(
    html: str,
    url: str,
    vehicle_type: str,
    card_meta: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Parse an individual ikman.lk ad page into a structured vehicle record.

    Intentionally excludes PII (contact names, phone numbers, shop contact cards).
    """
    data = extract_initial_data(html)
    if not data:
        return None
    ad = data.get("adDetail", {}).get("data", {}).get("ad")
    if not isinstance(ad, dict) or not ad.get("id"):
        return None

    card_meta = card_meta or {}

    # Extract normalized properties list -> dict by key
    props: Dict[str, str] = {}
    for prop in ad.get("properties") or []:
        key = prop.get("key")
        val = prop.get("value")
        if key and val is not None:
            props[str(key)] = str(val).strip()

    money = ad.get("money") or {}
    price_raw = money.get("amount")
    price_lkr = parse_int(price_raw)
    is_negotiable = bool(money.get("negotiable"))

    location_obj = ad.get("location") or {}
    area_obj = ad.get("area") or {}
    city = location_obj.get("name")
    district = area_obj.get("name") or (location_obj.get("parent") or {}).get("name") or city
    lat, lon = compute_centroid(location_obj)
    if lat is None:
        lat, lon = compute_centroid(location_obj.get("parent"))

    images_obj = ad.get("images") or {}
    image_ids = images_obj.get("ids") or []
    image_count = len(image_ids) if image_ids else card_meta.get("card_image_count", 0)

    stats = ad.get("statistics") or {}
    views = parse_int(stats.get("views"))

    # Category & body type
    body_type = fix_mojibake(props.get("body"))
    if body_type:
        body_type = body_type.replace("Coupé", "Coupe")
    if vehicle_type == "Car" and body_type and "suv" in body_type.lower():
        normalized_vehicle_type = "SUV / 4x4"
    else:
        normalized_vehicle_type = vehicle_type
    if vehicle_type == "Van" and not body_type:
        body_type = "Van"

    return {
        "ad_id": str(ad.get("id")),
        "source": "ikman.lk",
        "url": url,
        "vehicle_type": normalized_vehicle_type,
        "category_raw": (ad.get("category") or {}).get("name") or vehicle_type,
        "title": fix_mojibake(ad.get("title")),
        "make": props.get("brand"),
        "model": props.get("model"),
        "trim_edition": props.get("edition"),
        "year": parse_int(props.get("model_year")),
        "condition": props.get("condition"),
        "transmission": props.get("transmission"),
        "body_type": body_type,
        "fuel_type": props.get("fuel_type"),
        "engine_cc": parse_int(props.get("engine_capacity")),
        "mileage_km": parse_int(props.get("mileage")),
        "district": district,
        "city": city,
        "latitude": lat,
        "longitude": lon,
        "price_lkr": price_lkr,
        "price_raw": price_raw,
        "is_negotiable": int(is_negotiable),
        "is_member": int(bool(ad.get("isMember", False))),
        "is_auth_dealer": int(bool(ad.get("isAuthDealer", False))),
        "is_verified": int(bool(ad.get("isVerified", False))),
        "membership_level": ad.get("membershipLevel") or "free",
        "is_promoted": int(
            bool(
                ad.get("isPromoted")
                or card_meta.get("is_top_ad")
                or card_meta.get("is_featured_ad")
            )
        ),
        "image_count": int(image_count or 0),
        "views": views,
        "ad_date": ad.get("adDate"),
        "details_text": sanitize_details(ad.get("description")),
    }
