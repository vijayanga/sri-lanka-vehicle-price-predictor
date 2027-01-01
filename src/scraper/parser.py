"""HTML parsing and normalization helpers for riyasewana.com vehicle listings."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

BASE_URL = "https://riyasewana.com"

_AD_ID_RE = re.compile(r"-(\d+)$")
_NUMBER_RE = re.compile(r"(\d[\d,]*)")
_PHONE_RE = re.compile(r"(?:\+?94[\s\-]?|0)(?:7\d|1\d|2\d|3\d|4\d|5\d|6\d|8\d|9\d)[\s\-]?\d{3}[\s\-]?\d{4}")


def sanitize_details(text: str) -> Optional[str]:
    """Remove phone numbers from free-text descriptions to keep dataset PII-free."""
    if not text:
        return None
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", text).strip()
    return cleaned or None


def extract_ad_id(url: str) -> Optional[str]:
    """Extract numeric ad ID from a Riyasewana listing URL."""
    match = _AD_ID_RE.search(url.rstrip("/"))
    return match.group(1) if match else None


def parse_int(text: Optional[str]) -> Optional[int]:
    """Parse first integer from text like 'Rs. 6,050,000' or '173,000 km'."""
    if not text:
        return None
    cleaned = text.strip()
    if not cleaned or cleaned in {"-", "N/A", "Negotiable"}:
        return None
    match = _NUMBER_RE.search(cleaned)
    if not match:
        return None
    try:
        return int(match.group(1).replace(",", ""))
    except ValueError:
        return None


def parse_search_page(html: str, vehicle_type: str) -> List[Dict[str, Any]]:
    """Parse a Riyasewana search listing page and return listing URLs + card metadata."""
    soup = BeautifulSoup(html, "html.parser")
    cards = soup.select("li.v-card")
    results: List[Dict[str, Any]] = []
    seen_urls = set()

    for card in cards:
        title_link = card.select_one(".v-card-title a[href]")
        if not title_link:
            title_link = card.select_one("a[href*='/buy/']")
        if not title_link:
            continue

        href = title_link.get("href", "").strip()
        if not href:
            continue
        if href.startswith("//"):
            full_url = "https:" + href
        else:
            full_url = urljoin(BASE_URL, href)

        if "/buy/" not in full_url or full_url in seen_urls:
            continue
        seen_urls.add(full_url)

        classes = card.get("class") or []
        is_promoted = "promoted" in classes

        price_el = card.select_one(".v-card-price")
        year_el = card.select_one(".v-card-year")
        card_price_raw = price_el.get_text(" ", strip=True) if price_el else None
        card_year = parse_int(year_el.get_text(" ", strip=True)) if year_el else None

        results.append(
            {
                "ad_id": extract_ad_id(full_url),
                "url": full_url,
                "vehicle_type": vehicle_type,
                "is_promoted": is_promoted,
                "card_title": title_link.get_text(" ", strip=True),
                "card_price_raw": card_price_raw,
                "card_year": card_year,
            }
        )

    return results


def parse_ad_detail(
    html: str,
    url: str,
    vehicle_type: str,
    is_promoted: bool = False,
) -> Dict[str, Any]:
    """Parse an individual Riyasewana ad page into a structured vehicle record.

    Note: Intentionally excludes PII such as seller names and phone numbers.
    """
    soup = BeautifulSoup(html, "html.parser")

    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else None

    price_el = soup.select_one(".price-amount")
    price_raw = price_el.get_text(" ", strip=True) if price_el else None
    is_negotiable = bool(price_raw and "negotiable" in price_raw.lower())
    price_lkr = None if is_negotiable else parse_int(price_raw)

    # Extract key-value rows from detail-card
    details_map: Dict[str, str] = {}
    for row in soup.select(".detail-row"):
        label_el = row.select_one(".detail-label")
        value_el = row.select_one(".detail-value")
        if label_el and value_el:
            key = label_el.get_text(" ", strip=True).lower()
            val = value_el.get_text(" ", strip=True)
            details_map[key] = val

    # Extract Options and More Details cards
    options_text = ""
    more_details_text = ""
    for card in soup.select(".more-card"):
        title_el = card.select_one(".more-card-title")
        if not title_el:
            continue
        card_heading = title_el.get_text(" ", strip=True).lower()
        body_el = card.select_one(".more-card-body")
        if card_heading == "options":
            # Options may appear in span/div badges or card body
            if body_el:
                options_text = body_el.get_text(" | ", strip=True)
            else:
                # Remove heading text from card text
                parts = [
                    t.strip()
                    for t in card.stripped_strings
                    if t.strip().lower() != "options"
                ]
                options_text = " | ".join(parts)
        elif card_heading == "more details":
            if body_el:
                more_details_text = body_el.get_text(" ", strip=True)
            else:
                parts = [
                    t.strip()
                    for t in card.stripped_strings
                    if t.strip().lower() != "more details"
                ]
                more_details_text = " ".join(parts)

    options_upper = options_text.upper()

    year = parse_int(details_map.get("year"))
    mileage_raw = details_map.get("mileage")
    mileage_km = parse_int(mileage_raw)
    engine_raw = details_map.get("engine (cc)")
    engine_cc = parse_int(engine_raw)

    return {
        "ad_id": extract_ad_id(url),
        "source": "riyasewana.com",
        "url": url,
        "vehicle_type": vehicle_type,
        "title": title,
        "make": details_map.get("make"),
        "model": details_map.get("model"),
        "year": year,
        "condition": details_map.get("condition"),
        "transmission": details_map.get("gear"),
        "fuel_type": details_map.get("fuel type"),
        "engine_cc": engine_cc,
        "mileage_km": mileage_km,
        "location": details_map.get("location"),
        "price_lkr": price_lkr,
        "price_raw": price_raw,
        "is_negotiable": is_negotiable,
        "is_promoted": is_promoted,
        "ad_date": details_map.get("ad date"),
        "options": options_text or None,
        "has_ac": int("AIR CONDITION" in options_upper),
        "has_power_steering": int("POWER STEERING" in options_upper),
        "has_power_mirror": int("POWER MIRROR" in options_upper),
        "has_power_window": int("POWER WINDOW" in options_upper),
        "details_text": sanitize_details(more_details_text),
    }
