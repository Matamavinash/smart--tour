"""Coordinate utilities for SmartTour."""

import json
import os
import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import requests


def _get_json_with_retry(url: str, *, params: Dict, headers: Dict, timeout: int, retries: int = 2):
    """Best-effort GET with small exponential backoff."""
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            # Retry only on server/transient errors.
            if r.status_code >= 500 and attempt < retries:
                time.sleep(0.4 * (2 ** attempt))
                continue
            return None
        except requests.RequestException:
            if attempt < retries:
                time.sleep(0.4 * (2 ** attempt))
                continue
            return None
    return None


def normalize_text(x: str) -> str:
    return str(x).strip().lower().replace(" ", "_")


def to_float_or_nan(value) -> float:
    try:
        if pd.isna(value):
            return np.nan
        return float(value)
    except Exception:
        return np.nan


def build_coordinate_lookup(source_json_path: str):
    """Build lookup maps for destination coordinates from source dataset."""
    if not os.path.exists(source_json_path):
        return {}, {}, {}

    try:
        with open(source_json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}, {}, {}

    by_dest_state: Dict[str, Tuple[float, float]] = {}
    by_dest: Dict[str, Tuple[float, float]] = {}
    by_id: Dict[str, Tuple[float, float]] = {}
    for item in raw:
        item_id = item.get("id")
        dest = normalize_text(item.get("destination_name", ""))
        state = normalize_text(item.get("state", "")) or normalize_text(item.get("state_or_region", ""))

        coords = item.get("coordinates", {}) or {}
        lat = to_float_or_nan(coords.get("latitude"))
        lon = to_float_or_nan(coords.get("longitude"))
        if pd.isna(lat) or pd.isna(lon):
            lat = to_float_or_nan(item.get("latitude"))
            lon = to_float_or_nan(item.get("longitude"))
        if pd.isna(lat) or pd.isna(lon):
            continue

        if item_id is not None:
            by_id[str(item_id)] = (lat, lon)
        if dest:
            if state:
                by_dest_state[f"{dest}|{state}"] = (lat, lon)
            if dest not in by_dest:
                by_dest[dest] = (lat, lon)

    return by_dest_state, by_dest, by_id


def resolve_row_coordinates(row: pd.Series) -> Tuple[float, float]:
    """Read coordinates from any supported column naming style."""
    pairs = [
        ("coordinates.latitude", "coordinates.longitude"),
        ("latitude", "longitude"),
        ("lat", "lon"),
        ("lat", "lng"),
    ]
    for lat_col, lon_col in pairs:
        lat = to_float_or_nan(row.get(lat_col, np.nan))
        lon = to_float_or_nan(row.get(lon_col, np.nan))
        if pd.notna(lat) and pd.notna(lon):
            return lat, lon
    return np.nan, np.nan


def geocode_place_name(place_name: str):
    """Geocode a human-readable place to (lat, lon, display_name)."""
    if not place_name or not place_name.strip():
        return None
    try:
        url = "https://nominatim.openstreetmap.org/search"
        params = {"q": place_name.strip(), "format": "json", "limit": 1}
        headers = {"User-Agent": "smarttour-app/1.0"}
        data = _get_json_with_retry(
            url,
            params=params,
            headers=headers,
            timeout=10,
            retries=2,
        )
        if not data:
            return None
        item = data[0]
        lat = to_float_or_nan(item.get("lat"))
        lon = to_float_or_nan(item.get("lon"))
        if pd.isna(lat) or pd.isna(lon):
            return None
        return lat, lon, str(item.get("display_name", "")).strip()
    except Exception:
        return None
