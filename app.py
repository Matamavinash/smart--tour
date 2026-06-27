# app.py
# ==========================================================
# SmartTour - Enhanced Explainable Tourist Recommendation System
# Streamlit Web App (Production-ready with Advanced ML Features)
# ----------------------------------------------------------
# Features:
# - Content-based filtering (original)
# - Collaborative Filtering (optional)
# - Learning-to-Rank (optional)
# - Weather integration (optional)
# - Distance calculations (optional)
# - Map visualization
# - Explainable outputs with rich formatting
# - Debug mode with scoring breakdown
# - Multi-destination route planning
# ==========================================================

import json
import os
import ast
import pickle
import logging
import time
import uuid
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from smarttour.filtering import apply_intent_filter
from smarttour.geo import build_coordinate_lookup, resolve_row_coordinates
from smarttour.intents import INTENT_DEFINITIONS, INTENT_LABEL_TO_KEY
from smarttour.relevance import add_intent_columns
from smarttour.runtime_config import get_artifact_dir
from smarttour.security import env_flag, verify_sha256_file
from smarttour.ui_results import render_header_metrics, render_results
from smarttour.ui_sidebar import build_sidebar
from smarttour.ui_styles import render_footer, render_initial_state, render_title, setup_page

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Try to import advanced components (graceful fallback if not available)
try:
    from advanced_components import (
        CollaborativeFilteringRecommender,
        LearningToRankModel,
        WeatherService,
        DistanceCalculator,
        MapVisualizer
    )
    ADVANCED_FEATURES_AVAILABLE = True
except ImportError:
    CollaborativeFilteringRecommender = None
    LearningToRankModel = None
    WeatherService = None
    DistanceCalculator = None
    MapVisualizer = None
    ADVANCED_FEATURES_AVAILABLE = False


setup_page()
render_title()
if "smarttour_session_id" not in st.session_state:
    st.session_state["smarttour_session_id"] = uuid.uuid4().hex[:12]


# ----------------------------
# Helper Functions
# ----------------------------
def normalize_text(x: str) -> str:
    """Normalize text for consistent matching."""
    return str(x).strip().lower().replace(" ", "_")


def safe_literal_eval_list(x):
    """Parse list-like strings from CSV."""
    if isinstance(x, list):
        return x
    if pd.isna(x):
        return []
    if isinstance(x, str):
        try:
            val = ast.literal_eval(x)
            return val if isinstance(val, list) else []
        except Exception:
            return [i.strip() for i in x.split(",") if i.strip()]
    return []


def build_recommendation_signature(ui: Dict) -> str:
    """Create stable signature for the current recommendation inputs."""
    payload = {
        "ui_mode": ui.get("ui_mode"),
        "budget_level": ui.get("budget_level"),
        "trip_types": sorted([str(x) for x in ui.get("trip_types", [])]),
        "preferred_season": str(ui.get("preferred_season", "")),
        "companions": str(ui.get("companions", "")),
        "duration": int(ui.get("duration", 0)),
        "selected_profiles": sorted([str(x) for x in ui.get("selected_profiles", [])]),
        "strict_duration": bool(ui.get("strict_duration", False)),
        "strict_intent_match": bool(ui.get("strict_intent_match", True)),
        "user_location": (
            [round(float(ui["user_location"][0]), 5), round(float(ui["user_location"][1]), 5)]
            if ui.get("user_location")
            else None
        ),
        "user_id": str(ui.get("user_id", "")),
        "use_weather": bool(ui.get("use_weather", False)),
        "top_n": int(ui.get("top_n", 10)),
        "weights": {k: round(float(v), 6) for k, v in sorted(ui.get("weights", {}).items())},
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def log_event(event: str, **fields) -> None:
    """Emit structured JSON log entry."""
    payload = {"event": event, "ts": int(time.time()), **fields}
    logger.info(json.dumps(payload, ensure_ascii=True))


def get_rate_limit_per_minute() -> int:
    raw = str(os.getenv("SMARTTOUR_RATE_LIMIT_PER_MINUTE", "20")).strip()
    try:
        value = int(raw)
    except ValueError:
        value = 20
    return max(1, min(200, value))


def allow_recommendation_request() -> bool:
    """Simple per-session limiter for recommendation generation."""
    now = time.time()
    limit = get_rate_limit_per_minute()
    events = st.session_state.get("smarttour_rate_events", [])
    events = [ts for ts in events if (now - float(ts)) <= 60]
    if len(events) >= limit:
        st.session_state["smarttour_rate_events"] = events
        return False
    events.append(now)
    st.session_state["smarttour_rate_events"] = events
    return True


@st.cache_resource
def load_ml_models(artifact_dir: str):
    """Load pre-trained ML models if available."""
    models = {
        'cf_model': None,
        'ltr_model': None,
        'weather_service': None
    }
    
    if not ADVANCED_FEATURES_AVAILABLE:
        return models

    require_signed_models = not env_flag("SMARTTOUR_ALLOW_UNSIGNED_MODELS", default=False)

    def _load_pickle_with_optional_hash(model_path: str):
        """Load pickle model with integrity validation."""
        model_abs_path = os.path.abspath(model_path)
        artifact_abs_dir = os.path.abspath(artifact_dir)
        if os.path.commonpath([model_abs_path, artifact_abs_dir]) != artifact_abs_dir:
            raise ValueError(f"Refusing to load model outside artifact directory: {model_abs_path}")

        verify_sha256_file(
            model_abs_path,
            required=require_signed_models,
            label="model artifact",
        )

        with open(model_abs_path, "rb") as f:
            return pickle.load(f)
    
    try:
        # Try to load CF model
        cf_path = os.path.join(artifact_dir, 'cf_model.pkl')
        if os.path.exists(cf_path):
            models['cf_model'] = _load_pickle_with_optional_hash(cf_path)
        
        # Try to load LTR model
        ltr_path = os.path.join(artifact_dir, 'ltr_model.pkl')
        if os.path.exists(ltr_path):
            models['ltr_model'] = _load_pickle_with_optional_hash(ltr_path)
        
        # Initialize weather service
        weather_api_key = os.getenv("OPENWEATHERMAP_API_KEY")
        models['weather_service'] = WeatherService(api_key=weather_api_key)
        
    except Exception as e:
        logger.exception("Advanced model loading failed: %s", e)
        st.warning("Advanced model loading failed. Continuing with base recommendation mode.")
    
    return models


@st.cache_data(show_spinner=False)
def load_artifacts(artifact_dir: str):
    """Load processed data and configuration."""
    preferred_processed = os.getenv("SMARTTOUR_PROCESSED_CSV", "destinations_processed.150.places.csv")
    df_path = os.path.join(artifact_dir, preferred_processed)
    if not os.path.exists(df_path):
        df_path = os.path.join(artifact_dir, "destinations_processed.csv")
    enc_path = os.path.join(artifact_dir, "encoders.json")
    cfg_path = os.path.join(artifact_dir, "config.json")

    if not os.path.exists(df_path):
        raise FileNotFoundError(f"Missing {df_path}")
    if not os.path.exists(enc_path):
        raise FileNotFoundError(f"Missing {enc_path}")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Missing {cfg_path}")

    require_signed_data = not env_flag("SMARTTOUR_ALLOW_UNSIGNED_DATA_ARTIFACTS", default=False)
    verify_sha256_file(df_path, required=require_signed_data, label="dataset artifact")
    verify_sha256_file(enc_path, required=require_signed_data, label="encoder artifact")
    verify_sha256_file(cfg_path, required=require_signed_data, label="config artifact")

    df = pd.read_csv(df_path)

    with open(enc_path, "r", encoding="utf-8") as f:
        enc = json.load(f)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Parse list-like columns
    for col in ["trip_types_norm", "best_seasons_norm", "ideal_for_norm", "activities_norm"]:
        if col in df.columns:
            df[col] = df[col].apply(safe_literal_eval_list)

    # Ensure required text columns exist
    required_text_cols = [
        "destination_name",
        "state",
        "region",
        "district",
        "accessibility",
        "road_connectivity",
        "trip_types",
        "best_seasons",
        "unique_experiences",
    ]
    for col in required_text_cols:
        if col not in df.columns:
            df[col] = ""

    # Ensure required numeric columns exist
    required_numeric_cols = [
        "budget_daily_min",
        "budget_daily_max",
        "mid_daily_min",
        "mid_daily_max",
        "lux_daily_min",
        "lux_daily_max",
        "minimum_days",
        "maximum_days",
        "ideal_days",
        "popularity_score",
        "safety_rating",
        "accessibility_score",
        "latitude",
        "longitude",
        "coordinates.latitude",
        "coordinates.longitude",
    ]
    for col in required_numeric_cols:
        if col not in df.columns:
            df[col] = np.nan

    for col in required_numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Enrich coordinates from source JSON for rows that are missing coordinates.
    source_json_path = os.getenv("SMARTTOUR_SOURCE_DATASET", os.path.join("data", "tourism_dataset_150.json"))
    if not os.path.exists(source_json_path):
        source_json_path = os.path.join("data", "india_tourism_dataset.json")
    by_dest_state, by_dest, by_id = build_coordinate_lookup(source_json_path)
    if by_dest_state or by_dest or by_id:
        for idx, row in df.iterrows():
            current_lat, current_lon = resolve_row_coordinates(row)
            if pd.notna(current_lat) and pd.notna(current_lon):
                continue

            coord = None
            item_id = row.get("id", np.nan)
            if pd.notna(item_id):
                coord = by_id.get(str(int(item_id)) if isinstance(item_id, (int, np.integer, float, np.floating)) else str(item_id))

            if coord is None:
                dest_key = normalize_text(row.get("destination_name", ""))
                state_key = normalize_text(row.get("state", ""))
                coord = by_dest_state.get(f"{dest_key}|{state_key}") or by_dest.get(dest_key)

            if coord:
                lat, lon = coord
                df.at[idx, "latitude"] = lat
                df.at[idx, "longitude"] = lon
                df.at[idx, "coordinates.latitude"] = lat
                df.at[idx, "coordinates.longitude"] = lon

    return df, enc, cfg


def create_companion_and_profile_columns(df: pd.DataFrame):
    """Split ideal_for into companions and traveler profiles."""
    TRAVEL_COMPANIONS = {"solo", "couple", "family", "friends", "any"}

    def split_ideal(x):
        x = [normalize_text(i) for i in x] if isinstance(x, list) else []
        companions = [i for i in x if i in TRAVEL_COMPANIONS]
        profiles = [i for i in x if i not in TRAVEL_COMPANIONS]
        return companions, profiles

    companions_list = []
    profiles_list = []
    for lst in df["ideal_for_norm"]:
        c, p = split_ideal(lst)
        companions_list.append(c)
        profiles_list.append(p)

    df["companions_norm"] = companions_list
    df["profiles_norm"] = profiles_list

    # Season avoid normalization
    if "avoid_seasons_norm" not in df.columns:
        def norm_avoid(x):
            if isinstance(x, list):
                return [normalize_text(i) for i in x]
            if isinstance(x, str) and x.strip():
                return [normalize_text(i) for i in x.split(",")]
            return []
        
        if "avoid_seasons" in df.columns:
            df["avoid_seasons_norm"] = df["avoid_seasons"].apply(norm_avoid)
        else:
            df["avoid_seasons_norm"] = [[] for _ in range(len(df))]

    return df


# ----------------------------
# Scoring Functions
# ----------------------------
def get_budget_range(row: pd.Series, budget_level: str) -> Tuple[Optional[float], Optional[float]]:
    """Get budget range for specified tier."""
    if budget_level == "budget":
        return row.get("budget_daily_min"), row.get("budget_daily_max")
    elif budget_level == "mid":
        return row.get("mid_daily_min"), row.get("mid_daily_max")
    else:
        return row.get("lux_daily_min"), row.get("lux_daily_max")


def budget_score(row: pd.Series, budget_level: str) -> float:
    """Score budget match."""
    mn, mx = get_budget_range(row, budget_level)
    if pd.isna(mn) or pd.isna(mx):
        return 0.0
    return 1.0  # Perfect categorical match for selected tier


def season_score(row: pd.Series, season: str) -> float:
    """Score seasonal suitability."""
    if not season or season == "any":
        return 0.5

    best = row.get("best_seasons_norm", [])
    avoid = row.get("avoid_seasons_norm", [])

    if season in best:
        return 1.0
    if season in avoid:
        return 0.0
    return 0.5  # Acceptable but not ideal


def duration_score(row: pd.Series, duration: int) -> float:
    """Score duration fit with decay for out-of-range."""
    mn = row.get("minimum_days")
    mx = row.get("maximum_days")
    ideal = row.get("ideal_days")

    if pd.isna(mn) or pd.isna(mx):
        return 0.5

    # Perfect match with ideal
    if pd.notna(ideal) and duration == int(ideal):
        return 1.0

    # Within range
    if mn <= duration <= mx:
        if pd.notna(ideal):
            dist = abs(duration - ideal)
            rng = max(mx - mn, 1)
            return float(1.0 - (0.3 * dist / rng))
        return 0.9

    # Outside range with exponential decay
    if duration < mn:
        off = mn - duration
    else:
        off = duration - mx
    
    return max(0.0, float(1.0 - 0.2 * off))


def companions_score(row: pd.Series, companions: str) -> float:
    """Score travel companion suitability."""
    if companions == "any":
        return 1.0
    
    companions_norm = row.get("companions_norm", [])
    if companions in companions_norm:
        return 1.0
    
    # Partial match for related groups
    related = {
        'solo': ['couple'],
        'couple': ['solo', 'friends'],
        'family': [],
        'friends': ['couple']
    }
    
    for related_comp in related.get(companions, []):
        if related_comp in companions_norm:
            return 0.7
    
    return 0.3


def profile_score(row: pd.Series, selected_profiles: List[str]) -> float:
    """Score traveler profile match."""
    if not selected_profiles:
        return 0.5  # Neutral
    
    profiles = set(row.get("profiles_norm", []))
    overlap = profiles.intersection(set(selected_profiles))
    
    if not selected_profiles:
        return 0.5
    
    return len(overlap) / len(set(selected_profiles))


def popularity_safety_score(row: pd.Series, popularity_weight: float = 0.6) -> float:
    """Combined popularity and safety score."""
    pop = row.get("popularity_score", 5)
    safe = row.get("safety_rating", 5)
    
    if pd.isna(pop):
        pop = 5
    if pd.isna(safe):
        safe = 5
    
    pop_norm = pop / 10
    safety_norm = safe / 10
    
    return float(popularity_weight * pop_norm + (1 - popularity_weight) * safety_norm)


def accessibility_score_func(row: pd.Series) -> float:
    """Score accessibility (normalized to 0-1)."""
    val = row.get("accessibility_score", 2)
    if pd.isna(val):
        val = 2
    return float(val / 3)


def build_user_trip_vector(trip_types: List[str], all_trip_types: List[str]) -> np.ndarray:
    """Build binary trip type vector for user."""
    trip_set = set(trip_types)
    return np.array([1 if t in trip_set else 0 for t in all_trip_types], dtype=float)


def cosine_trip_similarity(user_trip_vec: np.ndarray, dest_trip_mat: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between user and destination trip types."""
    if user_trip_vec.sum() == 0:
        return np.ones(dest_trip_mat.shape[0]) * 0.5
    
    sims = cosine_similarity(user_trip_vec.reshape(1, -1), dest_trip_mat)[0]
    return sims


# ----------------------------
# Filtering & Ranking
# ----------------------------
def filter_destinations(df: pd.DataFrame, budget_level: str, duration: int, 
                       strict_duration: bool, season: str = None,
                       selected_intents: List[str] = None,
                       strict_intent_match: bool = True) -> pd.DataFrame:
    """Filter destinations based on hard constraints."""
    filtered = df.copy()

    # Budget availability (hard constraint)
    budget_col = "budget_daily_min"
    if budget_level == "budget":
        budget_col = "budget_daily_min"
    elif budget_level == "mid":
        budget_col = "mid_daily_min"
    else:
        budget_col = "lux_daily_min"

    if budget_col in filtered.columns and filtered[budget_col].notna().any():
        filtered = filtered[filtered[budget_col].notna()]

    # Duration filtering
    has_duration_data = (
        "minimum_days" in filtered.columns and
        "maximum_days" in filtered.columns and
        filtered["minimum_days"].notna().any() and
        filtered["maximum_days"].notna().any()
    )
    if has_duration_data:
        if strict_duration:
            filtered = filtered[
                (filtered["minimum_days"] <= duration) &
                (filtered["maximum_days"] >= duration)
            ]
        else:
            filtered = filtered[
                (filtered["minimum_days"] <= duration + 2) &
                (filtered["maximum_days"] >= duration - 2)
            ]

    # Intent filtering for relevance
    filtered = apply_intent_filter(
        filtered,
        selected_intents=selected_intents or [],
        strict_intent_match=strict_intent_match,
    )

    return filtered.reset_index(drop=True)


def rank_destinations(
    df: pd.DataFrame,
    budget_level: str,
    trip_types: List[str],
    season: str,
    companions: str,
    duration: int,
    selected_profiles: List[str],
    weights: Dict[str, float],
    ml_models: Dict = None,
    user_id: str = None,
    user_location: Tuple[float, float] = None,
    use_weather: bool = True,
    top_n: int = 10
) -> pd.DataFrame:
    """
    Rank destinations using hybrid scoring with optional ML enhancements.
    """
    # Build trip type vectors
    all_trip_types = list(INTENT_DEFINITIONS.keys())
    trip_cols = [f"intent_{t}" for t in all_trip_types]
    for col in trip_cols:
        if col not in df.columns:
            df[col] = 0
    user_trip = build_user_trip_vector(trip_types, all_trip_types)
    dest_trip_mat = df[trip_cols].values.astype(float)
    
    # Compute trip similarity
    trip_sims = cosine_trip_similarity(user_trip, dest_trip_mat)

    # Score each destination
    rows = []
    for i, row in df.iterrows():
        # Base scores
        T = float(trip_sims[i])
        B = budget_score(row, budget_level)
        S = season_score(row, season)
        D = duration_score(row, duration)
        C = companions_score(row, companions)
        PR = profile_score(row, selected_profiles)
        PS = popularity_safety_score(row)
        A = accessibility_score_func(row)

        # Initialize additional scores
        CF = 0.5  # Collaborative filtering
        LTR = T  # Learning-to-rank (fallback to trip similarity)
        W = 0.7  # Weather score
        DIST = 0.5  # Distance score

        # Add CF score if available
        if ml_models and ml_models.get('cf_model') and user_id:
            try:
                CF = ml_models['cf_model'].predict_score(user_id, row['destination_name'])
            except Exception as exc:
                logger.warning("CF scoring failed for user=%s destination=%s: %s", user_id, row.get("destination_name"), exc)

        # Add LTR score if available
        if ml_models and ml_models.get('ltr_model'):
            try:
                LTR = ml_models['ltr_model'].predict(row, {
                    'budget_level': budget_level,
                    'trip_types': trip_types,
                    'preferred_season': season,
                    'traveling_with': companions,
                    'duration_days': duration
                }, cf_score=CF)
            except Exception as exc:
                logger.warning("LTR scoring failed for destination=%s: %s", row.get("destination_name"), exc)

        # Add weather score if available
        if use_weather and ml_models and ml_models.get('weather_service'):
            try:
                lat, lon = resolve_row_coordinates(row)
                
                if pd.notna(lat) and pd.notna(lon):
                    weather_data = ml_models['weather_service'].get_current_weather(lat, lon)
                    W = ml_models['weather_service'].get_weather_score(weather_data)
            except Exception as exc:
                logger.warning("Weather scoring failed for destination=%s: %s", row.get("destination_name"), exc)

        # Add distance score if user location provided
        if user_location and ADVANCED_FEATURES_AVAILABLE:
            try:
                lat, lon = resolve_row_coordinates(row)
                
                if pd.notna(lat) and pd.notna(lon):
                    dist = DistanceCalculator.haversine_distance(
                        user_location[0], user_location[1], lat, lon
                    )
                    DIST = 1 / (1 + dist / 500)  # Normalize
            except Exception as exc:
                logger.warning("Distance scoring failed for destination=%s: %s", row.get("destination_name"), exc)

        # Compute final weighted score
        final = (
            weights.get("trip_similarity", 0.25) * T +
            weights.get("budget", 0.10) * B +
            weights.get("season", 0.10) * S +
            weights.get("duration", 0.10) * D +
            weights.get("companions", 0.08) * C +
            weights.get("traveler_profile", 0.05) * PR +
            weights.get("popularity_safety", 0.08) * PS +
            weights.get("accessibility", 0.04) * A +
            weights.get("cf_score", 0.10) * CF +
            weights.get("ltr_score", 0.05) * LTR +
            weights.get("weather", 0.03) * W +
            weights.get("distance", 0.02) * DIST
        )

        # Strongly penalize destinations with no selected-intent match.
        if trip_types and T <= 0.01:
            final *= 0.35

        lat, lon = resolve_row_coordinates(row)
        rows.append({
            "destination_name": row["destination_name"],
            "state": row["state"],
            "district": row.get("district", ""),
            "region": row.get("region", ""),
            "final_score": final,
            "trip_similarity": T,
            "budget_score": B,
            "season_score": S,
            "duration_score": D,
            "companions_score": C,
            "traveler_profile_score": PR,
            "popularity_safety": PS,
            "accessibility": A,
            "cf_score": CF,
            "ltr_score": LTR,
            "weather_score": W,
            "distance_score": DIST,
            "trip_types": row.get("trip_types", ""),
            "best_seasons": row.get("best_seasons", ""),
            "ideal_days": row.get("ideal_days", np.nan),
            "popularity_score": row.get("popularity_score", np.nan),
            "safety_rating": row.get("safety_rating", np.nan),
            "unique_experiences": row.get("unique_experiences", ""),
            "budget_daily_min": row.get("budget_daily_min", np.nan),
            "budget_daily_max": row.get("budget_daily_max", np.nan),
            "mid_daily_min": row.get("mid_daily_min", np.nan),
            "mid_daily_max": row.get("mid_daily_max", np.nan),
            "lux_daily_min": row.get("lux_daily_min", np.nan),
            "lux_daily_max": row.get("lux_daily_max", np.nan),
            "latitude": lat,
            "longitude": lon
        })

    ranked = pd.DataFrame(rows).sort_values("final_score", ascending=False).reset_index(drop=True)
    ranked = (
        ranked.sort_values("final_score", ascending=False)
        .drop_duplicates(subset=["destination_name", "state"], keep="first")
        .reset_index(drop=True)
    )
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    
    return ranked.head(top_n)


# ----------------------------
# Explanation Generation
# ----------------------------
def explain_destination(
    rec_row: pd.Series,
    season: str,
    budget_level: str,
    companions: str,
    duration: int,
    trip_types: List[str],
    selected_profiles: List[str],
    show_advanced: bool = False
) -> List[str]:
    """Generate human-readable explanations."""
    reasons = []

    # Budget
    mn, mx = get_budget_range(rec_row, budget_level)
    if pd.notna(mn) and pd.notna(mx):
        reasons.append(f"Budget range ({budget_level.title()}): Rs {int(mn):,}-Rs {int(mx):,} per day")

    # Season
    if rec_row["season_score"] >= 0.99:
        reasons.append(f"Excellent season fit: {season.title()} is one of the best times to visit")
    elif rec_row["season_score"] <= 0.01:
        reasons.append(f"Season caution: {season.title()} is generally not recommended")
    else:
        reasons.append(f"Season fit: acceptable for {season.title()}, though not peak period")

    # Trip type match
    if trip_types and rec_row['trip_similarity'] > 0.5:
        reasons.append(f"Strong trip-type match (similarity: {rec_row['trip_similarity']:.2f})")

    # Companions
    if companions != "any":
        if rec_row['companions_score'] >= 0.9:
            reasons.append(f"Very suitable for {companions.title()} travelers")
        elif rec_row['companions_score'] >= 0.6:
            reasons.append(f"Good match for {companions.title()} travel (score: {rec_row['companions_score']:.2f})")

    # Profile
    if selected_profiles and rec_row['traveler_profile_score'] > 0.5:
        reasons.append(f"Traveler profile match (score: {rec_row['traveler_profile_score']:.2f})")

    # Duration
    ideal = rec_row.get("ideal_days")
    if pd.notna(ideal):
        if abs(duration - ideal) <= 1:
            reasons.append(f"Duration fit is strong ({duration} days vs ideal {int(ideal)} days)")
        else:
            reasons.append(f"Duration is compatible ({duration} days, ideal: {int(ideal)} days)")

    # Popularity & Safety
    pop = rec_row.get("popularity_score")
    safe = rec_row.get("safety_rating")
    if pd.notna(pop) and pd.notna(safe):
        if pop >= 7:
            reasons.append(f"Popular destination (popularity: {int(pop)}/10)")
        if safe >= 8:
            reasons.append(f"Strong safety score ({int(safe)}/10)")

    # Advanced features
    if show_advanced:
        if rec_row.get('cf_score', 0) > 0.7:
            reasons.append(f"Collaborative filtering signal is high (CF: {rec_row['cf_score']:.2f})")
        
        if rec_row.get('weather_score', 0) > 0.8:
            reasons.append(f"Current weather score is favorable ({rec_row['weather_score']:.2f})")
        
        if rec_row.get('distance_score', 0) > 0.7:
            reasons.append(f"Distance is favorable from your location ({rec_row['distance_score']:.2f})")

    # Unique experiences
    ux = str(rec_row.get("unique_experiences", "")).strip()
    if ux and ux.lower() != "nan" and len(ux) > 10:
        ux_short = ux if len(ux) <= 150 else ux[:150] + "..."
        reasons.append(f"Unique experience: {ux_short}")

    return reasons


# ----------------------------
# Load Data & Models
# ----------------------------
ARTIFACT_DIR = get_artifact_dir("./smarttour_artifacts")

try:
    with st.spinner("Loading destination data..."):
        df, enc, cfg = load_artifacts(ARTIFACT_DIR)
        df = create_companion_and_profile_columns(df)
        df = add_intent_columns(df)
        ml_models = load_ml_models(ARTIFACT_DIR)
    
    st.success(f"Loaded {len(df)} destinations")
    
except Exception as e:
    logger.exception("Artifact loading failed: %s", e)
    st.error("Failed to load required data artifacts.")
    st.info("Please ensure the 'smarttour_artifacts' folder exists with required files.")
    st.stop()


# ----------------------------
# Build UI Vocabularies
# ----------------------------
all_trip_types = [INTENT_DEFINITIONS[k]["label"] for k in INTENT_DEFINITIONS]
all_seasons = cfg.get("valid_seasons", []) or enc.get("all_seasons", [])
all_seasons = sorted({normalize_text(s) for s in all_seasons if str(s).strip()})
if not all_seasons:
    all_seasons = ["any"]

# Extract traveler profiles
TRAVEL_COMPANIONS = {"solo", "couple", "family", "friends", "any"}
all_profiles = sorted({
    p for lst in df["profiles_norm"] 
    for p in lst 
    if p and p not in TRAVEL_COMPANIONS
})


# ----------------------------
# Sidebar: User Preferences
# ----------------------------
required_token = str(os.getenv("SMARTTOUR_ACCESS_TOKEN", "")).strip()
if required_token:
    provided_token = st.sidebar.text_input("Access Token", type="password", key="smarttour_access_token")
    if not provided_token or provided_token != required_token:
        st.error("Unauthorized. Provide a valid access token.")
        st.stop()

ui = build_sidebar(
    all_trip_types=all_trip_types,
    all_seasons=all_seasons,
    all_profiles=all_profiles,
    advanced_features_available=ADVANCED_FEATURES_AVAILABLE,
    cfg=cfg,
)

render_header_metrics(df, len(all_trip_types), ADVANCED_FEATURES_AVAILABLE)
current_signature = build_recommendation_signature(ui)

if st.button("Get Recommendations", type="primary", use_container_width=True):
    if not allow_recommendation_request():
        st.warning("Rate limit reached. Please wait a minute and retry.")
        log_event("rate_limit_block", session_id=st.session_state["smarttour_session_id"])
        st.stop()

    season = normalize_text(ui["preferred_season"])
    selected_intent_keys = [INTENT_LABEL_TO_KEY[t] for t in ui["trip_types"] if t in INTENT_LABEL_TO_KEY]

    with st.spinner("Analyzing destinations..."):
        filtered_df = filter_destinations(
            df,
            ui["budget_level"],
            ui["duration"],
            ui["strict_duration"],
            season,
            selected_intents=selected_intent_keys,
            strict_intent_match=ui["strict_intent_match"],
        )

        if len(filtered_df) == 0:
            st.warning("No destinations match your criteria. Try relaxing one or two filters.")
            st.stop()

        ranked = rank_destinations(
            filtered_df,
            budget_level=ui["budget_level"],
            trip_types=selected_intent_keys,
            season=season,
            companions=normalize_text(ui["companions"]),
            duration=int(ui["duration"]),
            selected_profiles=[normalize_text(x) for x in ui["selected_profiles"]],
            weights=ui["weights"],
            ml_models=ml_models,
            user_id=ui["user_id"] if ui["user_id"] else None,
            user_location=ui["user_location"],
            use_weather=ui["use_weather"],
            top_n=int(ui["top_n"]),
        )

    st.session_state["smarttour_ranked"] = ranked
    st.session_state["smarttour_filtered_count"] = int(len(filtered_df))
    st.session_state["smarttour_request_signature"] = current_signature
    log_event(
        "recommendations_generated",
        session_id=st.session_state["smarttour_session_id"],
        result_count=int(len(ranked)),
        filtered_count=int(len(filtered_df)),
        top_n=int(ui["top_n"]),
    )

has_ranked = "smarttour_ranked" in st.session_state
is_current = st.session_state.get("smarttour_request_signature") == current_signature

if has_ranked and is_current:
    season = normalize_text(ui["preferred_season"])
    selected_intent_keys = [INTENT_LABEL_TO_KEY[t] for t in ui["trip_types"] if t in INTENT_LABEL_TO_KEY]
    render_results(
        ranked=st.session_state["smarttour_ranked"],
        filtered_count=int(st.session_state.get("smarttour_filtered_count", len(st.session_state["smarttour_ranked"]))),
        show_map=ui["show_map"],
        use_weather=ui["use_weather"],
        user_location=ui["user_location"],
        user_id=ui["user_id"],
        weights=ui["weights"],
        show_debug=ui["show_debug"],
        budget_level=ui["budget_level"],
        season=season,
        companions=normalize_text(ui["companions"]),
        duration=int(ui["duration"]),
        selected_intent_keys=selected_intent_keys,
        selected_profiles=[normalize_text(x) for x in ui["selected_profiles"]],
        ui_mode=ui["ui_mode"],
        advanced_features_available=ADVANCED_FEATURES_AVAILABLE,
        map_visualizer_cls=MapVisualizer,
        distance_calculator_cls=DistanceCalculator,
        explain_destination_fn=explain_destination,
        get_budget_range_fn=get_budget_range,
    )
elif has_ranked and not is_current:
    st.info("Preferences changed. Click 'Get Recommendations' to refresh results for the new inputs.")
    render_initial_state(df)
else:
    render_initial_state(df)

# Footer
render_footer(len(df), ADVANCED_FEATURES_AVAILABLE)
