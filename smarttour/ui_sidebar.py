"""Sidebar controls and preference collection."""

from typing import Dict, List, Optional, Tuple

import streamlit as st
from smarttour.geo import geocode_place_name


def _weight_default(default_weights: Dict, key: str, fallback: float) -> float:
    if key == "companions":
        return float(default_weights.get("companions", default_weights.get("group", fallback)))
    return float(default_weights.get(key, fallback))


def build_sidebar(
    *,
    all_trip_types: List[str],
    all_seasons: List[str],
    all_profiles: List[str],
    advanced_features_available: bool,
    cfg: Dict,
) -> Dict:
    st.sidebar.markdown("## Travel Planner")
    st.sidebar.caption("Set essentials first, then fine-tune in Advanced mode.")
    ui_mode = st.sidebar.radio("Experience", ["Simple", "Advanced"], index=0, horizontal=True)

    with st.sidebar.expander("Trip Preferences", expanded=True):
        budget_level = st.selectbox(
            "Budget Level",
            ["budget", "mid", "luxury"],
            index=1,
            help="Select your daily budget category",
        )

        trip_types = st.multiselect(
            "Trip Intent",
            all_trip_types,
            default=[],
            help="Choose 1-2 intents for best recommendations",
        )

        preferred_season = st.selectbox(
            "Preferred Season",
            sorted(all_seasons),
            index=0 if all_seasons else 0,
            help="When do you plan to travel?",
        )

        companions = st.selectbox(
            "Traveling With",
            ["any", "solo", "couple", "family", "friends"],
            index=0,
            help="Who will you be traveling with?",
        )

        duration = st.slider(
            "Trip Duration (days)",
            min_value=1,
            max_value=14,
            value=3,
            help="How many days do you plan to spend?",
        )

    with st.sidebar.expander("Features", expanded=True):
        show_map = st.checkbox("Show map in results", value=True)
        use_weather = st.checkbox(
            "Use weather in ranking",
            value=advanced_features_available,
            disabled=not advanced_features_available,
            help="Uses OpenWeather when API key is available, otherwise heuristic weather.",
        )

    selected_profiles: List[str] = []
    strict_duration = False
    strict_intent_match = True
    user_location: Optional[Tuple[float, float]] = None
    user_id = ""
    show_debug = False

    with st.sidebar.expander("Your Location", expanded=True):
        use_location = st.checkbox(
            "Use my location for distance and route planning",
            value=True,
        )
        city_query = st.text_input("City / locality (optional)", value="")
        if st.button("Auto-detect from city", use_container_width=True):
            geo = geocode_place_name(city_query)
            if geo:
                lat, lon, label = geo
                st.session_state["smarttour_lat"] = float(lat)
                st.session_state["smarttour_lon"] = float(lon)
                st.success(f"Detected: {label}")
            else:
                st.warning("Could not detect location from city. Please enter coordinates.")

        if "smarttour_lat" not in st.session_state:
            st.session_state["smarttour_lat"] = 28.6139
        if "smarttour_lon" not in st.session_state:
            st.session_state["smarttour_lon"] = 77.2090
        col1, col2 = st.columns(2)
        with col1:
            user_lat = st.number_input("Latitude", value=float(st.session_state["smarttour_lat"]), format="%.4f")
        with col2:
            user_lon = st.number_input("Longitude", value=float(st.session_state["smarttour_lon"]), format="%.4f")
        st.session_state["smarttour_lat"] = user_lat
        st.session_state["smarttour_lon"] = user_lon
        if use_location:
            user_location = (user_lat, user_lon)

    if ui_mode == "Advanced":
        with st.sidebar.expander("Advanced Options"):
            selected_profiles = st.multiselect(
                "Traveler Profile (optional)",
                all_profiles,
                default=[],
                help="Select specific traveler types that match your style",
            )

            strict_duration = st.checkbox(
                "Strict duration filtering",
                value=False,
                help="Only show destinations that exactly match your duration",
            )
            strict_intent_match = st.checkbox(
                "Strict intent matching",
                value=True,
                help="Avoid destinations that do not match your selected intent",
            )

            user_id = st.text_input(
                "User ID (for personalization)",
                value="",
                help="Optional: Enter your user ID for collaborative filtering",
            )

            show_debug = st.checkbox("Show detailed scoring", value=False)
    else:
        st.sidebar.caption("Simple mode keeps only essential controls. Switch to Advanced for fine-tuning.")

    st.sidebar.markdown("---")
    default_weights = cfg.get("default_weights", {})

    if ui_mode == "Advanced":
        st.sidebar.subheader("Ranking Weights")
        with st.sidebar.expander("Customize Scoring Weights"):
            st.write("**Core Factors:**")
            w_trip = st.slider("Trip Similarity", 0.0, 1.0, _weight_default(default_weights, "trip_similarity", 0.25), 0.05)
            w_budget = st.slider("Budget", 0.0, 1.0, _weight_default(default_weights, "budget", 0.10), 0.05)
            w_season = st.slider("Season", 0.0, 1.0, _weight_default(default_weights, "season", 0.10), 0.05)
            w_duration = st.slider("Duration", 0.0, 1.0, _weight_default(default_weights, "duration", 0.10), 0.05)

            st.write("**Social & Safety:**")
            w_companions = st.slider("Travel Companions", 0.0, 1.0, _weight_default(default_weights, "companions", 0.08), 0.05)
            w_profile = st.slider("Traveler Profile", 0.0, 1.0, _weight_default(default_weights, "traveler_profile", 0.05), 0.05)
            w_pop_safe = st.slider("Popularity & Safety", 0.0, 1.0, _weight_default(default_weights, "popularity_safety", 0.08), 0.05)
            w_access = st.slider("Accessibility", 0.0, 1.0, _weight_default(default_weights, "accessibility", 0.04), 0.05)

            if advanced_features_available:
                st.write("**Advanced ML:**")
                w_cf = st.slider("Collaborative Filtering", 0.0, 1.0, _weight_default(default_weights, "cf_score", 0.10), 0.05)
                w_ltr = st.slider("Learning-to-Rank", 0.0, 1.0, _weight_default(default_weights, "ltr_score", 0.05), 0.05)
                w_weather = st.slider("Weather", 0.0, 1.0, _weight_default(default_weights, "weather", 0.03), 0.05)
                w_distance = st.slider("Distance", 0.0, 1.0, _weight_default(default_weights, "distance", 0.02), 0.05)
            else:
                w_cf = w_ltr = w_weather = w_distance = 0.0

            weights = {
                "trip_similarity": w_trip,
                "budget": w_budget,
                "season": w_season,
                "duration": w_duration,
                "companions": w_companions,
                "traveler_profile": w_profile,
                "popularity_safety": w_pop_safe,
                "accessibility": w_access,
                "cf_score": w_cf,
                "ltr_score": w_ltr,
                "weather": w_weather,
                "distance": w_distance,
            }
    else:
        weights = {
            "trip_similarity": _weight_default(default_weights, "trip_similarity", 0.25),
            "budget": _weight_default(default_weights, "budget", 0.10),
            "season": _weight_default(default_weights, "season", 0.10),
            "duration": _weight_default(default_weights, "duration", 0.10),
            "companions": _weight_default(default_weights, "companions", 0.08),
            "traveler_profile": _weight_default(default_weights, "traveler_profile", 0.05),
            "popularity_safety": _weight_default(default_weights, "popularity_safety", 0.08),
            "accessibility": _weight_default(default_weights, "accessibility", 0.04),
            "cf_score": _weight_default(default_weights, "cf_score", 0.10) if advanced_features_available else 0.0,
            "ltr_score": _weight_default(default_weights, "ltr_score", 0.05) if advanced_features_available else 0.0,
            "weather": _weight_default(default_weights, "weather", 0.03) if advanced_features_available and use_weather else 0.0,
            "distance": _weight_default(default_weights, "distance", 0.02) if user_location else 0.0,
        }

    if not use_weather:
        weights["weather"] = 0.0
    if user_location is None:
        weights["distance"] = 0.0
    if not advanced_features_available:
        weights["cf_score"] = 0.0
        weights["ltr_score"] = 0.0
        weights["weather"] = 0.0
        weights["distance"] = 0.0

    w_sum = sum(weights.values())
    if w_sum > 0:
        weights = {k: v / w_sum for k, v in weights.items()}

    top_n = st.sidebar.selectbox("Number of Results", [5, 10, 15, 20], index=1)

    return {
        "ui_mode": ui_mode,
        "show_map": show_map,
        "use_weather": use_weather,
        "budget_level": budget_level,
        "trip_types": trip_types,
        "preferred_season": preferred_season,
        "companions": companions,
        "duration": duration,
        "selected_profiles": selected_profiles,
        "strict_duration": strict_duration,
        "strict_intent_match": strict_intent_match,
        "user_location": user_location,
        "user_id": user_id,
        "show_debug": show_debug,
        "weights": weights,
        "top_n": top_n,
    }
