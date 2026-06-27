"""Results rendering helpers."""

from datetime import datetime
from importlib.util import find_spec
from typing import Callable, Dict, List

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st


def _supports_background_gradient() -> bool:
    """Return True when pandas Styler background_gradient can run."""
    return find_spec("matplotlib") is not None


def _to_float_or_nan(value):
    try:
        if pd.isna(value):
            return float("nan")
        return float(value)
    except Exception:
        return float("nan")


def _extract_map_data(ranked: pd.DataFrame) -> pd.DataFrame:
    """Build map dataframe from any supported coordinate columns."""
    records = []
    for _, row in ranked.iterrows():
        lat = _to_float_or_nan(row.get("latitude", float("nan")))
        lon = _to_float_or_nan(row.get("longitude", float("nan")))
        if pd.isna(lat) or pd.isna(lon):
            lat = _to_float_or_nan(row.get("coordinates.latitude", float("nan")))
            lon = _to_float_or_nan(row.get("coordinates.longitude", float("nan")))
        if pd.isna(lat) or pd.isna(lon):
            lat = _to_float_or_nan(row.get("lat", float("nan")))
            lon = _to_float_or_nan(row.get("lng", row.get("lon", float("nan"))))
        records.append(
            {
                "destination_name": row.get("destination_name", ""),
                "state": row.get("state", ""),
                "final_score": _to_float_or_nan(row.get("final_score", 0)),
                "latitude": lat,
                "longitude": lon,
            }
        )
    out = pd.DataFrame(records)
    if len(out) == 0:
        return out
    return out.dropna(subset=["latitude", "longitude"])


def _render_plotly_geo_map(map_data: pd.DataFrame, using_india_scope: bool) -> bool:
    """Render marker map without tile dependency using plotly geo projection."""
    if find_spec("plotly") is None:
        return False
    try:
        import plotly.express as px

        fig = px.scatter_geo(
            map_data,
            lat="latitude",
            lon="longitude",
            hover_name="destination_name",
            hover_data={"state": True, "final_score": ":.3f"},
            color="final_score",
            color_continuous_scale="RdYlGn",
        )
        if using_india_scope:
            fig.update_geos(
                scope="asia",
                center={"lat": 22.6, "lon": 79.8},
                projection_scale=4.0,
                showcountries=True,
                showcoastlines=True,
            )
        else:
            fig.update_geos(scope="world", showcountries=True, showcoastlines=True)
        fig.update_layout(height=560, margin={"l": 0, "r": 0, "t": 0, "b": 0})
        st.plotly_chart(fig, use_container_width=True)
        return True
    except Exception:
        return False


def _render_leaflet_osm_map(map_data: pd.DataFrame, focus: pd.DataFrame, using_india_scope: bool) -> bool:
    """Render Leaflet map via folium using OpenStreetMap tiles."""
    if find_spec("folium") is None or find_spec("streamlit_folium") is None:
        return False
    try:
        import folium
        from streamlit_folium import st_folium

        if len(focus) == 1:
            center_lat = float(focus.iloc[0]["latitude"])
            center_lon = float(focus.iloc[0]["longitude"])
            zoom_start = 6
        elif using_india_scope:
            center_lat, center_lon, zoom_start = 22.6, 79.8, 4
        else:
            center_lat, center_lon, zoom_start = 20.0, 0.0, 2

        fmap = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=zoom_start,
            tiles="OpenStreetMap",
            control_scale=True,
        )

        for _, row in map_data.iterrows():
            score = float(row.get("final_score", 0))
            popup = (
                f"<b>{row.get('destination_name', 'Unknown')}</b><br/>"
                f"{row.get('state', '')}<br/>"
                f"Score: {score:.3f}"
            )
            folium.CircleMarker(
                location=[float(row["latitude"]), float(row["longitude"])],
                radius=6,
                color="#1d4ed8",
                fill=True,
                fill_color="#ef4444",
                fill_opacity=0.85,
                weight=2,
                popup=popup,
            ).add_to(fmap)

        if len(focus) == 1:
            f = focus.iloc[0]
            focus_lat = float(f["latitude"])
            focus_lon = float(f["longitude"])
            focus_name = str(f.get("destination_name", "Selected Destination"))
            focus_state = str(f.get("state", ""))
            focus_score = float(f.get("final_score", 0))

            # Highlight selected destination outside the cluster so it is always visible.
            folium.CircleMarker(
                location=[focus_lat, focus_lon],
                radius=11,
                color="#0f172a",
                fill=True,
                fill_color="#2563eb",
                fill_opacity=0.95,
                weight=3,
                popup=(
                    f"<b>Focused: {focus_name}</b><br/>"
                    f"{focus_state}<br/>"
                    f"Score: {focus_score:.3f}"
                ),
                tooltip=folium.Tooltip(f"Focused: {focus_name}", sticky=True),
            ).add_to(fmap)

            # Add a persistent label near the focused point.
            folium.Marker(
                location=[focus_lat, focus_lon],
                icon=folium.DivIcon(
                    html=(
                        '<div style="display:inline-block;font-size:14px;font-weight:700;'
                        'line-height:1.25;white-space:nowrap;'
                        'color:#0f172a;background:rgba(255,255,255,0.96);padding:6px 10px;'
                        'border:2px solid #2563eb;border-radius:8px;'
                        'box-shadow:0 2px 8px rgba(15,23,42,0.25);">'
                        f"{focus_name}</div>"
                    )
                ),
            ).add_to(fmap)

        st_folium(fmap, use_container_width=True, height=560, key="smarttour_leaflet_osm_map")
        return True
    except Exception:
        return False


def render_header_metrics(df: pd.DataFrame, intent_count: int, advanced_features_available: bool) -> None:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Destinations", len(df))
    with col2:
        st.metric("Trip Intents", intent_count)
    with col3:
        features_count = 5 + (3 if advanced_features_available else 0)
        st.metric("Available Features", f"{features_count}/8")
    with col4:
        coord_count = int(df["latitude"].notna().sum()) if "latitude" in df.columns else 0
        st.metric("With Coordinates", coord_count)
    st.markdown("---")
    st.caption(
        "Weather influences ranking when enabled. Map shows recommended destinations "
        "with valid coordinates."
    )


def render_results(
    *,
    ranked: pd.DataFrame,
    filtered_count: int,
    show_map: bool,
    use_weather: bool,
    user_location,
    user_id: str,
    weights: Dict[str, float],
    show_debug: bool,
    budget_level: str,
    season: str,
    companions: str,
    duration: int,
    selected_intent_keys: List[str],
    selected_profiles: List[str],
    ui_mode: str,
    advanced_features_available: bool,
    map_visualizer_cls,
    distance_calculator_cls,
    explain_destination_fn: Callable,
    get_budget_range_fn: Callable,
) -> None:
    st.success(f"Found {len(ranked)} recommendations from {filtered_count} matching destinations.")
    active_features = [
        f"Map: {'On' if show_map else 'Off'}",
        f"Weather: {'On' if use_weather and weights.get('weather', 0) > 0 else 'Off'}",
        f"Distance: {'On' if user_location and weights.get('distance', 0) > 0 else 'Off'}",
        f"Collaborative Filtering: {'On' if user_id and weights.get('cf_score', 0) > 0 else 'Off'}",
    ]
    st.caption("Active features: " + " | ".join(active_features))

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Avg Match Score", f"{ranked['final_score'].mean():.3f}")
    with col2:
        st.metric("Top Score", f"{ranked.iloc[0]['final_score']:.3f}")
    with col3:
        st.metric("Regions", ranked["region"].nunique())
    with col4:
        st.metric("States", ranked["state"].nunique())

    st.markdown("---")
    tab_map, tab_overview, tab_details, tab_tools = st.tabs(["Map", "Overview", "Details", "Tools"])

    with tab_overview:
        st.subheader("Top Picks")
        top_cards = ranked.head(3)
        card_cols = st.columns(len(top_cards)) if len(top_cards) > 0 else []
        for idx, (_, rec) in enumerate(top_cards.iterrows()):
            with card_cols[idx]:
                st.markdown(
                    f"""
                    <div class="pick-card">
                        <div class="pick-rank">Rank #{int(rec['rank'])}</div>
                        <div class="pick-title">{rec['destination_name']}</div>
                        <div class="pick-meta">{rec['state']} | {rec['region']}</div>
                        <div class="pick-score">Match {rec['final_score']:.3f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        st.subheader("All Results")

        table_df = ranked.copy()
        rename_map = {
            "rank": "Rank",
            "destination_name": "Destination",
            "state": "State",
            "region": "Region",
            "final_score": "Match Score",
            "weather_score": "Weather Score",
            "trip_similarity": "Trip Similarity",
            "season_score": "Season Score",
            "duration_score": "Duration Score",
            "companions_score": "Companions Score",
        }
        display_cols = ["rank", "destination_name", "state", "region", "final_score"]
        if use_weather and "weather_score" in table_df.columns:
            display_cols.append("weather_score")
        if show_debug:
            display_cols.extend(["trip_similarity", "season_score", "duration_score", "companions_score"])
        table_df = table_df[display_cols].rename(columns=rename_map)

        style_subset = ["Match Score"]
        if "Weather Score" in table_df.columns:
            style_subset.append("Weather Score")
        table_formatters = {}
        for col in ["Match Score", "Weather Score", "Trip Similarity", "Season Score", "Duration Score", "Companions Score"]:
            if col in table_df.columns:
                table_formatters[col] = "{:.3f}"
        if _supports_background_gradient():
            styled_table = table_df.style.background_gradient(subset=style_subset, cmap="RdYlGn").format(table_formatters)
            st.dataframe(styled_table, use_container_width=True, height=430)
        else:
            st.dataframe(table_df.style.format(table_formatters), use_container_width=True, height=430)

    with tab_map:
        st.subheader("Map View")
        base_map_data = _extract_map_data(ranked)
        base_map_data["latitude"] = pd.to_numeric(base_map_data["latitude"], errors="coerce")
        base_map_data["longitude"] = pd.to_numeric(base_map_data["longitude"], errors="coerce")
        base_map_data = base_map_data[
            base_map_data["latitude"].between(-90, 90) & base_map_data["longitude"].between(-180, 180)
        ].dropna(subset=["latitude", "longitude"])
        india_map_data = base_map_data[
            base_map_data["latitude"].between(6.0, 38.5) &
            base_map_data["longitude"].between(68.0, 98.5)
        ].copy()
        using_india_scope = len(india_map_data) > 0
        map_data = india_map_data if using_india_scope else base_map_data

        map_diag = {
            "ranked_rows": int(len(ranked)),
            "with_lat_lon": int(len(base_map_data)),
            "valid_numeric_coords": int(len(base_map_data)),
            "india_coords": int(len(india_map_data)),
            "map_points_used": int(len(map_data)),
            "scope": "India" if using_india_scope else "Global fallback",
            "ranked_columns": [str(c) for c in ranked.columns],
        }

        if not show_map:
            st.info("Map is disabled from sidebar. Enable 'Show map in results' to view it.")
        elif len(map_data) > 0:
            if using_india_scope:
                st.caption(f"Showing {len(map_data)} destinations in India")
            else:
                st.caption(f"Showing {len(map_data)} destinations (outside India bounds, using global fallback)")
            map_data["focus_label"] = map_data["destination_name"].astype(str) + " - " + map_data["state"].astype(str)
            map_col, list_col = st.columns([2.4, 1.0])
            with list_col:
                st.markdown("**Focus Destination**")
                options = ["Auto (India view)"] + map_data["focus_label"].tolist()
                selected_name = st.selectbox(
                    "Choose destination",
                    options,
                    index=0,
                    label_visibility="collapsed",
                    key="smarttour_map_focus_destination",
                )
                st.markdown("**Top on map**")
                st.dataframe(
                    map_data[["destination_name", "state", "final_score"]]
                    .sort_values("final_score", ascending=False)
                    .head(8)
                    .rename(
                        columns={
                            "destination_name": "Destination",
                            "state": "State",
                            "final_score": "Score",
                        }
                    ),
                    use_container_width=True,
                    height=300,
                )

            focus = map_data[map_data["focus_label"] == selected_name].head(1)
            if len(focus) == 1:
                f_lat = float(focus.iloc[0]["latitude"])
                f_lon = float(focus.iloc[0]["longitude"])
                view_state = pdk.ViewState(latitude=f_lat, longitude=f_lon, zoom=6.0, pitch=0)
            else:
                view_state = pdk.ViewState(latitude=22.6, longitude=79.8, zoom=4.3, pitch=0)

            points_layer = pdk.Layer(
                "ScatterplotLayer",
                data=map_data,
                get_position=["longitude", "latitude"],
                get_fill_color=[230, 57, 70, 190],
                get_radius=65000,
                radius_min_pixels=9,
                radius_max_pixels=18,
                stroked=True,
                get_line_color=[255, 255, 255, 220],
                line_width_min_pixels=2,
                pickable=True,
            )
            focus_layer = pdk.Layer(
                "ScatterplotLayer",
                data=focus,
                get_position=["longitude", "latitude"],
                get_fill_color=[37, 99, 235, 220],
                get_radius=90000,
                radius_min_pixels=14,
                radius_max_pixels=26,
                stroked=True,
                get_line_color=[255, 255, 255, 255],
                line_width_min_pixels=3,
                pickable=True,
            )
            labels_layer = pdk.Layer(
                "TextLayer",
                data=map_data.head(10),
                get_position=["longitude", "latitude"],
                get_text="destination_name",
                get_size=12,
                get_color=[30, 30, 30, 220],
                get_alignment_baseline="top",
                get_pixel_offset=[0, 10],
                pickable=False,
            )
            with map_col:
                default_view_state = (
                    pdk.ViewState(latitude=22.6, longitude=79.8, zoom=4.3, pitch=0)
                    if using_india_scope
                    else pdk.ViewState(latitude=20, longitude=0, zoom=1.2, pitch=0)
                )
                render_view_state = view_state if len(focus) == 1 else default_view_state
                map_errors = {}
                map_rendered = False

                try:
                    map_rendered = _render_leaflet_osm_map(map_data, focus, using_india_scope)
                    if map_rendered:
                        st.caption("Showing Leaflet + OpenStreetMap mode.")
                except Exception as map_err:
                    map_errors["leaflet_osm"] = str(map_err)

                try:
                    if not map_rendered:
                        st.pydeck_chart(
                            pdk.Deck(
                                layers=[points_layer, focus_layer, labels_layer],
                                initial_view_state=render_view_state,
                                map_style="light",
                                height=560,
                                tooltip={
                                    "html": "<b>{destination_name}</b><br/>{state}<br/>Score: {final_score}",
                                    "style": {"backgroundColor": "white", "color": "#111"},
                                },
                            ),
                            use_container_width=True,
                        )
                        map_rendered = True
                except Exception as map_err:
                    map_errors["pydeck_full"] = str(map_err)

                if not map_rendered:
                    try:
                        simple_points_layer = pdk.Layer(
                            "ScatterplotLayer",
                            data=map_data,
                            get_position=["longitude", "latitude"],
                            get_fill_color=[230, 57, 70, 190],
                            get_radius=65000,
                            radius_min_pixels=8,
                            radius_max_pixels=16,
                            pickable=True,
                        )
                        st.pydeck_chart(
                            pdk.Deck(
                                layers=[simple_points_layer],
                                initial_view_state=render_view_state,
                                map_style="light",
                                height=560,
                                tooltip={
                                    "html": "<b>{destination_name}</b><br/>{state}<br/>Score: {final_score}",
                                    "style": {"backgroundColor": "white", "color": "#111"},
                                },
                            ),
                            use_container_width=True,
                        )
                        st.caption("Showing compatibility map mode.")
                        map_rendered = True
                    except Exception as map_err:
                        map_errors["pydeck_simple"] = str(map_err)

                if not map_rendered:
                    try:
                        st.map(map_data[["latitude", "longitude"]].rename(columns={"latitude": "lat", "longitude": "lon"}))
                        st.caption("Showing simple map mode.")
                        map_rendered = True
                    except Exception as map_err:
                        map_errors["st_map"] = str(map_err)

                if not map_rendered:
                    try:
                        map_rendered = _render_plotly_geo_map(map_data, using_india_scope)
                        if map_rendered:
                            st.caption("Showing geo map compatibility mode.")
                        else:
                            map_errors["plotly_geo"] = "plotly not installed or rendering unavailable"
                    except Exception as map_err:
                        map_errors["plotly_geo"] = str(map_err)

                if not map_rendered:
                    st.warning(
                        "Interactive map could not be rendered in this environment. "
                        "Showing fallback coordinate plot."
                    )
                    scatter = (
                        alt.Chart(map_data)
                        .mark_circle(size=90, opacity=0.85, color="#E63946")
                        .encode(
                            x=alt.X("longitude:Q", title="Longitude"),
                            y=alt.Y("latitude:Q", title="Latitude"),
                            tooltip=["destination_name:N", "state:N", "final_score:Q"],
                        )
                        .properties(height=560)
                    )
                    st.altair_chart(scatter, use_container_width=True)
                    st.caption("Map fallback reason(s): " + " | ".join([f"{k}: {v}" for k, v in map_errors.items()]))
                    with st.expander("Map Diagnostics", expanded=True):
                        map_diag["map_errors"] = map_errors
                        st.json(map_diag)
                elif map_errors:
                    with st.expander("Map Diagnostics", expanded=False):
                        map_diag["map_errors"] = map_errors
                        st.json(map_diag)
                st.caption("Hover marker for details. Use 'Focus Destination' to recenter and highlight.")
            with st.expander("Coordinate Preview", expanded=False):
                st.dataframe(
                    map_data[["destination_name", "state", "latitude", "longitude"]].head(10),
                    use_container_width=True,
                )
            with st.expander("Map Diagnostics", expanded=True):
                st.json(map_diag)
        else:
            st.warning(
                "No coordinates found in ranked destinations. "
                "Coordinate enrichment is attempted from source dataset; verify source data has coordinates."
            )
            with st.expander("Map Diagnostics", expanded=True):
                st.json(map_diag)

    with tab_details:
        st.subheader("Detailed Recommendations")
        for _, rec in ranked.iterrows():
            with st.expander(
                f"#{int(rec['rank'])} | {rec['destination_name']} ({rec['state']}) | Match: {rec['final_score']:.3f}",
                expanded=(rec["rank"] <= 3),
            ):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.write(f"**Region:** {rec['region']}")
                with col2:
                    st.write(f"**District:** {rec.get('district', 'N/A')}")
                with col3:
                    mn, mx = get_budget_range_fn(rec, budget_level)
                    if pd.notna(mn) and pd.notna(mx):
                        st.write(f"**Budget:** Rs {int(mn):,}-Rs {int(mx):,}/day")

                st.markdown("---")
                st.markdown("**Why this destination fits your preferences:**")
                reasons = explain_destination_fn(
                    rec,
                    season=season,
                    budget_level=budget_level,
                    companions=companions,
                    duration=int(duration),
                    trip_types=selected_intent_keys,
                    selected_profiles=selected_profiles,
                    show_advanced=(ui_mode == "Advanced"),
                )
                for reason in reasons:
                    st.markdown(f"- {reason}")

                if show_debug:
                    st.markdown("---")
                    st.markdown("**Detailed Scoring Breakdown:**")
                    score_data = {
                        "Factor": [
                            "Trip Similarity",
                            "Budget Match",
                            "Season Fit",
                            "Duration Fit",
                            "Companions",
                            "Profile Match",
                            "Popularity & Safety",
                            "Accessibility",
                        ],
                        "Score": [
                            rec["trip_similarity"],
                            rec["budget_score"],
                            rec["season_score"],
                            rec["duration_score"],
                            rec["companions_score"],
                            rec["traveler_profile_score"],
                            rec["popularity_safety"],
                            rec["accessibility"],
                        ],
                        "Weight": [
                            weights["trip_similarity"],
                            weights["budget"],
                            weights["season"],
                            weights["duration"],
                            weights["companions"],
                            weights["traveler_profile"],
                            weights["popularity_safety"],
                            weights["accessibility"],
                        ],
                    }
                    if advanced_features_available:
                        score_data["Factor"].extend(["CF Score", "LTR Score", "Weather", "Distance"])
                        score_data["Score"].extend(
                            [rec.get("cf_score", 0), rec.get("ltr_score", 0), rec.get("weather_score", 0), rec.get("distance_score", 0)]
                        )
                        score_data["Weight"].extend(
                            [weights["cf_score"], weights["ltr_score"], weights["weather"], weights["distance"]]
                        )
                    score_df = pd.DataFrame(score_data)
                    score_df["Contribution"] = score_df["Score"] * score_df["Weight"]
                    score_formatters = {"Score": "{:.3f}", "Weight": "{:.3f}", "Contribution": "{:.3f}"}
                    if _supports_background_gradient():
                        styled_scores = score_df.style.background_gradient(
                            subset=["Score", "Contribution"], cmap="RdYlGn"
                        ).format(score_formatters)
                        st.dataframe(styled_scores, use_container_width=True)
                    else:
                        st.dataframe(score_df.style.format(score_formatters), use_container_width=True)
                    st.write(f"**Final Score:** {rec['final_score']:.3f} (sum of contributions)")

    with tab_tools:
        if len(ranked) >= 3 and advanced_features_available:
            with st.expander("Route Planner", expanded=True):
                route_df = ranked.copy()
                route_df["route_key"] = (
                    route_df["destination_name"].astype(str) + " - " + route_df["state"].astype(str)
                )
                selected_dests = st.multiselect(
                    "Select destinations to create a route (in order):",
                    route_df["route_key"].tolist(),
                    default=route_df["route_key"].head(3).tolist(),
                )
                if len(selected_dests) >= 2:
                    try:
                        st.caption(
                            f"Default route uses top 3 recommendations. Add or remove destinations as needed."
                        )
                        route_data = map_visualizer_cls.create_route_data(selected_dests, route_df)
                        if not route_data.get("waypoints"):
                            st.warning("Selected destinations do not have usable coordinates for route planning.")
                        else:
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Total Distance", f"{route_data['total_distance_km']} km")
                            with col2:
                                st.metric("Estimated Travel Time", route_data["estimated_travel_time"]["estimated_time"])
                            st.markdown("**Route Waypoints:**")
                            for wp in route_data["waypoints"]:
                                dist_info = (
                                    f" - {wp.get('distance_from_prev', 0):.0f} km from previous"
                                    if "distance_from_prev" in wp
                                    else ""
                                )
                                st.write(f"{wp['order']}. **{wp['name']}** ({wp['state']}){dist_info}")

                            if user_location and distance_calculator_cls is not None:
                                st.markdown("**Distance from your location:**")
                                for wp in route_data["waypoints"]:
                                    d = distance_calculator_cls.haversine_distance(
                                        user_location[0], user_location[1], wp["lat"], wp["lng"]
                                    )
                                    st.write(f"- {wp['name']}: {d:.1f} km from your location")
                    except Exception as e:
                        st.error(f"Could not generate route: {e}")

        with st.expander("Export Recommendations", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                csv = ranked.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"smarttour_recommendations_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                )
            with col2:
                json_data = ranked.to_json(orient="records", indent=2)
                st.download_button(
                    label="Download JSON",
                    data=json_data,
                    file_name=f"smarttour_recommendations_{datetime.now().strftime('%Y%m%d')}.json",
                    mime="application/json",
                )
