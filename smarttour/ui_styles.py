"""Styling and static UI sections."""

import streamlit as st


def setup_page() -> None:
    st.set_page_config(
        page_title="SmartTour | Travel Recommendations",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        :root {
            --accent: #0f766e;
            --accent-dark: #115e59;
            --bg-soft: #f4f7f7;
            --text-muted: #4b5563;
        }
        .main-header {
            font-size: 2.1rem;
            font-weight: 700;
            color: var(--accent-dark);
            margin-bottom: 0.2rem;
        }
        .sub-header {
            color: var(--text-muted);
            margin-bottom: 1rem;
        }
        .pick-card {
            background: linear-gradient(180deg, #f8fbfb 0%, #eef6f5 100%);
            border: 1px solid #d5e7e5;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            min-height: 130px;
        }
        .pick-rank {
            color: var(--accent-dark);
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .pick-title {
            margin-top: 0.2rem;
            margin-bottom: 0.2rem;
            font-size: 1.05rem;
            font-weight: 700;
            color: #111827;
        }
        .pick-meta {
            color: #334155;
            font-size: 0.88rem;
        }
        .pick-score {
            margin-top: 0.45rem;
            display: inline-block;
            background: #dff3f0;
            color: #0f766e;
            border-radius: 999px;
            padding: 0.18rem 0.55rem;
            font-size: 0.8rem;
            font-weight: 700;
        }
        [data-testid="stSidebar"] .stSelectbox,
        [data-testid="stSidebar"] .stMultiSelect,
        [data-testid="stSidebar"] .stNumberInput,
        [data-testid="stSidebar"] .stTextInput {
            margin-bottom: 0.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_title() -> None:
    st.markdown('<p class="main-header">SmartTour</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Find destinations using your budget, trip style, season, and optional weather/distance intelligence.</p>',
        unsafe_allow_html=True,
    )


def render_initial_state(df) -> None:
    st.info(
        """
    **Welcome to SmartTour**

    Set your travel preferences in the sidebar, then click **Get Recommendations**.

    **Features:**
    - Preference-based matching using trip types, budget, season, and duration
    - Optional ML enhancements (CF, LTR, weather, distance)
    - Map visualization for destinations with coordinates
    - Transparent scoring and explanations
    - Advanced mode for full weighting controls
    - Multi-destination route planning
    """
    )
    st.subheader("Popular Destinations in Dataset")
    sample = df.nlargest(10, "popularity_score")[
        ["destination_name", "state", "region", "popularity_score", "trip_types"]
    ]
    st.dataframe(sample, use_container_width=True)


def render_footer(df_len: int, advanced_features_available: bool) -> None:
    st.markdown("---")
    st.caption(
        f"""
    SmartTour Recommendation System v2.0 |
    {df_len} destinations |
    {'Advanced ML enabled' if advanced_features_available else 'Basic mode'} |
    Built with Streamlit
"""
    )
