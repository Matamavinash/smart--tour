"""Filtering helpers for recommendation pre-selection."""

from typing import List

import pandas as pd


def apply_intent_filter(
    df: pd.DataFrame,
    *,
    selected_intents: List[str],
    strict_intent_match: bool,
) -> pd.DataFrame:
    """Filter by selected intent columns; strict mode returns zero rows on zero matches."""
    if not selected_intents or not strict_intent_match:
        return df

    intent_cols = [f"intent_{i}" for i in selected_intents if f"intent_{i}" in df.columns]
    if not intent_cols:
        return df.iloc[0:0].copy()

    matched = df[intent_cols].sum(axis=1) > 0
    return df[matched]
