"""Intent relevance utilities."""

import pandas as pd

from smarttour.intents import INTENT_DEFINITIONS


def normalize_text(x: str) -> str:
    return str(x).strip().lower().replace(" ", "_")


def dest_has_intent(tags: set, intent_key: str) -> int:
    keywords = INTENT_DEFINITIONS[intent_key]["keywords"]
    for kw in keywords:
        kw_norm = normalize_text(kw)
        for tag in tags:
            if kw_norm in tag or tag in kw_norm:
                return 1
    return 0


def add_intent_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Create compact intent columns to simplify user choices and scoring."""
    type_cols = [c for c in df.columns if c.startswith("type_")]

    for idx, row in df.iterrows():
        tags = set()
        trip_norm = row.get("trip_types_norm", [])
        if isinstance(trip_norm, list):
            tags.update({normalize_text(t) for t in trip_norm})

        for col in type_cols:
            try:
                if float(row.get(col, 0)) > 0:
                    tags.add(normalize_text(col.replace("type_", "")))
            except Exception:
                pass

        for intent_key in INTENT_DEFINITIONS:
            df.at[idx, f"intent_{intent_key}"] = dest_has_intent(tags, intent_key)

    for intent_key in INTENT_DEFINITIONS:
        df[f"intent_{intent_key}"] = (
            pd.to_numeric(df[f"intent_{intent_key}"], errors="coerce").fillna(0).astype(int)
        )

    return df

