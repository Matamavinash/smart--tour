import pandas as pd

from smarttour.filtering import apply_intent_filter


def test_apply_intent_filter_strict_zero_match_returns_empty():
    df = pd.DataFrame(
        [
            {"destination_name": "A", "intent_religious_pilgrimage": 0},
            {"destination_name": "B", "intent_religious_pilgrimage": 0},
        ]
    )
    out = apply_intent_filter(
        df,
        selected_intents=["religious_pilgrimage"],
        strict_intent_match=True,
    )
    assert len(out) == 0


def test_apply_intent_filter_non_strict_returns_original():
    df = pd.DataFrame(
        [
            {"destination_name": "A", "intent_religious_pilgrimage": 0},
            {"destination_name": "B", "intent_religious_pilgrimage": 0},
        ]
    )
    out = apply_intent_filter(
        df,
        selected_intents=["religious_pilgrimage"],
        strict_intent_match=False,
    )
    assert len(out) == len(df)
