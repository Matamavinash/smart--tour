import pandas as pd

from smarttour.relevance import add_intent_columns, dest_has_intent


def test_dest_has_intent_religious_match():
    tags = {"spiritual", "temple_visits", "heritage"}
    assert dest_has_intent(tags, "religious_pilgrimage") == 1
    assert dest_has_intent(tags, "beach_island") == 0


def test_add_intent_columns_creates_binary_flags():
    df = pd.DataFrame(
        [
            {"trip_types_norm": ["spiritual", "pilgrimage"], "type_beach": 0},
            {"trip_types_norm": ["beach", "relaxation"], "type_beach": 1},
        ]
    )
    out = add_intent_columns(df)
    assert "intent_religious_pilgrimage" in out.columns
    assert "intent_beach_island" in out.columns
    assert out.loc[0, "intent_religious_pilgrimage"] == 1
    assert out.loc[0, "intent_beach_island"] == 0
    assert out.loc[1, "intent_beach_island"] == 1

