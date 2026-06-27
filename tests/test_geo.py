import json

import pandas as pd

from smarttour.geo import build_coordinate_lookup, resolve_row_coordinates


def test_resolve_row_coordinates_supports_multiple_column_styles():
    row_a = pd.Series({"coordinates.latitude": 12.1, "coordinates.longitude": 77.1})
    row_b = pd.Series({"latitude": 13.2, "longitude": 78.2})
    row_c = pd.Series({"lat": 14.3, "lng": 79.3})

    assert resolve_row_coordinates(row_a) == (12.1, 77.1)
    assert resolve_row_coordinates(row_b) == (13.2, 78.2)
    assert resolve_row_coordinates(row_c) == (14.3, 79.3)


def test_build_coordinate_lookup(tmp_path):
    payload = [
        {
            "id": 1,
            "destination_name": "Rishikesh",
            "state": "Uttarakhand",
            "coordinates": {"latitude": 30.0869, "longitude": 78.2676},
        }
    ]
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    by_dest_state, by_dest, by_id = build_coordinate_lookup(str(path))
    assert by_id["1"] == (30.0869, 78.2676)
    assert by_dest["rishikesh"] == (30.0869, 78.2676)
    assert by_dest_state["rishikesh|uttarakhand"] == (30.0869, 78.2676)

