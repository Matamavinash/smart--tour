from smarttour.intents import INTENT_DEFINITIONS, INTENT_LABEL_TO_KEY


def test_intent_labels_are_unique():
    labels = [v["label"] for v in INTENT_DEFINITIONS.values()]
    assert len(labels) == len(set(labels))


def test_label_to_key_reverse_mapping():
    for key, meta in INTENT_DEFINITIONS.items():
        assert INTENT_LABEL_TO_KEY[meta["label"]] == key

