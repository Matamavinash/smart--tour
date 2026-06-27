"""Curated user-facing trip intents."""

INTENT_DEFINITIONS = {
    "religious_pilgrimage": {
        "label": "Religious and Pilgrimage",
        "keywords": ["religious", "pilgrimage", "temple", "spiritual", "ghat", "darshan", "jyotirlinga", "char_dham"],
    },
    "ashram_yoga_wellness": {
        "label": "Ashram, Yoga and Wellness",
        "keywords": ["ashram", "yoga", "wellness", "meditation", "retreat"],
    },
    "heritage_culture": {
        "label": "Heritage and Culture",
        "keywords": ["heritage", "history", "culture", "unesco", "handicraft", "festival"],
    },
    "nature_hills": {
        "label": "Nature and Hills",
        "keywords": ["nature", "mountain", "hill", "valley", "waterfall", "tea", "plantation", "viewpoint"],
    },
    "beach_island": {
        "label": "Beach and Island",
        "keywords": ["beach", "coastal", "island", "snorkelling", "diving", "water_sports", "sunset", "backwaters"],
    },
    "wildlife_safari": {
        "label": "Wildlife and Safari",
        "keywords": ["wildlife", "safari", "tiger", "birding", "birdwatching", "wetland"],
    },
    "adventure_trekking": {
        "label": "Adventure and Trekking",
        "keywords": ["adventure", "trekking", "trek", "camping", "skiing", "high_altitude", "road_trip"],
    },
    "city_food_shopping": {
        "label": "City, Food and Shopping",
        "keywords": ["city", "food", "nightlife", "shopping", "cafe"],
    },
    "offbeat_slow_travel": {
        "label": "Offbeat and Slow Travel",
        "keywords": ["offbeat", "slow_travel", "workation", "rural", "weekend_getaway"],
    },
}

INTENT_LABEL_TO_KEY = {v["label"]: k for k, v in INTENT_DEFINITIONS.items()}

