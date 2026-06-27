# SmartTour

SmartTour is a Streamlit-based travel recommendation system focused on India tourism.
It combines preference-based ranking with optional advanced signals (collaborative filtering, learning-to-rank, weather, distance), explainable scoring, map visualization, and route planning.

This README is written as a complete onboarding guide for new contributors and operators.

---

## 1) What This Project Does

SmartTour helps a user answer:
- Where should I travel in India based on my trip intent and constraints?
- Which places fit my budget, season, duration, and travel group?
- Which destinations are top recommendations right now?
- How can I plan a practical multi-stop route from top recommendations?

The app:
- Loads preprocessed destination artifacts.
- Builds intent signals from tags.
- Filters destinations by hard constraints.
- Computes hybrid ranking scores.
- Renders results in tabs:
  - `Map`
  - `Overview`
  - `Details`
  - `Tools`

---

## 2) Current Product Scope

### Included
- India-focused destination recommendations.
- Compact trip intent taxonomy (curated for user clarity).
- Optional weather and distance influence.
- Map markers with hover tooltip and focus highlight.
- Route planning from top recommendations.
- Detailed scoring breakdown (Advanced mode).
- CSV/JSON export of recommendations.

### Removed/Disabled (current state)
- Gemini/AI tips UI and API flow were removed for stability.
- `smarttour/llm.py` and `check_existing.py` are no longer part of runtime.
- Legacy/experimental scripts referenced in older notes (artifact generation/cleanup helpers) are not part of this repository snapshot.

---

## 3) Repository Structure

```
smarttour_project/
  app.py
  advanced_components.py
  requirements.txt
  .env.example
  data/
    tourism_dataset_150.json
    tourism_dataset_150.csv
    india_tourism_dataset.json
    dataset_schema.json
    ...
  smarttour/
    __init__.py
    filtering.py
    geo.py
    intents.py
    relevance.py
    runtime_config.py
    security.py
    ui_sidebar.py
    ui_results.py
    ui_styles.py
  smarttour_artifacts/
    destinations_processed.csv
    encoders.json
    config.json
    ...
  tests/
    test_filtering.py
    test_intents.py
    test_geo.py
    test_relevance.py
    test_runtime_config.py
    test_security.py
```

---

## 4) Core Architecture

### 4.1 App Entry
- File: `app.py`
- Responsibilities:
  - Load env vars.
  - Import optional advanced modules.
  - Configure page and title.
  - Load artifacts/models.
  - Collect UI inputs.
  - Trigger ranking.
  - Persist ranking in session state.
  - Render final UI tabs and tools.

### 4.2 Domain Modules
- `smarttour/intents.py`
  - User-facing intent taxonomy and label-to-key mapping.
- `smarttour/relevance.py`
  - Converts destination tags into binary intent columns.
- `smarttour/geo.py`
  - Coordinate lookup support and place geocoding.
  - Includes retry/backoff for transient network failures.
- `smarttour/filtering.py`
  - Centralized strict-intent filtering behavior.
- `smarttour/runtime_config.py`
  - Runtime configuration helpers (artifact directory override).
- `smarttour/security.py`
  - Security helpers:
    - env flag parsing
    - SHA-256 artifact verification

### 4.3 UI Modules
- `smarttour/ui_sidebar.py`
  - Preference collection, simple/advanced mode.
- `smarttour/ui_results.py`
  - Results tabs, map rendering, route planner, exports.
- `smarttour/ui_styles.py`
  - App-wide styles and static sections.

### 4.4 Advanced Components
- File: `advanced_components.py`
- Contains optional classes:
  - `CollaborativeFilteringRecommender`
  - `LearningToRankModel`
  - `WeatherService`
  - `DistanceCalculator`
  - `MapVisualizer`

If this module import fails, app now degrades gracefully to base mode.

---

## 5) Recommendation Pipeline

1. User sets preferences in sidebar.
2. App converts user-selected intent labels into internal intent keys.
3. App applies hard filters:
   - budget availability
   - duration constraints (strict or relaxed)
   - strict intent matching (optional; returns zero rows if no strict matches exist)
4. For each destination, app computes feature scores:
   - trip similarity
   - budget
   - season fit
   - duration fit
   - companions
   - traveler profile
   - popularity/safety
   - accessibility
   - optional: CF, LTR, weather, distance
5. Weighted sum creates `final_score`.
6. Intent mismatch penalty is applied when needed.
7. Duplicates are removed by `(destination_name, state)`.
8. Top N are displayed and exported.

---

## 6) Map and Route Behavior

### Map
- India-only coordinates are displayed in map tab.
- Markers:
  - red = regular recommendations
  - blue = focused destination
- Hover tooltip shows destination, state, and score.
- Focus selector (`Destination - State`) recenters map and highlights selected point.

### Route Planning
- Route planner defaults to top 3 recommendations.
- Uses unique route key: `Destination - State` to avoid name collisions.
- Calculates total route distance and estimated travel time.
- Shows distances from user location when enabled.

---

## 7) Session State and UX Correctness

SmartTour avoids stale UI-results mismatch by binding results to an input signature:
- Generated recommendations are stored in session state with a signature.
- If inputs change, old results are not shown as current recommendations.
- User is prompted to click `Get Recommendations` again.

This prevents misleading explanations/map/routes caused by old rankings with new filters.

---

## 8) Security Hardening (Implemented)

### 8.1 Signed artifact enforcement

By default, app requires SHA-256 sidecar files.

Required data signatures:
- `smarttour_artifacts/destinations_processed.csv.sha256`
- `smarttour_artifacts/encoders.json.sha256`
- `smarttour_artifacts/config.json.sha256`

Optional model signatures (required if model file exists and unsigned-mode is off):
- `smarttour_artifacts/cf_model.pkl.sha256`
- `smarttour_artifacts/ltr_model.pkl.sha256`

### 8.2 Dev-only bypass flags

Use only for local trusted development:
- `SMARTTOUR_ALLOW_UNSIGNED_DATA_ARTIFACTS=true`
- `SMARTTOUR_ALLOW_UNSIGNED_MODELS=true`

Keep both unset/false in production.

### 8.3 Reduced sensitive UI error leakage

User-facing errors are generic; detailed failures are logged server-side.

### 8.4 Optional access token gate

If `SMARTTOUR_ACCESS_TOKEN` is set, user must provide token to use app.

### 8.5 Rate limiting

Per-session recommendation requests are limited by:
- `SMARTTOUR_RATE_LIMIT_PER_MINUTE` (default: `20`)

### 8.6 Structured logging

App emits JSON logs for key events:
- recommendation generation
- rate limit blocks

---

## 9) Environment Variables

See `.env.example` for canonical definitions.
Note: `.env.example` currently contains `GEMINI_API_KEY` as a legacy variable, but it is not used by the current runtime app.

Common variables:
- `OPENWEATHERMAP_API_KEY`
- `SMARTTOUR_ARTIFACTS_DIR`
- `SMARTTOUR_PROCESSED_CSV`
- `SMARTTOUR_SOURCE_DATASET`
- `SMARTTOUR_ALLOW_UNSIGNED_MODELS`
- `SMARTTOUR_ALLOW_UNSIGNED_DATA_ARTIFACTS`
- `SMARTTOUR_ACCESS_TOKEN`
- `SMARTTOUR_RATE_LIMIT_PER_MINUTE`

---

## 10) Setup and Run (Windows / PowerShell)

### 10.1 Create environment
```powershell
conda create -n smarttour python=3.10 -y
conda activate smarttour
```

### 10.2 Install dependencies
```powershell
pip install -r requirements.txt
```

Current direct dependencies in `requirements.txt` include:
- `streamlit`, `pandas`, `numpy`, `scikit-learn`, `requests`, `python-dotenv`
- `altair`, `pydeck`, `plotly`, `folium`, `streamlit-folium`
- `pytest` (for test runs)

### 10.3 Create `.env`
```powershell
Copy-Item .env.example .env
```

Fill values as needed.

If your artifacts are not in the default location, set:
```env
SMARTTOUR_ARTIFACTS_DIR=./smarttour_artifacts
```

Optional runtime overrides (if needed):
```env
SMARTTOUR_PROCESSED_CSV=destinations_processed.csv
SMARTTOUR_SOURCE_DATASET=data/tourism_dataset_150.json
```

### 10.4 Start app
```powershell
streamlit run app.py
```

---

## 11) Testing

Run all tests:
```powershell
python -m pytest -q
```

Current test coverage areas:
- intent mapping and reverse mapping
- coordinate resolution and lookup
- intent feature creation
- security signature validation cases
- strict intent filtering behavior
- runtime artifact-dir config override

Note: this README intentionally does not hardcode a pass-count, because it drifts as tests evolve.

---

## 12) Troubleshooting

### App says artifact load failed
- Verify `smarttour_artifacts` exists.
- Ensure required files exist:
  - `destinations_processed.csv`
  - `encoders.json`
  - `config.json`
- Ensure matching `.sha256` files exist (or set unsigned dev flag temporarily).

### Weather seems generic
- If OpenWeather key is missing/invalid, app uses fallback weather heuristic.

### Route planner misses waypoints
- Ensure selected destinations have valid coordinates.
- Coordinate enrichment uses source dataset where possible.

### Map doesn't show expected focus
- Choose destination from `Focus Destination` selector.
- Confirm selected place has India-bounded coordinates.

### Artifacts path not found
- Set `SMARTTOUR_ARTIFACTS_DIR` in `.env` when using a non-default artifact folder.
- Ensure that folder contains:
  - `destinations_processed.csv`
  - `encoders.json`
  - `config.json`

---

## 12.1) Artifact Management Notes

This repository snapshot includes pre-generated artifacts and signatures under:
- `smarttour_artifacts/`
- `smarttour_artifacts_fixed/`

If you manually modify a signed artifact (for example `destinations_processed.csv`, `encoders.json`, or `config.json`), regenerate its corresponding `.sha256` file before running with signature enforcement enabled.

---

## 13) Operational Guidance (Production)

- Keep unsigned-artifact bypass flags disabled.
- Set `SMARTTOUR_ARTIFACTS_DIR` explicitly in deployment environments.
- Optional: set `SMARTTOUR_PROCESSED_CSV` to choose a processed CSV inside artifacts
  (default in app is `destinations_processed.150.places.csv`, fallback `destinations_processed.csv`).
- Set `SMARTTOUR_ACCESS_TOKEN`.
- Keep a strict request limit.
- Rotate API keys regularly.
- Restrict filesystem access to artifact directories.
- Monitor logs for repeated model/weather/geocode failures.

---

## 14) Data and Model Notes

- Core ranking data is loaded from:
  - `smarttour_artifacts/destinations_processed.150.places.csv` (default in app)
  - fallback: `smarttour_artifacts/destinations_processed.csv`
- `encoders.json` and `config.json` provide metadata/config defaults.
- Optional ML model artifacts:
  - `cf_model.pkl`
  - `ltr_model.pkl`
- Coordinate enrichment can pull from:
  - `data/tourism_dataset_150.json` (default)
  - `data/india_tourism_dataset.json` (fallback)

---

## 15) Design Decisions and Tradeoffs

- Streamlit chosen for rapid interactive iteration.
- Hybrid scoring keeps explainability while allowing advanced signals.
- Intent taxonomy was reduced to avoid user confusion from too many trip types.
- Route key uses `Destination - State` to avoid ambiguous names.
- Security posture favors default-deny for unsigned artifacts.

---

## 16) Known Limitations

- No full user authentication system (token gate only).
- Rate limiting is per Streamlit session, not global/distributed.
- Some advanced model behavior depends on artifact availability.
- Retry/backoff is lightweight and not a full circuit-breaker framework.

---

## 17) Suggested Next Enhancements

- Add distributed/global rate limiting for multi-instance deployments.
- Add role-based auth instead of a shared token.
- Add lockfile + automated dependency vulnerability scanning in CI.
- Add integration tests for session-state UX flows.
- Add structured request IDs through all logs and API calls.

---

## 18) Quick Start for New Contributors

1. Read this README fully.
2. Create env and install requirements.
3. Copy `.env.example` to `.env` and set needed values.
4. Run tests.
5. Start Streamlit app.
6. Validate:
   - recommendation generation
   - map focus/highlight
   - route planning
   - export buttons

If all pass, you are ready to contribute.
