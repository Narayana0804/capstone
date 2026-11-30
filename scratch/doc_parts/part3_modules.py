# -*- coding: utf-8 -*-
"""Part 3: Section 8 Module-by-Module Analysis of Complete Technical Documentation."""

def get_part3():
    return '''# SECTION 8: MODULE-BY-MODULE ANALYSIS

### 8.1 Scope and Analytical Structure
This section presents an exhaustive, file-by-file technical audit of all source modules within the platform. For every module, we detail:
- **File Path & LOC:** Canonical workspace path and total physical lines of code.
- **Architectural Responsibility:** Role within the tiered software architecture.
- **Key Imports & Dependencies:** External and internal package linkages.
- **Internal Mechanisms & Logic:** Algorithms, mathematical equations, data transformations, and state mutations.
- **Interactions:** Caller and callee modules across the system.

---

### 8.2 Root Scripts & System Entry Points

#### 1. `run_pipeline.py` (30 lines)
- **File Path:** `run_pipeline.py`
- **Architectural Responsibility:** Master CLI script for executing the full end-to-end data processing, feature extraction, and model training workflow.
- **Key Imports:** `subprocess`, `sys`, `pathlib.Path`.
- **Logic & Execution:**
  - Sequentially invokes `python mn_model_train.py` and `python mn_spectral_pipeline.py` using synchronous `subprocess.run()`.
  - Checks return codes (`check=True`) and halts immediately upon any unhandled exception.
  - Serves as the primary batch orchestration wrapper for headless server deployments.
- **Interactions:** Calls `mn_model_train.py` and `mn_spectral_pipeline.py`.

#### 2. `mn_model_train.py` (604 lines)
- **File Path:** `mn_model_train.py`
- **Architectural Responsibility:** Complete multi-model training pipeline for Objective 6 (`d6_manganese_ai`). Builds datasets, performs spatial cross-validation, trains 6 model architectures, computes SHAP values, and outputs serialized model cards.
- **Key Imports:** `numpy`, `pandas`, `sklearn.*`, `torch`, `joblib`, `mn_platform.d6_manganese_ai.*`.
- **Logic & Execution:**
  - Assembles global ground truth dataset (1,700 points) combining USGS MRDS, GSI, and Macrostrat lithologies.
  - Implements `train_all_models()`: fits Random Forest, XGBoost (with fallback to RF if missing), Logistic Regression, Support Vector Classifier, 1D-CNN (PyTorch), and a Meta-Stacking Ensemble.
  - Enforces a 70/30 spatial group split by country/deposit cluster, isolating an all-India validation holdout to evaluate regional transferability.
  - Generates serialized JSON model cards containing Test Accuracy, ROC-AUC, Precision, Recall, F1, and India Holdout AUC.
- **Interactions:** Imports from `mn_platform/d6_manganese_ai/`; writes model binaries to `models/manganese_ai/`.

#### 3. `mn_spectral_pipeline.py` (577 lines)
- **File Path:** `mn_spectral_pipeline.py`
- **Architectural Responsibility:** Standalone 5-step remote sensing spectral inference pipeline. Processes multi-spectral satellite reflectance across global test coordinates.
- **Key Imports:** `numpy`, `scipy`, `sklearn.linear_model.LogisticRegression`, `joblib`.
- **Logic & Execution:**
  - Evaluates 5 complementary spectral and lithological algorithms:
    1. *Step 1: Band Ratios:* Computes Mn-specific absorption ratios (e.g., SWIR B11/B12 for hydroxyl/carbonate alteration and B11/B8A for ferrous iron).
    2. *Step 2: Principal Component Analysis (PCA):* Decomposes bands 2-12 and isolates PC components exhibiting strong opposing loadings in manganese absorption channels.
    3. *Step 3: Spectral Angle Mapper (SAM):* Computes n-dimensional spectral angle $\\theta = \\arccos\\left(\\frac{\\mathbf{x} \\cdot \\mathbf{r}}{\\|\\mathbf{x}\\| \\|\\mathbf{r}\\|}\\right)$ against reference braunite/pyrolusite USGS laboratory spectra.
    4. *Step 4: Constrained Energy Minimization (CEM):* Applies an optimal FIR filter $\\mathbf{w} = \\frac{\\mathbf{R}^{-1}\\mathbf{d}}{\\mathbf{d}^T \\mathbf{R}^{-1}\\mathbf{d}}$ to maximize target signature while minimizing background variance.
    5. *Step 5: Macrostrat Regional Geology Prior:* Applies a logistic score derived from lithological age and host rock associations.
  - Integrates these 5 stages using a meta-learner `LogisticRegression` classifier, outputting a calibrated global prospectivity probability $\\in [0, 1]$.
- **Interactions:** Serves requests from `/v1/spectral/predict` in `mn_platform/api.py`.

#### 4. Maintenance & Catalog Scripts
- **`scripts/build_mn_catalogue.py` (138 lines):** Queries GSI and local portals to compile the India-wide manganese occurrences database (`data/reference/deposits/india_manganese.csv`).
- **`scripts/build_mn_catalogue_world.py` (161 lines):** Fetches and normalizes global USGS MRDS manganese deposit records, filtering by primary commodity "Manganese" and spatial accuracy.
- **`scripts/screenshot_ui.py` (49 lines):** Headless browser automation script using Playwright to render and capture high-resolution screenshots of the 8 dashboard panels for audit reports.

---

### 8.3 Platform Core & Shared Modules

#### 1. `mn_platform/shared/config.py` (138 lines)
- **File Path:** `mn_platform/shared/config.py`
- **Architectural Responsibility:** Centralized configuration management and path resolution.
- **Key Classes:** `Settings(BaseSettings)` powered by Pydantic.
- **Key Attributes & Defaults:**
  - `DATA_DIR`: Defaults to `Path(__file__).parents[2] / "data"`.
  - `MODELS_DIR`: Defaults to `Path(__file__).parents[2] / "models"`.
  - `AREAS_DIR`: `DATA_DIR / "areas"`.
  - `AGENT_RUNS_DIR`: `DATA_DIR / "agent_runs"`.
  - `MN_ENABLE_LLM`: Boolean flag (default `False`, enabled via `MN_ENABLE_LLM=1`) governing Anthropic Claude API calls.
  - `ANTHROPIC_API_KEY`: Secret API key for generative summaries.
- **Helper Functions:** `get_settings()` singleton factory with automatic directory creation.

#### 2. `mn_platform/shared/rasterio_io.py` (39 lines)
- **File Path:** `mn_platform/shared/rasterio_io.py`
- **Architectural Responsibility:** Low-level, exception-safe wrapper around `rasterio` file handles.
- **Functions:**
  - `read_geotiff(path)`: Safely opens a single or multi-band GeoTIFF, returns `(numpy_array, transform, crs)`.
  - `write_geotiff(path, array, transform, crs, nodata)`: Writes 2D/3D float32 arrays with LZW compression.
  - `get_raster_bounds(path)`: Returns bounding box coordinates `(minx, miny, maxx, maxy)` in WGS84.

#### 3. `mn_platform/locations.py` (524 lines)
- **File Path:** `mn_platform/locations.py`
- **Architectural Responsibility:** Master spatial registry for geographic study areas, mining lease definitions, and Nominatim search autocomplete.
- **Key Constants & Geometries:**
  - `BHARWELI_LEASE_POLY`: Exact polygon coordinates representing the 182.3004 ha statutory lease boundary per November 2024 IBM inspection.
  - `BHARWELI_CENTROID`: `(21.8797, 80.2238)`.
  - `LOCATIONS_REGISTRY`: Dictionary of pre-configured global manganese districts:
    - `"bharweli"`: Balaghat, MP, India (Primary Pilot).
    - `"chanda"`: Maharashtra, India.
    - `"woodie_woodie"`: Pilbara, Western Australia.
    - `"kalahari"`: Hotazel, South Africa.
    - `"groote_eylandt"`: Northern Territory, Australia.
    - `"moanda"`: Gabon.
- **Functions:**
  - `get_location(location_id)`: Retrieves spatial bounds, EPSG codes, and active raster layers for a study area.
  - `suggest_places(query)` / `search_places(query)`: Interfaces with OpenStreetMap Nominatim API with in-memory caching to autocomplete global place names.

---

### 8.4 Objective 1 Data Subsystem (`mn_platform/d1_data/`)

#### 1. `acquire.py` (232 lines)
- **Architectural Responsibility:** Dynamic acquisition of Sentinel-2 L2A optical, Sentinel-1 RTC SAR, and Copernicus DEM data via STAC APIs.
- **Key Logic:**
  - Connects to AWS Earth Search (`https://earth-search.aws.element84.com/v1`) for Sentinel-2.
  - Connects to Microsoft Planetary Computer (`https://planetarycomputer.microsoft.com/api/stac/v1`) with SAS token signing for Sentinel-1.
  - Applies cloud masking using the Scene Classification Layer (SCL: keeps classes 4 [vegetation], 5 [bare soil], excludes 3, 8, 9, 10).
  - Calculates temporal median composites over Q4-2025 acquisitions to eliminate ephemeral atmospheric contamination.

#### 2. `features.py` (234 lines)
- **Architectural Responsibility:** Computes 14 normalized geoscientific feature bands from raw satellite and elevation arrays.
- **Feature Set:**
  1. `b11_b12_ratio`: SWIR alteration index (Braunite/carbonates).
  2. `b11_b8a_ratio`: Ferrous iron / Mn-hydroxyl index.
  3. `ndvi`: Normalized Difference Vegetation Index $\\frac{\\text{B08} - \\text{B04}}{\\text{B08} + \\text{B04}}$.
  4. `mndwi`: Modified Normalized Difference Water Index $\\frac{\\text{B03} - \\text{B11}}{\\text{B03} + \\text{B11}}$.
  5. `b02_blue`: Blue surface reflectance.
  6. `b03_green`: Green surface reflectance.
  7. `b04_red`: Red surface reflectance.
  8. `b08_nir`: Near-infrared surface reflectance.
  9. `sar_vv`: Sentinel-1 VV backscatter in dB ($10 \\log_{10}(\\gamma_0)$).
  10. `sar_vh`: Sentinel-1 VH backscatter in dB.
  11. `sar_cross_ratio`: VH / VV ratio (structural roughness).
  12. `slope`: DEM slope in degrees calculated via 2D Horn gradient filter.
  13. `aspect`: DEM topographic aspect in radians.
  14. `roughness`: Standard deviation of elevation in a moving $3 \\times 3$ window.
  *(Note: Absolute elevation was permanently removed to prevent domain shift).*

#### 3. `known_deposits.py` (273 lines)
- **Architectural Responsibility:** Loads verified mining workings, pits, and shaft locations.
- **Logic:** Buffers ground truth coordinates by 25 m and 50 m spatial tolerance polygons to generate positive training labels and calculate spatial evaluation metrics.

#### 4. `packages.py` (275 lines)
- **Architectural Responsibility:** Ingestion manager for the 19 offline multi-spectral raster packages in `image_packages/`.
- **Logic:** Inspects zipped archives, verifies expected band channels (B02-B12, VV, VH, DEM), extracts rasters to temporary workspace, and validates spatial co-registration.

---

### 8.5 Objective 2 Prospectivity Subsystem (`mn_platform/d2_prospectivity/`)

#### 1. `model.py` (278 lines)
- **Architectural Responsibility:** Core prospectivity modeling engine. Implements Positive-Unlabeled (PU) Bagging ensembles.
- **Algorithms:**
  - Trains an ensemble of 20 sub-estimators (Random Forest and Gradient Boosting) where each sub-estimator is fit on all verified positive workings and a random, equal-sized bootstrap sample of unlabeled background pixels.
  - Generates calibrated probability heatmaps $P(\\text{Prospectivity} = 1 \\mid \\mathbf{x})$.
  - Implements `extract_targets()`: applies a local maximum peak-finding filter over the probability surface, enforces minimum spatial separation ($>150\\,\\text{m}$), and returns prioritized target coordinates with geometric uncertainty radii.

#### 2. `area_scan.py` (354 lines)
- **Architectural Responsibility:** On-the-fly regional grid scanner.
- **Logic:** Accepts arbitrary lat/lon bounding boxes, slices available regional rasters, applies feature engineering, runs PU-model inference, and caches the resulting GeoTIFF and JSON summaries in `data/areas/`.

#### 3. `image_upload.py` (522 lines)
- **Architectural Responsibility:** State machine managing user-uploaded GeoTIFF datasets.
- **Logic:** Handles multi-part file uploads across named slots (e.g., `b02`, `b03`, `b11`, `dem`), checks bounding box and resolution compatibility, and triggers custom prospectivity scans.

---

### 8.6 Objective 3 Geostatistics Subsystem (`mn_platform/d3_resources/`)

#### 1. `drillholes.py` (211 lines)
- **Architectural Responsibility:** Subsurface drillhole data processing and synthetic test generator.
- **Logic:**
  - `generate_synthetic_drillholes()`: Synthesizes a realistic brownfield exploration campaign (25-50 boreholes) intersecting an inclined tabular reef (strike $\\text{N}60^{\\circ}\\text{E}$, dip $75^{\\circ}\\,\\text{NW}$) with realistic lognormal grade (25-45% Mn) and thickness (3-12 m) variations.
  - `parse_drillhole_csvs()`: Desurveys user-supplied collar, deviation survey, and assay tables using minimum-curvature interpolation to calculate true 3D $(X, Y, Z)$ trajectories.

#### 2. `estimate.py` (349 lines)
- **Architectural Responsibility:** 3D Geostatistical Resource Estimation engine.
- **Mathematical Execution:**
  - Fits an optimal ore plane via Principal Component Analysis (PCA) on $(X, Y, Z)$ intercept coordinates, rotating 3D space into along-strike ($U$) and down-dip ($V$) 2D coordinates.
  - Calculates Accumulation $A = \\text{Grade} \\times \\text{Thickness}$ and Thickness $T$.
  - Fits experimental spherical variograms: $\\gamma(h) = c_0 + c \\left(1.5 \\frac{h}{a} - 0.5 \\left(\\frac{h}{a}\\right)^3\\right)$.
  - Inverts the Ordinary Kriging matrix system $\\mathbf{K} \\mathbf{\\lambda} = \\mathbf{k}$ to estimate accumulation and thickness at block grid nodes.
  - Executes 200 Conditional Gaussian Simulations (CGS) with exact point conditioning to produce stochastic tonnage and grade distributions, extracting JORC/UNFC P10, P50, and P90 quantiles.

---

### 8.7 Objective 4 Autonomous Exploration Agents (`mn_platform/d4_agents/`)

#### 1. `agents.py` (454 lines)
- **Architectural Responsibility:** Multi-agent decision framework automating exploration target selection and drill planning.
- **Deterministic 6-Agent Execution Loop:**
  1. `DataQualityAgent`: Verifies raster alignment, cloud mask completeness, and feature table sanity.
  2. `GeologicalEvidenceAgent`: Evaluates proximity to Sausar structural contacts and known gondite reef extensions.
  3. `ProspectivityAgent`: Queries D2 model outputs to identify spatial probability anomalies.
  4. `ResourceAgent`: Queries D3 Kriging block models, identifying regions of high expected ore thickness and high Kriging variance (high uncertainty).
  5. `PlanningAgent`: Synthesizes outputs into concrete drillhole proposals (collar $(X,Y)$, azimuth, dip, planned depth).
  6. `CriticAgent`: Quality control gate; checks statutory lease boundary violations, environmental buffer constraints, and budget caps.
- **Safety Gate:** Locks all recommendations to `PENDING_HUMAN_REVIEW`. Prohibits autonomous drilling execution without human API sign-off.
- **LLM Integration:** If `MN_ENABLE_LLM=1`, invokes `anthropic.Anthropic()` to generate a narrative executive summary of the recommendation.

---

### 8.8 Objective 5 Econometric Panel Forecasting (`mn_platform/d5_production/`)

#### 1. `forecast.py` (210 lines)
- **Architectural Responsibility:** Macroeconomic mineral supply-demand forecasting engine.
- **Data & Methods:**
  - Ingests 2018–2023 historical production, import, and export panels from the Indian Minerals Yearbook (IMYB 2023) and MOIL annual reports.
  - Fits log-linear trend models: $\\ln(Y_t) = \\beta_0 + \\beta_1 t + \\epsilon_t$.
  - Executes 2,000 residual bootstrap draws to generate 95% confidence intervals for domestic output through 2030.
  - Simulates supply-shock scenarios:
    - *Scenario 1: Baseline Trend:* Steady 4.2% annual growth in domestic demand.
    - *Scenario 2: Shaft Expansion:* +25% production surge from MOIL deep vertical shaft commissioning.
    - *Scenario 3: Monsoon Inundation:* -35% supply disruption representing underground mine flooding during severe monsoon events.
  - Quantifies national import dependence and steel-sector manganese shortfall.

---

### 8.9 Objective 6 Global Manganese AI Subsystem (`mn_platform/d6_manganese_ai/` & `mn_platform/d6_detector/`)

#### 1. Core ML Engine (`mn_platform/d6_manganese_ai/`)
- **`schemas.py` (177 lines):** Pydantic schemas defining contracts for datasets, model cards, predictions, and evaluation metrics.
- **`models.py` (228 lines):** Model factory creating Scikit-Learn pipelines, XGBoost wrappers, and the PyTorch `Manganese1DCNN` network (3 Conv1D layers, BatchNorm, LeakyReLU, Dropout, Linear head).
- **`train.py` (365 lines):** Coordinates training of all 6 model architectures with spatial cross-validation and India holdout evaluation.
- **`predict.py` (561 lines):** Production inference service; processes multi-band rasters, generates probability rasters, extracts vector GeoJSON target features, and exports summary CSVs.
- **`evaluate.py` (135 lines):** Calculates comprehensive evaluation metrics (Accuracy, Balanced Accuracy, ROC-AUC, PR-AUC, F1, Precision, Recall, Confusion Matrix).
- **`explainability.py` (171 lines):** Feature importance extractor; calculates Gini impurity importances for trees and SHAP values when `shap` is installed.
- **`dataset_builder.py` (186 lines):** Merges satellite spectral features with Macrostrat geological features to construct `dataset.parquet`.
- **`band_ratios.py` (85 lines), `sam.py` (79 lines), `cem.py` (60 lines), `pca.py` (50 lines):** Mathematical implementations of core remote sensing algorithms.
- **`geological_features.py` (125 lines):** Encodes Macrostrat lithology, stratigraphic age, and distance to fault structures.
- **`ground_truth.py` (381 lines):** Global deposit coordinates database covering 700 verified manganese occurrences and 1,000 verified background non-deposit points.

#### 2. Regional Detector Subsystem (`mn_platform/d6_detector/`)
- **`detector.py` (135 lines):** High-level detector orchestrator.
- **`dataset.py` (257 lines):** Extracts feature arrays for 675 global benchmark locations.
- **`geology.py` (244 lines):** Interfaces with Macrostrat REST API (`https://macrostrat.org/api/v2/units`) to fetch regional lithological descriptions.
- **`presence.py` (98 lines):** Calculates baseline heuristic occurrence probabilities based on Sausar Group analogues.
- **`apply.py` (151 lines):** Applies trained detector models across spatial raster grids.

---

### 8.10 Automated Test Suite (`tests/`)

#### 1. `tests/test_contracts.py` (287 lines)
- **Architectural Responsibility:** API contract testing for D1 through D5 subsystems.
- **Test Cases:**
  - Verifies `/health` returns healthy status and correct dataset versions.
  - Tests `/v1/exploration/layers` returns all 14 expected feature layers.
  - Tests `/v1/prospectivity/targets` returns valid GeoJSON features with probability bounds.
  - Tests `/v1/resources/estimate` returns P10, P50, and P90 tonnages satisfying $P_{10} > P_{50} > P_{90}$.
  - Tests `/v1/agents/recommendations/run` halts with status `PENDING_HUMAN_REVIEW`.
  - Tests `/v1/production/forecast` returns valid baseline and shock scenario projections.

#### 2. `tests/test_manganese_ai.py` (383 lines)
- **Architectural Responsibility:** Algorithmic and mathematical validation of D6 components.
- **Test Cases:**
  - Tests mathematical accuracy of SAM and CEM implementations against synthetic spectral vectors.
  - Tests PCA eigenvalue decomposition and component inversion.
  - Tests PyTorch `Manganese1DCNN` forward pass, gradient computation, and output shape `(batch_size, 1)`.
  - Tests dataset builder schema validation and null-imputation pipelines.
'''

if __name__ == "__main__":
    print(f"Part 3 length: {len(get_part3())} characters")
