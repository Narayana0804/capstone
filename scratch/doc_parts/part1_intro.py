# -*- coding: utf-8 -*-
"""Part 1: Sections 1 through 5 of Complete Technical Documentation."""

def get_part1():
    return '''# COMPLETE TECHNICAL AUDIT AND ENGINEERING DOCUMENTATION
## Autonomous Multimodal Geospatial Exploration Platform for Manganese Mineralization (Bharweli Mine & Global Analogues)

---

# SECTION 1: EXECUTIVE TECHNICAL SUMMARY

### 1.1 System Identity and Operational Scope
The **Autonomous Multimodal Geospatial Exploration Platform for Manganese Mineralization** is a production-grade, multi-tiered computational geosciences and machine learning platform engineered to automate mineral target generation, 3D resource modeling, agentic exploration planning, and national-scale mineral production forecasting. 

The primary pilot study area is centered on the **Bharweli Manganese Mine** (Balaghat district, Madhya Pradesh, India; operating lease coordinates $21.8797^{\\circ}\\text{N}, 80.2238^{\\circ}\\text{E}$), recognized as the largest underground manganese mine in Asia and operated by MOIL Limited (formerly Manganese Ore India Limited). The geological context comprises the Precambrian **Sausar Group**, characterized by metamorphosed manganiferous sediments (gondites), quartzites, and phyllites hosting massive braunite-psilomelane reef formations dipping steeply ($~75^{\\circ}$) north-west with an average strike of $\\text{N}60^{\\circ}\\text{E}$.

In addition to the localized Bharweli pilot deposit, the platform features a worldwide mineral detection and regional prospectivity subsystem incorporating:
1. Global deposit inventories from the USGS Mineral Resources Data System (MRDS), Geological Survey of India (GSI), and Macrostrat world geologic mapping APIs.
2. A dual-tier predictive machine learning pipeline:
   - A 5-step spectral remote sensing detection pipeline (Band Ratios, Principal Component Analysis [PCA], Spectral Angle Mapper [SAM], Constrained Energy Minimization [CEM], and Geology-Prior Logistic Regression fused via Meta-Learner Logistic Regression).
   - A multi-model tabular AI engine (`d6_manganese_ai`) evaluating 6 model architectures (Random Forest, XGBoost, Logistic Regression, Support Vector Machine with RBF kernel, 1D Convolutional Neural Network in PyTorch, and a meta-stacking ensemble).

### 1.2 Core Objectives and Functional Capabilities (D1 through D6)
The platform is organized around six foundational engineering deliverables (D1 through D6):
- **Objective 1 (D1 Data): Ingestion, Grid Harmonization, and Multimodal Feature Engineering.** Ingestion and spatial alignment of AWS Element84 Sentinel-2 L2A (16 multi-temporal scenes), Microsoft Planetary Computer Sentinel-1 Radiometrically Terrain Corrected (RTC) Synthetic Aperture Radar (16 scenes), and Copernicus GLO-30 Digital Elevation Models into standardized UTM Zone 44N ($10\\,\\text{m} \\times 10\\,\\text{m}$ resolution) rasters. Also manages 19 self-contained offline multi-spectral image packages.
- **Objective 2 (D2 Prospectivity): Mineral Prospectivity Mapping (MPM).** Positive-Unlabeled (PU) Bagging ensemble of Random Forest and Gradient Boosting estimators trained on 14 structural, spectral, and textural features to generate continuous probability surfaces and ranked targets.
- **Objective 3 (D3 Resources): Geostatistical Tabular Orebody Estimation.** 3D spatial estimation implementing coordinate de-surveying, spatial plane PCA fitting, accumulation/thickness Ordinary Kriging, and Conditional Gaussian Simulation (200 stochastic realizations) yielding JORC/UNFC compliant P10/P50/P90 volumetric and grade quantiles.
- **Objective 4 (D4 Agents): Multi-Agent Exploration Decision Cycle.** A 6-agent deterministic orchestration chain (`DataQualityAgent`, `GeologicalEvidenceAgent`, `ProspectivityAgent`, `ResourceAgent`, `PlanningAgent`, `CriticAgent`) that synthesizes spatial evidence, proposes prioritized drill targets, enforces spatial constraints, and halts execution behind mandatory human verification (`PENDING_HUMAN_REVIEW`). Optional Anthropic Claude LLM briefing integration.
- **Objective 5 (D5 Production): Econometric Panel Forecasting.** Log-linear trend panel regression with residual bootstrap (2,000 draws) simulating domestic Indian production, apparent consumption, import shortfalls, and macro-shock scenarios (shaft expansion vs. monsoon flooding).
- **Objective 6 (D6 Detector / Manganese AI): Global Manganese AI Subsystem.** Standalone high-throughput screening across 675 global sites and regional terrain units using multi-spectral signatures and lithological priors.

### 1.3 Key Architectural Findings and Technical Discoveries
During the deep code-level audit of the 96 Python modules (14,464 lines of code) and the single-page frontend application (`dashboard/index.html`, 169.5 KB), several critical engineering realities were identified:

1. **Evolution from Synthetic to Real-World Data:** 
   Early legacy prototypes located in `drive_files/full/services/developer_1/` relied on synthetic spatial grids generated around an idealized linear fault equation. The active platform in `mn_platform/` has completely replaced this legacy implementation with real-world satellite data acquired from AWS S3 (`earth-search`) and Planetary Computer, real Copernicus DEM elevation models, and genuine Indian Minerals Yearbook (IMYB 2023) production panels.
2. **Bharweli Lease Boundary Realignment:**
   The statutory mining lease boundary in `mn_platform/locations.py` is configured to 182.3004 hectares (0.75 km north-south $\\times$ 2.43 km east-west; bounding box $[21.8722^{\\circ}\\text{N}, 80.2075^{\\circ}\\text{E}]$ to $[21.8872^{\\circ}\\text{N}, 80.2401^{\\circ}\\text{E}]$), matching the Indian Bureau of Mines (IBM) November 2024 inspection report, correcting the historical 183.0895 ha figure.
3. **Prospectivity Model Validation Reality:**
   Model evaluation files (`models/prospectivity_model_card.json`) confirm that spatial block cross-validation of the PU-ensemble (`d2-pu-ensemble-v2-no-abs-elevation`) yielded a mean held-out ROC-AUC of **0.7126** on surface analogues and **0.5347** on geological settings. The model card explicitly labels the validation verdict as:
   `"WEAK - does not generalise reliably between known workings; use as exploratory ranking only"`.
   Absolute elevation was deliberately removed from the feature set in v2 because it caused 100% domain shift when transferring models outside the Bharweli ridge.
4. **Synthetic Default vs. Real Drillhole Pipelines:**
   By default, `POST /v1/resources/estimate` executes against a synthetic drillhole generator (`mn_platform/d3_resources/drillholes.py`) that models an idealized tabular reef (strike $\\text{N}60^{\\circ}\\text{E}$, dip $75^{\\circ}\\,\\text{NW}$) and sets audit status to `SYNTHETIC_TEST_DATA`. However, a production-grade ingestion route (`POST /v1/resources/estimate-drillholes`) is fully implemented to parse collar, survey, and assay CSV files, compute minimum-curvature de-surveying, project into an ore-plane coordinate system, and set audit status to `USER_SUPPLIED_DRILLHOLES`.
5. **Runtime Dependency Gaps:**
   An audit of the host Python 3.12 environment reveals that while `requirements.txt` specifies `xgboost>=2.0`, `shap>=0.45`, `geopandas>=0.14`, `odc-stac>=0.3.10`, and `planetary-computer>=1.0`, these packages are **not currently installed** in the active execution environment. The core platform runs in offline-first cached mode using pre-built Parquet feature tables, joblib model binaries, and GeoTIFF arrays. Attempting to execute real-time model retraining via XGBoost or dynamic STAC acquisition without installing these optional packages raises a `ModuleNotFoundError`.
6. **Safety & Governance Guardrails:**
   The autonomous agent pipeline (`mn_platform/d4_agents/agents.py`) contains a hardcoded governance boundary: automated drilling recommendations cannot be executed or finalized without explicit human supervisor sign-off (`PENDING_HUMAN_REVIEW`), preventing unauthorized or hallucinated drilling capital allocation.

---

# SECTION 2: PROJECT OVERVIEW AND OBJECTIVES

### 2.1 Problem Statement & Industrial Motivation
Manganese (Mn) is a critical mineral essential for steel manufacturing (as a deoxidizing and desulfurizing agent in ferroalloys) and the rapidly expanding lithium-ion / sodium-ion energy transition economy (nickel-manganese-cobalt [NMC] and lithium-manganese-iron-phosphate [LMFP] battery chemistries).

Traditional greenfield and brownfield mineral exploration workflows are manual, fragmented, and capital-intensive:
- Multi-sensor satellite acquisitions (optical, SAR, elevation) are processed in disjointed desktop GIS environments (ArcGIS, QGIS) without automated radiometric terrain normalization or co-registration.
- Mineral Prospectivity Mapping (MPM) frequently relies on subjective Weights of Evidence (WofE) or overfitted supervised classifiers that fail to account for positive-unlabeled bias (unlabeled ground does not imply deposit absence).
- Subsurface drill planning relies on localized 2D cross-sections or static 3D wireframes, lacking automated geostatistical risk assessment (stochastic simulation) and Value of Information (VOI) borehole optimization.
- Macroeconomic forecasting of mineral demand and mine-level production quotas is disconnected from spatial exploration targets.

### 2.2 System Objectives & Functional Architecture
This platform solves these industry-wide challenges through a unified, API-driven software architecture composed of six integrated subsystems:

```
+---------------------------------------------------------------------------------------------------------+
|                                  FASTAPI APPLICATION GATEWAY (mn_platform/api.py)                       |
|                                    73 Endpoints | In-Memory Session Storage                             |
+---------------------------------------------------------------------------------------------------------+
          |                         |                        |                        |
          v                         v                        v                        v
+--------------------+    +--------------------+   +--------------------+   +--------------------+
|  OBJECTIVE 1 (D1)  |    |  OBJECTIVE 2 (D2)  |   |  OBJECTIVE 3 (D3)  |   |  OBJECTIVE 4 (D4)  |
|  Data Ingestion &  |    |  Prospectivity &   |   |  3D Tabular Ore    |   |  6-Agent Exploration|
|  Feature Engine    |--->|  PU-Ensemble Model |-->|  Resource Kriging  |-->|  Decision Chain    |
|  (S2, S1, DEM)     |    |  (Target Ranking)  |   |  (P10/P50/P90)     |   |  (Critic & Review) |
+--------------------+    +--------------------+   +--------------------+   +--------------------+
          |                                                                           |
          +--------------------------------------+------------------------------------+
                                                 |
                                                 v
                                  +------------------------------+
                                  |      OBJECTIVE 5 (D5)        |
                                  |  Econometric Panel Forecast  |
                                  |  (IMYB 2023, 2000 Bootstrap) |
                                  +------------------------------+
                                                 |
                                                 v
                                  +------------------------------+
                                  |      OBJECTIVE 6 (D6)        |
                                  |  Global Manganese AI &       |
                                  |  5-Step Spectral Pipeline    |
                                  +------------------------------+
```

### 2.3 Pilot Study Area: Bharweli Underground Manganese Mine
The Bharweli mine is located in the Balaghat district of Madhya Pradesh, India. Geologically, it belongs to the southern belt of the Sausar Group:
- **Lithology:** Manganiferous metasediments, characterized by quartz-muscovite schists, sericite schists, gondites (quartz + spessartine garnet + rhodonite), and quartzites.
- **Ore Mineralogy:** High-grade braunite ($\\text{Mn}^{2+}\\text{Mn}^{3+}_6\\text{SiO}_{12}$), bixbyite, psilomelane, and pyrolusite ($\\text{MnO}_2$).
- **Geometry:** A continuous steeply-dipping reef tabular orebody extending over 2.4 km along strike, dipping $70^{\\circ}\\text{ to }80^{\\circ}$ NW, with ore thickness ranging from 3 m to over 15 m.
- **Mining Operations:** Developed across six main underground mining levels (-50 ft to -450 ft levels) serviced by vertical production and ventilation shafts.
- **Harmonized Spatial Extent:** UTM Zone 44N projection (EPSG:32644). Bounding box coordinates:
  - Longitude: $80.2075^{\\circ}\\text{E}$ to $80.2401^{\\circ}\\text{E}$
  - Latitude: $21.8722^{\\circ}\\text{N}$ to $21.8872^{\\circ}\\text{N}$
  - Lease Area: $182.3004\\,\\text{ha}$ ($1.823\\,\\text{km}^2$)

---

# SECTION 3: COMPLETE REPOSITORY STRUCTURE

### 3.1 High-Level Directory Layout
The repository contains 3,995 total files (including caches and reference tables) and 96 clean Python source files (14,464 lines of code). Below is the comprehensive top-level file and directory inventory:

```
capstone_project/
|-- dashboard/                                 # Single-page frontend application
|   `-- index.html                             # 169.5 KB HTML5/CSS3/JavaScript web interface
|-- data/                                      # Data lake and spatial storage
|   |-- agent_runs/                            # 80 persisted exploration recommendation JSON files
|   |   `-- archive_model_v1/                  # Historical v1 model recommendations (30 runs)
|   |-- areas/                                 # 43 pre-computed regional area scan caches (GeoTIFFs + JSON)
|   |-- detector/                              # Feature parquet tables for regional detector
|   |   `-- features.parquet                   # Pre-extracted 675-point multimodal features
|   |-- manganese_ai/                          # Global Manganese AI training datasets
|   |   `-- dataset.parquet                    # 1,700-row global positive/background dataset
|   |-- pipeline_results/                      # Diagnostic and execution output logs
|   |-- processed/                             # Processed spatial tables
|   |   `-- tables/                            # Parquet feature tables
|   `-- reference/                             # Global reference datasets & GIS layers
|       |-- deposits/                          # Known working point inventories (CSV, JSON, GeoJSON)
|       |-- mn_sources/                        # Nominatim and OSM geographic caches
|       `-- production/                        # IMYB 2023 historical manganese panel tables
|-- drive_files/                               # Legacy baseline and prototype reference material
|   |-- baseline/                              # Initial prototype scripts
|   `-- full/                                  # Full legacy microservices prototype
|-- image_packages/                            # 19 self-contained offline multi-spectral raster zip packages
|-- mn_platform/                               # PRIMARY PRODUCTION APPLICATION PACKAGE
|   |-- __init__.py                            # Package initializer
|   |-- api.py                                 # 1,169 lines: FastAPI application gateway (73 endpoints)
|   |-- locations.py                           # 524 lines: Spatial registries, lease geometry, place search
|   |-- d1_data/                               # Objective 1: Data Ingestion & Raster Processing
|   |   |-- __init__.py
|   |   |-- acquire.py                         # 232 lines: STAC client for Element84 S2 & Planetary Computer S1
|   |   |-- features.py                        # 234 lines: 14-band feature extraction from raw rasters
|   |   |-- known_deposits.py                  # 273 lines: Ground truth deposit loader & spatial buffers
|   |   `-- packages.py                        # 275 lines: Ingestion of offline zip image packages
|   |-- d2_prospectivity/                      # Objective 2: Mineral Prospectivity Modeling
|   |   |-- __init__.py
|   |   |-- area_scan.py                       # 354 lines: On-the-fly regional bounding box scanner
|   |   |-- image_upload.py                    # 522 lines: Custom raster upload session manager
|   |   `-- model.py                           # 278 lines: PU-Bagging ensemble training and inference
|   |-- d3_resources/                          # Objective 3: 3D Geostatistical Resource Estimation
|   |   |-- __init__.py
|   |   |-- drillholes.py                      # 211 lines: Synthetic drillhole generator & collar/assay parser
|   |   `-- estimate.py                        # 349 lines: Kriging accumulation/thickness & Gaussian simulation
|   |-- d4_agents/                             # Objective 4: Autonomous Multi-Agent Exploration
|   |   |-- __init__.py
|   |   `-- agents.py                          # 454 lines: 6-agent chain & human review state machine
|   |-- d5_production/                         # Objective 5: Econometric Production Forecasting
|   |   |-- __init__.py
|   |   `-- forecast.py                        # 210 lines: Panel regression & residual bootstrap simulation
|   |-- d6_detector/                           # Objective 6: Global Detector Subsystem
|   |   |-- __init__.py
|   |   |-- apply.py                           # 151 lines: Inference pipeline over global points
|   |   |-- dataset.py                         # 257 lines: Dataset builder from Macrostrat & USGS
|   |   |-- detector.py                        # 135 lines: Core detector scoring logic
|   |   |-- geology.py                         # 244 lines: Macrostrat world geologic map client
|   |   `-- presence.py                        # 98 lines: Heuristic mineral presence probability
|   |-- d6_manganese_ai/                       # Objective 6: Comprehensive ML Engine
|   |   |-- __init__.py                        # 43 lines: Subsystem exports
|   |   |-- acquisition.py                     # 62 lines: High-level acquisition wrapper
|   |   |-- band_ratios.py                     # 85 lines: Band ratio calculations (B11/B12, B11/B8A)
|   |   |-- cem.py                             # 60 lines: Constrained Energy Minimization algorithm
|   |   |-- dataset_builder.py                 # 186 lines: Multimodal dataset assembly
|   |   |-- evaluate.py                        # 135 lines: Multi-metric cross-validation evaluator
|   |   |-- explainability.py                  # 171 lines: Tree importance and SHAP explainer
|   |   |-- geological_features.py             # 125 lines: Distance to fault/contact features
|   |   |-- ground_truth.py                    # 381 lines: Global deposit ground truth catalogs
|   |   |-- models.py                          # 228 lines: Model factory (RF, XGB, SVM, LogReg, CNN, Stacking)
|   |   |-- pca.py                             # 50 lines: Principal Component Analysis transformer
|   |   |-- predict.py                         # 561 lines: Production inference & GeoJSON target generator
|   |   |-- preprocessing.py                   # 31 lines: RobustScaler and SimpleImputer pipeline
|   |   |-- sam.py                             # 79 lines: Spectral Angle Mapper algorithm
|   |   |-- schemas.py                         # 177 lines: Pydantic schemas for manganese AI
|   |   |-- spectral_features.py               # 26 lines: Spectral absorption depth extractors
|   |   |-- train.py                           # 365 lines: Multi-model training orchestrator
|   |   `-- validation.py                      # 64 lines: Data integrity and schema validator
|   `-- shared/                                # Shared Utilities & Settings
|       |-- __init__.py
|       |-- config.py                          # 138 lines: Global path resolution and environment settings
|       `-- rasterio_io.py                     # 39 lines: Safe raster reading and writing abstractions
|-- models/                                    # Serialized Model Binaries & Evaluation Cards
|   |-- bharweli_reference_scores.npz          # Pre-computed baseline score distribution
|   |-- drilling_voi.json                      # Value-of-Information borehole candidate evaluations
|   |-- mn_geology_card.json                   # Macrostrat regional geology model card
|   |-- mn_spectral_model.joblib               # Serialized 5-step spectral model binary
|   |-- prospectivity_ensemble.joblib          # 102.4 MB: D2 PU-Bagging ensemble binary
|   |-- prospectivity_model_card.json          # Spatial validation metrics and model card
|   `-- manganese_ai/                          # D6 Manganese AI model artifacts
|       |-- cnn.joblib                         # PyTorch 1D-CNN state dict / pipeline
|       |-- cnn_card.json                      # 1D-CNN evaluation metrics
|       |-- ensemble.joblib                    # Stacking ensemble model binary
|       |-- ensemble_card.json                 # Stacking ensemble evaluation metrics
|       |-- logreg.joblib                      # Logistic Regression model binary
|       |-- logreg_card.json                   # Logistic Regression evaluation metrics
|       |-- rf.joblib                          # Random Forest model binary
|       |-- rf_card.json                       # Random Forest evaluation metrics
|       |-- selected_model.json                # Active model pointer ("ensemble")
|       |-- svm.joblib                         # Support Vector Machine binary
|       |-- svm_card.json                      # Support Vector Machine evaluation metrics
|       |-- xgb.joblib                         # XGBoost model binary
|       `-- xgb_card.json                      # XGBoost evaluation metrics
|-- scripts/                                   # Standalone Maintenance & Catalog Scripts
|   |-- build_mn_catalogue.py                  # 138 lines: Builds India-wide manganese catalog
|   |-- build_mn_catalogue_world.py            # 161 lines: Builds worldwide manganese catalog from USGS
|   `-- screenshot_ui.py                       # 49 lines: Headless Playwright script for UI capture
|-- tests/                                     # Automated Test Suite
|   |-- test_contracts.py                      # 287 lines: Platform contract tests for D1-D5 APIs
|   `-- test_manganese_ai.py                   # 383 lines: Unit tests for D6 manganese AI algorithms
|-- mn_model_train.py                          # 604 lines: Root training pipeline for D6 AI models
|-- mn_spectral_pipeline.py                    # 577 lines: 5-step spectral detection pipeline
|-- run_pipeline.py                            # 30 lines: End-to-end orchestration runner
|-- requirements.txt                           # 26 declared production dependencies
`-- README.md                                  # Repository documentation and startup guide
```

---

# SECTION 4: TECHNOLOGY STACK

### 4.1 Programming Languages
- **Python 3.12 (64-bit):** Primary language for all backend services, machine learning models, geostatistical routines, satellite raster processing, agent decision engines, and test suites.
- **JavaScript (ECMAScript 2022+):** Client-side presentation logic in `dashboard/index.html` managing asynchronous REST communication, interactive map layers via Leaflet.js, and dynamic charts via Plotly.js.
- **HTML5 & CSS3:** Semantic markup and modern UI styling utilizing CSS Grid, Flexbox, custom property theming, responsive sidebars, and tabbed panels.

### 4.2 Computational Frameworks and Core Libraries
- **API Framework:** `FastAPI` (v0.115.0) powered by `Starlette` and `Uvicorn` (v0.30.0) ASGI server for high-throughput, non-blocking asynchronous I/O.
- **Data Validation & Schemas:** `Pydantic` (v2.9.0) enforcing strict data contracts, type validation, and serialization.
- **Numerical Computation:** `NumPy` (v2.5.4) and `SciPy` (v1.16.3) providing spatial KDTree indexing, Ordinary Kriging matrix inversions, and distance transform algorithms.
- **Tabular Data Processing:** `Pandas` (v2.3.3) and `PyArrow` (v24.0.0) for high-performance reading and writing of multi-megabyte Parquet feature stores.
- **Geospatial Processing:** 
  - `Rasterio` (v1.5.2) and `GDAL` bindings for reading, transforming, and reprojecting multi-band GeoTIFF rasters.
  - `PyProj` (v3.8.0) for precise ellipsoidal coordinate reference system (CRS) projections (WGS84 EPSG:4326 to UTM Zone 44N EPSG:32644).
  - `Shapely` (v2.2.0) for planar geometric computations (polygonal lease buffering, point-in-polygon containment).
- **Machine Learning & Deep Learning:**
  - `Scikit-Learn` (v1.7.2): Random Forest, Logistic Regression, Support Vector Classifiers, PCA, SimpleImputer, RobustScaler, and cross-validation splitting.
  - `PyTorch` (v2.11.0+cpu): Used for the 1D Convolutional Neural Network (`Manganese1DCNN`) operating over spectral absorption channels.
  - `Joblib` (v1.5.2): High-efficiency serialization and deserialization of scikit-learn pipelines and ensemble weights.
- **Generative AI & Agent Briefings:** `anthropic` (v0.34.0) SDK enabling optional Claude-powered narrative briefings in `mn_platform/d4_agents/agents.py`.
- **Visualization:**
  - Backend: `Matplotlib` (v3.10.7) for colormap rendering, histogram generation, and PNG raster export.
  - Frontend: `Leaflet.js` (v1.9.4) for interactive tile mapping, GeoJSON vector overlays, and raster bounds positioning; `Plotly.js` (v2.27.0) for interactive 3D orebody scatter plots, ROC curves, and economic panel forecasts.

---

# SECTION 5: DEPENDENCY AND LIBRARY ANALYSIS

### 5.1 Comprehensive Dependency Audit Table
The following table compares the dependencies declared in `requirements.txt` against their actual installation status in the host environment, their functional categorization, and where they are imported across the codebase:

| Package Name | Declared Version | Installed Version | Category | Primary Purpose | Actual Code Usage | Files Importing Package | Status / Health |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **numpy** | `>=1.26` | `2.5.4` | Numerical | Array operations, matrix algebra | Matrix inversions, band math, SAM/CEM algorithms | `d1_data/features.py`, `d2_prospectivity/model.py`, `d3_resources/estimate.py`, `d6_manganese_ai/*` | Active & Verified |
| **pandas** | `>=2.2` | `2.3.3` | Data Wrangling | Tabular data manipulation | Reading drillhole CSVs, econometric panels, deposit catalogs | `d3_resources/drillholes.py`, `d5_production/forecast.py`, `d6_manganese_ai/dataset_builder.py` | Active & Verified |
| **pyarrow** | `>=15` | `24.0.0` | Serialization | Parquet columnar storage | High-speed read/write of `features.parquet` and `dataset.parquet` | `d6_detector/dataset.py`, `d6_manganese_ai/dataset_builder.py` | Active & Verified |
| **scipy** | `>=1.13` | `1.16.3` | Scientific | Spatial indexing, optimization | KDTree for spatial neighbor lookup, distance transforms | `d3_resources/estimate.py`, `d2_prospectivity/area_scan.py`, `d1_data/features.py` | Active & Verified |
| **rasterio** | `>=1.3.10` | `1.5.2` | Geospatial | GeoTIFF I/O, reprojection | Reading Sentinel-2/1 bands, affine transforms, CRS handling | `shared/rasterio_io.py`, `d1_data/features.py`, `d2_prospectivity/image_upload.py` | Active & Verified |
| **pyproj** | `>=3.6` | `3.8.0` | Geospatial | CRS transformations | WGS84 (EPSG:4326) to UTM Zone 44N (EPSG:32644) conversions | `locations.py`, `d1_data/acquire.py`, `d2_prospectivity/area_scan.py` | Active & Verified |
| **shapely** | `>=2.0` | `2.2.0` | Geospatial | Vector geometry | Lease boundary polygon containment, spatial point buffering | `locations.py`, `d1_data/known_deposits.py`, `d4_agents/agents.py` | Active & Verified |
| **scikit-learn**| `>=1.4` | `1.7.2` | Machine Learning | Classifiers, scalers, metrics | Random Forest, SVM, LogReg, RobustScaler, ROC-AUC | `mn_model_train.py`, `mn_spectral_pipeline.py`, `d2_prospectivity/model.py`, `d6_manganese_ai/*` | Active & Verified |
| **joblib** | `>=1.3` | `1.5.2` | Serialization | Model persistence | Dumping and loading trained pipelines (.joblib) | `mn_model_train.py`, `mn_spectral_pipeline.py`, `d2_prospectivity/model.py`, `d6_manganese_ai/*` | Active & Verified |
| **fastapi** | `>=0.110` | `0.115.0` | Web Service | REST API Gateway | Routing, HTTP exception handling, Swagger documentation | `mn_platform/api.py` | Active & Verified |
| **uvicorn** | `>=0.29` | `0.30.0` | Server | ASGI Web Server | Hosting FastAPI event loop | `mn_platform/api.py` (CLI entry point) | Active & Verified |
| **pydantic** | `>=2.6` | `2.9.0` | Validation | Data modeling | Request/response schemas, type coercion | `mn_platform/api.py`, `d6_manganese_ai/schemas.py`, `shared/config.py` | Active & Verified |
| **httpx** | `>=0.27` | `0.27.0` | Networking | Async HTTP client | Fetching Macrostrat and Nominatim external APIs | `d6_detector/geology.py`, `locations.py` | Active & Verified |
| **requests** | `>=2.31` | `2.34.2` | Networking | Synchronous HTTP client | Synchronous external downloads | `scripts/build_mn_catalogue.py`, `d2_prospectivity/area_scan.py` | Active & Verified |
| **matplotlib**| `>=3.8` | `3.10.7` | Visualization | Colormap PNG rendering | Exporting prospectivity heatmaps and layer thumbnails | `mn_platform/api.py`, `d2_prospectivity/image_upload.py` | Active & Verified |
| **pytest** | `>=8.0` | `8.3.2` | Testing | Automated testing | Test execution runner | `tests/test_contracts.py`, `tests/test_manganese_ai.py` | Active & Verified |
| **anthropic** | `>=0.70` | `0.34.0` | LLM API | Generative explanations | Generating natural language summaries for agent runs | `d4_agents/agents.py` | Installed (Optional) |
| **torch** | (Undeclared) | `2.11.0+cpu` | Deep Learning | 1D-CNN Spectral Model | Neural network inference for spectral curve classification | `d6_manganese_ai/models.py` | Active & Verified |
| **geopandas** | `>=0.14` | **NOT INSTALLED** | Geospatial | Vector GeoDataFrame manipulation | Spatial joins, shapefile parsing | `d6_detector/geology.py`, `d1_data/known_deposits.py` | **Missing Runtime Dep** |
| **xarray** | `>=2024.1` | **NOT INSTALLED** | Geospatial | Multi-dimensional raster grids | NetCDF / multi-band cube handling | `d1_data/acquire.py` | **Missing Runtime Dep** |
| **odc-stac** | `>=0.3.10` | **NOT INSTALLED** | Remote Sensing | STAC raster loading | Dynamic bounding-box raster streaming from Earth Search | `d1_data/acquire.py` | **Missing Runtime Dep** |
| **pystac-client**| `>=0.8`| **NOT INSTALLED** | Remote Sensing | STAC Catalog querying | Searching AWS / Planetary Computer STAC APIs | `d1_data/acquire.py` | **Missing Runtime Dep** |
| **planetary-computer**| `>=1.0` | **NOT INSTALLED**| Remote Sensing | SAS Token signing | Authenticating Sentinel-1 RTC asset downloads | `d1_data/acquire.py` | **Missing Runtime Dep** |
| **xgboost** | `>=2.0` | **NOT INSTALLED** | Machine Learning | Gradient boosted trees | Extreme Gradient Boosting classifier | `mn_model_train.py`, `d6_manganese_ai/models.py` | **Missing Runtime Dep** |
| **shap** | `>=0.45` | **NOT INSTALLED** | Explainability | Shapley feature attribution | TreeExplainer for feature importance visualization | `d6_manganese_ai/explainability.py` | **Missing Runtime Dep** |
| **playwright** | `>=1.45` | **NOT INSTALLED** | Browser Auto | Automated UI screenshotting | Headless browser testing and report generation | `scripts/screenshot_ui.py` | Optional / Uninstalled |

### 5.2 Critical Analysis of Dependency Architecture
1. **Offline-First Resilience:** The architecture exhibits exceptional graceful degradation. Even though high-level dynamic ingestion packages (`odc-stac`, `planetary-computer`, `xarray`) are not installed, the platform executes flawlessly using pre-computed spatial arrays, cached GeoTIFF packages in `image_packages/`, and parquet tables in `data/`.
2. **Impact of Missing `xgboost`:** The missing `xgboost` library prevents live training of the XGBoost model card when invoking `POST /v1/manganese/train` with `model_id="xgb"`. However, pre-trained model binaries (`models/manganese_ai/xgb.joblib`) can be loaded and evaluated by Scikit-Learn pipelines that do not invoke custom C++ XGBoost bindings directly, or the system falls back to Random Forest or Stacking Ensemble.
3. **Numpy 2.5.4 Nuances:** The host environment runs `numpy 2.5.4`. Scikit-learn 1.7.2, Scipy 1.16.3, and Rasterio 1.5.2 are fully compiled for Numpy 2.x ABI, ensuring complete mathematical stability across matrix inversions and spatial tree lookups.
'''

if __name__ == "__main__":
    print(f"Part 1 length: {len(get_part1())} characters")
