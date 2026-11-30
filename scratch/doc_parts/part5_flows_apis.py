# -*- coding: utf-8 -*-
"""Part 5: Sections 10 through 14 of Complete Technical Documentation."""

def get_part5():
    return '''# SECTION 10: APPLICATION INITIALIZATION AND EXECUTION FLOW

### 10.1 System Startup Sequence
The platform is launched via Uvicorn as an ASGI application:
`uvicorn mn_platform.api:app --host 0.0.0.0 --port 8000`

The startup sequence proceeds deterministically through five phases:
1. **Configuration Resolution:** `Settings` singleton is loaded from environment variables and `.env` files via Pydantic. Directory trees (`data/areas`, `data/agent_runs`, `data/pipeline_results`) are verified or created.
2. **Model Registry Pre-loading:** 
   - Inspects `models/prospectivity_ensemble.joblib` (D2 PU-model).
   - Inspects `models/manganese_ai/selected_model.json` to identify the active production classifier (defaulting to `"ensemble"`).
   - Inspects `models/mn_geology_card.json` for Macrostrat lithology associations.
3. **Spatial Reference Registration:** Loads statutory mining lease boundaries (`BHARWELI_LEASE_POLY`), UTM EPSG codes, and global deposit catalogs into memory.
4. **FastAPI Route Registration:** Iterates over the router hierarchy, mounting all 73 REST endpoints and configuring global CORS middleware (`allow_origins=["*"]`).
5. **Static Frontend Serving:** The dashboard is delivered as a static single-page application from `dashboard/index.html` or accessed directly via a local HTTP server.

---

# SECTION 11: COMPLETE DATA-FLOW ANALYSIS

### 11.1 End-to-End Data Lifecycle
Data flows through the platform across five distinct operational states:

```
[Raw Physical Earth Observation]
       |  Sentinel-2 L2A (12 Bands) + Sentinel-1 RTC SAR (VV/VH) + Copernicus GLO-30 DEM
       v
[Spatial Co-registration & Harmonization]
       |  Reprojection to EPSG:32644 (UTM Zone 44N), 10m x 10m Bicubic Resampling, SCL Cloud Mask
       v
[14-Band Feature Engineering]
       |  MNDWI, NDVI, B11/B12, B11/B8A, Texture Variance, Horn Slope/Aspect, SAR Cross-Ratio
       v
[Predictive Subsystems (D2, D3, D5, D6)]
       |-- D2: PU-Bagging Forest -> Continuous Prospectivity Probability -> Target Extraction
       |-- D3: Collar/Assay CSVs -> De-surveying -> PCA Ore Plane -> Ordinary Kriging -> 200 CGS
       |-- D5: IMYB Panels -> Log-Linear Trend -> 2000 Bootstrap -> Monte Carlo Supply/Demand
       `-- D6: Spectral Absorption Curves + Macrostrat Priors -> 6 ML Models -> GeoJSON Targets
       v
[Actionable Exploration Deliverables]
       |-- Prioritized Drillholes (Collar X/Y, Azimuth, Dip, Depth)
       |-- JORC/UNFC Resource Quantiles (P10 Upside, P50 Expected, P90 Proven)
       |-- Supply Shortfall Forecasts (2024-2030)
       `-- Audit-Trail JSON Records (Status: PENDING_HUMAN_REVIEW)
```

---

# SECTION 12: API DOCUMENTATION

The platform exposes **73 REST endpoints** via FastAPI (`mn_platform/api.py`). The following tables document every endpoint across all 13 functional categories:

### 1. System & Health Endpoints
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/` | API Root / Service Banner | None | `200 OK`: `{"service": "mn_platform", "status": "running"}` |
| `GET` | `/health` | Health Check & Dataset Status | None | `200 OK`: `{"status": "healthy", "dataset_version": "d1-real-v1.0.0", "models_loaded": true}` |

### 2. Objective 1: Exploration Data & Quality Control
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/v1/exploration/datasets/{version}` | Dataset Metadata Inspection | Path: `version: str` | `200 OK`: Dataset manifest, bounding box, band inventory |
| `GET` | `/v1/exploration/qc` | Quality Control & Co-registration Report | None | `200 OK`: Alignment offsets, cloud cover percentages, nodata counts |
| `GET` | `/v1/exploration/layers` | List Available Exploration Layers | None | `200 OK`: Array of 14 layer names with descriptions |
| `GET` | `/v1/exploration/layers/{name}.png` | Dynamic Colormapped Layer PNG Stream | Path: `name: str`, Query: `cmap: str = "viridis"` | `200 OK`: Binary image stream (`image/png`) |
| `GET` | `/v1/exploration/layers/{name}/meta` | Layer Spatial Metadata & Bounds | Path: `name: str` | `200 OK`: `{"bounds": [...], "crs": "EPSG:32644", "min": 0.0, "max": 1.0}` |
| `GET` | `/v1/exploration/workings` | GeoJSON of Known Historical Pits/Shafts | None | `200 OK`: FeatureCollection of verified mining workings |

### 3. Objective 2: Prospectivity Modeling & Target Generation
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/v1/prospectivity/targets` | Extract Ranked Exploration Targets | Query: `min_prob: float = 0.65`, `limit: int = 10` | `200 OK`: FeatureCollection with coordinates, score, priority rank |
| `GET` | `/v1/prospectivity/explain/{target_id}` | Target Feature Importance Attribution | Path: `target_id: str` | `200 OK`: Gini importances and feature contributions for target |
| `GET` | `/v1/prospectivity/metrics/{version}` | Prospectivity Model Card & Validation | Path: `version: str` | `200 OK`: Cross-validation metrics, held-out AUC, model card |

### 4. Objective 3: 3D Geostatistical Resource Estimation
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/v1/resources/estimate` | Run Synthetic Tabular Resource Kriging | Body: `EstimateRequest` (cutoffs, density) | `200 OK`: `ResourceSummary` (P10, P50, P90 tonnages, mean grade) |
| `GET` | `/v1/resources/reference` | Reference Mine Structural Dimensions | None | `200 OK`: Strike $\\text{N}60^{\\circ}\\text{E}$, dip $75^{\\circ}$, reef thickness dimensions |
| `GET` | `/v1/resources/drilling-voi` | Value of Information Borehole Ranking | None | `200 OK`: Ranked drilling candidates by Kriging variance reduction |
| `POST` | `/v1/resources/estimate-drillholes` | Run Estimation on User Drillhole CSVs | Multipart Form: `collar.csv`, `survey.csv`, `assay.csv` | `200 OK`: JORC/UNFC resources with `USER_SUPPLIED_DRILLHOLES` flag |
| `GET` | `/v1/resources/template/{table}.csv` | Download CSV Template for Drillholes | Path: `table: str` (`"collar"`, `"survey"`, `"assay"`) | `200 OK`: Text/CSV template with expected schema headers |

### 5. Area Scans & Grid Analysis
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/v1/areas/scan` | Trigger Regional Bounding Box Scan | Body: `AreaScanRequest` (`bbox`, `resolution_m`) | `202 Accepted`: `{"area_id": "AREA_...", "status": "PROCESSING"}` |
| `GET` | `/v1/areas/jobs/{area_id}` | Check Scan Job Progress Status | Path: `area_id: str` | `200 OK`: `{"status": "COMPLETED", "progress": 1.0}` |
| `GET` | `/v1/areas` | List All Pre-computed Area Scans | None | `200 OK`: Array of 43 cached area metadata summaries |
| `GET` | `/v1/areas/{area_id}` | Retrieve Area Scan Metadata & Stats | Path: `area_id: str` | `200 OK`: Coordinate bounds, mean prospectivity, target count |
| `GET` | `/v1/areas/{area_id}/layers/{name}.png` | Dynamic Layer PNG for Area Scan | Path: `area_id: str`, `name: str` | `200 OK`: Binary image stream (`image/png`) |
| `GET` | `/v1/areas/{area_id}/layers/{name}/meta` | Layer Metadata for Area Scan | Path: `area_id: str`, `name: str` | `200 OK`: Bounds, dimensions, min/max values |

### 6. Location Registry & Geolocation
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/v1/locations` | List Pre-configured Study Locations | None | `200 OK`: Array of locations (`"bharweli"`, `"woodie_woodie"`, etc.) |
| `GET` | `/v1/locations/{location_id}` | Get Study Location Details | Path: `location_id: str` | `200 OK`: Bounding box, CRS, geological context |
| `GET` | `/v1/locations/{location_id}/overview` | High-level Geographic & Mine Overview | Path: `location_id: str` | `200 OK`: Operator, deposit type, discovery year, production stats |
| `GET` | `/v1/locations/{location_id}/layers` | List Active Raster Layers for Location | Path: `location_id: str` | `200 OK`: Array of available GeoTIFF layers |
| `GET` | `/v1/locations/{location_id}/targets` | Get Pre-computed Targets for Location | Path: `location_id: str` | `200 OK`: GeoJSON FeatureCollection of exploration targets |
| `GET` | `/v1/locations/{location_id}/point` | Sample Multi-Band Values at Single Point | Path: `location_id`, Query: `lat`, `lon` | `200 OK`: Pixel reflectance across all 14 feature channels |
| `GET` | `/v1/locations/{location_id}/workings` | Historical Pits for Specific Location | Path: `location_id: str` | `200 OK`: FeatureCollection of localized ground truth workings |
| `GET` | `/v1/presence` | Heuristic Occurrence Probability | Query: `lat: float`, `lon: float` | `200 OK`: `{"presence_probability": 0.42, "heuristic": "sausar_belt"}` |

### 7. Detector & Macrostrat Regional Geology
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/v1/detector/geology` | Macrostrat Lithology at Coordinates | Query: `lat: float`, `lon: float` | `200 OK`: Stratigraphic unit, rock types, age, lithology class |
| `GET` | `/v1/detector` | Regional Geological Prior Probability | Query: `lat: float`, `lon: float` | `200 OK`: Macrostrat geological prior score $\\in [0, 1]$ |
| `GET` | `/v1/locations/{loc}/detector` | Retrieve Cached Detector Grid Meta | Path: `loc: str` | `200 OK`: Spatial dimensions and score summary |
| `POST` | `/v1/locations/{loc}/detector` | Run Macrostrat Detector on Location | Path: `loc: str` | `200 OK`: Generates detector probability raster |
| `GET` | `/v1/locations/{loc}/detector/layer.png`| Detector Probability Raster PNG Stream | Path: `loc: str` | `200 OK`: Binary image stream (`image/png`) |
| `GET` | `/v1/locations/{loc}/detector/layer/meta`| Detector Layer Metadata | Path: `loc: str` | `200 OK`: Coordinate bounds and pixel resolutions |

### 8. Places & Search Autocomplete
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/v1/places/suggest` | Fast Place Autocomplete Suggestions | Query: `q: str` | `200 OK`: Array of place names matching query string |
| `GET` | `/v1/places/search` | Full OSM Geocoding Search | Query: `q: str` | `200 OK`: Geographic coordinates, bounding boxes, place types |

### 9. Image Packages & Custom Upload Sessions
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/v1/packages` | List Offline Multi-spectral Packages | None | `200 OK`: Array of 19 image packages in `image_packages/` |
| `POST` | `/v1/packages` | Register New Offline Image Package | Multipart Form: `package.zip` | `201 Created`: Unpacks archive, verifies bands, registers package |
| `GET` | `/v1/packages/{name}` | Inspect Image Package Details | Path: `name: str` | `200 OK`: Included channels, dimensions, bounds, acquisition date |
| `GET` | `/v1/packages/{name}/zip` | Download Raw Image Package Archive | Path: `name: str` | `200 OK`: File stream (`application/zip`) |
| `POST` | `/v1/uploads/from-package` | Create Upload Session from Package | Query: `package_name: str` | `201 Created`: Initializes upload session pre-filled with package |
| `GET` | `/v1/uploads/requirements` | Required Spectral Slots Specification | None | `200 OK`: List of required slots (`"b02"`, `"b03"`, ..., `"dem"`) |
| `POST` | `/v1/uploads` | Initialize Empty User Upload Session | None | `201 Created`: `{"session_id": "...", "status": "PENDING"}` |
| `GET` | `/v1/uploads/{session_id}` | Check Upload Session Status | Path: `session_id: str` | `200 OK`: Populated slots, missing slots, spatial metadata |
| `POST` | `/v1/uploads/{session_id}/files` | Upload GeoTIFF to Named Slot | Multipart: `slot: str`, `file: UploadFile` | `200 OK`: Assigns file to slot, validates CRS and dimensions |
| `DELETE` | `/v1/uploads/{session_id}/slots/{slot}` | Clear Uploaded File from Slot | Path: `session_id: str`, `slot: str` | `200 OK`: Removes file and resets slot to unassigned |
| `POST` | `/v1/uploads/{session_id}/analyse` | Trigger Prospectivity Analysis on Session | Path: `session_id: str` | `200 OK`: Runs 14-band feature extraction and PU-ensemble |

### 10. Objective 4: Autonomous Exploration Agents
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/v1/agents/recommendations/run` | Execute 6-Agent Exploration Cycle | Body: `{"location_id": "bharweli"}` | `200 OK`: `ExplorationRecommendation` (status: `PENDING_HUMAN_REVIEW`) |
| `GET` | `/v1/agents/recommendations` | List Historical Agent Recommendation Runs | None | `200 OK`: Array of 80 run summaries with timestamps and decisions |
| `GET` | `/v1/agents/recommendations/{id}` | Retrieve Specific Recommendation Details | Path: `id: str` | `200 OK`: Full agent trace, proposed drillholes, budget breakdown |
| `POST` | `/v1/agents/recommendations/{id}/review` | Human Supervisor Sign-off Gate | Body: `{"decision": "APPROVED", "notes": "..."}` | `200 OK`: Updates status to `APPROVED` or `REJECTED`, logs auditor ID |

### 11. Objective 5: Econometric Production Forecasting
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/v1/production/forecast` | Run Econometric Panel Forecast | Body: `ForecastRequest` (`horizon_years`, `scenario`) | `200 OK`: Domestic output, apparent consumption, import shortfall |
| `GET` | `/v1/production/scenarios` | List Available Macro-shock Scenarios | None | `200 OK`: Definitions of `baseline`, `shaft_expansion`, `monsoon_flood` |

### 12. 5-Step Spectral Pipeline Endpoints
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/v1/spectral/predict` | Run 5-Step Spectral Inference on Point | Body: `SpectralPredictRequest` (`lat`, `lon`) | `200 OK`: Scores for Ratios, PCA, SAM, CEM, Geology, and Meta-Probability |
| `GET` | `/v1/spectral/model-info` | Spectral Model Architecture & Weights | None | `200 OK`: Serialized coefficients of meta-logistic regression |
| `GET` | `/v1/spectral/predict` | Fast Query-Param Spectral Inference | Query: `lat: float`, `lon: float` | `200 OK`: Meta-probability and individual step scores |

### 13. Objective 6: Manganese AI Subsystem Endpoints
| HTTP Method | Path | Summary & Purpose | Request Parameters / Body | Response Schema / Status |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/v1/manganese/fetch-training-data` | Synchronize Global Ground Truth Points | None | `200 OK`: Downloads/updates USGS and GSI deposit tables |
| `GET` | `/v1/manganese/dataset-summary` | Training Dataset Statistics & Class Balance | None | `200 OK`: 1,700 points (700 positive, 1,000 background, 126 countries) |
| `POST` | `/v1/manganese/prepare-features` | Build Parquet Feature Table from Rasters | None | `200 OK`: Rebuilds `data/manganese_ai/dataset.parquet` |
| `POST` | `/v1/manganese/train` | Train Single Model Architecture | Body: `{"model_id": "rf"}` | `200 OK`: Fits model, returns model card metrics |
| `POST` | `/v1/manganese/train-all` | Batch Train All 6 Model Architectures | None | `200 OK`: Trains RF, XGB, LogReg, SVM, 1D-CNN, Stacking Ensemble |
| `GET` | `/v1/manganese/models` | List Trained Models & Active Selection | None | `200 OK`: Array of 6 model cards; highlights selected model |
| `GET` | `/v1/manganese/evaluation/{model_id}` | Detailed Cross-Validation Metrics | Path: `model_id: str` | `200 OK`: Confusion matrix, ROC curve coordinates, PR curve |
| `POST` | `/v1/manganese/compare-models` | Compare Multiple Model Metrics Side-by-Side | Body: `{"model_ids": ["rf", "ensemble"]}` | `200 OK`: Tabular comparison of accuracy, AUC, F1, latency |
| `POST` | `/v1/manganese/select-model` | Set Active Production Inference Model | Body: `{"selected_model_id": "ensemble"}` | `200 OK`: Updates `models/manganese_ai/selected_model.json` |
| `POST` | `/v1/manganese/predict` | Single Coordinate Inference via Active Model | Body: `{"lat": 21.88, "lon": 80.22}` | `200 OK`: Manganese probability, feature values, model version |
| `POST` | `/v1/manganese/predict-package` | Run Inference on Offline Image Package | Body: `{"package_name": "bharweli_pilot"}` | `200 OK`: Generates prediction GeoTIFF and vector GeoJSON targets |
| `GET` | `/v1/manganese/prediction/{id}` | Retrieve Stored Package Prediction Summary | Path: `id: str` | `200 OK`: Target count, mean score, processing time |
| `GET` | `/v1/manganese/prediction/{id}/targets.geojson`| Export Extracted Targets as GeoJSON | Path: `id: str` | `200 OK`: FeatureCollection (`application/geo+json`) |
| `GET` | `/v1/manganese/prediction/{id}/summary.csv` | Export Target Summary Table as CSV | Path: `id: str` | `200 OK`: Text/CSV table of target ranks, coordinates, and grades |
| `GET` | `/v1/manganese/feature-importance/{model_id}` | Global Feature Importance Attribution | Path: `model_id: str` | `200 OK`: Ranked feature importance dictionary |

---

# SECTION 13: DATABASE ARCHITECTURE

### 13.1 Absence of Relational Database Management System (RDBMS)
The platform explicitly **does not utilize a relational database** (e.g., PostgreSQL, MySQL, SQLite) or a NoSQL document database (e.g., MongoDB). This architectural decision is deliberate and optimized for:
1. **Zero External Daemon Dependencies:** Enables instant, portable execution on cloud instances, local developer workstations, and edge mining camp servers without database provisioning, connection pooling, or migration management.
2. **High-Throughput Columnar Performance:** Multi-megabyte scientific feature matrices are stored in Apache Parquet format, offering columnar compression, SIMD scan acceleration, and instant zero-copy reads into Pandas/NumPy arrays via PyArrow.
3. **Native GIS Interoperability:** Spatial layers are maintained as standard Cloud-Optimized GeoTIFFs (COG), directly loadable into desktop GIS environments (QGIS, ArcGIS Pro) without database spatial query overhead.

### 13.2 File-Based Persistence Schema & Layout
The platform organizes its data tier across structured file formats:

| Storage Domain | Format | File Path / Directory | Schema / Structure | Indexing & Retrieval Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **Feature Store** | Apache Parquet | `data/processed/tables/feature_table.parquet`, `data/detector/features.parquet` | 14 float32 columns (`b11_b12_ratio`, `ndvi`, etc.), `lat`, `lon`, `deposit_id` | Columnar memory mapping via `pyarrow.parquet.read_table()` |
| **Global AI Dataset**| Apache Parquet | `data/manganese_ai/dataset.parquet` | 1,700 rows $\\times$ 22 columns (spectral features, lithology, labels) | Spatial group partition by country / deposit cluster |
| **Spatial Rasters** | GeoTIFF | `image_packages/*.zip`, `data/areas/AREA_*/` | 10m UTM Zone 44N multi-band rasters, LZW compression | Affine geotransform matrix with internal GDAL overviews |
| **Agent Records** | JSON | `data/agent_runs/REC_*.json` | Pydantic schema: recommendation ID, targets, agent trace, review status | Direct UUID filename lookup (`REC_<hash>.json`) |
| **Area Scan Caches**| JSON + GeoTIFF | `data/areas/AREA_<lat>_<lon>_<radius>/` | `admin.json`, `qc.json`, `sources.json`, `summary.json`, GeoTIFFs | Coordinate-derived directory key hashing |
| **Model Binaries** | Joblib (`.joblib`) | `models/manganese_ai/*.joblib`, `models/*.joblib` | Pickled Scikit-Learn pipelines, PyTorch state dicts, joblib compression | Loaded via `joblib.load()` into in-process memory |
| **Model Metadata** | JSON | `models/manganese_ai/*_card.json`, `models/*_card.json` | Cross-validation metrics, dataset hashes, training timestamps | Key-value JSON deserialization |

---

# SECTION 14: EXTERNAL INTEGRATIONS

### 14.1 External REST APIs and Cloud Data Sources
The platform integrates with five external cloud data providers:

#### 1. AWS Earth Search (Element84) — Sentinel-2 L2A STAC API
- **Endpoint:** `https://earth-search.aws.element84.com/v1`
- **Purpose:** Querying and streaming bottom-of-atmosphere (L2A) multi-spectral Sentinel-2 scenes over requested exploration bounding boxes.
- **Authentication:** Unauthenticated public open-data bucket access (`s3://sentinel-cogs`).
- **Data Extracted:** Multi-spectral reflectance channels (B02 Blue, B03 Green, B04 Red, B08 NIR, B11 SWIR-1, B12 SWIR-2, SCL Scene Classification).

#### 2. Microsoft Planetary Computer — Sentinel-1 RTC SAR STAC API
- **Endpoint:** `https://planetarycomputer.microsoft.com/api/stac/v1`
- **Purpose:** Ingesting Sentinel-1 Radiometrically Terrain Corrected (RTC) Synthetic Aperture Radar imagery.
- **Authentication:** Dynamic Shared Access Signature (SAS) token generation via `planetary_computer.sign()`.
- **Data Extracted:** Dual-polarization $\\gamma_0$ backscatter (VV and VH channels) corrected for local terrain slope variations.

#### 3. Copernicus GLO-30 Digital Elevation Model
- **Endpoint:** OpenTopography / AWS S3 Copernicus DEM portal.
- **Purpose:** Sourcing $30\\,\\text{m}$ global elevation arrays for topographic slope, aspect, and surface roughness calculation.
- **Processing:** Resampled on ingestion to $10\\,\\text{m}$ grid co-registered with Sentinel-2.

#### 4. Macrostrat World Geological Mapping API
- **Endpoint:** `https://macrostrat.org/api/v2/units`
- **Purpose:** On-the-fly retrieval of regional stratigraphic units, lithological rock types, and geological ages.
- **Client Implementation:** Implemented in `mn_platform/d6_detector/geology.py` using `httpx.AsyncClient` with fallback to local cached lithological dictionaries.

#### 5. OpenStreetMap Nominatim Geocoding API
- **Endpoint:** `https://nominatim.openstreetmap.org/search`
- **Purpose:** Autocompleting global place names, mining districts, and geographic settlements in the dashboard search bar.
- **Rate Limiting & Safety:** Enforces strict user-agent headers (`Antigravity-Manganese-Explorer/1.0`), client-side debouncing (300 ms), and persistent disk caching in `data/reference/mn_sources/nominatim/` to prevent upstream rate-limit throttling.

#### 6. Anthropic Claude API (Optional LLM Integration)
- **Endpoint:** `https://api.anthropic.com/v1/messages`
- **Purpose:** Synthesizing human-readable narrative executive summaries of the 6-agent exploration cycle (`DataQuality` through `Critic`).
- **Activation:** Strictly gated by environment variable `MN_ENABLE_LLM=1`. If disabled or if API key is missing, the platform bypasses the call and outputs a structured rule-based summary without raising exceptions.
'''

if __name__ == "__main__":
    print(f"Part 5 length: {len(get_part5())} characters")
