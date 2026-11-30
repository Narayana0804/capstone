# -*- coding: utf-8 -*-
"""Part 2: Sections 6 and 7 of Complete Technical Documentation."""

def get_part2():
    return '''# SECTION 6: SYSTEM ARCHITECTURE

### 6.1 Architectural Pattern and Core Design Principles
The platform adopts a **Modular Monolithic Architecture** combined with an **Offline-First Layered Pipeline Pattern**. The architecture emphasizes strict spatial decoupling, immutability of raw physical observations, deterministic feature extraction, and defensive graceful degradation.

The system is organized into four distinct architectural tiers:

```
+----------------------------------------------------------------------------------------------------+
|                                    1. PRESENTATION LAYER                                           |
|       Single-Page Application (dashboard/index.html) | Leaflet.js Mapping | Plotly.js 3D/Charts    |
+----------------------------------------------------------------------------------------------------+
                                                  |  HTTP REST / JSON / PNG Streams
                                                  v
+----------------------------------------------------------------------------------------------------+
|                                    2. API GATEWAY & ROUTER                                         |
|     FastAPI (mn_platform/api.py) | 73 Endpoints | In-Memory Upload Sessions | CORS Middleware      |
+----------------------------------------------------------------------------------------------------+
                                                  |  Internal In-Process Dispatch
                                                  v
+----------------------------------------------------------------------------------------------------+
|                                3. DOMAIN SUBSYSTEMS & PIPELINES                                    |
|  +--------------------+  +--------------------+  +--------------------+  +--------------------+   |
|  |     D1: DATA       |  |  D2: PROSPECTIVITY |  |   D3: RESOURCES    |  |    D4: AGENTS      |   |
|  | Ingestion, STAC,   |  | PU-Bagging Forest, |  | De-surveying, PCA, |  | 6-Agent Chain,     |   |
|  | Radiometry, S1/S2  |  | Target Generation  |  | Kriging, 200 CGS   |  | Human Gate Review  |   |
|  +--------------------+  +--------------------+  +--------------------+  +--------------------+   |
|  +--------------------+  +--------------------------------------------------------------------+   |
|  |   D5: PRODUCTION   |  |                  D6: GLOBAL MANGANESE AI SUBSYSTEM                 |   |
|  | Econometric Panel, |  | 5-Step Spectral Pipeline (SAM, CEM, PCA, Band Ratios, Meta-LogReg) |   |
|  | 2000 Bootstrap Sim |  | Multi-Model Tabular Engine (RF, XGB, LogReg, SVM, 1D-CNN, Stacking)|   |
|  +--------------------+  +--------------------------------------------------------------------+   |
+----------------------------------------------------------------------------------------------------+
                                                  |  Native File I/O (No RDBMS)
                                                  v
+----------------------------------------------------------------------------------------------------+
|                               4. PERSISTENCE & DATA LAKE TIER                                      |
|  Parquet Columnar Tables | GeoTIFF Raster Arrays | Serialized Models (.joblib) | JSON Run Logs     |
+----------------------------------------------------------------------------------------------------+
```

### 6.2 Architectural Layer Breakdown

#### Tier 1: Presentation Layer
- **Component:** `dashboard/index.html` (169.5 KB).
- **Architecture:** Zero-build, pure vanilla JavaScript client communicating asynchronously via `fetch()` with the FastAPI gateway.
- **Sub-Panels / Navigation Views:**
  1. *Exploration & Data (D1):* Displays RGB True Color, False Color Infrared, SAR VV/VH, DEM Hillshade, and band ratio layers with opacity blending.
  2. *Prospectivity Mapping (D2):* Overlays continuous probability heatmaps, candidate exploration targets, and SHAP explainability radar charts.
  3. *Resource Estimation (D3):* Renders interactive Plotly 3D scatter plots of drillhole intercepts, fitted orebody strike/dip planes, and JORC/UNFC P10/P50/P90 tonnage distributions.
  4. *Exploration Agents (D4):* Timeline visualizer tracking the 6-agent execution loop (`DataQuality` -> `Critic`), displaying confidence scores and human review approval toggles.
  5. *Production Forecasting (D5):* Monte Carlo economic projections (2024–2030) showing domestic output, import dependencies, and monsoon flood stress tests.
  6. *Global Manganese AI (D6):* Multi-model benchmark leaderboard, ROC curves, feature importance bar charts, and single-point spectral curve classifiers.

#### Tier 2: API Gateway & Controller Layer
- **Component:** `mn_platform/api.py` (1,169 lines).
- **Architecture:** Asynchronous REST controller powered by `FastAPI`.
- **Responsibilities:**
  - Route registration for 73 endpoints across all functional objectives.
  - Request body parsing and validation via Pydantic schemas.
  - Image rendering: converts 2D NumPy float arrays into dynamic PNG binary streams using Matplotlib colormaps (`viridis`, `magma`, `RdYlGn`) for direct map tile display.
  - In-memory state management: manages temporary multi-band raster upload sessions (`UploadSession`) for user-supplied GeoTIFF datasets.

#### Tier 3: Domain Subsystems (Business Logic)
1. **D1 Data Engine (`mn_platform/d1_data/`):**
   - Coordinates spatial data ingestion from cloud STAC catalogs and local offline packages.
   - Computes 14 normalized geophysical/remote-sensing features co-registered to a common $10\\,\\text{m}$ grid in UTM Zone 44N.
2. **D2 Prospectivity Engine (`mn_platform/d2_prospectivity/`):**
   - Implements Positive-Unlabeled (PU) Bagging ensembles to handle unknown negative bias.
   - Extracts local spatial maxima as prioritized drilling targets with geometric radii.
3. **D3 Resource Geostatistics Engine (`mn_platform/d3_resources/`):**
   - Implements minimum-curvature borehole de-surveying.
   - Performs Principal Component Analysis (PCA) on 3D coordinates to fit an optimal planar strike/dip coordinate system.
   - Solves the dual Ordinary Kriging system for Accumulation ($A = \\text{Grade} \\times \\text{Thickness}$) and Thickness ($T$), followed by 200 Conditional Gaussian Simulations (CGS).
4. **D4 Autonomous Multi-Agent Engine (`mn_platform/d4_agents/`):**
   - Linear deterministic workflow chaining 6 specialized decision agents.
   - Maintains an immutable evidence registry and halts behind a mandatory human approval gate.
5. **D5 Econometric Production Engine (`mn_platform/d5_production/`):**
   - Fits log-linear macroeconomic panel models over 2018–2023 IBM production records.
   - Executes 2,000 residual bootstrap draws to simulate future supply shortfalls under geopolitical and climatic disruptions.
6. **D6 Global Manganese AI Subsystem (`mn_platform/d6_manganese_ai/` & `mn_platform/d6_detector/`):**
   - Evaluates multi-spectral absorption physics and regional lithological priors.
   - Orchestrates multi-model training (RF, XGB, SVM, LogReg, PyTorch 1D-CNN, Stacking) over global deposit catalogs.

#### Tier 4: Data Lake & Persistence Tier
- The platform uses a file-based storage architecture (no relational database):
  - **Columnar Tables:** Apache Parquet (`features.parquet`, `dataset.parquet`) for multi-feature tables.
  - **Spatial Arrays:** GeoTIFF raster format for multi-spectral bands, DEM elevations, and SAR backscatter.
  - **Model Checkpoints:** Scikit-learn and PyTorch binaries serialized via Joblib (`.joblib`) and NumPy (`.npz`).
  - **Execution Records:** Structured JSON files for agent runs (`data/agent_runs/*.json`) and regional scan summaries (`data/areas/*.json`).

---

# SECTION 7: ARCHITECTURE DIAGRAMS (MERMAID)

### Diagram 1: High-Level System Architecture
```mermaid
flowchart TD
    subgraph UI ["Presentation Layer (Browser)"]
        HTML["dashboard/index.html (Vanilla JS + CSS)"]
        Leaflet["Leaflet.js 1.9.4 (Spatial Mapping)"]
        Plotly["Plotly.js 2.27.0 (3D & Visualizations)"]
        HTML --> Leaflet
        HTML --> Plotly
    end

    subgraph API ["Gateway Tier (FastAPI - mn_platform/api.py)"]
        Router["FastAPI Application Router (73 Endpoints)"]
        CORS["CORSMiddleware (Allow All Origins)"]
        SessionMgr["In-Memory Upload Session Manager"]
        PNGGen["Matplotlib Colormap PNG Stream Generator"]
    end

    subgraph D1 ["Objective 1: Data Ingestion & Features"]
        Acq["acquire.py (STAC / PC Client)"]
        Feat["features.py (14-Band Feature Extractor)"]
        Pkg["packages.py (Offline Zip Ingestion)"]
        Dep["known_deposits.py (Ground Truth Buffers)"]
    end

    subgraph D2 ["Objective 2: Prospectivity Modeling"]
        PUModel["model.py (PU-Bagging Random Forest)"]
        Scanner["area_scan.py (Regional Grid Scanner)"]
        UploadMgr["image_upload.py (Custom Session Ingestion)"]
    end

    subgraph D3 ["Objective 3: 3D Geostatistics"]
        Drill["drillholes.py (De-surveying & Synthetic Generator)"]
        Est["estimate.py (PCA Ore Plane + Ordinary Kriging + CGS)"]
    end

    subgraph D4 ["Objective 4: Autonomous Agents"]
        AgentChain["agents.py (6-Agent Deterministic Workflow)"]
        HumanGate["Human Review Safety Barrier (PENDING_HUMAN_REVIEW)"]
        LLM["Anthropic Claude API (Optional Briefing)"]
    end

    subgraph D5 ["Objective 5: Econometric Production"]
        PanelMod["forecast.py (Log-Linear Econometric Model)"]
        Bootstrap["Residual Bootstrap (2000 Iterations)"]
    end

    subgraph D6 ["Objective 6: Global Manganese AI"]
        SpecPipe["mn_spectral_pipeline.py (5-Step Remote Sensing)"]
        MNAI["d6_manganese_ai/ (6 ML Models + PyTorch 1D-CNN)"]
        Detector["d6_detector/ (Macrostrat Regional Lithology)"]
    end

    subgraph Storage ["Storage & Persistence Tier"]
        Parquet["Apache Parquet (features.parquet, dataset.parquet)"]
        Rasters["GeoTIFF Bands (S2 L2A, S1 RTC, DEM)"]
        Models["Joblib Model Store (.joblib, .npz)"]
        AgentLogs["Agent Run Records (data/agent_runs/*.json)"]
    end

    UI <==> |HTTP REST / JSON / PNG Streams| API
    Router --> D1
    Router --> D2
    Router --> D3
    Router --> D4
    Router --> D5
    Router --> D6

    D1 --> Rasters
    D1 --> Parquet
    D2 --> Models
    D3 --> Models
    D4 --> AgentLogs
    D4 -.-> LLM
    D5 --> Storage
    D6 --> Models
    D6 --> Parquet
```

### Diagram 2: Module Dependency & Import Hierarchy
```mermaid
graph TD
    API["mn_platform/api.py"] --> SharedConf["mn_platform/shared/config.py"]
    API --> SharedRast["mn_platform/shared/rasterio_io.py"]
    API --> Loc["mn_platform/locations.py"]
    API --> D1Feat["mn_platform/d1_data/features.py"]
    API --> D1Pkg["mn_platform/d1_data/packages.py"]
    API --> D1Dep["mn_platform/d1_data/known_deposits.py"]
    API --> D2Mod["mn_platform/d2_prospectivity/model.py"]
    API --> D2Scan["mn_platform/d2_prospectivity/area_scan.py"]
    API --> D2Upload["mn_platform/d2_prospectivity/image_upload.py"]
    API --> D3Est["mn_platform/d3_resources/estimate.py"]
    API --> D3Drill["mn_platform/d3_resources/drillholes.py"]
    API --> D4Agent["mn_platform/d4_agents/agents.py"]
    API --> D5Fore["mn_platform/d5_production/forecast.py"]
    API --> D6Det["mn_platform/d6_detector/detector.py"]
    API --> D6Geol["mn_platform/d6_detector/geology.py"]
    API --> D6Train["mn_platform/d6_manganese_ai/train.py"]
    API --> D6Pred["mn_platform/d6_manganese_ai/predict.py"]
    API --> D6Eval["mn_platform/d6_manganese_ai/evaluate.py"]
    API --> D6Expl["mn_platform/d6_manganese_ai/explainability.py"]

    D2Mod --> D1Feat
    D2Scan --> D2Mod
    D2Scan --> SharedRast
    D2Upload --> D2Mod

    D3Est --> D3Drill
    D4Agent --> D2Mod
    D4Agent --> D3Est
    D4Agent --> Loc

    D6Train --> D6Mod["d6_manganese_ai/models.py"]
    D6Train --> D6Data["d6_manganese_ai/dataset_builder.py"]
    D6Pred --> D6Mod
    D6Pred --> D6Feat["d6_manganese_ai/spectral_features.py"]
    D6Pred --> D6GeolFeat["d6_manganese_ai/geological_features.py"]
```

### Diagram 3: Component Interaction Diagram
```mermaid
sequenceDiagram
    autonumber
    actor User as Exploration Geologist
    participant UI as Dashboard UI (index.html)
    participant API as FastAPI Gateway (api.py)
    participant D2 as Prospectivity Engine (model.py)
    participant D3 as Geostatistics Engine (estimate.py)
    participant D4 as Multi-Agent Loop (agents.py)
    participant Store as Data Lake (Parquet/JSON)

    User->>UI: Select Study Area (Bharweli Lease) & Request Run
    UI->>API: POST /v1/agents/recommendations/run {location_id: "bharweli"}
    API->>D4: run_exploration_cycle(location_id)
    
    activate D4
    D4->>D4: Step 1: DataQualityAgent (Verify S2/S1/DEM Co-registration)
    D4->>D4: Step 2: GeologicalEvidenceAgent (Query structural reef contacts)
    D4->>D2: Step 3: ProspectivityAgent (Extract top targets from PU-model)
    D2-->>D4: Ranked candidate coordinates & probabilities
    D4->>D3: Step 4: ResourceAgent (Query P50 orebody envelope & Kriging variance)
    D3-->>D4: Block model Kriging variance & P50 volume
    D4->>D4: Step 5: PlanningAgent (Optimize collar coordinates & depths)
    D4->>D4: Step 6: CriticAgent (Enforce lease boundaries & quality gates)
    D4->>Store: Persist Recommendation JSON (REC_xxx, PENDING_HUMAN_REVIEW)
    deactivate D4

    D4-->>API: ExplorationRecommendation Object
    API-->>UI: 200 OK {recommendation_id, status: "PENDING_HUMAN_REVIEW", targets}
    UI->>User: Display targets on Leaflet Map & show "Review Required" banner

    User->>UI: Click "Approve Target T01"
    UI->>API: POST /v1/agents/recommendations/REC_xxx/review {decision: "APPROVED"}
    API->>D4: update_recommendation_status("APPROVED", notes)
    D4->>Store: Write approval timestamp & audit log
    API-->>UI: 200 OK {status: "APPROVED"}
    UI->>User: Update UI to "APPROVED" (Ready for Drilling Execution)
```

### Diagram 4: Application Lifecycle & Startup Flow
```mermaid
flowchart TD
    Start([Process Invocation: uvicorn mn_platform.api:app]) --> Conf[Load Config & Settings via Pydantic]
    Conf --> CheckPaths{Verify Local Storage Paths}
    CheckPaths -->|Missing| Mkdir[Create data/areas, data/agent_runs, etc.]
    CheckPaths -->|Exists| VerifyModels
    Mkdir --> VerifyModels{Check Serialized Models in models/}
    
    VerifyModels --> LoadPU[Verify prospectivity_ensemble.joblib]
    VerifyModels --> LoadMNAI[Verify models/manganese_ai/*.joblib]
    VerifyModels --> LoadGeo[Verify models/mn_geology_card.json]

    LoadPU --> InitRouter[Register 73 FastAPI Routes]
    LoadMNAI --> InitRouter
    LoadGeo --> InitRouter

    InitRouter --> MountCORS[Mount CORSMiddleware - Allow All]
    MountCORS --> Ready([Server Ready on 0.0.0.0:8000])

    Ready --> ReqWait{Incoming HTTP Request?}
    ReqWait -->|GET /health| HealthResp[Return Healthy Status & Dataset Versions]
    ReqWait -->|GET /v1/...| DispatchRoute[Dispatch to Async Route Handler]
    ReqWait -->|Shutdown| Cleanup([Flush Logs & Terminate])
```

### Diagram 5: Multi-Sensor Data-Flow Pipeline (Raw Rasters to 14 Features)
```mermaid
flowchart LR
    subgraph Sensors ["Satellite & Elevation Sources"]
        S2["Sentinel-2 L2A (16 Scenes Q4-2025)"]
        S1["Sentinel-1 RTC (16 Scenes Gamma0)"]
        DEM["Copernicus GLO-30 DEM (30m Global)"]
    end

    subgraph Preproc ["Grid Alignment & Resampling"]
        S2Mask["SCL Cloud & Shadow Masking + Temporal Median"]
        S1Gamma["Gamma0 dB Backscatter: 10*log10(intensity)"]
        DEMResamp["Bicubic Resampling to 10m UTM Zone 44N"]
    end

    subgraph FeatEng ["14-Band Feature Engineering (features.py)"]
        F1["Band Math: MNDWI, NDVI, B11/B12, B11/B8A"]
        F2["Texture: Multi-scale Variance (3x3, 7x7, 15x15)"]
        F3["SAR: VV, VH, Cross-Ratio (VH/VV)"]
        F4["Morphometry: Slope, Aspect, Roughness (Abs Elevation dropped)"]
    end

    subgraph Target ["Output Data Product"]
        ParquetOut["data/processed/tables/feature_table.parquet"]
        GeoTIFFOut["Stacked 14-Channel GeoTIFF Array"]
    end

    S2 --> S2Mask --> F1
    S1 --> S1Gamma --> F3
    DEM --> DEMResamp --> F4
    S2Mask --> F2

    F1 --> ParquetOut
    F2 --> ParquetOut
    F3 --> ParquetOut
    F4 --> ParquetOut
    ParquetOut --> GeoTIFFOut
```

### Diagram 6: API Request-Response Lifecycle
```mermaid
sequenceDiagram
    autonumber
    participant Client as HTTP Client / Browser
    participant Uvicorn as Uvicorn ASGI Server
    participant Router as FastAPI Router (api.py)
    participant Validator as Pydantic Schema Validator
    participant Service as Domain Subsystem Service
    participant Disk as Local File Cache

    Client->>Uvicorn: HTTP POST /v1/manganese/predict {package_name: "test_pkg"}
    Uvicorn->>Router: Forward Request to Handler `predict_package()`
    Router->>Validator: Validate Request Body vs. PredictionRequest Schema
    alt Validation Fails
        Validator-->>Client: 422 Unprocessable Entity {detail: errors}
    else Validation Succeeds
        Validator->>Service: Execute predict_package_pipeline()
        Service->>Disk: Check if Pre-Computed Prediction Exists
        alt Cached Hit
            Disk-->>Service: Load Cached GeoJSON & Summary
        else Cache Miss
            Service->>Disk: Load GeoTIFF Bands
            Service->>Service: Run Feature Transformer & Model Ensemble
            Service->>Disk: Save Prediction JSON & GeoJSON Targets
        end
        Service-->>Router: PredictionResponse Object
        Router-->>Uvicorn: Serialize Response to JSON
        Uvicorn-->>Client: 200 OK Application/JSON
    end
```

### Diagram 7: 3D Geostatistical Resource Estimation Flow
```mermaid
flowchart TD
    DrillCSV["Drillhole Input Data (Collar, Survey, Assay CSVs)"] --> Desurvey["Minimum-Curvature De-surveying: Calculate (X, Y, Z) Trace"]
    Desurvey --> Comp["Length-Weighted Compositing across Ore Intercepts"]
    Comp --> OreCoords["Extract (X, Y, Z, Grade, Thickness) per Intercept"]
    
    OreCoords --> PCAFit["Principal Component Analysis (PCA) on Spatial Coordinates"]
    PCAFit --> OrePlane["Determine Orebody Strike (N60E) & Dip (75° NW)"]
    OrePlane --> TransCoord["Project Intercepts into Along-Strike (U) & Down-Dip (V) Plane"]
    
    TransCoord --> AccumCalc["Calculate Accumulation: A = Grade * Thickness"]
    AccumCalc --> Variogram["Fit Experimental Semi-Variogram (Spherical Model)"]
    
    Variogram --> OKSystem["Solve Dual Ordinary Kriging System: OK(A) and OK(T)"]
    OKSystem --> MeanEst["Compute Kriging Estimates: Mean A(u,v) & Mean T(u,v)"]
    MeanEst --> EstGrade["Compute Estimated Grade: G(u,v) = A(u,v) / T(u,v)"]
    
    OKSystem --> CGS["Conditional Gaussian Simulation (200 Stochastic Realizations)"]
    CGS --> VolCalc["Calculate Stochastic Volumes & Tonnages (Bulk Density = 3.8 g/cm³)"]
    VolCalc --> Quantiles["Extract JORC / UNFC Quantiles: P10 (Upside), P50 (Expected), P90 (Proven)"]
    Quantiles --> ResultJSON["Output ResourceSummary Object"]
```

### Diagram 8: D6 Multi-Model Training & Evaluation Lifecycle
```mermaid
flowchart TD
    RawData["Global Ground Truth (USGS MRDS + GSI + Macrostrat)"] --> FeatBuild["DatasetBuilder: Extract 14 Features for 1,700 Points"]
    FeatBuild --> Split["70/30 Spatial Group Split + India Isolated Holdout"]
    
    Split --> Preproc["Preprocessing: SimpleImputer (median) + RobustScaler"]
    Preproc --> TrainModels["Train 6 Model Architectures in Parallel"]
    
    TrainModels --> RF["Random Forest (n_estimators=300, max_depth=12)"]
    TrainModels --> XGB["XGBoost (n_estimators=250, learning_rate=0.05)"]
    TrainModels --> LogReg["Logistic Regression (L2 penalty, C=1.0)"]
    TrainModels --> SVM["Support Vector Classifier (RBF kernel, probability=True)"]
    TrainModels --> CNN["1D-CNN (PyTorch: 3 Conv1D layers + BatchNorm + Dropout)"]
    TrainModels --> Stacking["Meta-Stacking Ensemble (LogReg meta-learner over out-of-fold preds)"]

    RF --> Eval["Multi-Metric Evaluation (Test Acc, ROC-AUC, India Holdout AUC, F1)"]
    XGB --> Eval
    LogReg --> Eval
    SVM --> Eval
    CNN --> Eval
    Stacking --> Eval

    Eval --> ModelCards["Generate Model Cards (*_card.json)"]
    Eval --> Serialize["Save Model Checkpoints (*.joblib)"]
    ModelCards --> Selector["Select Best Model (Default: 'ensemble') -> selected_model.json"]
    Serialize --> Selector
```
'''

if __name__ == "__main__":
    print(f"Part 2 length: {len(get_part2())} characters")
