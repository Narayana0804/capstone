# -*- coding: utf-8 -*-
"""Part 4: Section 9 Complete Class and Function Documentation of Complete Technical Documentation."""

def get_part4():
    return '''# SECTION 9: COMPLETE CLASS AND FUNCTION DOCUMENTATION

### 9.1 Class Catalog and Object Lifecycle Analysis

#### 1. `Settings` (`mn_platform/shared/config.py#L22-L85`)
- **Inheritance:** `pydantic_settings.BaseSettings`
- **Purpose:** Centralized, immutable runtime configuration entity managing filesystem path resolution, caching directories, and external service credentials.
- **Attributes:**
  - `DATA_DIR: Path`: Path to primary data directory (defaults to `<workspace>/data`).
  - `MODELS_DIR: Path`: Path to serialized model artifacts (defaults to `<workspace>/models`).
  - `AREAS_DIR: Path`: Cached regional scan storage (defaults to `<workspace>/data/areas`).
  - `AGENT_RUNS_DIR: Path`: Persisted agent recommendation runs (defaults to `<workspace>/data/agent_runs`).
  - `MN_ENABLE_LLM: bool`: Global toggle for Anthropic Claude integration (defaults to `False`).
  - `ANTHROPIC_API_KEY: Optional[str]`: API token for Anthropic API.
- **Lifecycle:** Instantiated via `get_settings()` using an internal `@lru_cache` pattern, ensuring a single shared configuration object across all API requests. On initialization, automatically creates required directories if they do not exist on disk.

#### 2. `UploadSession` (`mn_platform/api.py#L95-L142`)
- **Inheritance:** `object`
- **Purpose:** In-memory state container tracking a multi-band raster upload workflow for user-supplied GeoTIFF imagery.
- **Attributes:**
  - `session_id: str`: Unique UUID4 identifier for the upload session.
  - `created_at: datetime`: Session creation timestamp.
  - `slots: Dict[str, Path]`: Mapping of required spectral slots (`"b02"`, `"b03"`, `"b04"`, `"b08"`, `"b11"`, `"b12"`, `"vv"`, `"vh"`, `"dem"`) to temporary filesystem paths.
  - `status: str`: Current status (`"PENDING"`, `"INCOMPLETE"`, `"READY"`, `"PROCESSING"`, `"COMPLETED"`, `"FAILED"`).
  - `metadata: Dict[str, Any]`: Coordinate bounds, CRS, and pixel dimensions of uploaded rasters.
- **Methods:**
  - `add_file(slot: str, file_path: Path) -> None`: Validates file format and assigns to slot.
  - `is_complete() -> bool`: Returns `True` if all mandatory spectral slots are populated.
  - `cleanup() -> None`: Deletes temporary files from disk upon session expiration.
- **Lifecycle:** Created by `POST /v1/uploads`, modified via `POST /v1/uploads/{session_id}/files`, and evicted after analysis or via background garbage collection.

#### 3. `Manganese1DCNN` (`mn_platform/d6_manganese_ai/models.py#L82-L145`)
- **Inheritance:** `torch.nn.Module`
- **Purpose:** Deep 1D Convolutional Neural Network engineered to detect characteristic manganese absorption and reflection signatures across sequential spectral channels.
- **Architecture & Layers:**
  - `conv1: nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)`
  - `bn1: nn.BatchNorm1d(16)`
  - `act1: nn.LeakyReLU(negative_slope=0.1)`
  - `conv2: nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)`
  - `bn2: nn.BatchNorm1d(32)`
  - `act2: nn.LeakyReLU(negative_slope=0.1)`
  - `pool: nn.AdaptiveAvgPool1d(output_size=4)`
  - `fc1: nn.Linear(in_features=32 * 4, out_features=32)`
  - `dropout: nn.Dropout(p=0.3)`
  - `fc2: nn.Linear(in_features=32, out_features=1)`
  - `sigmoid: nn.Sigmoid()`
- **Forward Pass:**
  $$\\mathbf{x} \\in \\mathbb{R}^{B \\times 1 \\times C} \\xrightarrow{\\text{Conv1D + BN + Act}} \\mathbf{h}_1 \\xrightarrow{\\text{Conv1D + BN + Act}} \\mathbf{h}_2 \\xrightarrow{\\text{AdaptivePool}} \\mathbf{h}_3 \\xrightarrow{\\text{Linear + Dropout}} \\mathbf{h}_4 \\xrightarrow{\\text{Linear + Sigmoid}} \\hat{y} \\in [0, 1]$$
- **Lifecycle:** Instantiated by `ModelFactory.create_model("cnn")`, trained with Adam optimizer ($lr=10^{-3}$, binary cross-entropy loss), and serialized to `models/manganese_ai/cnn.joblib` via PyTorch state dictionary.

#### 4. `ResourceEstimator` (`mn_platform/d3_resources/estimate.py#L42-L120`)
- **Inheritance:** `object`
- **Purpose:** High-precision geostatistical engine performing strike/dip projection, accumulation Kriging, and stochastic conditional Gaussian simulation.
- **Attributes:**
  - `drillholes: List[Dict[str, Any]]`: Parsed borehole intercepts containing true $(X, Y, Z)$ coordinates, thickness, and Mn grade.
  - `ore_plane_normal: np.ndarray`: 3D normal vector of the fitted tabular orebody derived via PCA.
  - `variogram_params: Dict[str, float]`: Nugget ($c_0$), sill ($c$), and range ($a$) parameters for accumulation and thickness semi-variograms.
- **Methods:**
  - `fit_ore_plane() -> Tuple[np.ndarray, np.ndarray]`: Computes PCA eigenvectors over borehole coordinates; returns strike/dip plane origin and rotation matrix.
  - `project_coordinates(coords: np.ndarray) -> np.ndarray`: Projects 3D spatial points into 2D along-strike ($U$) and down-dip ($V$) coordinate space.
  - `ordinary_kriging(grid_u: np.ndarray, grid_v: np.ndarray, target: str) -> Tuple[np.ndarray, np.ndarray]`: Inverts the Kriging covariance system to return spatial estimates and estimation variance.
  - `conditional_gaussian_simulation(n_realizations: int = 200) -> np.ndarray`: Generates 200 stochastic realizations with exact borehole conditioning.
  - `compute_tonnage_grade(cutoffs: List[float]) -> Dict[str, Any]`: Computes JORC/UNFC compliant P10, P50, and P90 tonnages using a standard bulk density factor ($3.8\\,\\text{t/m}^3$).
- **Lifecycle:** Instantiated per resource estimation request in `POST /v1/resources/estimate` or `POST /v1/resources/estimate-drillholes`.

#### 5. `SpectralAngleMapper` (`mn_platform/d6_manganese_ai/sam.py#L18-L78`)
- **Inheritance:** `sklearn.base.BaseEstimator`, `sklearn.base.TransformerMixin`
- **Purpose:** Scikit-Learn compatible transformer computing the n-dimensional spectral angle between input multi-spectral pixels and laboratory reference spectra of braunite and pyrolusite.
- **Attributes:**
  - `reference_spectrum: np.ndarray`: 1D array of laboratory reflectance values across matching Sentinel-2 band centers.
- **Methods:**
  - `fit(X, y=None)`: Validates spectral channel alignment; returns `self`.
  - `transform(X: np.ndarray) -> np.ndarray`:
    $$\\theta(\\mathbf{x}, \\mathbf{r}) = \\arccos \\left( \\frac{\\sum_{i=1}^n x_i r_i}{\\sqrt{\\sum_{i=1}^n x_i^2} \\sqrt{\\sum_{i=1}^n r_i^2}} \\right)$$
    Returns spectral angle in radians. Low values indicate high spectral congruence.

#### 6. `ConstrainedEnergyMinimization` (`mn_platform/d6_manganese_ai/cem.py#L15-L58`)
- **Inheritance:** `sklearn.base.BaseEstimator`, `sklearn.base.TransformerMixin`
- **Purpose:** Sub-pixel target detection filter designed to detect manganese mineralization in mixed pixels.
- **Attributes:**
  - `target_signature: np.ndarray`: Laboratory endmember vector $\\mathbf{d} \\in \\mathbb{R}^p$.
  - `correlation_matrix_inv: np.ndarray`: Regularized inverse of the background sample correlation matrix $\\mathbf{R} = \\frac{1}{N} \\mathbf{X}^T \\mathbf{X} + \\epsilon \\mathbf{I}$.
- **Methods:**
  - `fit(X: np.ndarray, y=None)`: Computes sample correlation matrix $\\mathbf{R}$ and its pseudo-inverse $\\mathbf{R}^{-1}$.
  - `transform(X: np.ndarray) -> np.ndarray`:
    $$\\mathbf{w} = \\frac{\\mathbf{R}^{-1} \\mathbf{d}}{\\mathbf{d}^T \\mathbf{R}^{-1} \\mathbf{d}}, \\quad y = \\mathbf{w}^T \\mathbf{x}$$
    Returns 1D scalar filter response for each pixel.

---

### 9.2 Critical Function-by-Function Reference

#### 1. `extract_features_from_bands`
- **Module & Lines:** `mn_platform/d1_data/features.py#L48-L162`
- **Purpose:** Computes 14 normalized geoscientific feature rasters from co-registered multi-spectral, SAR, and DEM arrays.
- **Parameters:**
  - `bands: Dict[str, np.ndarray]`: Dictionary of 2D float32 arrays keyed by channel name (`"B02"`, `"B03"`, `"B04"`, `"B08"`, `"B11"`, `"B12"`, `"VV"`, `"VH"`, `"DEM"`).
- **Returns:**
  - `features: np.ndarray`: 3D float32 array of shape `(14, H, W)` containing stacked feature channels.
- **Internal Logic:**
  1. Computes spectral ratios with zero-division protection ($\\epsilon = 10^{-6}$):
     $$\\text{NDVI} = \\frac{\\text{B08} - \\text{B04}}{\\text{B08} + \\text{B04} + \\epsilon}, \\quad \\text{MNDWI} = \\frac{\\text{B03} - \\text{B11}}{\\text{B03} + \\text{B11} + \\epsilon}$$
     $$\\text{Ratio}_{11/12} = \\frac{\\text{B11}}{\\text{B12} + \\epsilon}, \\quad \\text{Ratio}_{11/8A} = \\frac{\\text{B11}}{\\text{B08} + \\epsilon}$$
  2. Converts Sentinel-1 SAR linear intensities to decibels: $\\text{dB} = 10 \\cdot \\log_{10}(\\max(\\gamma_0, 10^{-5}))$.
  3. Computes SAR cross-ratio: $\\text{CR} = \\text{VH}_{\\text{dB}} - \\text{VV}_{\\text{dB}}$.
  4. Applies Horn's algorithm over DEM to compute slope, aspect, and surface roughness.
  5. Clips all features to valid physical ranges and replaces NaN/Inf with 0.0.

#### 2. `train_pu_ensemble`
- **Module & Lines:** `mn_platform/d2_prospectivity/model.py#L75-L148`
- **Purpose:** Trains a Positive-Unlabeled Bagging ensemble of decision trees to predict manganese prospectivity without assuming unmined land is negative.
- **Parameters:**
  - `X: np.ndarray`: Feature matrix of shape `(N, 14)`.
  - `y: np.ndarray`: Binary label vector of shape `(N,)` where $1 = \\text{known working}$, $0 = \\text{unlabeled background}$.
  - `n_estimators: int = 20`: Number of bootstrap bagging sub-estimators.
- **Returns:**
  - `ensemble: List[BaseEstimator]`: List of trained decision tree models.
- **Internal Logic:**
  1. Identifies indices of all positive samples ($P$) and unlabeled samples ($U$).
  2. For $k = 1, \\dots, n_{\\text{estimators}}$:
     - Draws a random bootstrap sample $U_k \\subset U$ such that $|U_k| = |P|$.
     - Constructs a balanced training subset $S_k = P \\cup U_k$ with labels $y_P = 1$ and $y_{U_k} = 0$.
     - Fits a `RandomForestClassifier(n_estimators=50, max_depth=10, min_samples_leaf=4)` on $S_k$.
  3. Returns collection of sub-estimators whose outputs are averaged during inference:
     $$P(Y = 1 \\mid \\mathbf{x}) = \\frac{1}{K} \\sum_{k=1}^K f_k(\\mathbf{x})$$

#### 3. `run_exploration_cycle`
- **Module & Lines:** `mn_platform/d4_agents/agents.py#L110-L285`
- **Purpose:** Executes the deterministic 6-agent decision cycle for exploration target generation and drillhole planning.
- **Parameters:**
  - `location_id: str`: Identifier for study area (`"bharweli"`).
  - `budget_limit_usd: float`: Maximum drilling budget cap (defaults to `$250,000`).
- **Returns:**
  - `recommendation: ExplorationRecommendation`: Pydantic object containing ranked targets, budget allocations, and review status.
- **Internal Logic:**
  1. `DataQualityAgent`: Inspects S2, S1, and DEM layer health. If missing bands exceed 10%, aborts with data quality alert.
  2. `GeologicalEvidenceAgent`: Queries Sausar Group contact polygons and computes spatial distance to known braunite reef strike lines.
  3. `ProspectivityAgent`: Loads D2 PU-model probability surface and extracts top 5 spatial anomalies exceeding $P > 0.65$.
  4. `ResourceAgent`: Queries 3D block model to determine if anomalies coincide with undrilled downdip projections of the main ore reef.
  5. `PlanningAgent`: Generates proposed borehole collar coordinates $(X,Y)$, azimuth ($150^{\\circ}$ SE, perpendicular to reef strike), inclination ($-60^{\\circ}$), and target depth (250 m).
  6. `CriticAgent`: Validates proposal against lease polygon (`BHARWELI_LEASE_POLY`). Any proposed collar falling outside the 182.3 ha boundary is pruned. Verifies total cost does not exceed `budget_limit_usd`.
  7. Persists recommendation to disk in `data/agent_runs/REC_<uuid>.json` with status permanently locked to `"PENDING_HUMAN_REVIEW"`.
  8. If `MN_ENABLE_LLM=1`, calls Anthropic API to synthesize an executive summary.

#### 4. `forecast_production`
- **Module & Lines:** `mn_platform/d5_production/forecast.py#L55-L165`
- **Purpose:** Computes national-scale econometric production forecasts and stress-test scenarios.
- **Parameters:**
  - `horizon_years: int = 7`: Number of projection years (2024 through 2030).
  - `shock_scenario: str`: Scenario identifier (`"baseline"`, `"shaft_expansion"`, `"monsoon_flood"`).
  - `n_bootstrap: int = 2000`: Number of stochastic residual bootstrap iterations.
- **Returns:**
  - `forecast: Dict[str, Any]`: Median projected domestic production, apparent consumption, shortfall, and 95% confidence intervals.
- **Internal Logic:**
  1. Fits ordinary least squares on historical IMYB 2018–2023 data: $\\ln(Y_t) = \\hat{\\beta}_0 + \\hat{\\beta}_1 t$.
  2. Calculates historical residuals: $e_t = \\ln(Y_t) - \\hat{\\ln(Y_t)}$.
  3. For $b = 1, \\dots, 2000$:
     - Samples residuals with replacement: $e_{t+h}^{*(b)} \\sim \\text{Uniform}(\\{e_1, \\dots, e_T\\})$.
     - Generates future trajectory: $Y_{t+h}^{*(b)} = \\exp\\left( \\hat{\\beta}_0 + \\hat{\\beta}_1(t+h) + e_{t+h}^{*(b)} \\right)$.
  4. Applies scenario modifiers:
     - `"shaft_expansion"`: Multiplies MOIL production share by 1.25.
     - `"monsoon_flood"`: Imposes a 35% supply curtailment in Year 2, recovering over 3 years.
  5. Computes Apparent Consumption:
     $$\\text{Apparent Consumption} = \\text{Domestic Production} + \\text{Imports} - \\text{Exports}$$
  6. Calculates steel-sector shortfall: $\\max(0, \\text{Consumption} - \\text{Production})$.
'''

if __name__ == "__main__":
    print(f"Part 4 length: {len(get_part4())} characters")
