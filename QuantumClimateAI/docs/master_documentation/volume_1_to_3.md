# QUANTUMCLIMATE AI: COMPLETE ENGINEERING DOCUMENTATION

---

# VOLUME 1: PROJECT OVERVIEW

## 1. Executive Summary
QuantumClimate AI is an end-to-end Hybrid Quantum-Classical Climate Intelligence Platform. It bridges the chasm between experimental Quantum Machine Learning (QML) and production-grade Geospatial AI. By establishing a robust Spatial Engine to process raw Earth Observation (EO) data into statistically dense ML features, the platform evaluates whether Variational Quantum Circuits (VQCs) offer representational advantages over classical baselines (e.g., Gradient Boosting) in highly non-linear, multi-dimensional climate systems. Crucially, the platform demonstrates a zero-trust cryptographic ML architecture, neutralizing the arbitrary code execution vulnerabilities inherent to standard Python ML deployments.

## 2. Project Vision
To construct the definitive reference architecture for integrating Quantum Machine Learning into enterprise Geospatial Decision Support Systems, establishing a standard for absolute ML artifact security and rigorous spatial geometry management.

## 3. Problem Statement
Current state-of-the-art climate models (like ECMWF's SEAS5) and classical AI models struggle to generalize local extreme weather events (such as flash floods) from global atmospheric predictors due to the "curse of dimensionality" and complex atmospheric teleconnections. Simultaneously, quantum research is bottlenecked by a severe "deployment gap"—researchers lack the MLOps engineering knowledge to connect geospatial data streams to quantum circuits securely and reliably.

## 4. Industry Background
The geospatial AI sector relies heavily on convolutional architectures (U-Net, ResNet) applied to rasterized data. However, analyzing tabular temporal-spatial extractions (Zonal Statistics) often yields faster, more interpretable results for policy-makers. Unfortunately, integrating quantum logic into these mature tabular pipelines remains an academic exercise, rarely engineered for production SLA environments.

## 5. Climate Change Problem
Anthropogenic climate change has amplified the frequency and severity of extreme hydrological events. Non-stationary climate drivers mean historical baseline data is increasingly unreliable. AI models must dynamically learn emerging correlations between disparate atmospheric variables (e.g., how anomalous sea-surface temperatures in the Pacific dictate monsoon intensity in the Indian subcontinent).

## 6. Flood Prediction Challenges
1. **Spatio-Temporal Entanglement**: Flood events are delayed responses to rainfall, soil saturation, and upstream catchment dynamics.
2. **False Negative Catastrophe**: In predictive classification, failing to predict a flood (False Negative) costs human lives and billions in damages. Models must be heavily penalized for FNs.
3. **Data Dimensionality**: Earth Observation grids generate petabytes of data; extracting relevant signal without overwhelming the model requires precise spatial feature engineering.

## 7. Current Solutions
- **Physics-based Hydrological models (e.g., SWAT, HEC-RAS)**: Highly accurate but computationally expensive and require massive parameter calibration.
- **Classical AI (Random Forests, LSTMs)**: Fast inference but often act as black boxes and struggle with the extreme correlations of thousands of spatial features.

## 8. Research Gap
No open-source platform successfully combines:
1. Automated, CRS-aware extraction of satellite GeoTIFF data.
2. Integration of those spatial features directly into PyTorch-backed PennyLane VQCs.
3. Cryptographically sealed artifact registries that prevent supply-chain poisoning.

## 9. Research Motivation
Can the Hilbert space representation within a Variational Quantum Circuit capture the complex, non-linear atmospheric teleconnections better than classical dense neural layers? Can this be deployed safely in a REST API?

## 10. Research Objectives
- **O1**: Engineer a purely decoupled `SpatialEngine` utilizing GDAL/RasterIO.
- **O2**: Train and benchmark a Hybrid QNN against LightGBM and Random Forests.
- **O3**: Eliminate `pickle` vulnerabilities using Ed25519 cryptography and `safetensors`.
- **O4**: Expose all features via asynchronous FastAPI endpoints and interactive Streamlit UIs.

## 11. Project Scope
The scope encompasses data engineering (GeoTIFF/NetCDF), spatial processing, classical and quantum model orchestration, security tracking, and API serving. Real-time streaming (Kafka) and physical Quantum Processing Unit (QPU) execution are currently out of scope (simulated on CPU).

## 12. Project Limitations
- **Quantum Hardware**: Currently simulated on classical CPUs (`default.qubit`), limiting the model to a maximum of ~8-12 qubits before memory constraints cause exponentially slow training epochs.
- **Geospatial Processing**: Single-threaded. While RasterIO is highly optimized, massive planetary-scale spatial joins require distributed computing (e.g., Apache Sedona / Dask) not yet implemented.

## 13. Expected Outcomes
1. A reproducible scientific framework comparing Classical vs. Quantum generalization on spatial data.
2. A deployment-ready codebase adhering to SOLID principles and Clean Architecture.

## 14. Innovation
- **Cryptographic Model Registry**: A zero-trust paradigm applying SHA256 checksums and digital signatures to ML binaries.
- **Seamless Geo-to-Quantum Pipeline**: Direct translation of `geopandas` topological features into quantum probability amplitudes.

## 15. Unique Selling Points
- **Uncompromising Security**: Mitigates CVE-2024-37065 (Joblib ACE) natively.
- **Spatial Integrity**: Dynamically calculates UTM projections to guarantee metric accuracy over WGS84 degree distortions.
- **Developer Experience (DX)**: 100% Pythonic, strict typing, fully documented API.

## 16. Business Applications
- **Insurance**: Parametric flood insurance pricing.
- **Agriculture**: Crop yield risk forecasting.
- **Disaster Response**: Resource allocation based on real-time probabilistic heatmaps.

## 17. Research Contributions
Provides the scientific community with an open-source template for scaling QML experiments into production-grade microservices without sacrificing experimental flexibility.

## 18. Project Evolution
Initially a prototype script using `pandas` and synthetic latitude/longitude logic clustered around a static point (London). It evolved by tearing down all hardcoded assumptions and rebuilding the system upon rigorous GIS algorithms (`shapely`, `pyproj`).

## 19. Architecture Evolution
**V1 (Prototype)**: `script.py` -> `joblib` -> Streamlit.
**V2 (Production)**: GeoTIFF -> `SpatialEngine` -> `FeatureGenerator` -> PyTorch/PennyLane -> `safetensors` + `Ed25519` -> `ModelRegistry` -> FastAPI.

## 20. Final Architecture
A Modular Monolith separated into Data, Compute, Control, and Serving planes, optimized for asynchronous inference and strict separation of concerns.

---

# VOLUME 2: SYSTEM ARCHITECTURE

## 1. Overview
QuantumClimate AI strictly adheres to the principles of Clean Architecture and SOLID. Dependency Injection (DI) is utilized heavily to decouple concrete implementations (like `RasterIO`) from business logic (like Feature Generation).

## 2. Layer By Layer Analysis

### 2.1 Presentation Layer (Streamlit)
**Why it exists**: Provides non-technical stakeholders (policy makers, insurers) a visual GUI to interact with complex spatial and quantum predictions.
**Coupling**: Loosely coupled to the API Layer (or internal Facades) via HTTP or injected service boundaries.

### 2.2 API Layer (FastAPI)
**Why it exists**: Serves the ML models to the outside world via high-performance ASGI REST endpoints.
**How it works**: Uses Pydantic schemas to strictly validate input payloads (e.g., enforcing valid GeoJSON properties).

### 2.3 Business Layer (Orchestration)
**Why it exists**: Manages the training and inference workflows. For instance, `run_pipeline.py` coordinates the ingestion of data, spatial feature generation, model training, and registry saving.

### 2.4 Pipeline Layer (Preprocessing)
**Why it exists**: Machine learning models require scaled, normalized, and imputed numeric arrays. The Pipeline layer utilizes `sklearn.pipeline.Pipeline` to guarantee that train-time statistical properties (mean, variance) are identical at inference time.

### 2.5 Data Layer (Sources)
**Why it exists**: Acts as an Adapter pattern connecting external satellite APIs (NASA POWER, ERA5) into standard `pandas` DataFrames.

### 2.6 Registry Layer (Model Registry)
**Why it exists**: To act as a secure vault for binary artifacts.
**Design**: Repository Pattern. The Registry handles disk I/O, hashing, and signature validation, abstracting the filesystem completely from the ML algorithms.

### 2.7 Spatial Layer (Engine)
**Why it exists**: GIS operations are computationally unique and error-prone. The `SpatialEngine` acts as a Facade pattern over `geopandas`, `rasterio`, and `pyproj`.

### 2.8 Quantum Layer
**Why it exists**: Encapsulates PennyLane VQCs and PyTorch hybrid classes. It hides the complexities of parameter-shift gradients and quantum measurement away from the standard training loop.

### 2.9 Security Layer
**Why it exists**: Cross-cutting concern applied at the Registry and API layers to prevent arbitrary code execution and unauthorized access.

### 2.10 Feature Store
**Why it exists**: Ensures reproducible ML. By versioning data into Parquet files with accompanying JSON metadata, data scientists can time-travel to exact dataset states.

## 3. Engineering Principles
- **SOLID**: 
  - *Single Responsibility*: `RasterProcessor` only loads and clips GeoTIFFs; `ZonalStatistics` only calculates aggregations.
  - *Open/Closed*: `BaseDataSource` allows adding new adapters (e.g., ISRO Bhuvan) without modifying existing ingestion logic.
  - *Dependency Inversion*: `SpatialEngine` takes an injected `SpatialCache` object rather than hardcoding memory management.
- **Modularity**: Code is structured by domain (`spatial`, `quantum_models`, `pipeline`).
- **Scalability**: The FastAPI layer is stateless and can be horizontally scaled infinitely behind a load balancer.
- **Maintainability**: Enforcement of type-hints, Docstrings, and extensive `pytest` suites ensures that future engineers can refactor confidently.

---

# VOLUME 3: DATA ENGINEERING

## 1. Historical Data Sources
- **NASA POWER**: Prediction Of Worldwide Energy Resources. Provides high-resolution meteorology (temperature, humidity, precipitation).
- **ERA5 (ECMWF)**: Global atmospheric reanalysis. Unrivaled for historical backtesting of extreme weather patterns.
- **NOAA / EM-DAT**: Used for historical verification of flood events (ground truth labels).
- *(Planned)*: Google Flood API, NASA LANCE, GloFAS, ISRO Bhuvan, HydroSense.

## 2. Data Acquisition & Validation
**How**: External APIs are polled via asynchronous `httpx` requests.
**Validation**: Payloads are piped through Pydantic. If a payload expects temperature to be bounded `[-50, 60]`, outliers trigger a `ValueError` or are automatically masked.

## 3. Geospatial Processing (Raster & Vector)
- **GeoTIFF**: Gridded pixel data (e.g., satellite imagery). `RasterIO` reads these as multi-dimensional numpy arrays.
- **NetCDF**: Similar to GeoTIFF but optimized for scientific time-series data.
- **Vector (GeoJSON/Shapefile)**: Points, Lines, Polygons representing administrative boundaries or river catchments.

## 4. Feature Engineering (Spatial & Temporal)
- **Spatial Aggregation (Zonal Statistics)**: We utilize `rasterstats`. It lays a vector polygon over a raster array and calculates the `mean`, `max`, or `sum` of the pixels falling inside the boundary.
- **CRS Transformation**: A geometric point is useless without a Coordinate Reference System. `pyproj` is used to validate CRS equality. `estimate_utm_crs()` dynamically reprojects degree-based WGS84 geometries into meter-based UTM geometries so that areas and perimeters can be calculated physically accurately.

## 5. Feature Store & Governance
Data is saved in Apache Parquet format.
- **Why Parquet?**: Columnar storage layout compresses numeric data vastly better than CSV and retains strict data types (e.g., `float32` vs `float64`), which is critical for PyTorch memory management.
- **Metadata & Lineage**: Every `.parquet` file generates a `.metadata.json` containing the SHA256 hash of the data, the exact bounding box, and the source API timestamp. This guarantees total reproducibility.
- **Drift Detection**: The system is designed to allow statistical monitoring of input distributions over time to alert engineers when satellite sensor decay affects model accuracy.
