# APPENDICES

## Appendix A: Folder Structure
```text
QuantumClimateAI/
├── src/
│   ├── api/                   # FastAPI endpoints and middleware
│   ├── classical_models/      # Scikit-Learn baselines
│   ├── dashboard/             # Streamlit UI
│   ├── data_sources/          # External API adapters
│   ├── pipeline/              # Model Registry and Auth
│   ├── quantum_models/        # PennyLane VQCs
│   ├── spatial/               # RasterIO and GeoPandas Facade
│   ├── utils/                 # Logging and Secrets
│   └── run_pipeline.py        # Orchestrator
├── tests/
├── datasets/
└── docs/
```

## Appendix B: Configuration Files
- `requirements.txt`: Strictly pinned dependencies to prevent environment drift.
- `.env`: (Untracked) Contains the `SECRET_KEY` and the `PRIVATE_KEY` for Ed25519 signing.

## Appendix C: Key Algorithms
**Geometry Buffering Algorithm**:
```python
def ensure_geometry_valid(gdf):
    invalid_mask = ~gdf.is_valid
    if invalid_mask.any():
        # Buffer(0) resolves self-intersections
        gdf.loc[invalid_mask, 'geometry'] = gdf[invalid_mask].geometry.buffer(0)
    return gdf
```

## Appendix D: Mathematics
**F1-Score**: 
$$F1 = 2 \cdot \frac{Precision \cdot Recall}{Precision + Recall}$$

**Parameter Shift Rule**:
$$\nabla_\theta f(\theta) = \frac{1}{2} \left[ f\left(\theta + \frac{\pi}{2}\right) - f\left(\theta - \frac{\pi}{2}\right) \right]$$

## Appendix E: Glossary
- **VQC**: Variational Quantum Circuit.
- **CRS**: Coordinate Reference System.
- **UTM**: Universal Transverse Mercator.
- **ACE**: Arbitrary Code Execution.
- **QPU**: Quantum Processing Unit.

## Appendix F: References
- Schuld, M. et al. (2018). *Evaluating analytic gradients on quantum hardware*.
- HuggingFace (2023). *Safetensors: Fast and Safe Tensor Serialization*.

## Appendix G: Lessons Learned
1. Never trust WGS84 for spatial joins; always dynamically reproject to UTM.
2. `pickle` is insecure by design. Standard ML tutorials propagate bad security practices.

## Appendix H: Engineering Decisions
- **Decision**: `skops` over `joblib`.
- **Rationale**: Immediate neutralization of deserialization supply-chain attacks.
- **Decision**: Decoupling GIS into a Facade.
- **Rationale**: Keeps FastAPI completely agnostic to complex numpy array masking logic.

## Appendix I: Known Issues
- `rasterstats` is single-threaded and struggles with global 1KM resolution datasets. Parallel implementation via `Dask` is required for extreme scale.
- Simulating PennyLane on standard CPUs causes Out-Of-Memory (OOM) errors past 15 qubits.

## Appendix J: Future Research
- Experimenting with **Amplitude Embedding** over **Angle Embedding** to compress 64 spatial features into just 6 qubits.
- Exploring Quantum Support Vector Machines (QSVM) as an alternative to VQCs.
