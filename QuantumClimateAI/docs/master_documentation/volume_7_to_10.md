# VOLUME 7: BACKEND

## 1. FastAPI Architecture
The backend leverages FastAPI to construct an asynchronous, non-blocking ASGI microservice. 
- **Why Chosen**: Native Pydantic integration guarantees JSON payload validation instantly. Swagger/OpenAPI documentation is auto-generated, crucial for ML engineering teams collaborating with frontend developers.

## 2. Prediction Pipeline & Lifecycle
The API utilizes the `@asynccontextmanager` `lifespan` event. Upon server startup, the `ModelRegistry` securely decrypts and loads the `safetensors` ML models into a global state. 
- **Performance**: This prevents the devastating latency of loading a multi-megabyte PyTorch tensor graph from disk for every single inference request.

## 3. Cryptographic Serialization
- **Skops**: Used explicitly instead of `joblib`. It patches the infamous Python `pickle` vulnerability by inspecting the deserialization stream and rejecting arbitrary object instantiation via `get_untrusted_types()`.
- **Safetensors**: A zero-copy serialization format that is physically incapable of executing arbitrary code.

## 4. Middleware and Concurrency
The API employs strict Error Handling. If a user inputs impossible climate data (e.g., Rainfall = -10mm), the API instantly returns a 422 Unprocessable Entity. FastAPI leverages Python's `asyncio` to handle hundreds of concurrent requests, ensuring thread safety during inference graph execution.

---

# VOLUME 8: FRONTEND

## 1. Streamlit Dashboard
The frontend is constructed purely in Python via Streamlit. 
- **Why Chosen**: Allows Data Scientists to build interactive UIs without maintaining a parallel React/Node.js stack.

## 2. UI Flow and Widgets
1. **Geospatial Analytics Map**: Utilizes `streamlit-folium`. Real GeoJSON polygons are plotted, heavily leveraging Plotly for hover-tooltips detailing localized historical precipitation.
2. **Quantum Training Monitor**: Allows dynamic manipulation of Qubit counts and Circuit Depths, automatically triggering background Subprocess pipelines.
3. **Prediction History**: A tabular view tracking inference outcomes.

## 3. SHAP Explanations
Integrated seamlessly into the UI. The dashboard renders waterfall plots and summary beeswarm plots to provide interpretability for complex HQML decisions, directly addressing the "Black Box" criticism of AI in policy-making.

---

# VOLUME 9: SECURITY

## 1. Threat Model & Pickle Risks
**The Risk**: Standard Python ML relies on `pickle`. `pickle` is not just data; it is an execution language. A tampered `model.pkl` file can contain a payload that opens a reverse shell to an attacker the moment `pickle.load()` is called. 

## 2. Zero-Trust Architecture
QuantumClimate AI assumes the file system is compromised.
- **SHA256**: Generates a cryptographic checksum of the ML artifact. If one bit flips, the hash changes completely.
- **Ed25519 Signing**: The SHA256 hash is signed by a private asymmetric key (`Ed25519`). This prevents an attacker from simply swapping the file and updating the hash in the metadata. 
- **Registry Defense**: `verify()` ensures the signature mathematically matches the public key, the hash matches the file, and the schema matches Pydantic. Only then is it loaded.

## 3. Secrets Management
Currently, `.pem` keys are securely scoped via Unix file permissions. For enterprise deployment, these keys must be ingested securely via Environment Variables linked to HashiCorp Vault, AWS Secrets Manager, or Kubernetes Secrets.

---

# VOLUME 10: TESTING

## 1. PyTest Framework
Quality assurance is enforced via rigorous `pytest` execution. The suite is divided into logical boundaries covering spatial integrity, cryptography, and logic correctness.

## 2. Test Breakdown
- **Unit Tests**: Granular logic verification. Example: Injecting a tampered string into a cryptographic signature and asserting that `InvalidSignature` is raised instantly.
- **Spatial Tests**: Supplying self-intersecting "bowtie" polygons to the Spatial Engine and asserting that `ensure_geometry_valid()` repairs them via buffering.
- **Integration Tests**: *(Planned)* End-to-end execution of a GeoJSON payload through FastAPI, into the Spatial Engine, through the QNN, returning a 200 OK.

## 3. CI/CD & Coverage
All branches must pass automated testing before merging. Future implementations will configure GitHub Actions to block pull requests dropping below 90% test coverage or failing Ruff security linting.
