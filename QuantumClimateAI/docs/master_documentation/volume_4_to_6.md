# VOLUME 4: MACHINE LEARNING

## 1. Classical Models
QuantumClimate AI uses classical ML as a highly rigorous benchmark.
- **Logistic Regression**: Serves as the linear baseline.
- **Random Forest (RF)**: An ensemble of decision trees. Exceptionally robust to outliers and does not require extensive scaling.
- **Gradient Boosting (GBM) & XGBoost / LightGBM**: Sequentially optimized trees minimizing residual errors. Often the state-of-the-art for tabular data.
- **Support Vector Machines (SVM)**: Effective in high-dimensional feature spaces using RBF kernels.
- **Multi-Layer Perceptron (MLP)**: Classical deep neural network.

## 2. Selection Rationale & Hyperparameters
- **Why Chosen**: Decision trees natively handle non-linear spatial boundaries. However, they struggle to model entangled distant atmospheric variables.
- **Hyperparameters**: Tuned via Optuna (planned). Standard Random Forest uses `n_estimators=100`, `max_depth=None`, and `class_weight='balanced'`.

## 3. Evaluation & Metrics
Predicting floods is an imbalanced classification problem (floods are rare). Accuracy is a deceptive metric.
- **Precision**: How many predicted floods were actual floods?
- **Recall**: Out of all actual floods, how many did we predict?
- **F1-Score**: Harmonic mean of Precision and Recall. $F1 = 2 \cdot \frac{Precision \cdot Recall}{Precision + Recall}$
- **False Negative Analysis**: The ultimate metric. A False Negative (predicting safety when a flood occurs) is catastrophic. Class weights are aggressively skewed to penalize False Negatives.

## 4. Cross Validation and Calibration
Spatial data is highly autocorrelated. Standard K-Fold CV causes data leakage (e.g., adjacent pixels in training and test sets). We utilize **Spatial Block Cross-Validation** to ensure the model generalizes to geographically distinct unseen regions. Models output probabilities which are calibrated using Platt Scaling to represent true probabilistic confidence.

---

# VOLUME 5: QUANTUM MACHINE LEARNING

## 1. Quantum Computing Basics
Unlike classical bits, **Qubits** exist in a state of superposition, represented mathematically on the **Bloch Sphere** by two angles ($\theta, \phi$). Multiple qubits can be **entangled**, meaning their states are mathematically inseparable. Upon **measurement**, the wave function collapses to classical 0s and 1s.

## 2. Parameterized Quantum Circuits (VQCs)
A Variational Quantum Circuit uses parameterized rotation gates (e.g., $R_X(\theta)$) as its "weights". These angles are optimized via classical backpropagation.

## 3. Embedding Strategies
Data must be embedded into the quantum state.
- **Angle Embedding**: $x_i \rightarrow R_Y(x_i)$. Simple, but requires $N$ qubits for $N$ features.
- **Amplitude Embedding**: Encodes data into the amplitude of the wavefunction. An $N$-qubit system can encode $2^N$ features. A 4-qubit system encodes 16 features.

## 4. The TorchLayer and PyTorch Integration
PennyLane allows a quantum circuit to be wrapped in a `TorchLayer`. This means PyTorch treats the quantum circuit identically to a standard `nn.Linear` layer, seamlessly executing the forward and backward passes.

## 5. Quantum Gradients: Parameter Shift Rule
How do you calculate the derivative of a physical quantum state? The Parameter Shift Rule proves that for Pauli-generated gates:
$\frac{\partial f}{\partial \theta} = \frac{f(\theta + \frac{\pi}{2}) - f(\theta - \frac{\pi}{2})}{2}$
This allows precise, exact gradients without finite-difference approximations.

## 6. The Tensor Shape Bug (Resolved)
**Root Cause**: In early iterations, the batch dimension returned by PennyLane conflicted with PyTorch's expected matrix dimensions (e.g., expecting `[batch_size, out_features]` but receiving `[out_features]`).
**Solution**: Carefully tracking `features.shape[-1]` and explicitly unsqueezing the measurement tensor to ensure batch compatibility across the `TorchLayer`.

## 7. Computational Complexity
- **Advantages**: Theoretically exponentially large feature spaces can be explored.
- **Limitations (NISQ Era)**: The Noisy Intermediate-Scale Quantum era limits circuit depth due to decoherence. Simulating circuits on classical CPUs requires $O(2^N)$ memory, strictly limiting experiments to ~10 qubits.

---

# VOLUME 6: SPATIAL ENGINE

## 1. Core Architecture
The Spatial Engine is a facade protecting the ML pipeline from the inherent complexities of GIS.
- **RasterIO**: Handles gridded pixel I/O (GeoTIFFs).
- **GeoPandas**: Extends `pandas` with a `geometry` column for vector processing.
- **Shapely**: Executes geometric algorithms (Intersections, Buffers).
- **PyProj**: Executes Coordinate Reference System translations.

## 2. Coordinate Systems & EPSG
- **EPSG:4326 (WGS84)**: Standard GPS coordinates (degrees). Useless for physical measurements (area, distance) because the distance between degrees shrinks at the poles.
- **UTM**: Universal Transverse Mercator. Projects the spherical earth onto flat localized zones using meters. The Spatial Engine uses `estimate_utm_crs()` dynamically to guarantee physical accuracy.

## 3. Spatial Aggregation & Zonal Statistics
Using `rasterstats`, the engine overlays a vector polygon (e.g., a city boundary) onto a raster grid (e.g., temperature map). It identifies intersecting pixels, applies a mask, and calculates the requested mathematical array operations (`mean`, `max`, `std`).

## 4. Spatial Indexing
Searching a database of polygons to see which one intersects a point is $O(N)$. By building an **R-Tree** (Bounding Box Hierarchy) via `GeoPandas.sindex`, the complexity is reduced to $O(\log N)$, allowing real-time spatial joins.

## 5. Real Dashboard Mapping
Prior to this implementation, synthetic `np.random` locations were generated to render the Streamlit UI. The Spatial Engine allows dynamic parsing of true GeoJSON boundaries, plotting real geometries onto Folium Maps accurately. Fake coordinates were eradicated to ensure research validity and production readiness.
