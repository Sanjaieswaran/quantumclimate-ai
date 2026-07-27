# 🌍 QuantumClimate AI

> **Hybrid Quantum-Classical Decision Support System for Climate-Driven Flood Risk Prediction**

QuantumClimate AI is a research-oriented platform that combines **Quantum Machine Learning (QML)** and **Classical Machine Learning** to predict climate-driven flood risk using real-world climate and geospatial data. The project explores how hybrid quantum-classical models can complement traditional AI techniques while providing explainable and scalable predictions.

---

## 🚀 Project Overview

Climate change has significantly increased the frequency and intensity of flood events worldwide. Traditional machine learning models provide strong predictive performance, but Quantum Machine Learning introduces new possibilities for modelling complex feature spaces.

QuantumClimate AI was developed to investigate this potential through a modular platform that integrates:

* Hybrid Quantum-Classical Machine Learning
* Classical ML benchmarking
* Geospatial analytics
* Explainable AI
* Secure model management
* Interactive web dashboard
* REST API deployment

---

## ✨ Features

* ⚛️ Hybrid Quantum-Classical Neural Network using PennyLane & PyTorch
* 🤖 Classical ML models

  * Logistic Regression
  * Random Forest
  * Gradient Boosting
  * Support Vector Machine (SVM)
  * Multi-Layer Perceptron (MLP)
* 🌦️ Climate data integration (NASA POWER)
* 🗺️ Geospatial feature engineering with GeoPandas & RasterIO
* 📊 Interactive Streamlit dashboard
* ⚡ FastAPI inference service
* 🔍 Explainable AI using SHAP
* 🔒 Secure model registry with artifact integrity verification
* 🧩 Modular software architecture
* 🧪 Automated testing support

---

# 🏗 Project Architecture

```text
                Climate Data
            (NASA POWER / ERA5)
                     │
                     ▼
            Data Preprocessing
                     │
                     ▼
        Geospatial Feature Engineering
                     │
                     ▼
          Feature Engineering Pipeline
                     │
      ┌──────────────┴──────────────┐
      │                             │
      ▼                             ▼
Classical ML Models        Quantum ML Model
      │                             │
      └──────────────┬──────────────┘
                     ▼
          Model Evaluation & SHAP
                     │
                     ▼
             Model Registry
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
     FastAPI API         Streamlit Dashboard
```

---

# 🛠 Tech Stack

| Category        | Technologies        |
| --------------- | ------------------- |
| Programming     | Python              |
| Quantum ML      | PennyLane, PyTorch  |
| Classical ML    | Scikit-learn        |
| Backend         | FastAPI             |
| Dashboard       | Streamlit           |
| Geospatial      | GeoPandas, RasterIO |
| Explainability  | SHAP                |
| Deployment      | Docker              |
| Version Control | Git & GitHub        |

---

# 📂 Project Structure

```text
QuantumClimateAI/
│
├── config/
├── configs/
├── datasets/
├── docs/
├── models/
├── src/
│   ├── api/
│   ├── dashboard/
│   ├── preprocessing/
│   ├── quantum_models/
│   ├── classical_models/
│   ├── evaluation/
│   ├── spatial/
│   └── utils/
│
├── tests/
├── streamlit_app.py
├── Dockerfile
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/Sanjaieswaran/quantumclimate-ai.git

cd quantumclimate-ai
```

Create a virtual environment

```bash
python -m venv venv
```

Activate it

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

Run the Streamlit dashboard

```bash
streamlit run streamlit_app.py
```

Run the FastAPI server

```bash
uvicorn src.api.main:app --reload
```

---

# 📈 Machine Learning Models

Classical Models

* Logistic Regression
* Random Forest
* Gradient Boosting
* Support Vector Machine
* Multi-Layer Perceptron

Quantum Model

* Variational Quantum Classifier (VQC)
* Hybrid Quantum Neural Network

---

# 🌍 Data Sources

* NASA POWER Climate Dataset
* ERA5 Reanalysis Dataset
* Spatial GeoJSON Features

---

# 📊 Explainable AI

The project integrates SHAP (SHapley Additive Explanations) to improve model transparency by:

* Feature importance analysis
* Local prediction explanations
* Global model interpretation

---

# 🔒 Security Features

* Model artifact verification
* Secure model registry
* Configuration validation
* Data schema validation

---

# 🧪 Testing

Run all tests

```bash
pytest
```

---

# 🚀 Future Enhancements

* Real-time weather data integration
* Satellite imagery support
* Multi-hazard prediction
* Cloud deployment
* Distributed training
* Quantum hardware execution
* Advanced spatial intelligence
* CI/CD automation

---

# 📸 Screenshots

> Add screenshots of:

* Dashboard
* Prediction Interface
* SHAP Explanation
* Model Comparison
* Architecture Diagram

---

# 🤝 Contributing

Contributions, feature requests, and suggestions are welcome.

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Open a Pull Request

---

# 📄 License

This project is licensed under the MIT License.

---

# 👨‍💻 Author

**Sanjaieswaran**

B.Tech Artificial Intelligence & Data Science

Passionate about Artificial Intelligence, Quantum Machine Learning, Climate Analytics, and Intelligent Decision Support Systems.

---

## ⭐ Support

If you found this project useful, consider giving it a **⭐ Star** on GitHub. It helps others discover the project and supports future development.
