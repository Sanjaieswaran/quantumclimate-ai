import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import subprocess
import skops.io as sio
import torch
from safetensors.torch import load_file
import plotly.express as px
# Hotfix for SHAP 0.41.0 with NumPy 1.24+
if not hasattr(np, 'bool'):
    np.bool = bool
import shap
import matplotlib.pyplot as plt
import datetime
import folium
import streamlit.components.v1 as components
import pennylane as qml

from src.pipeline.registry import ModelRegistry

def check_model_status():
    """Checks the local model registry to see which artifacts are available."""
    registry = ModelRegistry()
    trained = []
    if os.path.exists(registry.models_dir):
        for f in os.listdir(registry.models_dir):
            if f.endswith(".metadata.json"):
                trained.append(f.replace(".metadata.json", ""))
    return trained

def log_prediction(model_name, prob, risk, conf):
    """Logs predictions for persistence."""
    hist_file = "prediction_history.csv"
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_row = pd.DataFrame([{
        "Timestamp": timestamp,
        "Model": model_name,
        "Probability": f"{prob:.4f}",
        "Risk": risk,
        "Confidence": conf
    }])
    if os.path.exists(hist_file):
        new_row.to_csv(hist_file, mode='a', header=False, index=False)
    else:
        new_row.to_csv(hist_file, mode='w', header=True, index=False)

def render_home():
    st.title("Welcome to QuantumClimate AI ⚛️🌍")
    st.markdown("### A Hybrid Quantum-Classical Decision Support System for Climate Risk Analysis")
    st.markdown("---")
    st.write("This platform integrates classical machine learning and advanced quantum computing (via PennyLane) to evaluate and predict climate-driven disasters, focusing currently on **Flood Risk Prediction**.")
    
    trained_models = check_model_status()
    st.markdown("#### Real-time System Analytics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Available Models", f"{len(trained_models)} Models")
    col2.metric("Quantum Embeddings", "Angle (Configured)")
    col3.metric("System Status", "Live" if trained_models else "Awaiting Training")
    
    st.info("Navigate using the sidebar to explore data, train models, and view quantum circuits.")

def render_climate_dashboard():
    st.title("🌍 Climate Dashboard")
    st.write("Explore historical climate trends and distributions via interactive Plotly visualizations.")
    
    data_path = "datasets/feature_store/india_nasa_power.parquet"
    if not os.path.exists(data_path):
        st.error("Dataset not found. Please run the orchestration pipeline first.")
        return
        
    df = pd.read_parquet(data_path)
    
    # Check for Date column, if missing, create a dummy time index
    if 'Date' not in df.columns:
        df['Date'] = pd.date_range(start='1/1/2010', periods=len(df), freq='D')
    else:
        df['Date'] = pd.to_datetime(df['Date'])
        
    df = df.sort_values('Date')
    
    st.subheader("Time-Series Trends")
    df['Temp_Rolling_7D'] = df['temperature'].rolling(window=7).mean()
    
    fig1 = px.line(df, x='Date', y=['temperature', 'Temp_Rolling_7D'], 
                   title="Temperature Trend with 7-Day Rolling Average")
    st.plotly_chart(fig1, use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        fig2 = px.line(df, x='Date', y='precipitation', title="Rainfall Trend (mm)")
        st.plotly_chart(fig2, use_container_width=True)
    with col2:
        fig3 = px.line(df, x='Date', y='humidity', title="Humidity Trend (%)")
        st.plotly_chart(fig3, use_container_width=True)
        
    st.subheader("Distributions")
    col3, col4 = st.columns(2)
    with col3:
        fig4 = px.histogram(df, x='wind_speed', title="Wind Speed Distribution", nbins=30)
        st.plotly_chart(fig4, use_container_width=True)
    with col4:
        fig5 = px.histogram(df, x='humidity', title="Humidity Distribution", nbins=30)
        st.plotly_chart(fig5, use_container_width=True)

def render_geospatial_analytics():
    st.title("🗺️ Geospatial Analytics")
    
    st.info("🟢 Spatial Engine Mode: Folium Map rendered using genuine coordinates from geospatial vector data.")
    
    data_path = "datasets/spatial_features.geojson"
    if not os.path.exists(data_path):
        st.error("Spatial dataset not found. Please run the data generator.")
        return
        
    try:
        from src.spatial.engine import SpatialEngine
        engine = SpatialEngine()
        gdf = engine.load_vectors(data_path)
    except Exception as e:
        st.error(f"Failed to load spatial engine: {e}")
        return
    
    # Calculate center dynamically
    center_lon, center_lat = gdf.geometry.x.mean(), gdf.geometry.y.mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=5)
    
    for idx, row in gdf.iterrows():
        color = "red" if row.get("flood_risk", 0) == 1 else "blue"
        folium.CircleMarker(
            location=[row.geometry.y, row.geometry.x],
            radius=6,
            popup=f"Loc ID: {row.get('location_id', idx)}<br>Temp: {row.get('temperature', 0):.1f}°C<br>Rain: {row.get('precipitation', 0):.1f}mm",
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7
        ).add_to(m)
        
    components.html(m._repr_html_(), height=500)
    st.info("🔴 Red dots indicate historical flood risk hotspots; 🔵 Blue dots indicate normal conditions.")

def render_dataset_explorer():
    st.title("📊 Dataset Explorer")
    data_path = "datasets/feature_store/india_nasa_power.parquet"
    if os.path.exists(data_path):
        df = pd.read_parquet(data_path)
        st.dataframe(df.head(100), use_container_width=True)
        st.caption(f"Showing first 100 rows. Total records: {len(df)}")
    else:
        st.warning("No dataset cached. Run the pipeline with `--download` or click Train Models.")

def render_classical_ai():
    st.title("🤖 Classical AI Training")
    st.write("Train baseline classical models to establish a benchmark.")
    
    trained_models = [m for m in check_model_status() if "Hybrid" not in m]
    if trained_models:
        st.success(f"Classical Artifacts Ready: {', '.join(trained_models)}")
    else:
        st.warning("No classical models currently trained.")
        
    if st.button("Train Classical Pipeline", use_container_width=True):
        with st.spinner("Executing orchestration pipeline..."):
            try:
                result = subprocess.run(["python", "src/run_pipeline.py", "--train"], capture_output=True, text=True, check=True)
                st.success("Pipeline executed successfully! Artifacts written to Model Registry.")
                with st.expander("View Training Logs"):
                    st.code(result.stdout)
            except subprocess.CalledProcessError as e:
                st.error("Pipeline execution failed.")
                with st.expander("View Error Logs"):
                    st.code(e.stderr)

def render_quantum_ai():
    st.title("⚛️ Quantum AI Training")
    st.write("Configure and train the Hybrid Quantum Neural Network.")
    
    trained_models = [m for m in check_model_status() if "Hybrid" in m]
    if trained_models:
        st.success("Hybrid Quantum Artifact Ready: Hybrid_Quantum_VQC")
        
    st.markdown("### Circuit Configuration")
    col1, col2 = st.columns(2)
    with col1:
        qubits = st.slider("Number of Qubits", 2, 10, 4)
        depth = st.slider("Circuit Depth (Layers)", 1, 5, 2)
    with col2:
        embedding = st.selectbox("Embedding Strategy", ["Angle", "Amplitude", "Basis"])
        entanglement = st.selectbox("Entanglement Strategy", ["Basic", "Strong"])
        
    if st.button("Initialize & Visualize Quantum Circuit"):
        st.write("#### Quantum Circuit Representation")
        try:
            from src.quantum_models.vqc import VariationalQuantumCircuit
            vqc = VariationalQuantumCircuit(qubits, depth, entanglement.lower())
            circuit_str = vqc.visualize_circuit(np.zeros(qubits), np.zeros(vqc.get_weight_shape()))
            st.text(circuit_str)
            st.success(f"Initialized {qubits}-qubit VQC with {embedding} embedding.")
        except Exception as e:
            st.error(f"Failed to draw circuit: {e}")

def render_model_comparison():
    st.title("⚖️ Model Comparison")
    st.write("Evaluating Quantum vs Classical trade-offs dynamically from the Model Registry.")
    
    registry = ModelRegistry()
    data = []
    if os.path.exists(registry.models_dir):
        for f in os.listdir(registry.models_dir):
            if f.endswith(".metadata.json"):
                with open(os.path.join(registry.models_dir, f), 'r') as file:
                    meta = json.load(file)
                    metrics = meta.get("evaluation_metrics", {})
                    data.append({
                        "Model": meta.get("model_name", "Unknown"),
                        "Accuracy": metrics.get("accuracy", 0.0),
                        "Precision": metrics.get("precision", 0.0),
                        "Recall": metrics.get("recall", 0.0),
                        "F1_Score": metrics.get("f1_score", 0.0),
                        "ROC_AUC": metrics.get("roc_auc", 0.0),
                        "Trained_At": meta.get("trained_at", "N/A")[:16]
                    })
    
    if data:
        df = pd.DataFrame(data).sort_values(by="F1_Score", ascending=False)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No models evaluated yet. Please train models first.")

def render_explainability():
    st.title("🔍 Explainability (XAI)")
    st.write("Estimating the contribution of each climate feature through SHAP.")
    
    trained_models = check_model_status()
    if not trained_models:
        st.warning("Please train models first.")
        return
        
    model_choice = st.selectbox("Select Model for Explanation", trained_models)
    
    if st.button("Generate SHAP Explanation", type="primary"):
        with st.spinner("Calculating feature attributions (this may take a moment for Quantum models)..."):
            try:
                registry = ModelRegistry()
                unknown_types = sio.get_untrusted_types(file="models/preprocessor.skops")
                preprocessor = sio.load("models/preprocessor.skops", trusted=unknown_types)
                
                is_quantum = "Hybrid" in model_choice
                if is_quantum:
                    st.info("Quantum explanations using DeepExplainer active.")
                    from src.quantum_models.hybrid_model import HybridQuantumModel
                    state_dict, meta = registry.load_model(model_choice, is_pytorch=True)
                    model = HybridQuantumModel(input_dim=meta['feature_count'], num_qubits=4, num_layers=2)
                    model.load_state_dict(state_dict)
                    model.eval()
                else:
                    model, meta = registry.load_model(model_choice, is_pytorch=False)
                    
                df = pd.read_parquet("datasets/feature_store/india_nasa_power.parquet").dropna()
                X = df.drop(columns=['flood_risk', 'Date'], errors='ignore')
                X_sample = X.sample(min(100, len(X)), random_state=42)
                X_processed = preprocessor.transform(X_sample)
                
                shap_values_to_plot = None
                
                if is_quantum:
                    # PyTorch DeepExplainer requires tensors
                    X_tensor = torch.tensor(X_processed, dtype=torch.float32)
                    # We need a background dataset
                    background = torch.tensor(preprocessor.transform(X.sample(50, random_state=42)), dtype=torch.float32)
                    explainer = shap.DeepExplainer(model, background)
                    shap_values = explainer.shap_values(X_tensor)
                    shap_values_to_plot = shap_values
                else:
                    if "Forest" in model_choice or "Boost" in model_choice:
                        explainer = shap.TreeExplainer(model)
                    else:
                        background = shap.sample(X_processed, 25)
                        explainer = shap.KernelExplainer(model.predict, background)
                    
                    shap_values = explainer.shap_values(X_processed)
                    # Handle binary classification shapes (some models return list for classes)
                    if isinstance(shap_values, list): 
                        shap_values_to_plot = shap_values[1]
                    elif shap_values.ndim == 3: # Some models like RandomForest in newer scikit-learn
                        shap_values_to_plot = shap_values[:, :, 1]
                    else:
                        shap_values_to_plot = shap_values
                
                st.subheader("SHAP Summary Plot")
                plt.clf()
                shap.summary_plot(shap_values_to_plot, X_processed, feature_names=X.columns, show=False, color_bar=False)
                st.pyplot(plt.gcf())
                
                st.subheader("SHAP Bar Plot (Global Importance)")
                plt.clf()
                shap.summary_plot(shap_values_to_plot, X_processed, feature_names=X.columns, plot_type="bar", show=False)
                st.pyplot(plt.gcf())
                
            except Exception as e:
                st.error(f"Failed to generate SHAP plots: {e}")

def render_live_prediction():
    st.title("🚨 Live Disaster Prediction")
    st.write("Input current climate readings to estimate imminent flood risk.")
    
    col1, col2, col3, col4 = st.columns(4)
    temp = col1.number_input("Temperature (°C)", value=25.0)
    rain = col2.number_input("Precipitation (mm)", value=0.0)
    hum = col3.number_input("Humidity (%)", value=60.0)
    wind = col4.number_input("Wind Speed", value=10.0)
    
    trained_models = check_model_status()
    model_choice = st.selectbox("Select Model for Inference", trained_models if trained_models else ["No Models Available"])
    
    # Model Info Panel
    if model_choice and model_choice != "No Models Available":
        try:
            with open(os.path.join(ModelRegistry().models_dir, f"{model_choice}.metadata.json"), 'r') as f:
                meta = json.load(f)
            st.caption(f"**Model Info**: Dataset: {meta.get('dataset', 'N/A')} | Trained: {meta.get('trained_at', 'N/A')[:16]} | F1: {meta.get('evaluation_metrics', {}).get('f1_score', 'N/A')}")
        except Exception:
            pass
    
    if st.button("Predict Risk", type="primary", use_container_width=True):
        if not trained_models:
            st.error("Please train models first.")
            return
            
        with st.spinner("Running inference via PredictionInterface..."):
            try:
                registry = ModelRegistry()
                unknown_types = sio.get_untrusted_types(file="models/preprocessor.skops")
                preprocessor = sio.load("models/preprocessor.skops", trusted=unknown_types)
                
                is_quantum = "Hybrid" in model_choice
                if is_quantum:
                    from src.quantum_models.hybrid_model import HybridQuantumModel
                    state_dict, meta = registry.load_model(model_choice, is_pytorch=True)
                    model = HybridQuantumModel(input_dim=meta['feature_count'], num_qubits=meta['quantum']['qubits'], num_layers=meta['quantum']['circuit_depth'])
                    model.load_state_dict(state_dict)
                    model.eval()
                else:
                    model, meta = registry.load_model(model_choice, is_pytorch=False)
                
                from src.dashboard.prediction_interface import PredictionInterface
                pi = PredictionInterface(preprocessor, model)
                raw_input = {
                    "temperature": temp,
                    "precipitation": rain,
                    "humidity": hum,
                    "wind_speed": wind
                }
                
                result = pi.predict_risk(raw_input)
                
                if result['risk_level'] == "High":
                    st.error(f"Prediction: {result['risk_level']} Flood Risk Detected (Probability: {result['probability']:.2f})")
                elif result['risk_level'] == "Moderate":
                    st.warning(f"Prediction: {result['risk_level']} Flood Risk Detected (Probability: {result['probability']:.2f})")
                else:
                    st.success(f"Prediction: {result['risk_level']} Flood Risk (Probability: {result['probability']:.2f})")
                    
                st.info(f"Model Confidence: {result['confidence']}")
                
                # Append to prediction history
                log_prediction(model_choice, result['probability'], result['risk_level'], result['confidence'])
                
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    # Display Prediction History
    st.markdown("---")
    st.subheader("Prediction History")
    if os.path.exists("prediction_history.csv"):
        history_df = pd.read_csv("prediction_history.csv")
        st.dataframe(history_df.tail(10), use_container_width=True)
    else:
        st.caption("No prediction history yet.")

def render_reports():
    st.title("📄 Reports Generation")
    st.write("Export metrics, metadata, and insights for stakeholders.")
    
    registry = ModelRegistry()
    data = []
    if os.path.exists(registry.models_dir):
        for f in os.listdir(registry.models_dir):
            if f.endswith(".metadata.json"):
                with open(os.path.join(registry.models_dir, f), 'r') as file:
                    data.append(json.load(file))
                    
    if not data:
        st.warning("No models evaluated yet. Please train models first.")
        return
        
    # Generate CSV Metrics
    flat_data = []
    for meta in data:
        row = {"Model": meta.get("model_name")}
        row.update(meta.get("evaluation_metrics", {}))
        flat_data.append(row)
    csv_df = pd.DataFrame(flat_data)
    csv_str = csv_df.to_csv(index=False)
    
    # Generate JSON Metadata
    json_str = json.dumps(data, indent=4)
    
    # Generate Markdown Summary
    md_str = "# QuantumClimate AI Executive Summary\n\n"
    md_str += f"**Report Generated**: {datetime.datetime.now().strftime('%Y-%m-%d')}\n\n"
    md_str += "## Evaluated Models\n"
    for row in flat_data:
        md_str += f"- **{row['Model']}**: Accuracy = {row.get('accuracy', 'N/A')}, F1 = {row.get('f1_score', 'N/A')}\n"
        
    st.markdown("### Download Artifacts")
    col1, col2, col3 = st.columns(3)
    
    col1.download_button(
        label="Download Metrics (CSV)",
        data=csv_str,
        file_name="model_metrics.csv",
        mime="text/csv",
        use_container_width=True
    )
    
    col2.download_button(
        label="Download Metadata (JSON)",
        data=json_str,
        file_name="experiment_metadata.json",
        mime="application/json",
        use_container_width=True
    )
    
    col3.download_button(
        label="Download Report (Markdown)",
        data=md_str,
        file_name="executive_report.md",
        mime="text/markdown",
        use_container_width=True
    )

def render_about():
    st.title("ℹ️ About QuantumClimate AI")
    st.markdown("""
    **Research Question:** 
    > Can hybrid quantum feature representations improve climate-based flood risk prediction compared with classical machine learning models when evaluated on publicly available climate datasets?
    
    **Architecture Overview:** 
    - **Classical Preprocessing**: Scikit-Learn Pipelines
    - **Quantum Feature Maps & VQCs**: PennyLane
    - **Hybrid Optimization**: PyTorch
    """)
