import streamlit as st
from src.dashboard.pages import (
    render_home, render_climate_dashboard, render_geospatial_analytics,
    render_dataset_explorer, render_classical_ai, render_quantum_ai,
    render_model_comparison, render_explainability, render_live_prediction,
    render_reports, render_about
)

st.set_page_config(
    page_title="QuantumClimate AI",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    st.sidebar.title("⚛️ QuantumClimate AI")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio("Navigation", [
        "🏠 Home",
        "🌍 Climate Dashboard",
        "🗺️ Geospatial Analytics",
        "📊 Dataset Explorer",
        "🤖 Classical AI",
        "⚛️ Quantum AI",
        "⚖️ Model Comparison",
        "🔍 Explainability",
        "🚨 Live Prediction",
        "📄 Reports",
        "ℹ️ About"
    ])
    
    st.sidebar.markdown("---")
    st.sidebar.info("A Hybrid Quantum-Classical Decision Support System for Climate Risk Analysis.")

    if page == "🏠 Home":
        render_home()
    elif page == "🌍 Climate Dashboard":
        render_climate_dashboard()
    elif page == "🗺️ Geospatial Analytics":
        render_geospatial_analytics()
    elif page == "📊 Dataset Explorer":
        render_dataset_explorer()
    elif page == "🤖 Classical AI":
        render_classical_ai()
    elif page == "⚛️ Quantum AI":
        render_quantum_ai()
    elif page == "⚖️ Model Comparison":
        render_model_comparison()
    elif page == "🔍 Explainability":
        render_explainability()
    elif page == "🚨 Live Prediction":
        render_live_prediction()
    elif page == "📄 Reports":
        render_reports()
    elif page == "ℹ️ About":
        render_about()

if __name__ == "__main__":
    main()
