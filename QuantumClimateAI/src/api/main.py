from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import os
import skops.io as sio
import torch
from contextlib import asynccontextmanager

from src.utils.logger import get_logger
from src.pipeline.registry import ModelRegistry
from src.dashboard.prediction_interface import PredictionInterface
from src.quantum_models.hybrid_model import HybridQuantumModel

logger = get_logger(__name__)

# Global cache for loaded artifacts to avoid loading from disk on every request
app_state = {
    "preprocessor": None,
    "models": {}
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup validation: Pre-loads the preprocessor and available models into memory."""
    logger.info("Initializing QuantumClimate API and validating artifacts...")
    
    preprocessor_path = "models/preprocessor.skops"
    if not os.path.exists(preprocessor_path):
        logger.error("Preprocessor artifact not found. Please run the orchestration pipeline.")
        # We don't crash here; we allow the API to boot so the healthcheck can report the 503 status
    else:
        unknown_types = sio.get_untrusted_types(file=preprocessor_path)
        app_state["preprocessor"] = sio.load(preprocessor_path, trusted=unknown_types)
        logger.info("Preprocessor loaded successfully via skops.")
        
    registry = ModelRegistry()
    
    # 1. Attempt to load the Random Forest as the default classical baseline
    try:
        model, meta = registry.load_model("RandomForest", is_pytorch=False)
        app_state["models"]["RandomForest"] = model
        logger.info("RandomForest baseline loaded successfully.")
    except Exception as e:
        logger.warning(f"RandomForest artifact missing or invalid: {e}")
        
    try:
        state_dict, meta = registry.load_model("Hybrid_Quantum_VQC", is_pytorch=True)
        quantum_model = HybridQuantumModel(input_dim=meta['feature_count'], num_qubits=4, num_layers=2)
        quantum_model.load_state_dict(state_dict)
        quantum_model.eval()
        app_state["models"]["Hybrid_Quantum_VQC"] = quantum_model
        logger.info("Hybrid Quantum VQC loaded successfully.")
    except Exception as e:
        logger.warning(f"Hybrid Quantum artifact missing or invalid: {e}")
        
    yield
    # Shutdown logic
    logger.info("Shutting down API and clearing memory state...")
    app_state.clear()

app = FastAPI(
    title="QuantumClimate AI API", 
    version="1.0.0",
    description="API for Hybrid Quantum-Classical Climate Risk Prediction",
    lifespan=lifespan
)

class ClimateInput(BaseModel):
    temperature: float
    precipitation: float
    humidity: float
    wind_speed: float
    model_choice: str = "RandomForest" # Default to classical baseline

@app.get("/")
def read_root():
    status = "Active" if app_state["preprocessor"] else "Awaiting Training Artifacts"
    return {
        "service": "QuantumClimate AI API",
        "status": status,
        "loaded_models": list(app_state["models"].keys())
    }

@app.post("/predict")
def predict_risk(data: ClimateInput):
    """
    Executes live inference by routing climate data through the chosen model.
    """
    if app_state["preprocessor"] is None:
        raise HTTPException(
            status_code=503, 
            detail="System uninitialized. Missing preprocessor artifact. Please train models via the orchestration pipeline."
        )
        
    if data.model_choice not in app_state["models"]:
        available = list(app_state["models"].keys())
        raise HTTPException(
            status_code=400, 
            detail=f"Model '{data.model_choice}' is not loaded in memory. Available models: {available}"
        )
        
    try:
        # Fetch the cached model and preprocessor
        model = app_state["models"][data.model_choice]
        pi = PredictionInterface(app_state["preprocessor"], model)
        
        raw_input = {
            "temperature": data.temperature,
            "precipitation": data.precipitation,
            "humidity": data.humidity,
            "wind_speed": data.wind_speed
        }
        
        # Execute the prediction pipeline
        result = pi.predict_risk(raw_input)
        result["model_used"] = data.model_choice
        
        return result
        
    except Exception as e:
        logger.error(f"Inference API Error: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"Internal inference error during execution: {str(e)}"
        )
