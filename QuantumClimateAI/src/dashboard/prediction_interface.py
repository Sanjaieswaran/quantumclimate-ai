import pandas as pd
import numpy as np
import torch
from typing import Dict, Any
from src.utils.logger import get_logger

logger = get_logger(__name__)

class PredictionInterface:
    """
    Wraps the live prediction logic for the Streamlit dashboard.
    Seamlessly handles preprocessing raw UI inputs and routing them to 
    either the Classical or Quantum models.
    """
    
    def __init__(self, preprocessor, model):
        """
        Args:
            preprocessor: A fitted DataPreprocessor pipeline.
            model: A trained Scikit-Learn model or a PyTorch HybridQuantumModel.
        """
        self.preprocessor = preprocessor
        self.model = model
        
    def predict_risk(self, raw_input: Dict[str, float]) -> Dict[str, Any]:
        """
        Takes raw climate inputs from the UI, preprocesses them, 
        and runs them through the model to get a risk probability.
        """
        logger.info(f"Received live prediction request: {raw_input}")
        
        # 1. Convert to DataFrame (matching the schema expected by the preprocessor)
        df = pd.DataFrame([raw_input])
        
        # 2. Preprocess (Scaling, Imputation)
        try:
            X_processed = self.preprocessor.transform(df)
        except Exception as e:
            logger.error(f"Preprocessing failed during live prediction: {e}")
            raise RuntimeError(f"Preprocessing failed: {e}")
        
        # 3. Model Inference
        if isinstance(self.model, torch.nn.Module):
            # Quantum/PyTorch Execution
            X_tensor = torch.tensor(X_processed, dtype=torch.float32)
            self.model.eval()
            with torch.no_grad():
                prob = self.model(X_tensor).numpy().squeeze()
        else:
            # Classical Scikit-Learn Execution
            if hasattr(self.model, "predict_proba"):
                prob = self.model.predict_proba(X_processed)[0, 1]
            else:
                # Fallback if model doesn't support probability
                prob = float(self.model.predict(X_processed)[0])
                
        # 4. Risk Logic
        prob = float(prob) # Ensure scalar
        risk_level = "High" if prob > 0.7 else "Moderate" if prob > 0.35 else "Low"
        
        # Confidence logic based on how close the probability is to the margins
        confidence = "High" if (prob > 0.85 or prob < 0.15) else "Medium" if (prob > 0.7 or prob < 0.3) else "Low"
        
        result = {
            "probability": prob,
            "risk_level": risk_level,
            "confidence": confidence
        }
        
        logger.info(f"Prediction result generated: Risk={risk_level}, Prob={prob:.2f}")
        return result
