import shap
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from typing import List, Tuple, Any
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ExplainabilityEngine:
    """
    Handles Explainable AI (XAI) using SHAP and Permutation Feature Importance.
    Provides insights into *why* the models (classical or quantum) make their predictions.
    This is essential for a decision-support system in disaster management.
    """
    def __init__(self, feature_names: List[str]):
        self.feature_names = feature_names

    def get_shap_values_classical(self, model: Any, X: pd.DataFrame) -> Tuple[np.ndarray, Any]:
        """
        Computes SHAP values for classical machine learning models.
        Automatically attempts to use the highly optimized TreeExplainer for forests, 
        and falls back to standard Explainer for others.
        """
        logger.info("Computing SHAP values for classical model...")
        try:
            # Tree explainer is optimized for Random Forest / Gradient Boosting
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X)
        except Exception:
            # Fallback for generic/linear models
            explainer = shap.Explainer(model, X)
            shap_values = explainer(X).values
            
        return shap_values, explainer

    def get_shap_values_hybrid(self, model: torch.nn.Module, X_tensor: torch.Tensor, background_samples: int = 100) -> Tuple[np.ndarray, Any]:
        """
        Computes SHAP values for the PyTorch Hybrid Quantum Model.
        Uses GradientExplainer to backpropagate through the quantum circuit and classical layers
        to determine feature attribution.
        """
        logger.info("Computing SHAP values for hybrid quantum model...")
        model.eval()
        
        # Use a random subset as background to integrate over to save computation time
        bg_indices = np.random.choice(X_tensor.shape[0], min(background_samples, X_tensor.shape[0]), replace=False)
        bg = X_tensor[bg_indices]
        
        explainer = shap.GradientExplainer(model, bg)
        # We limit the evaluation to a subset if X_tensor is too large, or just pass it all
        shap_values = explainer.shap_values(X_tensor)
        
        return shap_values, explainer

    def plot_shap_summary(self, shap_values, X: pd.DataFrame, title: str = "SHAP Summary") -> plt.Figure:
        """
        Generates a SHAP summary plot (bee swarm plot).
        Returns the matplotlib figure for rendering in Streamlit.
        """
        fig = plt.figure(figsize=(10, 6))
        
        # Handle binary vs multi-class shap_values array formats
        if isinstance(shap_values, list):
            # For binary classification with TreeExplainer, shap_values[1] is the positive class
            target_shap = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            shap.summary_plot(target_shap, X, feature_names=self.feature_names, show=False)
        else:
            shap.summary_plot(shap_values, X, feature_names=self.feature_names, show=False)
            
        plt.title(title)
        plt.tight_layout()
        logger.info("Generated SHAP summary plot.")
        return fig

    def compute_permutation_importance(self, model: Any, X: np.ndarray, y: np.ndarray, 
                                       scoring: str = 'f1', n_repeats: int = 10) -> pd.DataFrame:
        """
        Computes Permutation Feature Importance.
        This measures the decrease in a model's score when a single feature value is randomly shuffled.
        Provides a model-agnostic, macroscopic view of feature importance.
        """
        logger.info(f"Computing permutation importance (scoring: {scoring})...")
        result = permutation_importance(model, X, y, n_repeats=n_repeats, 
                                        random_state=42, scoring=scoring)
                                        
        importances = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': result.importances_mean,
            'Std_Dev': result.importances_std
        }).sort_values(by='Importance', ascending=False)
        
        logger.info("Permutation importance computation complete.")
        return importances
