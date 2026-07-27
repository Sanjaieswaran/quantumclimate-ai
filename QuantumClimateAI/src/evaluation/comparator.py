import pandas as pd
import numpy as np
import time
import torch
from typing import Dict, Any, List
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ModelComparator:
    """
    Evaluates and compares Classical and Hybrid Quantum models.
    Generates the core data needed for the research paper experiments, 
    focusing heavily on False Negatives (missed disaster predictions) 
    and computational trade-offs.
    """
    def __init__(self):
        self.results = []
        
    def evaluate_classical(self, model, model_name: str, X_test: np.ndarray, y_test: np.ndarray, 
                           training_time: float = 0.0) -> Dict[str, Any]:
        """Evaluates a classical scikit-learn model."""
        start_time = time.time()
        y_pred = model.predict(X_test)
        inference_time = time.time() - start_time
        
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        
        return self._compute_metrics(model_name, y_test, y_pred, y_prob, training_time, inference_time, type='Classical')

    def evaluate_hybrid(self, hybrid_trainer, model_name: str, X_test: torch.Tensor, y_test: np.ndarray, 
                        training_time: float = 0.0) -> Dict[str, Any]:
        """Evaluates the PyTorch/PennyLane hybrid quantum model."""
        start_time = time.time()
        y_pred = hybrid_trainer.predict(X_test)
        inference_time = time.time() - start_time
        
        y_prob = hybrid_trainer.predict_proba(X_test)
        # Handle shape differences for binary vs multi-class probabilities
        if y_prob.ndim > 1 and y_prob.shape[1] == 1:
            y_prob = y_prob.squeeze()
        elif y_prob.ndim > 1:
            y_prob = y_prob[:, 1] # Assuming binary index 1 is the positive class
            
        return self._compute_metrics(model_name, y_test, y_pred, y_prob, training_time, inference_time, type='Hybrid Quantum')

    def _compute_metrics(self, name: str, y_true: np.ndarray, y_pred: np.ndarray, 
                         y_prob: np.ndarray, train_time: float, inf_time: float, type: str) -> Dict[str, Any]:
        """Computes all research metrics including false negatives and time complexity."""
        cm = confusion_matrix(y_true, y_pred)
        
        # For binary classification: [[TN, FP], [FN, TP]]
        # In climate disaster prediction, False Negatives (FN) are critical. 
        # Missing a flood warning is worse than a false alarm.
        if cm.shape == (2, 2):
            false_negatives = cm[1, 0]
        else:
            false_negatives = "N/A"
            
        metrics = {
            'Model': name,
            'Type': type,
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred, zero_division=0),
            'Recall': recall_score(y_true, y_pred, zero_division=0),
            'F1_Score': f1_score(y_true, y_pred, zero_division=0),
            'False_Negatives': false_negatives,
            'Train_Time_sec': round(train_time, 4),
            'Inference_Time_sec': round(inf_time, 4)
        }
        
        if y_prob is not None:
            try:
                metrics['ROC_AUC'] = roc_auc_score(y_true, y_prob)
            except ValueError:
                metrics['ROC_AUC'] = float('nan')
                
        self.results.append(metrics)
        logger.info(f"Evaluated {name} ({type}). F1: {metrics['F1_Score']:.4f}, FN: {false_negatives}")
        return metrics

    def get_comparison_df(self) -> pd.DataFrame:
        """Returns a Pandas DataFrame of all evaluations for easy visualization and reporting."""
        if not self.results:
            logger.warning("No models evaluated yet.")
            return pd.DataFrame()
            
        df = pd.DataFrame(self.results)
        # Sort by F1 Score descending to easily see the best performer
        return df.sort_values(by='F1_Score', ascending=False).reset_index(drop=True)
        
    def clear_results(self):
        """Clears stored results for a fresh evaluation run."""
        self.results = []
