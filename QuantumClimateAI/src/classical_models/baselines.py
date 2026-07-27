import os
import skops.io as sio
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from typing import Dict
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ClassicalModels:
    """
    Handles the initialization, training, evaluation, and saving of classical ML baselines.
    These serve as the benchmark to evaluate whether Quantum AI provides a meaningful advantage.
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {
            'LogisticRegression': LogisticRegression(random_state=random_state, max_iter=1000),
            'RandomForest': RandomForestClassifier(random_state=random_state, n_estimators=100),
            'SVM': SVC(random_state=random_state, probability=True),
            'GradientBoosting': GradientBoostingClassifier(random_state=random_state),
            'MLP': MLPClassifier(random_state=random_state, max_iter=1000, hidden_layer_sizes=(64, 32))
        }
        self.trained_models = {}

    def train_all(self, X_train: np.ndarray, y_train: np.ndarray):
        """Trains all classical baseline models."""
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            logger.info(f"{name} training complete.")

    def evaluate_model(self, model_name: str, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluates a single trained model and returns standard classification metrics."""
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} has not been trained yet.")
            
        model = self.trained_models[model_name]
        y_pred = model.predict(X_test)
        
        # Some models or binary classification states might not support predict_proba perfectly
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0)
        }
        
        if y_prob is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_test, y_prob)
            except ValueError:
                metrics['roc_auc'] = float('nan') # In case of single class in y_test
                
        return metrics

    def evaluate_all(self, X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
        """Evaluates all trained models and returns a comparison DataFrame."""
        if not self.trained_models:
            logger.warning("No models have been trained yet.")
            return pd.DataFrame()
            
        results = []
        for name in self.trained_models.keys():
            metrics = self.evaluate_model(name, X_test, y_test)
            metrics['Model'] = name
            results.append(metrics)
            
        results_df = pd.DataFrame(results)
        # Reorder columns to make 'Model' the first column
        cols = ['Model'] + [c for c in results_df.columns if c != 'Model']
        logger.info("Evaluated all classical models.")
        return results_df[cols]

    def save_models(self, dir_path: str):
        """Saves all trained models to the specified directory."""
        os.makedirs(dir_path, exist_ok=True)
        for name, model in self.trained_models.items():
            filepath = os.path.join(dir_path, f"{name}.skops")
            sio.dump(model, filepath)
            logger.info(f"Saved {name} to {filepath}")
            
    def load_model(self, filepath: str, model_name: str):
        """Loads a model from disk into the trained_models dictionary."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found at {filepath}")
        
        unknown_types = sio.get_untrusted_types(file=filepath)
        model = sio.load(filepath, trusted=unknown_types)
        
        self.trained_models[model_name] = model
        logger.info(f"Loaded {model_name} from {filepath}")
