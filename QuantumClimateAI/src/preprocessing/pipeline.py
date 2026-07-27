import pandas as pd
import numpy as np
import os
import skops.io as sio
from typing import List
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from src.utils.logger import get_logger

logger = get_logger(__name__)

class DataPreprocessor:
    """
    Handles data preprocessing, scaling, encoding, and imputation.
    Creates specialized pipelines for both Classical and Quantum models.
    """
    def __init__(self, numeric_features: List[str], categorical_features: List[str]):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.pipeline = None

    def build_classical_pipeline(self) -> Pipeline:
        """
        Builds a standard Scikit-Learn preprocessing pipeline suitable for models like 
        Random Forest, XGBoost, SVM, or Classical Neural Networks.
        Uses StandardScaler for zero mean and unit variance.
        """
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numeric_features),
                ('cat', categorical_transformer, self.categorical_features)
            ])
            
        self.pipeline = Pipeline(steps=[('preprocessor', preprocessor)])
        logger.info("Classical preprocessing pipeline built successfully.")
        return self.pipeline

    def build_quantum_pipeline(self) -> Pipeline:
        """
        Builds a preprocessing pipeline specifically for Quantum Machine Learning.
        Quantum embeddings (e.g., Angle Embedding in PennyLane) require features to be 
        strictly bounded, typically between 0 and pi (or -pi and pi) to represent rotation angles.
        """
        # Using MinMaxScaler scaled between 0 and pi for Angle Embedding
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', MinMaxScaler(feature_range=(0, np.pi)))
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numeric_features),
                ('cat', categorical_transformer, self.categorical_features)
            ])
            
        self.pipeline = Pipeline(steps=[('preprocessor', preprocessor)])
        logger.info("Quantum preprocessing pipeline built successfully with [0, pi] scaling.")
        return self.pipeline

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fits the pipeline to the data and returns transformed features."""
        if self.pipeline is None:
            raise ValueError("Pipeline not built. Call build_classical_pipeline() or build_quantum_pipeline() first.")
        logger.info("Fitting and transforming data...")
        return self.pipeline.fit_transform(X)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transforms data using the already fitted pipeline."""
        if self.pipeline is None:
            raise ValueError("Pipeline not built or fitted.")
        logger.info("Transforming data...")
        return self.pipeline.transform(X)

    def save_pipeline(self, filepath: str = "models/preprocessor.skops"):
        """Saves the fitted pipeline to disk securely using skops."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        sio.dump(self.pipeline, filepath)
        logger.info(f"Preprocessor pipeline securely saved to {filepath}")

    def load_pipeline(self, filepath: str = "models/preprocessor.skops"):
        """Loads a fitted pipeline securely from disk."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Preprocessor file not found at {filepath}")
        unknown_types = sio.get_untrusted_types(file=filepath)
        self.pipeline = sio.load(filepath, trusted=unknown_types)
        logger.info(f"Preprocessor pipeline securely loaded from {filepath}")
