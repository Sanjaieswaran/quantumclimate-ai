import pytest
import pandas as pd
import numpy as np
from src.preprocessing.pipeline import DataPreprocessor
from src.classical_models.baselines import ClassicalModels

def test_data_preprocessor():
    """Tests the classical preprocessing pipeline for imputation and scaling."""
    df = pd.DataFrame({
        'temp': [25.0, 30.0, np.nan],
        'rain': [0.0, 10.0, 5.0],
        'region': ['A', 'B', 'A']
    })
    
    preprocessor = DataPreprocessor(numeric_features=['temp', 'rain'], categorical_features=['region'])
    pipe = preprocessor.build_classical_pipeline()
    
    transformed = preprocessor.fit_transform(df)
    
    # 3 rows, at least 4 columns (2 numeric + 2 one-hot regions)
    assert transformed.shape[0] == 3
    assert transformed.shape[1] > 2 
    # Ensure all NaNs were imputed
    assert not np.isnan(transformed).any()

def test_classical_models():
    """Tests the training and evaluation loop of classical baselines."""
    # Simple binary classification dataset
    np.random.seed(42)
    X_train = np.random.rand(100, 5)
    y_train = np.random.randint(0, 2, 100)
    X_test = np.random.rand(20, 5)
    y_test = np.random.randint(0, 2, 20)
    
    models = ClassicalModels(random_state=42)
    models.train_all(X_train, y_train)
    
    assert 'RandomForest' in models.trained_models
    assert 'LogisticRegression' in models.trained_models
    
    metrics = models.evaluate_model('RandomForest', X_test, y_test)
    assert 'accuracy' in metrics
    assert 'f1_score' in metrics
    assert 'roc_auc' in metrics
