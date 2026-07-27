import pytest
import numpy as np
from src.classical_models.baselines import ClassicalModels
try:
    from streamlit.testing.v1 import AppTest
    HAS_APPTEST = True
except ImportError:
    HAS_APPTEST = False

def test_prediction_consistency():
    """Ensure identical inputs yield identical outputs (strict determinism)."""
    np.random.seed(42)
    X_train = np.random.rand(100, 5)
    y_train = np.random.randint(0, 2, 100)
    
    models = ClassicalModels(random_state=42)
    models.train_all(X_train, y_train)
    
    X_test = np.array([[0.5, 0.5, 0.5, 0.5, 0.5]])
    
    pred1 = models.trained_models["RandomForest"].predict(X_test)
    pred2 = models.trained_models["RandomForest"].predict(X_test)
    
    assert np.array_equal(pred1, pred2)

def test_dashboard_smoke():
    """Smoke test to ensure the Streamlit dashboard renders without fatal crashes."""
    if not HAS_APPTEST:
        pytest.skip("Streamlit AppTest requires a newer version of Streamlit")
        
    try:
        # Increased timeout to 15s to allow for heavy imports (Pandas, Plotly, PennyLane)
        at = AppTest.from_file("streamlit_app.py").run(timeout=15)
        assert not at.exception
    except Exception as e:
        pytest.fail(f"Dashboard smoke test failed with exception: {e}")

def test_angle_embedding_batch():
    """Regression test: Ensure AngleEmbedding can handle batched tensors from TorchLayer."""
    from src.quantum_models.embeddings import QuantumEmbeddings
    import torch
    import pennylane as qml
    
    # Simulate a batched input of shape (batch_size=8, num_features=4)
    x = torch.randn(8, 4)
    
    # We create a dummy qnode to ensure the embedding doesn't crash on length mismatch
    dev = qml.device('default.qubit', wires=4)
    @qml.qnode(dev, interface='torch')
    def dummy_circuit(inputs):
        QuantumEmbeddings.angle_embedding(inputs, rotation='Y')
        return [qml.expval(qml.PauliZ(i)) for i in range(4)]
        
    try:
        res = dummy_circuit(x)
        # PennyLane returns a tuple/list of tensors when multiple observables are measured
        assert isinstance(res, (list, tuple))
        assert len(res) == 4
        # Each tensor should correspond to the batch size
        assert res[0].shape == (8,) or res[0].shape == (1, 8)
    except Exception as e:
        pytest.fail(f"AngleEmbedding failed on batched input: {e}")
