from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_read_root():
    """Test that the API healthcheck responds correctly."""
    response = client.get("/")
    assert response.status_code == 200
    assert "service" in response.json()
    assert "status" in response.json()

def test_predict_validation_error():
    """Test that missing required parameters are caught by Pydantic."""
    # Missing precipitation, humidity, wind_speed
    payload = {"temperature": 25.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422 # Unprocessable Entity
    
def test_predict_unloaded_model_error():
    """Test that requesting a non-existent model returns a 400 or 503."""
    payload = {
        "temperature": 25.0,
        "precipitation": 10.0,
        "humidity": 60.0,
        "wind_speed": 15.0,
        "model_choice": "NonExistentQuantumModel"
    }
    response = client.post("/predict", json=payload)
    # Depending on whether the preprocessor is loaded during tests, it will return 503 or 400
    assert response.status_code in [400, 503]
