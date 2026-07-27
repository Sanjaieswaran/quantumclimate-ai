import pytest
from src.config.loader import ConfigLoader

def test_config_loader_loads_data_yaml():
    loader = ConfigLoader()
    data_config = loader.load_config("data")
    assert "project" in data_config
    assert data_config["project"]["name"] == "QuantumClimate AI"
    assert "roi" in data_config

def test_config_loader_loads_training_yaml():
    loader = ConfigLoader()
    training_config = loader.load_config("training")
    assert "training" in training_config
    assert training_config["training"]["random_seed"] == 42
    assert "models" in training_config

def test_config_loader_missing_file_raises_error():
    loader = ConfigLoader()
    with pytest.raises(FileNotFoundError):
        loader.load_config("nonexistent_config")
