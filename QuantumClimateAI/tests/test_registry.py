import pytest
import os
import json
import shutil
from src.pipeline.registry import ModelRegistry
from sklearn.linear_model import LogisticRegression

def test_model_registry_serialization():
    """Tests that classical models and metadata are saved and loaded securely with skops, SHA256, and Ed25519."""
    registry = ModelRegistry(models_dir="tests/mock_models/", secrets_dir="tests/mock_secrets/")
    model = LogisticRegression()
    metadata = {"feature_count": 5}
    
    registry.save_model(model, "LogisticRegression", metadata)
    
    meta_path = "tests/mock_models/LogisticRegression.metadata.json"
    skops_path = "tests/mock_models/LogisticRegression.skops"
    
    assert os.path.exists(meta_path)
    assert os.path.exists(skops_path)
    
    # Check that SHA256 and Ed25519 are present
    with open(meta_path, 'r') as f:
        meta = json.load(f)
        assert "sha256_checksum" in meta
        assert "ed25519_signature" in meta
        assert "versions" in meta
        assert meta["artifact_format"] == "skops"
    
    loaded_model, loaded_meta = registry.load_model("LogisticRegression", is_pytorch=False)
    assert loaded_meta["feature_count"] == 5
    assert loaded_meta["model_name"] == "LogisticRegression"
    assert "trained_at" in loaded_meta
    
    shutil.rmtree("tests/mock_models/")
    shutil.rmtree("tests/mock_secrets/")

def test_model_registry_tampering_rejection():
    """Tests that the registry explicitly rejects loading an artifact if the SHA256 hash doesn't match."""
    registry = ModelRegistry(models_dir="tests/mock_models/", secrets_dir="tests/mock_secrets/")
    model = LogisticRegression()
    registry.save_model(model, "LogisticRegression", {})
    
    # Tamper with the artifact
    skops_path = "tests/mock_models/LogisticRegression.skops"
    with open(skops_path, 'a') as f:
        f.write("Malicious Payload Injection")
        
    # Attempt to load the tampered model (SHA256 mismatch)
    with pytest.raises(RuntimeError, match="Tampered or corrupted artifact"):
        registry.load_model("LogisticRegression", is_pytorch=False)
        
    shutil.rmtree("tests/mock_models/")
    shutil.rmtree("tests/mock_secrets/")

def test_model_registry_metadata_forgery():
    """Tests that the registry rejects metadata if Ed25519 signature is tampered with (Test A)."""
    registry = ModelRegistry(models_dir="tests/mock_models/", secrets_dir="tests/mock_secrets/")
    model = LogisticRegression()
    registry.save_model(model, "LogisticRegression", {})
    
    # Tamper with the metadata by changing the signature
    meta_path = "tests/mock_models/LogisticRegression.metadata.json"
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    meta["ed25519_signature"] = meta["ed25519_signature"].replace("a", "b")
    with open(meta_path, 'w') as f:
        json.dump(meta, f)
        
    # Attempt to load (Signature mismatch)
    with pytest.raises(RuntimeError, match="Tampered or forged metadata"):
        registry.load_model("LogisticRegression", is_pytorch=False)
        
    shutil.rmtree("tests/mock_models/")
    shutil.rmtree("tests/mock_secrets/")

def test_model_registry_metadata_swap():
    """Tests that swapping metadata between two models fails due to SHA256 mismatch (Test C)."""
    registry = ModelRegistry(models_dir="tests/mock_models/", secrets_dir="tests/mock_secrets/")
    model_a = LogisticRegression()
    model_b = LogisticRegression()
    
    registry.save_model(model_a, "LogisticRegression", {"feature_count": 5})
    registry.save_model(model_b, "RandomForest", {"feature_count": 10})
    
    # Swap Metadata B into Model A
    meta_b_path = "tests/mock_models/RandomForest.metadata.json"
    meta_a_path = "tests/mock_models/LogisticRegression.metadata.json"
    
    shutil.copy(meta_b_path, meta_a_path)
    
    # Attempt to load LogisticRegression with RandomForest's metadata
    # The Model name inside the metadata won't match, or the SHA256 won't match the .skops file
    with pytest.raises(RuntimeError, match="Tampered or corrupted artifact"):
        registry.load_model("LogisticRegression", is_pytorch=False)
        
    shutil.rmtree("tests/mock_models/")
    shutil.rmtree("tests/mock_secrets/")

def test_model_registry_whitelist():
    """Tests that untrusted model names are rejected instantly."""
    registry = ModelRegistry(models_dir="tests/mock_models/", secrets_dir="tests/mock_secrets/")
    model = LogisticRegression()
    
    with pytest.raises(ValueError, match="not in the TRUSTED_MODELS"):
        registry.save_model(model, "UntrustedHackerModel", {})
        
    with pytest.raises(ValueError, match="Attempted to load untrusted model"):
        registry.load_model("UntrustedHackerModel")
        
    shutil.rmtree("tests/mock_models/")
    shutil.rmtree("tests/mock_secrets/")
