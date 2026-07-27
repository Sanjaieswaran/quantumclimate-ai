import yaml
import os
from pathlib import Path

# Get the root directory (QuantumClimateAI)
ROOT_DIR = Path(__file__).parent.parent.parent
CONFIG_PATH = ROOT_DIR / "config" / "config.yaml"

def load_config(config_path: str = str(CONFIG_PATH)) -> dict:
    """
    Loads the YAML configuration file and returns it as a dictionary.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at {config_path}")
        
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    # Resolve relative paths
    _resolve_paths(config, ROOT_DIR)
    
    return config

def _resolve_paths(config_dict: dict, base_path: Path):
    """
    Recursively resolve relative paths in the config to absolute paths.
    """
    for key, value in config_dict.items():
        if isinstance(value, dict):
            _resolve_paths(value, base_path)
        elif isinstance(value, str) and (value.startswith("datasets/") or value.startswith("logs/")):
            config_dict[key] = str(base_path / value)
