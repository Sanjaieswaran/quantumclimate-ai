import os
import yaml
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ConfigLoader:
    """Loads and parses YAML configuration files from the configs/ directory."""
    
    def __init__(self, config_dir="configs"):
        self.config_dir = Path(config_dir)
        self._configs = {}

    def load_config(self, config_name: str) -> dict:
        """
        Loads a specific YAML config file.
        
        Args:
            config_name: Name of the config file without extension (e.g., 'data')
            
        Returns:
            Dictionary containing the configuration.
        """
        if config_name in self._configs:
            return self._configs[config_name]
            
        file_path = self.config_dir / f"{config_name}.yaml"
        if not file_path.exists():
            logger.error(f"Configuration file not found: {file_path}")
            raise FileNotFoundError(f"Missing config: {file_path}")
            
        with open(file_path, "r") as f:
            try:
                config_data = yaml.safe_load(f)
                self._configs[config_name] = config_data
                logger.info(f"Successfully loaded configuration: {config_name}.yaml")
                return config_data
            except yaml.YAMLError as e:
                logger.error(f"Error parsing {config_name}.yaml: {e}")
                raise

# Singleton instance for easy importing
config_loader = ConfigLoader()
