import pandas as pd
import os
from src.utils.logger import get_logger
from src.utils.config import load_config
from .schema_validator import SchemaValidator

logger = get_logger(__name__)

class DataLoader:
    """Base class for loading and saving datasets."""
    def __init__(self):
        self.config = load_config()
        self.raw_path = self.config.get('data', {}).get('raw_path', 'datasets/raw/')
        self.processed_path = self.config.get('data', {}).get('processed_path', 'datasets/processed/')
        
        # Ensure directories exist
        os.makedirs(self.raw_path, exist_ok=True)
        os.makedirs(self.processed_path, exist_ok=True)

    def load_csv(self, filename: str) -> pd.DataFrame:
        filepath = os.path.join(self.raw_path, filename)
        if not os.path.exists(filepath):
            logger.error(f"File not found: {filepath}")
            raise FileNotFoundError(f"Dataset not found at {filepath}")
            
        logger.info(f"Loading dataset from {filepath}")
        return pd.read_csv(filepath)

    def save_processed(self, df: pd.DataFrame, filename: str):
        filepath = os.path.join(self.processed_path, filename)
        df.to_csv(filepath, index=False)
        logger.info(f"Saved processed dataset to {filepath}")

class ClimateDataLoader(DataLoader):
    """Specific loader for climate data (e.g., NASA POWER)."""
    
    EXPECTED_SCHEMA = {
        'date': 'datetime64',
        'temperature': 'float64',
        'precipitation': 'float64',
        'humidity': 'float64',
        'wind_speed': 'float64'
    }

    def load_and_validate(self, filename: str) -> pd.DataFrame:
        df = self.load_csv(filename)
        
        # Coerce date column to datetime
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            
        validator = SchemaValidator(self.EXPECTED_SCHEMA)
        if not validator.validate(df):
            raise ValueError(f"Dataset {filename} does not match expected Climate Data schema.")
            
        return df

class DisasterDataLoader(DataLoader):
    """Specific loader for disaster records (e.g., EM-DAT)."""
    
    EXPECTED_SCHEMA = {
        'date': 'datetime64',
        'event_type': 'object',
        'location': 'object',
        'severity': 'float64' # E.g., flood depth, damage scale, etc.
    }

    def load_and_validate(self, filename: str) -> pd.DataFrame:
        df = self.load_csv(filename)
        
        # Coerce date column to datetime
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            
        validator = SchemaValidator(self.EXPECTED_SCHEMA)
        if not validator.validate(df):
            raise ValueError(f"Dataset {filename} does not match expected Disaster Data schema.")
            
        return df
