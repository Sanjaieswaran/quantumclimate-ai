import pandas as pd
from typing import Dict, List
from src.utils.logger import get_logger

logger = get_logger(__name__)

class SchemaValidator:
    """
    Validates dataframe schemas against expected columns and data types.
    Ensures that the input data meets the required structure before processing.
    """
    def __init__(self, expected_schema: Dict[str, str]):
        self.expected_schema = expected_schema

    def validate(self, df: pd.DataFrame) -> bool:
        """
        Returns True if the DataFrame matches the expected schema.
        Logs errors if columns are missing or types mismatch.
        """
        missing_cols = [col for col in self.expected_schema.keys() if col not in df.columns]
        if missing_cols:
            logger.error(f"Schema validation failed. Missing columns: {missing_cols}")
            return False
            
        for col, expected_type in self.expected_schema.items():
            actual_type = str(df[col].dtype)
            
            # Numeric checks
            if expected_type in ['float64', 'int64'] and not pd.api.types.is_numeric_dtype(df[col]):
                 logger.error(f"Type mismatch for {col}. Expected numeric, got {actual_type}")
                 return False
                 
            # Datetime checks
            if expected_type == 'datetime64' and not pd.api.types.is_datetime64_any_dtype(df[col]):
                 logger.error(f"Type mismatch for {col}. Expected datetime, got {actual_type}")
                 return False
                 
        logger.info("Schema validation passed.")
        return True
