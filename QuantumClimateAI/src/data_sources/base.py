from abc import ABC, abstractmethod
import pandas as pd
from typing import Dict, Any

class BaseDataSource(ABC):
    """
    Abstract Base Class for all Geospatial and Climate Data Sources.
    Ensures every fetcher implements the same adapter interface.
    """
    
    @abstractmethod
    def authenticate(self) -> bool:
        """Authenticate with the API or data provider."""
        pass

    @abstractmethod
    def download(self, region: str, start_date: str, end_date: str) -> str:
        """
        Download the data for a specific region and time period.
        
        Returns:
            The filepath where the raw data was saved.
        """
        pass

    @abstractmethod
    def validate(self, filepath: str) -> bool:
        """Validate the downloaded data (e.g., check file integrity, schema)."""
        pass

    @abstractmethod
    def preprocess(self, filepath: str) -> pd.DataFrame:
        """
        Preprocess the raw data into a standardized Pandas DataFrame format 
        ready for the Feature Store.
        """
        pass

    @abstractmethod
    def metadata(self) -> Dict[str, Any]:
        """Return metadata about the data source (provider, resolution, coverage)."""
        pass
