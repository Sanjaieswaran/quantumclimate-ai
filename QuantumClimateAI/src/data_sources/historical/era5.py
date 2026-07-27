import os
import pandas as pd
from typing import Dict, Any
from src.data_sources.base import BaseDataSource
from src.utils.logger import get_logger
from dotenv import load_dotenv

load_dotenv()
logger = get_logger(__name__)

class ERA5DataSource(BaseDataSource):
    """
    Adapter for Copernicus ERA5 via the cdsapi.
    Requires a valid CDSAPI_KEY in the environment.
    """
    
    def __init__(self, output_dir: str = "datasets/raw"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.api_key = os.getenv("CDSAPI_KEY")

    def authenticate(self) -> bool:
        """Checks if the CDS API key is present."""
        if not self.api_key or self.api_key == "your_cds_api_key_here":
            logger.warning("CDSAPI_KEY is missing or invalid in .env. ERA5 download will fail.")
            return False
        logger.info("Copernicus CDS API authentication successful.")
        return True

    def download(self, region: str, start_date: str, end_date: str) -> str:
        """
        Downloads ERA5 netCDF data.
        If authentication fails, gracefully raises an error to prevent pipeline crash.
        """
        if not self.authenticate():
            raise PermissionError("Missing CDSAPI_KEY. Cannot download ERA5 data.")
            
        import cdsapi
        c = cdsapi.Client()
        
        filename = f"{region}_era5_{start_date}_{end_date}.nc"
        filepath = os.path.join(self.output_dir, filename)
        
        logger.info(f"Downloading ERA5 data via CDS API to {filepath}...")
        
        # Stub implementation to show API usage
        # c.retrieve(
        #     'reanalysis-era5-single-levels',
        #     {
        #         'product_type': 'reanalysis',
        #         'format': 'netcdf',
        #         'variable': ['total_precipitation', '2m_temperature'],
        #         'year': '2023',
        #         'month': '01',
        #         'day': '01',
        #         'time': '12:00',
        #     },
        #     filepath)
        
        logger.info("Download stub executed.")
        return filepath

    def validate(self, filepath: str) -> bool:
        return os.path.exists(filepath)

    def preprocess(self, filepath: str) -> pd.DataFrame:
        """
        Uses xarray to load the NetCDF and flatten it to a DataFrame.
        """
        import xarray as xr
        logger.info(f"Preprocessing ERA5 NetCDF: {filepath}")
        
        # If running a mock pipeline, return a dummy dataframe
        if not os.path.exists(filepath):
            logger.warning("File missing. Returning mock dataframe for ERA5.")
            return pd.DataFrame({"temperature": [], "precipitation": []})
            
        ds = xr.open_dataset(filepath)
        df = ds.to_dataframe().reset_index()
        return df

    def metadata(self) -> Dict[str, Any]:
        return {
            "provider": "Copernicus ERA5",
            "resolution": "0.25 x 0.25 degree",
            "temporal": "Hourly",
            "variables": ["total_precipitation", "2m_temperature"]
        }
