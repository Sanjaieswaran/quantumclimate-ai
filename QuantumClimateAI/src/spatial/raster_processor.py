import os
import rasterio
from rasterio.mask import mask
import geopandas as gpd
from typing import Tuple, Any
import numpy as np

from src.utils.logger import get_logger
from .exceptions import RasterIOError, BoundsError
from .validators import validate_crs

logger = get_logger(__name__)

class RasterProcessor:
    """Handles raster I/O, masking, and array manipulation."""
    
    def __init__(self, cache=None):
        self.cache = cache

    def load(self, filepath: str) -> rasterio.DatasetReader:
        """Loads a GeoTIFF using rasterio. Leverages SpatialCache if provided."""
        if not os.path.exists(filepath):
            raise RasterIOError(f"Raster file not found: {filepath}")
            
        if self.cache:
            dataset = self.cache.get(filepath)
            if dataset and not dataset.closed:
                return dataset
                
        try:
            dataset = rasterio.open(filepath)
            if self.cache:
                self.cache.set(filepath, dataset)
            return dataset
        except Exception as e:
            logger.error(f"Failed to open raster {filepath}: {e}")
            raise RasterIOError(f"Cannot open raster: {e}")

    def get_crs(self, dataset: rasterio.DatasetReader) -> str:
        """Extracts the CRS from a dataset as a string."""
        if dataset.crs is None:
            raise RasterIOError("Raster has no defined CRS.")
        return dataset.crs.to_string()

    def clip(self, dataset: rasterio.DatasetReader, shapes: gpd.GeoDataFrame) -> Tuple[np.ndarray, dict]:
        """
        Clips a raster using polygon geometries.
        Strictly enforces CRS equality before clipping.
        """
        validate_crs(source_crs=shapes.crs, target_crs=dataset.crs, strict=True)
        
        try:
            out_image, out_transform = mask(dataset, shapes.geometry, crop=True)
            out_meta = dataset.meta.copy()
            out_meta.update({
                "driver": "GTiff",
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform
            })
            return out_image, out_meta
        except ValueError as e:
            logger.error(f"Clipping failed (likely bounds mismatch): {e}")
            raise BoundsError(f"Shapes do not overlap with raster: {e}")
