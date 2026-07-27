import os
import geopandas as gpd
import pandas as pd
from typing import Dict, List, Any

from src.utils.logger import get_logger
from .cache import SpatialCache
from .raster_processor import RasterProcessor
from .zonal_statistics import ZonalStatistics
from .feature_generator import FeatureGenerator
from .spatial_index import SpatialIndex
from .coordinate_transform import CoordinateTransform

logger = get_logger(__name__)

class SpatialEngine:
    """
    Unified Spatial Engine Facade.
    Decouples GIS implementation details from the rest of the ML pipeline.
    """
    
    def __init__(self, cache_capacity: int = 5):
        self.cache = SpatialCache(capacity=cache_capacity)
        self.raster_processor = RasterProcessor(cache=self.cache)
        logger.info("Spatial Engine Initialized.")
        
    def load_vectors(self, filepath: str) -> gpd.GeoDataFrame:
        """Loads vector geometries (GeoJSON/Shapefile)."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Vector dataset not found: {filepath}")
        gdf = gpd.read_file(filepath)
        logger.info(f"Loaded {len(gdf)} features from {filepath} (CRS: {gdf.crs})")
        return gdf

    def aggregate_statistics(
        self, 
        vector_path: str, 
        raster_path: str, 
        stats: List[str] = None
    ) -> gpd.GeoDataFrame:
        """Computes basic zonal statistics."""
        vectors = self.load_vectors(vector_path)
        # Note: In a true robust setup, we would read raster CRS first,
        # but rasterstats handles minor reprojections dynamically.
        return ZonalStatistics.compute(raster_path, vectors, stats=stats)

    def create_feature_dataframe(
        self, 
        vector_path: str, 
        raster_paths: Dict[str, str], 
        stats: List[str] = None
    ) -> pd.DataFrame:
        """
        Generates enriched ML features.
        raster_paths format: {"precipitation": "data/precip.tif", "elevation": "data/dem.tif"}
        """
        vectors = self.load_vectors(vector_path)
        
        enriched_gdf = FeatureGenerator.generate_features(
            vectors=vectors,
            rasters=raster_paths,
            stats=stats
        )
        
        # Return pure pandas DataFrame without heavy geometry for ML pipelines
        return pd.DataFrame(enriched_gdf.drop(columns='geometry', errors='ignore'))
        
    def get_spatial_index(self, gdf: gpd.GeoDataFrame) -> SpatialIndex:
        """Returns a fast query index for the GeoDataFrame."""
        return SpatialIndex(gdf)
        
    def clear_cache(self):
        """Clears spatial memory cache."""
        self.cache.clear()
