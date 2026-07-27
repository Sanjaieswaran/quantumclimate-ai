import geopandas as gpd
import pandas as pd
from typing import Dict
from src.utils.logger import get_logger
from .coordinate_transform import CoordinateTransform
from .zonal_statistics import ZonalStatistics

logger = get_logger(__name__)

class FeatureGenerator:
    """Generates advanced GIS features for ML models."""
    
    @staticmethod
    def generate_features(
        vectors: gpd.GeoDataFrame, 
        rasters: Dict[str, str], 
        stats: list = None
    ) -> pd.DataFrame:
        """
        Generates ML features dynamically from a dictionary of rasters.
        Example rasters input: {"rainfall": "path/to/rain.tif", "elevation": "path/to/dem.tif"}
        """
        logger.info(f"Generating features from {len(rasters)} rasters...")
        
        # Start with a copy of the vectors to enrich
        enriched_gdf = vectors.copy()
        
        for feature_name, raster_path in rasters.items():
            enriched_gdf = ZonalStatistics.compute(
                raster_path=raster_path,
                vectors=enriched_gdf,
                stats=stats,
                prefix=feature_name
            )
            
        # We also generate geometric features (e.g. area, perimeter)
        # To get accurate metrics, we project to a UTM CRS
        utm_crs = CoordinateTransform.estimate_utm_crs(enriched_gdf)
        utm_gdf = CoordinateTransform.reproject(enriched_gdf, target_crs=utm_crs)
        
        enriched_gdf['geometry_area_sqm'] = utm_gdf.geometry.area
        enriched_gdf['geometry_perimeter_m'] = utm_gdf.geometry.length
        
        # Drop geometry to return a pure tabular ML feature dataset
        # Wait, sometimes we want to keep it. We will drop it in the engine if requested.
        return enriched_gdf
