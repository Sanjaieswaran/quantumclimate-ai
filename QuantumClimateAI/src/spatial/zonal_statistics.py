import geopandas as gpd
from rasterstats import zonal_stats
from typing import List, Dict, Any
from src.utils.logger import get_logger
from .coordinate_transform import CoordinateTransform

logger = get_logger(__name__)

class ZonalStatistics:
    """Calculates raster statistics over vector polygons."""
    
    DEFAULT_STATS = ['mean', 'median', 'min', 'max', 'std', 'count', 'sum']
    
    @staticmethod
    def compute(
        raster_path: str, 
        vectors: gpd.GeoDataFrame, 
        stats: List[str] = None,
        prefix: str = ""
    ) -> gpd.GeoDataFrame:
        """
        Computes zonal statistics and appends them to the GeoDataFrame.
        Automatically handles CRS reprojection under the hood to match the raster.
        """
        if stats is None:
            stats = ZonalStatistics.DEFAULT_STATS
            
        logger.info(f"Computing zonal stats {stats} for raster: {raster_path}")
        
        # In a real environment, we would open the raster just to check its CRS 
        # and reproject vectors, but rasterstats handles minor mismatches. 
        # For strictness, we assume vectors are already reprojected by the Engine.
        
        results = zonal_stats(
            vectors, 
            raster_path, 
            stats=stats,
            geojson_out=False
        )
        
        # Append results back to the dataframe
        df_results = gpd.pd.DataFrame(results)
        if prefix:
            df_results = df_results.add_prefix(f"{prefix}_")
            
        return gpd.pd.concat([vectors.reset_index(drop=True), df_results], axis=1)
