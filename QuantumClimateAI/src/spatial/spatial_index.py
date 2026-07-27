import geopandas as gpd
from shapely.geometry.base import BaseGeometry
from src.utils.logger import get_logger

logger = get_logger(__name__)

class SpatialIndex:
    """Provides fast R-Tree geometric querying."""
    
    def __init__(self, gdf: gpd.GeoDataFrame):
        logger.debug(f"Building Spatial Index for {len(gdf)} geometries.")
        self.gdf = gdf
        # GeoPandas builds the sindex lazily, we force it here
        self.sindex = self.gdf.sindex
        
    def query_intersects(self, geometry: BaseGeometry) -> gpd.GeoDataFrame:
        """Fast intersection query using R-Tree."""
        possible_matches_index = list(self.sindex.intersection(geometry.bounds))
        possible_matches = self.gdf.iloc[possible_matches_index]
        exact_matches = possible_matches[possible_matches.intersects(geometry)]
        return exact_matches
