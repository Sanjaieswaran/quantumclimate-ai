import geopandas as gpd
from pyproj import CRS
from src.utils.logger import get_logger
from .validators import ensure_geometry_valid

logger = get_logger(__name__)

class CoordinateTransform:
    """Manages CRS reprojections robustly."""
    
    @staticmethod
    def reproject(gdf: gpd.GeoDataFrame, target_crs: str) -> gpd.GeoDataFrame:
        """
        Reprojects a GeoDataFrame safely to the target CRS.
        """
        if gdf.crs is None:
            logger.warning("GeoDataFrame has no CRS. Assuming EPSG:4326.")
            gdf.set_crs(epsg=4326, inplace=True)
            
        current_crs = gdf.crs.to_string()
        target = CRS.from_user_input(target_crs).to_string()
        
        if current_crs == target:
            logger.debug(f"GeoDataFrame is already in target CRS {target}.")
            return gdf
            
        logger.info(f"Reprojecting vector from {current_crs} to {target}")
        gdf = ensure_geometry_valid(gdf)
        return gdf.to_crs(target_crs)

    @staticmethod
    def estimate_utm_crs(gdf: gpd.GeoDataFrame) -> str:
        """
        Dynamically estimates the best UTM projection for a geometry 
        for accurate meter-based area calculations.
        """
        if gdf.crs is None:
            gdf.set_crs(epsg=4326, inplace=True)
        
        # geopandas 0.10+ has an estimate_utm_crs method
        utm_crs = gdf.estimate_utm_crs()
        return utm_crs.to_string()
