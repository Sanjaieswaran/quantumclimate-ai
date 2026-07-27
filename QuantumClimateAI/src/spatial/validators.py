import geopandas as gpd
from pyproj import CRS
from typing import Union
from .exceptions import CRSMismatchError
from src.utils.logger import get_logger

logger = get_logger(__name__)

def validate_crs(source_crs: Union[str, CRS], target_crs: Union[str, CRS], strict: bool = True) -> bool:
    """
    Validates that two Coordinate Reference Systems match.
    If strict=True, raises CRSMismatchError on failure.
    """
    try:
        crs_s = CRS.from_user_input(source_crs)
        crs_t = CRS.from_user_input(target_crs)
        
        if crs_s != crs_t:
            msg = f"CRS Mismatch: Source is {crs_s.to_string()}, Target is {crs_t.to_string()}."
            if strict:
                logger.error(msg)
                raise CRSMismatchError(msg)
            else:
                logger.warning(msg)
                return False
        return True
    except Exception as e:
        if isinstance(e, CRSMismatchError):
            raise
        raise CRSMismatchError(f"Failed to parse CRS: {e}")

def ensure_geometry_valid(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Fixes invalid geometries safely."""
    invalid_mask = ~gdf.is_valid
    if invalid_mask.any():
        logger.warning(f"Found {invalid_mask.sum()} invalid geometries. Applying buffer(0) fix.")
        gdf.loc[invalid_mask, 'geometry'] = gdf[invalid_mask].geometry.buffer(0)
    return gdf
