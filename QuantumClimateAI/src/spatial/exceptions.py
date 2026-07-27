class SpatialEngineError(Exception):
    """Base exception for all Spatial Engine errors."""
    pass

class CRSMismatchError(SpatialEngineError):
    """Raised when spatial datasets have incompatible Coordinate Reference Systems."""
    pass

class BoundsError(SpatialEngineError):
    """Raised when clipping or intersection geometries fall outside the dataset bounds."""
    pass

class RasterIOError(SpatialEngineError):
    """Raised when a GeoTIFF or NetCDF fails to load or process."""
    pass
