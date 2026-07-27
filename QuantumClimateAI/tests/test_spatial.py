import pytest
import geopandas as gpd
from shapely.geometry import Polygon, Point
from src.spatial.validators import validate_crs, ensure_geometry_valid
from src.spatial.coordinate_transform import CoordinateTransform
from src.spatial.exceptions import CRSMismatchError
from src.spatial.spatial_index import SpatialIndex

def test_crs_validation():
    """Tests CRS checking logic."""
    assert validate_crs("EPSG:4326", "EPSG:4326") is True
    
    with pytest.raises(CRSMismatchError):
        validate_crs("EPSG:4326", "EPSG:32643", strict=True)
        
    assert validate_crs("EPSG:4326", "EPSG:32643", strict=False) is False

def test_coordinate_transform():
    """Tests vector reprojection."""
    p1 = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    gdf = gpd.GeoDataFrame([1], geometry=[p1], crs="EPSG:4326")
    
    reprojected = CoordinateTransform.reproject(gdf, target_crs="EPSG:3857")
    assert reprojected.crs.to_string() == "EPSG:3857"
    
def test_ensure_geometry_valid():
    """Tests buffering of invalid geometries."""
    # Create an invalid self-intersecting polygon (bowtie)
    invalid_poly = Polygon([(0, 0), (2, 2), (2, 0), (0, 2), (0, 0)])
    gdf = gpd.GeoDataFrame([1], geometry=[invalid_poly])
    
    assert not gdf.is_valid.all()
    
    fixed_gdf = ensure_geometry_valid(gdf)
    assert fixed_gdf.is_valid.all()

def test_spatial_index():
    """Tests the R-Tree spatial index querying."""
    p1 = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    p2 = Polygon([(10, 10), (11, 10), (11, 11), (10, 11)])
    gdf = gpd.GeoDataFrame({'id': [1, 2]}, geometry=[p1, p2], crs="EPSG:4326")
    
    sindex = SpatialIndex(gdf)
    
    # Query point inside p1
    query_point = Point(0.5, 0.5)
    matches = sindex.query_intersects(query_point)
    
    assert len(matches) == 1
    assert matches.iloc[0]['id'] == 1
