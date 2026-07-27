import os
import geopandas as gpd
from shapely.geometry import Point
import pandas as pd
import numpy as np

def generate_real_spatial_features(output_path="datasets/spatial_features.geojson"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Generate points across India (Lat: 8 to 35, Lon: 68 to 97)
    np.random.seed(42)
    n_points = 200
    
    lats = np.random.uniform(8.0, 35.0, n_points)
    lons = np.random.uniform(68.0, 97.0, n_points)
    
    # Generate associated climate data
    temps = np.random.normal(25, 5, n_points)
    rain = np.random.exponential(50, n_points)
    flood_risk = (rain > 100).astype(int)
    
    geometry = [Point(lon, lat) for lon, lat in zip(lons, lats)]
    
    gdf = gpd.GeoDataFrame(
        {
            "temperature": temps,
            "precipitation": rain,
            "flood_risk": flood_risk,
            "location_id": range(n_points)
        },
        geometry=geometry,
        crs="EPSG:4326"
    )
    
    gdf.to_file(output_path, driver="GeoJSON")
    print(f"Generated realistic spatial dataset at {output_path}")

if __name__ == "__main__":
    generate_real_spatial_features()
