import pandas as pd
import folium
from folium.plugins import HeatMap
import plotly.express as px
from src.utils.logger import get_logger

logger = get_logger(__name__)

class GeospatialVisualizer:
    """
    Class for interactive maps and spatial intelligence.
    Links climate data and disaster events to geographical locations.
    """
    
    @staticmethod
    def create_disaster_hotspot_map(df: pd.DataFrame, lat_col: str, lon_col: str, 
                                    weight_col: str = None, zoom_start: int = 4) -> folium.Map:
        """
        Creates a high-performance Folium heatmap of disaster occurrences.
        """
        if lat_col not in df.columns or lon_col not in df.columns:
            logger.error("Latitude or Longitude columns not found.")
            raise ValueError("Latitude or Longitude columns not found.")
            
        # Drop rows missing location data
        map_df = df.dropna(subset=[lat_col, lon_col])
        if weight_col:
            map_df = map_df.dropna(subset=[weight_col])
            
        if map_df.empty:
            logger.warning("No valid geospatial data remaining after dropping NaNs.")
            return folium.Map()

        center_lat = map_df[lat_col].mean()
        center_lon = map_df[lon_col].mean()
        
        # Using a dark theme which looks professional for academic dashboards
        m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom_start, tiles='CartoDB dark_matter')
        
        heat_data = []
        for _, row in map_df.iterrows():
            weight = row[weight_col] if weight_col else 1.0
            heat_data.append([row[lat_col], row[lon_col], weight])
            
        HeatMap(heat_data, radius=15, blur=20, max_zoom=1).add_to(m)
        logger.info(f"Created disaster hotspot Folium map using {len(map_df)} data points.")
        return m
        
    @staticmethod
    def plot_choropleth(df: pd.DataFrame, location_col: str, value_col: str, 
                        title: str = "Global Distribution") -> px.choropleth:
        """
        Plots a Plotly choropleth (world/regional map colored by value).
        Ideal for showing country-level or district-level risk metrics.
        """
        fig = px.choropleth(df, locations=location_col, locationmode="country names",
                            color=value_col, hover_name=location_col, 
                            color_continuous_scale=px.colors.sequential.Plasma,
                            title=title)
        fig.update_layout(
            geo=dict(showframe=False, showcoastlines=True, projection_type='equirectangular'),
            template="plotly_dark",
            margin={"r":0,"t":40,"l":0,"b":0}
        )
        logger.info("Generated choropleth map.")
        return fig
