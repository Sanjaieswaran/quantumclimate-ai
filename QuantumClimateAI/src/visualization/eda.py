import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import List, Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)

class EDAVisualizer:
    """
    Class for Exploratory Data Analysis visualizations using Plotly.
    Designed to generate professional, interactive charts for climate metrics.
    """
    
    @staticmethod
    def plot_correlation_matrix(df: pd.DataFrame, title: str = "Feature Correlation Matrix") -> go.Figure:
        """
        Plots an interactive correlation matrix for numerical features.
        Useful for identifying multi-collinearity among climate variables.
        """
        corr = df.select_dtypes(include=['float64', 'int64']).corr()
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", 
                        color_continuous_scale='RdBu_r', title=title)
        fig.update_layout(template="plotly_dark")
        logger.info("Generated correlation matrix plot.")
        return fig

    @staticmethod
    def plot_time_series(df: pd.DataFrame, date_col: str, value_cols: List[str], title: str = "Time Series Trends") -> go.Figure:
        """
        Plots interactive line charts for time-series climate data.
        """
        if date_col not in df.columns:
            logger.error(f"Date column '{date_col}' not found.")
            raise ValueError(f"Date column '{date_col}' not found.")
            
        fig = px.line(df, x=date_col, y=value_cols, title=title)
        fig.update_xaxes(title_text="Date")
        fig.update_yaxes(title_text="Value")
        fig.update_layout(template="plotly_dark", hovermode="x unified")
        logger.info(f"Generated time series plot for variables: {value_cols}")
        return fig

    @staticmethod
    def plot_feature_distributions(df: pd.DataFrame, features: List[str]) -> go.Figure:
        """
        Plots box plots to show feature distributions and detect extreme climate anomalies (outliers).
        """
        fig = go.Figure()
        for feature in features:
            if feature in df.columns:
                fig.add_trace(go.Box(y=df[feature], name=feature))
        fig.update_layout(title="Feature Distributions & Anomalies", template="plotly_dark")
        logger.info(f"Generated feature distribution plots for: {features}")
        return fig
