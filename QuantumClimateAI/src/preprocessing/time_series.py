import pandas as pd
import numpy as np
from typing import List, Tuple
from src.utils.logger import get_logger

logger = get_logger(__name__)

class TimeSeriesEngineer:
    """
    Handles all time-series related feature engineering.
    Crucial for climate data to capture historical trends, accumulative metrics, and seasonal patterns.
    """

    @staticmethod
    def create_lag_features(df: pd.DataFrame, columns: List[str], lags: List[int]) -> pd.DataFrame:
        """
        Creates lag features for given columns.
        For example, capturing the temperature of the previous day (t-1).
        """
        df_out = df.copy()
        for col in columns:
            if col not in df_out.columns:
                logger.warning(f"Column {col} not in DataFrame, skipping lag feature creation.")
                continue
            for lag in lags:
                df_out[f'{col}_lag_{lag}'] = df_out[col].shift(lag)
        logger.info(f"Created lag features for columns: {columns} with lags: {lags}")
        return df_out

    @staticmethod
    def create_rolling_features(df: pd.DataFrame, columns: List[str], window: int, agg_funcs: List[str] = ['mean', 'sum']) -> pd.DataFrame:
        """
        Creates rolling statistics (e.g., 7-day rolling sum of rainfall).
        """
        df_out = df.copy()
        for col in columns:
            if col not in df_out.columns:
                continue
            for func in agg_funcs:
                if func == 'mean':
                    df_out[f'{col}_roll{window}_mean'] = df_out[col].rolling(window=window).mean()
                elif func == 'sum':
                    df_out[f'{col}_roll{window}_sum'] = df_out[col].rolling(window=window).sum()
                elif func == 'std':
                    df_out[f'{col}_roll{window}_std'] = df_out[col].rolling(window=window).std()
        logger.info(f"Created rolling features (window={window}) for columns: {columns}")
        return df_out

    @staticmethod
    def extract_seasonal_indicators(df: pd.DataFrame, date_column: str = 'date') -> pd.DataFrame:
        """
        Extracts month, quarter, and season to capture annual climate cycles.
        """
        df_out = df.copy()
        if date_column in df_out.columns:
            # Ensure it's datetime
            if not pd.api.types.is_datetime64_any_dtype(df_out[date_column]):
                df_out[date_column] = pd.to_datetime(df_out[date_column], errors='coerce')
                
            df_out['month'] = df_out[date_column].dt.month
            df_out['quarter'] = df_out[date_column].dt.quarter
            # Simple season mapping (Northern Hemisphere default: 1=Winter, 2=Spring, 3=Summer, 4=Fall)
            season_map = {12: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4}
            df_out['season'] = df_out['month'].map(season_map)
            logger.info(f"Extracted seasonal indicators from {date_column}")
        else:
            logger.warning(f"Date column '{date_column}' not found. Skipping seasonal indicators.")
        return df_out

    @staticmethod
    def temporal_train_test_split(df: pd.DataFrame, date_column: str = 'date', train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Splits data chronologically to prevent data leakage from the future into the past.
        Standard random splits are INVALID for climate prediction.
        """
        if date_column in df.columns:
            df_sorted = df.sort_values(by=date_column).reset_index(drop=True)
        else:
            df_sorted = df.copy()
            logger.warning("No date column provided. Assuming dataframe is already chronologically sorted.")
            
        split_idx = int(len(df_sorted) * train_ratio)
        train_df = df_sorted.iloc[:split_idx].copy()
        test_df = df_sorted.iloc[split_idx:].copy()
        
        logger.info(f"Temporal split complete. Train size: {len(train_df)}, Test size: {len(test_df)}")
        return train_df, test_df
        
    @staticmethod
    def create_sequences(df: pd.DataFrame, feature_cols: List[str], target_col: str, window_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates 3D sequences (samples, timesteps, features) suitable for RNNs or advanced VQCs.
        """
        # Drop rows with NaNs first to ensure clean sequences
        clean_df = df.dropna(subset=feature_cols + [target_col])
        data = clean_df[feature_cols].values
        targets = clean_df[target_col].values
        
        X, y = [], []
        for i in range(len(data) - window_size):
            X.append(data[i : i + window_size])
            y.append(targets[i + window_size])
            
        logger.info(f"Generated {len(X)} sequences of window size {window_size}")
        return np.array(X), np.array(y)
