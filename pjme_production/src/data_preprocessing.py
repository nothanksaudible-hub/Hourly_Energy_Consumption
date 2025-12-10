"""
Data Preprocessing Pipeline for PJME Energy Consumption
Implements production-ready data preprocessing as per strategic plan
"""

import pandas as pd
import numpy as np
import holidays
import logging
from typing import Tuple, Optional
from datetime import datetime

# Set up logging
logger = logging.getLogger('pjme_forecasting.preprocessing')


class PJMEDataPreprocessor:
    """
    Production-ready data preprocessing pipeline for PJME energy consumption data.
    
    Implements:
    - Data validation and quality checks
    - Feature engineering (temporal, seasonal, holiday)
    - Missing value handling
    - Outlier detection
    - Data normalization
    """
    
    def __init__(self, company_name: str = 'PJME'):
        """
        Initialize the preprocessor.
        
        Args:
            company_name: Name of the electric company
        """
        self.company_name = company_name
        self.us_holidays = holidays.US()
        self.feature_names = []
        logger.info(f"Initialized PJMEDataPreprocessor for {company_name}")
    
    def validate_data(self, df: pd.DataFrame, datetime_col: str, target_col: str) -> bool:
        """
        Validate input data quality.
        
        Args:
            df: Input dataframe
            datetime_col: Name of datetime column
            target_col: Name of target column
            
        Returns:
            Boolean indicating if data passes validation
        """
        try:
            # Check required columns exist
            if datetime_col not in df.columns:
                logger.error(f"Missing datetime column: {datetime_col}")
                return False
            
            if target_col not in df.columns:
                logger.error(f"Missing target column: {target_col}")
                return False
            
            # Check for minimum data points
            if len(df) < 100:
                logger.error(f"Insufficient data points: {len(df)}")
                return False
            
            # Check datetime parsing
            try:
                pd.to_datetime(df[datetime_col])
            except Exception as e:
                logger.error(f"Invalid datetime format: {e}")
                return False
            
            # Check target column is numeric
            if not pd.api.types.is_numeric_dtype(df[target_col]):
                logger.error(f"Target column {target_col} is not numeric")
                return False
            
            logger.info("Data validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Validation error: {e}")
            return False
    
    def handle_missing_values(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input dataframe
            target_col: Name of target column
            
        Returns:
            Dataframe with missing values handled
        """
        initial_count = len(df)
        missing_count = df[target_col].isna().sum()
        
        if missing_count > 0:
            logger.warning(f"Found {missing_count} missing values in {target_col}")
            
            # For time-series, use forward fill then backward fill
            df[target_col] = df[target_col].fillna(method='ffill').fillna(method='bfill')
            
            # If still missing, use mean
            if df[target_col].isna().sum() > 0:
                mean_value = df[target_col].mean()
                df[target_col] = df[target_col].fillna(mean_value)
                logger.info(f"Filled remaining missing values with mean: {mean_value:.2f}")
        
        final_missing = df[target_col].isna().sum()
        logger.info(f"Missing value handling complete. Remaining missing: {final_missing}")
        
        return df
    
    def detect_outliers(self, df: pd.DataFrame, target_col: str, 
                       threshold: float = 3.0) -> pd.DataFrame:
        """
        Detect and log outliers using z-score method.
        
        Args:
            df: Input dataframe
            target_col: Name of target column
            threshold: Z-score threshold for outlier detection
            
        Returns:
            Dataframe with outlier flag
        """
        mean = df[target_col].mean()
        std = df[target_col].std()
        
        df['z_score'] = (df[target_col] - mean) / std
        df['is_outlier'] = df['z_score'].abs() > threshold
        
        outlier_count = df['is_outlier'].sum()
        outlier_pct = (outlier_count / len(df)) * 100
        
        logger.info(f"Detected {outlier_count} outliers ({outlier_pct:.2f}%)")
        
        return df
    
    def engineer_temporal_features(self, df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
        """
        Engineer temporal features from datetime.
        
        Args:
            df: Input dataframe
            datetime_col: Name of datetime column
            
        Returns:
            Dataframe with temporal features
        """
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        
        # Basic temporal features
        df['year'] = df[datetime_col].dt.year
        df['month'] = df[datetime_col].dt.month
        df['day'] = df[datetime_col].dt.day
        df['hour_of_day'] = df[datetime_col].dt.hour
        df['day_of_week'] = df[datetime_col].dt.dayofweek
        df['day_of_year'] = df[datetime_col].dt.dayofyear
        df['week_of_year'] = df[datetime_col].dt.isocalendar().week
        
        logger.info("Temporal features engineered")
        
        return df
    
    def engineer_seasonal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer seasonal features.
        
        Args:
            df: Input dataframe with month column
            
        Returns:
            Dataframe with seasonal features
        """
        def get_season(month):
            if month in [12, 1, 2]:
                return 'Winter'
            elif month in [3, 4, 5]:
                return 'Spring'
            elif month in [6, 7, 8]:
                return 'Summer'
            else:
                return 'Autumn'
        
        df['season'] = df['month'].apply(get_season)
        
        # One-hot encode seasons
        df = pd.get_dummies(df, columns=['season'], prefix='season')
        
        logger.info("Seasonal features engineered")
        
        return df
    
    def engineer_holiday_features(self, df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
        """
        Engineer holiday-related features.
        
        Args:
            df: Input dataframe
            datetime_col: Name of datetime column
            
        Returns:
            Dataframe with holiday features
        """
        # Check if date is a holiday
        df['is_holiday'] = df[datetime_col].dt.date.apply(
            lambda x: x in self.us_holidays
        ).astype(int)
        
        # Check if date is holiday eve (day before holiday)
        df['is_holiday_eve'] = df[datetime_col].dt.date.shift(1).apply(
            lambda x: x in self.us_holidays if pd.notna(x) else False
        ).astype(int)
        
        # Weekend indicator
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        holiday_count = df['is_holiday'].sum()
        logger.info(f"Holiday features engineered. Holidays in dataset: {holiday_count}")
        
        return df
    
    def prepare_features(self, df: pd.DataFrame, datetime_col: str, 
                        target_col: str) -> Tuple[pd.DataFrame, list]:
        """
        Complete feature preparation pipeline.
        
        Args:
            df: Input dataframe
            datetime_col: Name of datetime column
            target_col: Name of target column
            
        Returns:
            Tuple of (processed dataframe, list of feature names)
        """
        logger.info("Starting feature preparation pipeline")
        
        # Validate data
        if not self.validate_data(df, datetime_col, target_col):
            raise ValueError("Data validation failed")
        
        # Handle missing values
        df = self.handle_missing_values(df.copy(), target_col)
        
        # Detect outliers (for logging purposes)
        df = self.detect_outliers(df, target_col)
        
        # Engineer features
        df = self.engineer_temporal_features(df, datetime_col)
        df = self.engineer_seasonal_features(df)
        df = self.engineer_holiday_features(df, datetime_col)
        
        # Add company identifier
        df['electric_company'] = self.company_name
        
        # Define feature columns (exclude target, datetime, and helper columns)
        exclude_cols = [datetime_col, target_col, 'z_score', 'is_outlier']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Encode categorical variables
        if 'electric_company' in feature_cols:
            df = pd.get_dummies(df, columns=['electric_company'], prefix='company')
            feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        self.feature_names = feature_cols
        
        logger.info(f"Feature preparation complete. Total features: {len(feature_cols)}")
        logger.info(f"Feature names: {feature_cols}")
        
        return df, feature_cols
    
    def split_train_test(self, df: pd.DataFrame, datetime_col: str,
                        train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into train and test sets using time-based split.
        
        Args:
            df: Input dataframe
            datetime_col: Name of datetime column
            train_ratio: Ratio of data to use for training
            
        Returns:
            Tuple of (train_df, test_df)
        """
        # Sort by datetime
        df = df.sort_values(datetime_col).reset_index(drop=True)
        
        # Calculate split point
        split_idx = int(len(df) * train_ratio)
        
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        logger.info(f"Data split: Train={len(train_df)}, Test={len(test_df)}")
        logger.info(f"Train period: {train_df[datetime_col].min()} to {train_df[datetime_col].max()}")
        logger.info(f"Test period: {test_df[datetime_col].min()} to {test_df[datetime_col].max()}")
        
        return train_df, test_df
    
    def get_statistics(self, df: pd.DataFrame, target_col: str) -> dict:
        """
        Get statistical summary of the data.
        
        Args:
            df: Input dataframe
            target_col: Name of target column
            
        Returns:
            Dictionary with statistical information
        """
        stats = {
            'count': len(df),
            'mean': df[target_col].mean(),
            'std': df[target_col].std(),
            'min': df[target_col].min(),
            'max': df[target_col].max(),
            'median': df[target_col].median(),
            'q25': df[target_col].quantile(0.25),
            'q75': df[target_col].quantile(0.75),
        }
        
        logger.info(f"Data statistics: {stats}")
        
        return stats
