"""
Configuration settings for PJME Energy Consumption Forecasting System
Production-ready configuration management
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR.parent / "data"
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"

# Ensure directories exist
MODEL_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# Data configuration
DATA_CONFIG = {
    'pjme_data_path': DATA_DIR / "PJME_hourly.csv",
    'datetime_column': 'Datetime',
    'target_column': 'PJME_MW',
    'company_name': 'PJME',
    'train_test_split_ratio': 0.8,
}

# Model configuration - Random Forest (best performing model from analysis)
MODEL_CONFIG = {
    'model_type': 'RandomForest',
    'n_estimators': 100,
    'max_depth': 15,
    'min_samples_split': 10,
    'n_jobs': -1,
    'random_state': 42,
}

# Feature engineering configuration
FEATURE_CONFIG = {
    'temporal_features': ['year', 'month', 'hour_of_day', 'day_of_week'],
    'seasonal_features': True,
    'holiday_features': True,
    'company_encoding': True,
}

# Performance thresholds (from strategic plan - Tier 1 company)
PERFORMANCE_THRESHOLDS = {
    'target_mape': 0.08,  # 8% target for Tier 1 company
    'alert_mape': 0.10,   # Alert if MAPE exceeds 10%
    'critical_mape': 0.12,  # Critical if MAPE exceeds 12%
    'max_mae': 1200,      # Maximum acceptable MAE in MW
}

# Monitoring configuration
MONITORING_CONFIG = {
    'metrics_to_track': ['mae', 'mape', 'rmse'],
    'log_predictions': True,
    'log_level': 'INFO',
    'performance_report_frequency': 'weekly',
}

# Retraining configuration (from strategic plan)
RETRAINING_CONFIG = {
    'schedule': 'monthly',
    'drift_threshold': 0.02,  # Trigger retraining if MAPE increases by 2%
    'minimum_data_points': 1000,
    'validation_strategy': 'time_series_split',
    'n_splits': 3,
}

# API configuration
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 8000,
    'max_workers': 4,
    'timeout': 30,
    'rate_limit': 100,  # requests per minute
}

# Logging configuration
LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'detailed': {
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'level': 'INFO',
            'formatter': 'detailed',
        },
        'file': {
            'class': 'logging.handlers.RotatingFileHandler',
            'level': 'INFO',
            'formatter': 'detailed',
            'filename': LOG_DIR / 'pjme_forecasting.log',
            'maxBytes': 10485760,  # 10MB
            'backupCount': 5,
        },
    },
    'loggers': {
        'pjme_forecasting': {
            'level': 'INFO',
            'handlers': ['console', 'file'],
            'propagate': False,
        },
    },
}
