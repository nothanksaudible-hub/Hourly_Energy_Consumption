"""
Prediction API for PJME Energy Consumption Forecasting
REST API for serving predictions in production
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import json

from data_preprocessing import PJMEDataPreprocessor
from model_trainer import PJMEModelTrainer

# Set up logging
logger = logging.getLogger('pjme_forecasting.api')


class PredictionAPI:
    """
    Production-ready API for PJME energy consumption predictions.
    
    Features:
    - Single and batch predictions
    - Input validation
    - Error handling
    - Performance monitoring
    - Prediction logging
    """
    
    def __init__(self, model_path: Path, config: dict):
        """
        Initialize the Prediction API.
        
        Args:
            model_path: Path to trained model
            config: Configuration dictionary
        """
        self.config = config
        self.preprocessor = PJMEDataPreprocessor(company_name='PJME')
        self.model_trainer = PJMEModelTrainer(
            model_config=config.get('MODEL_CONFIG', {}),
            model_dir=config.get('MODEL_DIR', Path('./models'))
        )
        
        # Load the trained model
        try:
            self.model_trainer.load_model(model_path)
            logger.info(f"Prediction API initialized with model: {model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        self.prediction_count = 0
        self.prediction_log = []
    
    def validate_input(self, data: Dict) -> Tuple[bool, Optional[str]]:
        """
        Validate input data for prediction.
        
        Args:
            data: Input data dictionary
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check required fields
        if 'datetime' not in data:
            return False, "Missing required field: datetime"
        
        # Validate datetime format
        try:
            pd.to_datetime(data['datetime'])
        except Exception as e:
            return False, f"Invalid datetime format: {e}"
        
        return True, None
    
    def prepare_input_for_prediction(self, datetime_str: str) -> pd.DataFrame:
        """
        Prepare input data for prediction.
        
        Args:
            datetime_str: Datetime string
            
        Returns:
            Prepared DataFrame with features
        """
        # Create a single-row dataframe
        df = pd.DataFrame({
            'Datetime': [datetime_str],
            'PJME_MW': [0]  # Placeholder, not used for prediction
        })
        
        # Apply feature engineering
        df, feature_cols = self.preprocessor.prepare_features(
            df, 
            datetime_col='Datetime',
            target_col='PJME_MW'
        )
        
        # Extract only the feature columns needed for prediction
        X = df[self.model_trainer.feature_names]
        
        return X
    
    def predict_single(self, datetime_str: str) -> Dict:
        """
        Make a single prediction.
        
        Args:
            datetime_str: Datetime string for prediction
            
        Returns:
            Dictionary with prediction result
        """
        try:
            # Prepare input
            X = self.prepare_input_for_prediction(datetime_str)
            
            # Make prediction
            prediction_start = datetime.now()
            prediction = self.model_trainer.predict(X)[0]
            prediction_time = (datetime.now() - prediction_start).total_seconds() * 1000  # ms
            
            result = {
                'datetime': datetime_str,
                'predicted_mw': float(prediction),
                'prediction_time_ms': prediction_time,
                'model_version': self.model_trainer.training_stats.get('version', 'unknown'),
                'timestamp': datetime.now().isoformat(),
                'status': 'success'
            }
            
            # Log prediction
            self.prediction_count += 1
            self.log_prediction(result)
            
            logger.info(f"Prediction: {datetime_str} -> {prediction:.2f} MW ({prediction_time:.2f}ms)")
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {
                'datetime': datetime_str,
                'status': 'error',
                'error_message': str(e),
                'timestamp': datetime.now().isoformat(),
            }
    
    def predict_batch(self, datetime_list: List[str]) -> List[Dict]:
        """
        Make batch predictions.
        
        Args:
            datetime_list: List of datetime strings
            
        Returns:
            List of prediction results
        """
        logger.info(f"Processing batch prediction for {len(datetime_list)} timestamps")
        
        results = []
        for dt_str in datetime_list:
            result = self.predict_single(dt_str)
            results.append(result)
        
        return results
    
    def predict_next_n_hours(self, start_datetime: str, n_hours: int = 24) -> List[Dict]:
        """
        Predict for the next N hours.
        
        Args:
            start_datetime: Starting datetime
            n_hours: Number of hours to predict
            
        Returns:
            List of predictions
        """
        logger.info(f"Predicting next {n_hours} hours from {start_datetime}")
        
        start_dt = pd.to_datetime(start_datetime)
        datetime_list = [
            (start_dt + timedelta(hours=i)).strftime('%Y-%m-%d %H:%M:%S')
            for i in range(n_hours)
        ]
        
        return self.predict_batch(datetime_list)
    
    def log_prediction(self, result: Dict) -> None:
        """
        Log prediction for monitoring.
        
        Args:
            result: Prediction result dictionary
        """
        if self.config.get('MONITORING_CONFIG', {}).get('log_predictions', True):
            self.prediction_log.append(result)
            
            # Keep only last 1000 predictions in memory
            if len(self.prediction_log) > 1000:
                self.prediction_log = self.prediction_log[-1000:]
    
    def get_statistics(self) -> Dict:
        """
        Get API usage statistics.
        
        Returns:
            Dictionary with statistics
        """
        successful_predictions = [p for p in self.prediction_log if p['status'] == 'success']
        
        if successful_predictions:
            avg_prediction_time = np.mean([p['prediction_time_ms'] for p in successful_predictions])
            avg_predicted_value = np.mean([p['predicted_mw'] for p in successful_predictions])
        else:
            avg_prediction_time = 0
            avg_predicted_value = 0
        
        stats = {
            'total_predictions': self.prediction_count,
            'successful_predictions': len(successful_predictions),
            'failed_predictions': len(self.prediction_log) - len(successful_predictions),
            'avg_prediction_time_ms': avg_prediction_time,
            'avg_predicted_mw': avg_predicted_value,
            'model_version': self.model_trainer.training_stats.get('version', 'unknown'),
        }
        
        return stats
    
    def health_check(self) -> Dict:
        """
        Perform health check on the API.
        
        Returns:
            Dictionary with health status
        """
        health = {
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'model_loaded': self.model_trainer.model is not None,
            'total_predictions': self.prediction_count,
        }
        
        # Try a test prediction
        try:
            test_dt = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            test_result = self.predict_single(test_dt)
            health['test_prediction_successful'] = test_result['status'] == 'success'
        except Exception as e:
            health['status'] = 'unhealthy'
            health['error'] = str(e)
            health['test_prediction_successful'] = False
        
        return health


class SimplePredictionService:
    """
    Simplified prediction service for easy deployment.
    """
    
    def __init__(self, model_path: Path):
        """Initialize the service."""
        from config.config import MODEL_CONFIG, MODEL_DIR, MONITORING_CONFIG
        
        config = {
            'MODEL_CONFIG': MODEL_CONFIG,
            'MODEL_DIR': MODEL_DIR,
            'MONITORING_CONFIG': MONITORING_CONFIG,
        }
        
        self.api = PredictionAPI(model_path, config)
        logger.info("SimplePredictionService initialized")
    
    def predict(self, datetime_str: str) -> float:
        """
        Make a simple prediction.
        
        Args:
            datetime_str: Datetime string
            
        Returns:
            Predicted MW value
        """
        result = self.api.predict_single(datetime_str)
        if result['status'] == 'success':
            return result['predicted_mw']
        else:
            raise ValueError(f"Prediction failed: {result.get('error_message', 'Unknown error')}")
    
    def predict_next_day(self, start_datetime: Optional[str] = None) -> pd.DataFrame:
        """
        Predict for the next 24 hours.
        
        Args:
            start_datetime: Starting datetime (default: now)
            
        Returns:
            DataFrame with predictions
        """
        if start_datetime is None:
            start_datetime = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        results = self.api.predict_next_n_hours(start_datetime, n_hours=24)
        
        df = pd.DataFrame(results)
        return df[['datetime', 'predicted_mw']]
