"""
Model Training Module for PJME Energy Consumption Forecasting
Implements Random Forest model training with cross-validation
"""

import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional
from datetime import datetime

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Set up logging
logger = logging.getLogger('pjme_forecasting.training')


class PJMEModelTrainer:
    """
    Production-ready model trainer for PJME energy consumption forecasting.
    
    Features:
    - Random Forest model training
    - Time-series cross-validation
    - Model versioning and persistence
    - Performance tracking
    - Retraining capability
    """
    
    def __init__(self, model_config: dict, model_dir: Path):
        """
        Initialize the model trainer.
        
        Args:
            model_config: Configuration dictionary for model hyperparameters
            model_dir: Directory to save trained models
        """
        self.model_config = model_config
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True, parents=True)
        
        self.model = None
        self.feature_names = []
        self.training_stats = {}
        
        logger.info(f"Initialized ModelTrainer with config: {model_config}")
    
    def calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Percentage Error.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            MAPE value
        """
        # Avoid division by zero
        mask = y_true != 0
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))
        return mape
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance using multiple metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary with evaluation metrics
        """
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = self.calculate_mape(y_true, y_pred)
        
        # Calculate additional metrics
        r2_score = 1 - (np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
        
        metrics = {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'r2_score': r2_score,
            'mean_prediction': np.mean(y_pred),
            'std_prediction': np.std(y_pred),
        }
        
        logger.info(f"Model evaluation - MAE: {mae:.2f}, MAPE: {mape:.4f}, RMSE: {rmse:.2f}, R2: {r2_score:.4f}")
        
        return metrics
    
    def cross_validate(self, X: pd.DataFrame, y: pd.Series, 
                      n_splits: int = 3) -> Dict[str, list]:
        """
        Perform time-series cross-validation.
        
        Args:
            X: Feature matrix
            y: Target variable
            n_splits: Number of CV splits
            
        Returns:
            Dictionary with CV metrics for each fold
        """
        logger.info(f"Starting {n_splits}-fold time-series cross-validation")
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        cv_results = {
            'mae': [],
            'rmse': [],
            'mape': [],
        }
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
            logger.info(f"Processing fold {fold}/{n_splits}")
            
            X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
            y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
            
            # Train model on fold
            fold_model = RandomForestRegressor(**self.model_config)
            fold_model.fit(X_train_fold, y_train_fold)
            
            # Predict and evaluate
            y_pred_fold = fold_model.predict(X_val_fold)
            fold_metrics = self.evaluate_model(y_val_fold.values, y_pred_fold)
            
            cv_results['mae'].append(fold_metrics['mae'])
            cv_results['rmse'].append(fold_metrics['rmse'])
            cv_results['mape'].append(fold_metrics['mape'])
            
            logger.info(f"Fold {fold} - MAE: {fold_metrics['mae']:.2f}, MAPE: {fold_metrics['mape']:.4f}")
        
        # Calculate mean and std for each metric
        cv_summary = {}
        for metric, values in cv_results.items():
            cv_summary[f'{metric}_mean'] = np.mean(values)
            cv_summary[f'{metric}_std'] = np.std(values)
        
        logger.info(f"Cross-validation complete: {cv_summary}")
        
        return cv_results, cv_summary
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
             X_test: Optional[pd.DataFrame] = None,
             y_test: Optional[pd.Series] = None,
             perform_cv: bool = True) -> Dict[str, any]:
        """
        Train the Random Forest model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features (optional)
            y_test: Test target (optional)
            perform_cv: Whether to perform cross-validation
            
        Returns:
            Dictionary with training results
        """
        logger.info(f"Starting model training with {len(X_train)} samples")
        logger.info(f"Number of features: {X_train.shape[1]}")
        
        self.feature_names = X_train.columns.tolist()
        
        # Initialize and train model
        self.model = RandomForestRegressor(**self.model_config)
        
        training_start = datetime.now()
        self.model.fit(X_train, y_train)
        training_time = (datetime.now() - training_start).total_seconds()
        
        logger.info(f"Model training completed in {training_time:.2f} seconds")
        
        # Evaluate on training set
        y_train_pred = self.model.predict(X_train)
        train_metrics = self.evaluate_model(y_train.values, y_train_pred)
        
        results = {
            'training_time': training_time,
            'train_metrics': train_metrics,
            'n_samples': len(X_train),
            'n_features': X_train.shape[1],
        }
        
        # Evaluate on test set if provided
        if X_test is not None and y_test is not None:
            logger.info("Evaluating on test set")
            y_test_pred = self.model.predict(X_test)
            test_metrics = self.evaluate_model(y_test.values, y_test_pred)
            results['test_metrics'] = test_metrics
            results['test_predictions'] = y_test_pred
        
        # Perform cross-validation if requested
        if perform_cv:
            cv_results, cv_summary = self.cross_validate(X_train, y_train)
            results['cv_results'] = cv_results
            results['cv_summary'] = cv_summary
        
        # Get feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        results['feature_importance'] = feature_importance
        
        logger.info("Top 10 important features:")
        for idx, row in feature_importance.head(10).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        
        self.training_stats = results
        
        return results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the trained model.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of predictions
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Ensure features match training
        if set(X.columns) != set(self.feature_names):
            missing = set(self.feature_names) - set(X.columns)
            extra = set(X.columns) - set(self.feature_names)
            if missing:
                logger.warning(f"Missing features: {missing}")
            if extra:
                logger.warning(f"Extra features: {extra}")
            
            # Reorder columns to match training
            X = X[self.feature_names]
        
        predictions = self.model.predict(X)
        logger.info(f"Generated {len(predictions)} predictions")
        
        return predictions
    
    def save_model(self, version: Optional[str] = None) -> Path:
        """
        Save the trained model to disk.
        
        Args:
            version: Model version string (default: timestamp)
            
        Returns:
            Path to saved model
        """
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")
        
        if version is None:
            version = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        model_path = self.model_dir / f"pjme_rf_model_{version}.joblib"
        metadata_path = self.model_dir / f"pjme_rf_metadata_{version}.joblib"
        
        # Save model
        joblib.dump(self.model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Save metadata
        metadata = {
            'version': version,
            'timestamp': datetime.now().isoformat(),
            'feature_names': self.feature_names,
            'model_config': self.model_config,
            'training_stats': self.training_stats,
        }
        joblib.dump(metadata, metadata_path)
        logger.info(f"Metadata saved to {metadata_path}")
        
        return model_path
    
    def load_model(self, model_path: Path) -> None:
        """
        Load a trained model from disk.
        
        Args:
            model_path: Path to saved model
        """
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")
        
        # Try to load metadata
        version = model_path.stem.split('_')[-1]
        metadata_path = model_path.parent / f"pjme_rf_metadata_{version}.joblib"
        
        if metadata_path.exists():
            metadata = joblib.load(metadata_path)
            self.feature_names = metadata.get('feature_names', [])
            self.model_config = metadata.get('model_config', {})
            self.training_stats = metadata.get('training_stats', {})
            logger.info(f"Metadata loaded from {metadata_path}")
        else:
            logger.warning("Metadata file not found")
    
    def check_retraining_needed(self, current_mape: float, 
                               baseline_mape: float,
                               drift_threshold: float = 0.02) -> bool:
        """
        Check if model retraining is needed based on performance drift.
        
        Args:
            current_mape: Current model MAPE
            baseline_mape: Baseline MAPE from initial training
            drift_threshold: Threshold for triggering retraining
            
        Returns:
            Boolean indicating if retraining is needed
        """
        drift = current_mape - baseline_mape
        needs_retraining = drift > drift_threshold
        
        if needs_retraining:
            logger.warning(f"Model drift detected: {drift:.4f} > {drift_threshold}")
            logger.warning(f"Current MAPE: {current_mape:.4f}, Baseline: {baseline_mape:.4f}")
        else:
            logger.info(f"Model performance stable. Drift: {drift:.4f}")
        
        return needs_retraining
