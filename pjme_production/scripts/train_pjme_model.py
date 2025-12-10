"""
Training Script for PJME Energy Consumption Forecasting Model
Implements complete training pipeline as per strategic plan
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
sys.path.insert(0, str(Path(__file__).parent.parent / 'config'))

import pandas as pd
import numpy as np
import logging
import json
from datetime import datetime

from data_preprocessing import PJMEDataPreprocessor
from model_trainer import PJMEModelTrainer
from monitoring import PerformanceMonitor
from config import DATA_CONFIG, MODEL_CONFIG, MODEL_DIR, LOG_DIR, PERFORMANCE_THRESHOLDS

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / 'training.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger('pjme_forecasting.training_script')


def main():
    """Main training pipeline for PJME model."""
    
    logger.info("="*80)
    logger.info("PJME Energy Consumption Forecasting - Model Training")
    logger.info("="*80)
    logger.info(f"Training started at: {datetime.now().isoformat()}")
    
    try:
        # Step 1: Load data
        logger.info("\n[Step 1/6] Loading PJME data...")
        data_path = DATA_CONFIG['pjme_data_path']
        logger.info(f"Data path: {data_path}")
        
        if not data_path.exists():
            logger.error(f"Data file not found: {data_path}")
            return
        
        df = pd.read_csv(data_path)
        logger.info(f"Loaded {len(df)} records")
        logger.info(f"Date range: {df[DATA_CONFIG['datetime_column']].min()} to {df[DATA_CONFIG['datetime_column']].max()}")
        
        # Step 2: Preprocess data
        logger.info("\n[Step 2/6] Preprocessing data and engineering features...")
        preprocessor = PJMEDataPreprocessor(company_name=DATA_CONFIG['company_name'])
        
        # Get statistics before preprocessing
        stats = preprocessor.get_statistics(df, DATA_CONFIG['target_column'])
        logger.info(f"Energy consumption statistics: {stats}")
        
        # Prepare features
        df_processed, feature_cols = preprocessor.prepare_features(
            df,
            datetime_col=DATA_CONFIG['datetime_column'],
            target_col=DATA_CONFIG['target_column']
        )
        
        logger.info(f"Feature engineering complete. Total features: {len(feature_cols)}")
        
        # Step 3: Split data
        logger.info("\n[Step 3/6] Splitting data into train and test sets...")
        train_df, test_df = preprocessor.split_train_test(
            df_processed,
            datetime_col=DATA_CONFIG['datetime_column'],
            train_ratio=DATA_CONFIG['train_test_split_ratio']
        )
        
        # Prepare X and y
        X_train = train_df[feature_cols]
        y_train = train_df[DATA_CONFIG['target_column']]
        X_test = test_df[feature_cols]
        y_test = test_df[DATA_CONFIG['target_column']]
        
        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Test set: {len(X_test)} samples")
        
        # Step 4: Train model
        logger.info("\n[Step 4/6] Training Random Forest model...")
        logger.info(f"Model configuration: {MODEL_CONFIG}")
        
        trainer = PJMEModelTrainer(
            model_config=MODEL_CONFIG,
            model_dir=MODEL_DIR
        )
        
        training_results = trainer.train(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            perform_cv=True
        )
        
        logger.info(f"Training completed in {training_results['training_time']:.2f} seconds")
        
        # Step 5: Evaluate model
        logger.info("\n[Step 5/6] Evaluating model performance...")
        
        # Training metrics
        train_metrics = training_results['train_metrics']
        logger.info("\nTraining Set Performance:")
        logger.info(f"  MAE:  {train_metrics['mae']:.2f} MW")
        logger.info(f"  MAPE: {train_metrics['mape']:.4f} ({train_metrics['mape']*100:.2f}%)")
        logger.info(f"  RMSE: {train_metrics['rmse']:.2f} MW")
        logger.info(f"  R²:   {train_metrics['r2_score']:.4f}")
        
        # Test metrics
        test_metrics = training_results['test_metrics']
        logger.info("\nTest Set Performance:")
        logger.info(f"  MAE:  {test_metrics['mae']:.2f} MW")
        logger.info(f"  MAPE: {test_metrics['mape']:.4f} ({test_metrics['mape']*100:.2f}%)")
        logger.info(f"  RMSE: {test_metrics['rmse']:.2f} MW")
        logger.info(f"  R²:   {test_metrics['r2_score']:.4f}")
        
        # Cross-validation metrics
        if 'cv_summary' in training_results:
            cv_summary = training_results['cv_summary']
            logger.info("\nCross-Validation Performance:")
            logger.info(f"  MAE:  {cv_summary['mae_mean']:.2f} ± {cv_summary['mae_std']:.2f} MW")
            logger.info(f"  MAPE: {cv_summary['mape_mean']:.4f} ± {cv_summary['mape_std']:.4f}")
            logger.info(f"  RMSE: {cv_summary['rmse_mean']:.2f} ± {cv_summary['rmse_std']:.2f} MW")
        
        # Check against strategic plan thresholds
        logger.info("\n[Threshold Evaluation]")
        logger.info(f"Target MAPE (Tier 1): {PERFORMANCE_THRESHOLDS['target_mape']*100:.1f}%")
        logger.info(f"Actual Test MAPE: {test_metrics['mape']*100:.2f}%")
        
        if test_metrics['mape'] <= PERFORMANCE_THRESHOLDS['target_mape']:
            logger.info("✓ Model meets Tier 1 target threshold!")
        elif test_metrics['mape'] <= PERFORMANCE_THRESHOLDS['alert_mape']:
            logger.warning("⚠ Model exceeds target but below alert threshold")
        else:
            logger.warning("⚠ Model performance needs improvement")
        
        # Monitor performance
        monitor = PerformanceMonitor(
            thresholds=PERFORMANCE_THRESHOLDS,
            log_dir=LOG_DIR
        )
        
        y_test_pred = training_results['test_predictions']
        monitor_metrics = monitor.track_metrics(
            y_test.values,
            y_test_pred,
            metadata={
                'dataset': 'test',
                'model_version': 'initial',
                'n_samples': len(y_test)
            }
        )
        
        # Step 6: Save model
        logger.info("\n[Step 6/6] Saving trained model...")
        version = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = trainer.save_model(version=version)
        logger.info(f"Model saved to: {model_path}")
        
        # Save training summary
        summary = {
            'training_date': datetime.now().isoformat(),
            'model_version': version,
            'data_path': str(data_path),
            'n_train_samples': len(X_train),
            'n_test_samples': len(X_test),
            'n_features': len(feature_cols),
            'model_config': MODEL_CONFIG,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'cv_summary': training_results.get('cv_summary', {}),
            'feature_importance_top10': training_results['feature_importance'].head(10).to_dict('records'),
            'model_path': str(model_path),
        }
        
        summary_path = MODEL_DIR / f'training_summary_{version}.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Training summary saved to: {summary_path}")
        
        # Generate performance report
        logger.info("\nGenerating performance report...")
        report = monitor.generate_performance_report(period_days=1)
        report_path = monitor.save_report(report, f'initial_training_report_{version}.json')
        
        logger.info("\n" + "="*80)
        logger.info("Training completed successfully!")
        logger.info("="*80)
        logger.info(f"Model version: {version}")
        logger.info(f"Test MAPE: {test_metrics['mape']*100:.2f}%")
        logger.info(f"Test MAE: {test_metrics['mae']:.2f} MW")
        logger.info(f"Model path: {model_path}")
        logger.info("="*80)
        
        return model_path, summary
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
