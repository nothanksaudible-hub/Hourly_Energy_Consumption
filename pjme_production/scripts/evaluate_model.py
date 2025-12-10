"""
Model Evaluation Script for PJME Energy Consumption Forecasting
Comprehensive evaluation and retraining assessment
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
import argparse

from data_preprocessing import PJMEDataPreprocessor
from model_trainer import PJMEModelTrainer
from monitoring import PerformanceMonitor
from config import DATA_CONFIG, MODEL_CONFIG, MODEL_DIR, LOG_DIR, PERFORMANCE_THRESHOLDS, RETRAINING_CONFIG

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / 'evaluation.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger('pjme_forecasting.evaluation')


def load_latest_model(model_dir: Path) -> Path:
    """Find and return the path to the latest trained model."""
    model_files = list(model_dir.glob('pjme_rf_model_*.joblib'))
    if not model_files:
        raise FileNotFoundError("No trained models found")
    
    # Sort by modification time and get the latest
    latest_model = max(model_files, key=lambda p: p.stat().st_mtime)
    return latest_model


def evaluate_model(model_path: Path, data_path: Path) -> dict:
    """
    Evaluate a trained model on new data.
    
    Args:
        model_path: Path to trained model
        data_path: Path to evaluation data
        
    Returns:
        Evaluation results dictionary
    """
    logger.info("="*80)
    logger.info("PJME Model Evaluation")
    logger.info("="*80)
    logger.info(f"Model: {model_path}")
    logger.info(f"Data: {data_path}")
    
    # Load and preprocess data
    logger.info("\nLoading and preprocessing data...")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} records")
    
    preprocessor = PJMEDataPreprocessor(company_name=DATA_CONFIG['company_name'])
    df_processed, feature_cols = preprocessor.prepare_features(
        df,
        datetime_col=DATA_CONFIG['datetime_column'],
        target_col=DATA_CONFIG['target_column']
    )
    
    # Split data
    train_df, test_df = preprocessor.split_train_test(
        df_processed,
        datetime_col=DATA_CONFIG['datetime_column'],
        train_ratio=DATA_CONFIG['train_test_split_ratio']
    )
    
    X_test = test_df[feature_cols]
    y_test = test_df[DATA_CONFIG['target_column']]
    
    # Load model
    logger.info("\nLoading model...")
    trainer = PJMEModelTrainer(
        model_config=MODEL_CONFIG,
        model_dir=MODEL_DIR
    )
    trainer.load_model(model_path)
    
    # Make predictions
    logger.info("\nGenerating predictions...")
    y_pred = trainer.predict(X_test)
    
    # Evaluate
    logger.info("\nEvaluating performance...")
    metrics = trainer.evaluate_model(y_test.values, y_pred)
    
    logger.info("\nEvaluation Results:")
    logger.info(f"  MAE:  {metrics['mae']:.2f} MW")
    logger.info(f"  MAPE: {metrics['mape']:.4f} ({metrics['mape']*100:.2f}%)")
    logger.info(f"  RMSE: {metrics['rmse']:.2f} MW")
    logger.info(f"  R²:   {metrics['r2_score']:.4f}")
    
    # Monitor performance
    monitor = PerformanceMonitor(
        thresholds=PERFORMANCE_THRESHOLDS,
        log_dir=LOG_DIR
    )
    
    monitor_metrics = monitor.track_metrics(
        y_test.values,
        y_pred,
        metadata={
            'dataset': 'evaluation',
            'model_path': str(model_path),
            'n_samples': len(y_test),
            'evaluation_date': datetime.now().isoformat()
        }
    )
    
    # Check if retraining is needed
    logger.info("\n[Retraining Assessment]")
    baseline_mape = PERFORMANCE_THRESHOLDS['target_mape']
    current_mape = metrics['mape']
    
    needs_retraining = trainer.check_retraining_needed(
        current_mape=current_mape,
        baseline_mape=baseline_mape,
        drift_threshold=RETRAINING_CONFIG['drift_threshold']
    )
    
    drift_info = monitor.detect_drift(
        baseline_mape=baseline_mape,
        current_mape=current_mape,
        threshold=RETRAINING_CONFIG['drift_threshold']
    )
    
    if needs_retraining:
        logger.warning("⚠ Retraining recommended based on performance drift")
    else:
        logger.info("✓ Model performance is stable, no retraining needed")
    
    # Generate comprehensive report
    logger.info("\nGenerating performance report...")
    report = monitor.generate_performance_report(period_days=7)
    report_path = monitor.save_report(
        report,
        f'evaluation_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    )
    
    results = {
        'evaluation_date': datetime.now().isoformat(),
        'model_path': str(model_path),
        'data_path': str(data_path),
        'metrics': metrics,
        'drift_info': drift_info,
        'needs_retraining': needs_retraining,
        'report_path': str(report_path),
        'n_test_samples': len(y_test),
    }
    
    logger.info("="*80)
    logger.info("Evaluation completed!")
    logger.info("="*80)
    
    return results


def compare_models(model_paths: list, data_path: Path) -> pd.DataFrame:
    """
    Compare multiple models on the same dataset.
    
    Args:
        model_paths: List of model paths
        data_path: Path to evaluation data
        
    Returns:
        DataFrame with comparison results
    """
    logger.info("="*80)
    logger.info(f"Comparing {len(model_paths)} models")
    logger.info("="*80)
    
    results = []
    
    for model_path in model_paths:
        logger.info(f"\nEvaluating: {model_path.name}")
        try:
            eval_result = evaluate_model(model_path, data_path)
            
            results.append({
                'model_name': model_path.name,
                'model_path': str(model_path),
                'mae': eval_result['metrics']['mae'],
                'mape': eval_result['metrics']['mape'],
                'rmse': eval_result['metrics']['rmse'],
                'r2_score': eval_result['metrics']['r2_score'],
                'evaluation_date': eval_result['evaluation_date'],
            })
        except Exception as e:
            logger.error(f"Failed to evaluate {model_path}: {e}")
    
    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.sort_values('mape')
    
    logger.info("\n" + "="*80)
    logger.info("Model Comparison Results")
    logger.info("="*80)
    logger.info(comparison_df.to_string(index=False))
    
    # Save comparison
    comparison_path = LOG_DIR / f'model_comparison_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    comparison_df.to_csv(comparison_path, index=False)
    logger.info(f"\nComparison saved to: {comparison_path}")
    
    return comparison_df


def main():
    """Main evaluation pipeline."""
    parser = argparse.ArgumentParser(description='Evaluate PJME forecasting model')
    parser.add_argument('--model', type=str, help='Path to specific model (default: latest)')
    parser.add_argument('--data', type=str, help='Path to data (default: PJME_hourly.csv)')
    parser.add_argument('--compare-all', action='store_true', help='Compare all available models')
    
    args = parser.parse_args()
    
    # Determine data path
    data_path = Path(args.data) if args.data else DATA_CONFIG['pjme_data_path']
    
    try:
        if args.compare_all:
            # Compare all models
            model_files = list(MODEL_DIR.glob('pjme_rf_model_*.joblib'))
            if not model_files:
                logger.error("No models found to compare")
                return
            
            comparison_df = compare_models(model_files, data_path)
            
        else:
            # Evaluate single model
            if args.model:
                model_path = Path(args.model)
            else:
                model_path = load_latest_model(MODEL_DIR)
                logger.info(f"Using latest model: {model_path}")
            
            results = evaluate_model(model_path, data_path)
            
            # Save results
            results_path = LOG_DIR / f'evaluation_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            logger.info(f"\nResults saved to: {results_path}")
    
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
