"""
Deployment Script for PJME Prediction Service
Simple REST API deployment for production predictions
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
sys.path.insert(0, str(Path(__file__).parent.parent / 'config'))

import logging
from datetime import datetime
import argparse

from prediction_api import SimplePredictionService
from config import MODEL_DIR, LOG_DIR

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / 'prediction_service.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger('pjme_forecasting.deployment')


def find_latest_model() -> Path:
    """Find the latest trained model."""
    model_files = list(MODEL_DIR.glob('pjme_rf_model_*.joblib'))
    if not model_files:
        raise FileNotFoundError("No trained models found. Please train a model first.")
    
    latest_model = max(model_files, key=lambda p: p.stat().st_mtime)
    return latest_model


def test_prediction_service(service: SimplePredictionService):
    """Test the prediction service with sample predictions."""
    logger.info("\n" + "="*80)
    logger.info("Testing Prediction Service")
    logger.info("="*80)
    
    # Test single prediction
    test_datetime = "2015-01-01 12:00:00"
    logger.info(f"\nTest 1: Single prediction for {test_datetime}")
    try:
        prediction = service.predict(test_datetime)
        logger.info(f"✓ Predicted MW: {prediction:.2f}")
    except Exception as e:
        logger.error(f"✗ Prediction failed: {e}")
        return False
    
    # Test batch prediction (next 24 hours)
    logger.info(f"\nTest 2: Batch prediction for next 24 hours from {test_datetime}")
    try:
        predictions_df = service.predict_next_day(test_datetime)
        logger.info(f"✓ Generated {len(predictions_df)} predictions")
        logger.info(f"\nFirst 5 predictions:")
        logger.info(predictions_df.head().to_string(index=False))
        logger.info(f"\nPrediction statistics:")
        logger.info(f"  Mean: {predictions_df['predicted_mw'].mean():.2f} MW")
        logger.info(f"  Min:  {predictions_df['predicted_mw'].min():.2f} MW")
        logger.info(f"  Max:  {predictions_df['predicted_mw'].max():.2f} MW")
    except Exception as e:
        logger.error(f"✗ Batch prediction failed: {e}")
        return False
    
    # Test API health
    logger.info("\nTest 3: API health check")
    try:
        health = service.api.health_check()
        logger.info(f"✓ Health status: {health['status']}")
        logger.info(f"  Model loaded: {health['model_loaded']}")
        logger.info(f"  Test prediction: {health['test_prediction_successful']}")
    except Exception as e:
        logger.error(f"✗ Health check failed: {e}")
        return False
    
    logger.info("\n" + "="*80)
    logger.info("All tests passed! Service is ready for deployment.")
    logger.info("="*80)
    
    return True


def interactive_mode(service: SimplePredictionService):
    """Run the service in interactive mode."""
    logger.info("\n" + "="*80)
    logger.info("PJME Energy Consumption Prediction Service - Interactive Mode")
    logger.info("="*80)
    logger.info("\nCommands:")
    logger.info("  predict <datetime>       - Predict for a specific datetime")
    logger.info("  predict-day <datetime>   - Predict next 24 hours")
    logger.info("  stats                    - Show API statistics")
    logger.info("  health                   - Check service health")
    logger.info("  quit                     - Exit")
    logger.info("="*80)
    
    while True:
        try:
            user_input = input("\n> ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == 'quit':
                logger.info("Shutting down...")
                break
            
            elif user_input.startswith('predict-day'):
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2:
                    datetime_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                else:
                    datetime_str = parts[1]
                
                predictions_df = service.predict_next_day(datetime_str)
                print(f"\nPredictions for next 24 hours from {datetime_str}:")
                print(predictions_df.to_string(index=False))
            
            elif user_input.startswith('predict'):
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2:
                    print("Usage: predict <datetime>")
                    continue
                
                datetime_str = parts[1]
                prediction = service.predict(datetime_str)
                print(f"\nPredicted MW for {datetime_str}: {prediction:.2f}")
            
            elif user_input.lower() == 'stats':
                stats = service.api.get_statistics()
                print("\nAPI Statistics:")
                for key, value in stats.items():
                    print(f"  {key}: {value}")
            
            elif user_input.lower() == 'health':
                health = service.api.health_check()
                print("\nHealth Check:")
                for key, value in health.items():
                    print(f"  {key}: {value}")
            
            else:
                print("Unknown command. Type 'quit' to exit.")
        
        except KeyboardInterrupt:
            logger.info("\nInterrupted by user")
            break
        except Exception as e:
            logger.error(f"Error: {e}")


def main():
    """Main deployment function."""
    parser = argparse.ArgumentParser(description='Deploy PJME Prediction Service')
    parser.add_argument('--model', type=str, help='Path to specific model (default: latest)')
    parser.add_argument('--test', action='store_true', help='Run tests only')
    parser.add_argument('--interactive', action='store_true', help='Run in interactive mode')
    
    args = parser.parse_args()
    
    try:
        # Find or load model
        if args.model:
            model_path = Path(args.model)
        else:
            model_path = find_latest_model()
        
        logger.info("="*80)
        logger.info("PJME Energy Consumption Forecasting - Prediction Service Deployment")
        logger.info("="*80)
        logger.info(f"Model: {model_path}")
        logger.info(f"Deployment time: {datetime.now().isoformat()}")
        
        # Initialize service
        logger.info("\nInitializing prediction service...")
        service = SimplePredictionService(model_path)
        logger.info("✓ Service initialized successfully")
        
        # Run tests
        if args.test or args.interactive:
            success = test_prediction_service(service)
            if not success:
                logger.error("Service tests failed. Please fix issues before deployment.")
                return
        
        # Run interactive mode if requested
        if args.interactive:
            interactive_mode(service)
        else:
            logger.info("\n" + "="*80)
            logger.info("Prediction Service Ready")
            logger.info("="*80)
            logger.info("\nThe service is ready for production deployment.")
            logger.info("To use the service in your application:")
            logger.info("  from prediction_api import SimplePredictionService")
            logger.info(f"  service = SimplePredictionService('{model_path}')")
            logger.info("  prediction = service.predict('2015-01-01 12:00:00')")
            logger.info("\nTo run in interactive mode:")
            logger.info("  python deploy_prediction_service.py --interactive")
            logger.info("="*80)
    
    except Exception as e:
        logger.error(f"Deployment failed: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
