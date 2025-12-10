"""
Monitoring and Performance Tracking Module for PJME Forecasting
Implements comprehensive monitoring as per strategic plan
"""

import pandas as pd
import numpy as np
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timedelta

# Set up logging
logger = logging.getLogger('pjme_forecasting.monitoring')


class PerformanceMonitor:
    """
    Production-ready performance monitoring system.
    
    Features:
    - Real-time metric tracking (MAE, MAPE, RMSE)
    - Performance threshold alerts
    - Model drift detection
    - Performance reports
    - Historical metric tracking
    """
    
    def __init__(self, thresholds: dict, log_dir: Path):
        """
        Initialize the performance monitor.
        
        Args:
            thresholds: Performance threshold configuration
            log_dir: Directory for storing logs
        """
        self.thresholds = thresholds
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True, parents=True)
        
        self.metrics_history = []
        self.alerts = []
        
        logger.info(f"PerformanceMonitor initialized with thresholds: {thresholds}")
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate performance metrics.
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            
        Returns:
            Dictionary with metrics
        """
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        
        # MAPE calculation with zero handling
        mask = y_true != 0
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))
        
        # Additional metrics
        bias = np.mean(y_pred - y_true)
        max_error = np.max(np.abs(y_true - y_pred))
        
        metrics = {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'bias': bias,
            'max_error': max_error,
            'timestamp': datetime.now().isoformat(),
        }
        
        return metrics
    
    def check_thresholds(self, metrics: Dict[str, float]) -> List[Dict]:
        """
        Check if metrics exceed defined thresholds.
        
        Args:
            metrics: Calculated metrics
            
        Returns:
            List of alerts
        """
        alerts = []
        
        # Check MAPE thresholds
        mape = metrics['mape']
        if mape > self.thresholds.get('critical_mape', 0.12):
            alert = {
                'level': 'CRITICAL',
                'metric': 'MAPE',
                'value': mape,
                'threshold': self.thresholds['critical_mape'],
                'message': f"MAPE {mape:.4f} exceeds critical threshold {self.thresholds['critical_mape']:.4f}",
                'timestamp': datetime.now().isoformat(),
            }
            alerts.append(alert)
            logger.critical(alert['message'])
        
        elif mape > self.thresholds.get('alert_mape', 0.10):
            alert = {
                'level': 'WARNING',
                'metric': 'MAPE',
                'value': mape,
                'threshold': self.thresholds['alert_mape'],
                'message': f"MAPE {mape:.4f} exceeds warning threshold {self.thresholds['alert_mape']:.4f}",
                'timestamp': datetime.now().isoformat(),
            }
            alerts.append(alert)
            logger.warning(alert['message'])
        
        elif mape <= self.thresholds.get('target_mape', 0.08):
            logger.info(f"MAPE {mape:.4f} meets target threshold {self.thresholds['target_mape']:.4f}")
        
        # Check MAE thresholds
        mae = metrics['mae']
        max_mae = self.thresholds.get('max_mae', 1200)
        if mae > max_mae:
            alert = {
                'level': 'WARNING',
                'metric': 'MAE',
                'value': mae,
                'threshold': max_mae,
                'message': f"MAE {mae:.2f} MW exceeds threshold {max_mae} MW",
                'timestamp': datetime.now().isoformat(),
            }
            alerts.append(alert)
            logger.warning(alert['message'])
        
        return alerts
    
    def track_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                     metadata: Optional[Dict] = None) -> Dict:
        """
        Track performance metrics and check thresholds.
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            metadata: Additional metadata
            
        Returns:
            Dictionary with metrics and alerts
        """
        # Calculate metrics
        metrics = self.calculate_metrics(y_true, y_pred)
        
        # Add metadata if provided
        if metadata:
            metrics.update(metadata)
        
        # Check thresholds
        alerts = self.check_thresholds(metrics)
        metrics['alerts'] = alerts
        
        # Store in history
        self.metrics_history.append(metrics)
        self.alerts.extend(alerts)
        
        # Log to file
        self.log_metrics(metrics)
        
        return metrics
    
    def log_metrics(self, metrics: Dict) -> None:
        """
        Log metrics to file.
        
        Args:
            metrics: Metrics dictionary
        """
        log_file = self.log_dir / f"metrics_{datetime.now().strftime('%Y%m%d')}.jsonl"
        
        with open(log_file, 'a') as f:
            f.write(json.dumps(metrics) + '\n')
    
    def get_metrics_summary(self, hours: int = 24) -> Dict:
        """
        Get summary of recent metrics.
        
        Args:
            hours: Number of hours to look back
            
        Returns:
            Summary dictionary
        """
        if not self.metrics_history:
            return {'status': 'no_data'}
        
        cutoff_time = datetime.now() - timedelta(hours=hours)
        recent_metrics = [
            m for m in self.metrics_history
            if datetime.fromisoformat(m['timestamp']) > cutoff_time
        ]
        
        if not recent_metrics:
            return {'status': 'no_recent_data'}
        
        summary = {
            'period_hours': hours,
            'n_evaluations': len(recent_metrics),
            'mae_mean': np.mean([m['mae'] for m in recent_metrics]),
            'mae_std': np.std([m['mae'] for m in recent_metrics]),
            'mape_mean': np.mean([m['mape'] for m in recent_metrics]),
            'mape_std': np.std([m['mape'] for m in recent_metrics]),
            'rmse_mean': np.mean([m['rmse'] for m in recent_metrics]),
            'rmse_std': np.std([m['rmse'] for m in recent_metrics]),
            'recent_alerts': len([a for a in self.alerts 
                                 if datetime.fromisoformat(a['timestamp']) > cutoff_time]),
            'timestamp': datetime.now().isoformat(),
        }
        
        return summary
    
    def detect_drift(self, baseline_mape: float, current_mape: float,
                    threshold: float = 0.02) -> Dict:
        """
        Detect model performance drift.
        
        Args:
            baseline_mape: Baseline MAPE from training
            current_mape: Current MAPE
            threshold: Drift threshold
            
        Returns:
            Drift detection result
        """
        drift = current_mape - baseline_mape
        drift_detected = drift > threshold
        
        result = {
            'drift_detected': drift_detected,
            'baseline_mape': baseline_mape,
            'current_mape': current_mape,
            'drift': drift,
            'drift_percentage': (drift / baseline_mape) * 100,
            'threshold': threshold,
            'timestamp': datetime.now().isoformat(),
        }
        
        if drift_detected:
            logger.warning(f"Model drift detected: {drift:.4f} ({result['drift_percentage']:.2f}%)")
            logger.warning(f"Baseline: {baseline_mape:.4f}, Current: {current_mape:.4f}")
        else:
            logger.info(f"No significant drift. Drift: {drift:.4f}")
        
        return result
    
    def generate_performance_report(self, period_days: int = 7) -> Dict:
        """
        Generate comprehensive performance report.
        
        Args:
            period_days: Number of days to include in report
            
        Returns:
            Performance report dictionary
        """
        cutoff_time = datetime.now() - timedelta(days=period_days)
        period_metrics = [
            m for m in self.metrics_history
            if datetime.fromisoformat(m['timestamp']) > cutoff_time
        ]
        
        if not period_metrics:
            return {
                'status': 'insufficient_data',
                'period_days': period_days,
                'timestamp': datetime.now().isoformat(),
            }
        
        # Calculate statistics
        mae_values = [m['mae'] for m in period_metrics]
        mape_values = [m['mape'] for m in period_metrics]
        rmse_values = [m['rmse'] for m in period_metrics]
        
        period_alerts = [
            a for a in self.alerts
            if datetime.fromisoformat(a['timestamp']) > cutoff_time
        ]
        
        report = {
            'report_period_days': period_days,
            'start_date': cutoff_time.isoformat(),
            'end_date': datetime.now().isoformat(),
            'n_evaluations': len(period_metrics),
            
            # MAE statistics
            'mae_mean': np.mean(mae_values),
            'mae_median': np.median(mae_values),
            'mae_min': np.min(mae_values),
            'mae_max': np.max(mae_values),
            'mae_std': np.std(mae_values),
            
            # MAPE statistics
            'mape_mean': np.mean(mape_values),
            'mape_median': np.median(mape_values),
            'mape_min': np.min(mape_values),
            'mape_max': np.max(mape_values),
            'mape_std': np.std(mape_values),
            
            # RMSE statistics
            'rmse_mean': np.mean(rmse_values),
            'rmse_median': np.median(rmse_values),
            'rmse_min': np.min(rmse_values),
            'rmse_max': np.max(rmse_values),
            'rmse_std': np.std(rmse_values),
            
            # Alert summary
            'total_alerts': len(period_alerts),
            'critical_alerts': len([a for a in period_alerts if a['level'] == 'CRITICAL']),
            'warning_alerts': len([a for a in period_alerts if a['level'] == 'WARNING']),
            
            # Threshold compliance
            'mape_meets_target': np.mean(mape_values) <= self.thresholds.get('target_mape', 0.08),
            'mape_below_alert': np.mean(mape_values) < self.thresholds.get('alert_mape', 0.10),
            'mae_below_threshold': np.mean(mae_values) < self.thresholds.get('max_mae', 1200),
            
            'timestamp': datetime.now().isoformat(),
        }
        
        logger.info(f"Performance report generated for {period_days} days")
        logger.info(f"Average MAPE: {report['mape_mean']:.4f}, Average MAE: {report['mae_mean']:.2f}")
        
        return report
    
    def save_report(self, report: Dict, filename: Optional[str] = None) -> Path:
        """
        Save performance report to file.
        
        Args:
            report: Report dictionary
            filename: Output filename (optional)
            
        Returns:
            Path to saved report
        """
        if filename is None:
            filename = f"performance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        report_path = self.log_dir / filename
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Performance report saved to {report_path}")
        
        return report_path
    
    def export_metrics_csv(self, filename: Optional[str] = None) -> Path:
        """
        Export metrics history to CSV.
        
        Args:
            filename: Output filename (optional)
            
        Returns:
            Path to saved CSV
        """
        if not self.metrics_history:
            logger.warning("No metrics to export")
            return None
        
        if filename is None:
            filename = f"metrics_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        csv_path = self.log_dir / filename
        
        # Convert to DataFrame and save
        df = pd.DataFrame(self.metrics_history)
        df.to_csv(csv_path, index=False)
        
        logger.info(f"Metrics exported to {csv_path}")
        
        return csv_path
