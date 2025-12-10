"""
Energy Consumption Prediction using Machine Learning
=====================================================

This script implements a comprehensive machine learning solution for predicting
hourly energy consumption using 16-hour sequential windows from PJME dataset.

Features: First 15 hours of energy consumption
Label: 16th hour energy consumption

Models evaluated:
- Linear Regression
- Ridge Regression
- Random Forest
- Gradient Boosting (XGBoost)
- LightGBM
- Ensemble (Voting Regressor)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Try to import additional libraries
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available, skipping XGBoost models")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM not available, skipping LightGBM models")

import pickle
import json
from datetime import datetime
import os

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class EnergyPredictionPipeline:
    """Complete pipeline for energy consumption prediction"""
    
    def __init__(self, data_path='data/PJME_hourly.csv', window_size=16):
        """
        Initialize the pipeline
        
        Args:
            data_path: Path to the PJME hourly data CSV file
            window_size: Number of hours in each window (default: 16)
        """
        self.data_path = data_path
        self.window_size = window_size
        self.feature_size = window_size - 1  # First 15 hours
        self.models = {}
        self.scaler = StandardScaler()
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def load_data(self):
        """Load and perform initial inspection of the data"""
        print("=" * 80)
        print("STEP 1: LOADING DATA")
        print("=" * 80)
        
        self.df = pd.read_csv(self.data_path)
        print(f"\nDataset shape: {self.df.shape}")
        print(f"\nFirst few rows:")
        print(self.df.head())
        print(f"\nData types:")
        print(self.df.dtypes)
        print(f"\nMissing values:")
        print(self.df.isnull().sum())
        print(f"\nBasic statistics:")
        print(self.df.describe())
        
        # Convert datetime column
        self.df['Datetime'] = pd.to_datetime(self.df['Datetime'])
        
        return self.df
    
    def create_windows(self):
        """
        Create non-overlapping 16-hour windows
        First 15 hours: features (X)
        16th hour: label (y)
        """
        print("\n" + "=" * 80)
        print("STEP 2: CREATING NON-OVERLAPPING WINDOWS")
        print("=" * 80)
        
        energy_values = self.df['PJME_MW'].values
        n_samples = len(energy_values)
        n_windows = n_samples // self.window_size
        
        print(f"\nTotal hourly records: {n_samples}")
        print(f"Window size: {self.window_size} hours")
        print(f"Number of non-overlapping windows: {n_windows}")
        print(f"Records used: {n_windows * self.window_size}")
        print(f"Records discarded: {n_samples % self.window_size}")
        
        # Create windows
        X_list = []
        y_list = []
        
        for i in range(n_windows):
            start_idx = i * self.window_size
            end_idx = start_idx + self.window_size
            window = energy_values[start_idx:end_idx]
            
            # First 15 hours as features
            X_list.append(window[:self.feature_size])
            # 16th hour as label
            y_list.append(window[self.feature_size])
        
        self.X = np.array(X_list)
        self.y = np.array(y_list)
        
        print(f"\nFeatures shape (X): {self.X.shape}")
        print(f"Labels shape (y): {self.y.shape}")
        print(f"\nSample features (first window, first 5 hours): {self.X[0, :5]}")
        print(f"Sample label (16th hour of first window): {self.y[0]}")
        
        return self.X, self.y
    
    def split_and_scale_data(self, test_size=0.2):
        """Split data into train/test sets and scale features"""
        print("\n" + "=" * 80)
        print("STEP 3: SPLITTING AND SCALING DATA")
        print("=" * 80)
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=RANDOM_STATE, shuffle=True
        )
        
        print(f"\nTrain set size: {len(self.X_train)} samples ({(1-test_size)*100:.0f}%)")
        print(f"Test set size: {len(self.X_test)} samples ({test_size*100:.0f}%)")
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"\nFeature scaling applied using StandardScaler")
        print(f"Mean of scaled training features: {self.X_train_scaled.mean():.6f}")
        print(f"Std of scaled training features: {self.X_train_scaled.std():.6f}")
        
        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
    
    def train_linear_regression(self):
        """Train Linear Regression model"""
        print("\n" + "-" * 80)
        print("Training: Linear Regression")
        print("-" * 80)
        
        model = LinearRegression()
        model.fit(self.X_train_scaled, self.y_train)
        
        # Predictions
        y_train_pred = model.predict(self.X_train_scaled)
        y_test_pred = model.predict(self.X_test_scaled)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
        train_mae = mean_absolute_error(self.y_train, y_train_pred)
        test_mae = mean_absolute_error(self.y_test, y_test_pred)
        train_r2 = r2_score(self.y_train, y_train_pred)
        test_r2 = r2_score(self.y_test, y_test_pred)
        
        self.models['Linear Regression'] = model
        self.results['Linear Regression'] = {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'predictions': y_test_pred
        }
        
        print(f"Train RMSE: {train_rmse:.2f} | Test RMSE: {test_rmse:.2f}")
        print(f"Train MAE: {train_mae:.2f} | Test MAE: {test_mae:.2f}")
        print(f"Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f}")
        
        return model
    
    def train_ridge_regression(self, alpha=1.0):
        """Train Ridge Regression model"""
        print("\n" + "-" * 80)
        print(f"Training: Ridge Regression (alpha={alpha})")
        print("-" * 80)
        
        model = Ridge(alpha=alpha, random_state=RANDOM_STATE)
        model.fit(self.X_train_scaled, self.y_train)
        
        # Predictions
        y_train_pred = model.predict(self.X_train_scaled)
        y_test_pred = model.predict(self.X_test_scaled)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
        train_mae = mean_absolute_error(self.y_train, y_train_pred)
        test_mae = mean_absolute_error(self.y_test, y_test_pred)
        train_r2 = r2_score(self.y_train, y_train_pred)
        test_r2 = r2_score(self.y_test, y_test_pred)
        
        self.models['Ridge Regression'] = model
        self.results['Ridge Regression'] = {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'predictions': y_test_pred,
            'alpha': alpha
        }
        
        print(f"Train RMSE: {train_rmse:.2f} | Test RMSE: {test_rmse:.2f}")
        print(f"Train MAE: {train_mae:.2f} | Test MAE: {test_mae:.2f}")
        print(f"Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f}")
        
        return model
    
    def train_random_forest(self, n_estimators=100, max_depth=20):
        """Train Random Forest model"""
        print("\n" + "-" * 80)
        print(f"Training: Random Forest (n_estimators={n_estimators}, max_depth={max_depth})")
        print("-" * 80)
        
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        model.fit(self.X_train_scaled, self.y_train)
        
        # Predictions
        y_train_pred = model.predict(self.X_train_scaled)
        y_test_pred = model.predict(self.X_test_scaled)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
        train_mae = mean_absolute_error(self.y_train, y_train_pred)
        test_mae = mean_absolute_error(self.y_test, y_test_pred)
        train_r2 = r2_score(self.y_train, y_train_pred)
        test_r2 = r2_score(self.y_test, y_test_pred)
        
        self.models['Random Forest'] = model
        self.results['Random Forest'] = {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'predictions': y_test_pred,
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'feature_importance': model.feature_importances_
        }
        
        print(f"Train RMSE: {train_rmse:.2f} | Test RMSE: {test_rmse:.2f}")
        print(f"Train MAE: {train_mae:.2f} | Test MAE: {test_mae:.2f}")
        print(f"Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f}")
        
        return model
    
    def train_gradient_boosting(self, n_estimators=100, learning_rate=0.1, max_depth=5):
        """Train Gradient Boosting model"""
        print("\n" + "-" * 80)
        print(f"Training: Gradient Boosting (n_estimators={n_estimators}, lr={learning_rate}, max_depth={max_depth})")
        print("-" * 80)
        
        model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=RANDOM_STATE
        )
        model.fit(self.X_train_scaled, self.y_train)
        
        # Predictions
        y_train_pred = model.predict(self.X_train_scaled)
        y_test_pred = model.predict(self.X_test_scaled)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
        train_mae = mean_absolute_error(self.y_train, y_train_pred)
        test_mae = mean_absolute_error(self.y_test, y_test_pred)
        train_r2 = r2_score(self.y_train, y_train_pred)
        test_r2 = r2_score(self.y_test, y_test_pred)
        
        self.models['Gradient Boosting'] = model
        self.results['Gradient Boosting'] = {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'predictions': y_test_pred,
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'max_depth': max_depth,
            'feature_importance': model.feature_importances_
        }
        
        print(f"Train RMSE: {train_rmse:.2f} | Test RMSE: {test_rmse:.2f}")
        print(f"Train MAE: {train_mae:.2f} | Test MAE: {test_mae:.2f}")
        print(f"Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f}")
        
        return model
    
    def train_xgboost(self, n_estimators=100, learning_rate=0.1, max_depth=6):
        """Train XGBoost model"""
        if not XGBOOST_AVAILABLE:
            print("\n" + "-" * 80)
            print("Skipping: XGBoost (library not available)")
            print("-" * 80)
            return None
        
        print("\n" + "-" * 80)
        print(f"Training: XGBoost (n_estimators={n_estimators}, lr={learning_rate}, max_depth={max_depth})")
        print("-" * 80)
        
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        model.fit(self.X_train_scaled, self.y_train)
        
        # Predictions
        y_train_pred = model.predict(self.X_train_scaled)
        y_test_pred = model.predict(self.X_test_scaled)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
        train_mae = mean_absolute_error(self.y_train, y_train_pred)
        test_mae = mean_absolute_error(self.y_test, y_test_pred)
        train_r2 = r2_score(self.y_train, y_train_pred)
        test_r2 = r2_score(self.y_test, y_test_pred)
        
        self.models['XGBoost'] = model
        self.results['XGBoost'] = {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'predictions': y_test_pred,
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'max_depth': max_depth,
            'feature_importance': model.feature_importances_
        }
        
        print(f"Train RMSE: {train_rmse:.2f} | Test RMSE: {test_rmse:.2f}")
        print(f"Train MAE: {train_mae:.2f} | Test MAE: {test_mae:.2f}")
        print(f"Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f}")
        
        return model
    
    def train_lightgbm(self, n_estimators=100, learning_rate=0.1, max_depth=6):
        """Train LightGBM model"""
        if not LIGHTGBM_AVAILABLE:
            print("\n" + "-" * 80)
            print("Skipping: LightGBM (library not available)")
            print("-" * 80)
            return None
        
        print("\n" + "-" * 80)
        print(f"Training: LightGBM (n_estimators={n_estimators}, lr={learning_rate}, max_depth={max_depth})")
        print("-" * 80)
        
        model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1
        )
        model.fit(self.X_train_scaled, self.y_train)
        
        # Predictions
        y_train_pred = model.predict(self.X_train_scaled)
        y_test_pred = model.predict(self.X_test_scaled)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
        train_mae = mean_absolute_error(self.y_train, y_train_pred)
        test_mae = mean_absolute_error(self.y_test, y_test_pred)
        train_r2 = r2_score(self.y_train, y_train_pred)
        test_r2 = r2_score(self.y_test, y_test_pred)
        
        self.models['LightGBM'] = model
        self.results['LightGBM'] = {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'predictions': y_test_pred,
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'max_depth': max_depth,
            'feature_importance': model.feature_importances_
        }
        
        print(f"Train RMSE: {train_rmse:.2f} | Test RMSE: {test_rmse:.2f}")
        print(f"Train MAE: {train_mae:.2f} | Test MAE: {test_mae:.2f}")
        print(f"Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f}")
        
        return model
    
    def train_ensemble(self):
        """Train Ensemble model using Voting Regressor"""
        print("\n" + "-" * 80)
        print("Training: Ensemble (Voting Regressor)")
        print("-" * 80)
        
        # Create ensemble from best performing models
        estimators = []
        if 'Random Forest' in self.models:
            estimators.append(('rf', self.models['Random Forest']))
        if 'Gradient Boosting' in self.models:
            estimators.append(('gb', self.models['Gradient Boosting']))
        if XGBOOST_AVAILABLE and 'XGBoost' in self.models:
            estimators.append(('xgb', self.models['XGBoost']))
        if LIGHTGBM_AVAILABLE and 'LightGBM' in self.models:
            estimators.append(('lgb', self.models['LightGBM']))
        
        if len(estimators) < 2:
            print("Not enough models for ensemble. Skipping...")
            return None
        
        model = VotingRegressor(estimators=estimators)
        model.fit(self.X_train_scaled, self.y_train)
        
        # Predictions
        y_train_pred = model.predict(self.X_train_scaled)
        y_test_pred = model.predict(self.X_test_scaled)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
        train_mae = mean_absolute_error(self.y_train, y_train_pred)
        test_mae = mean_absolute_error(self.y_test, y_test_pred)
        train_r2 = r2_score(self.y_train, y_train_pred)
        test_r2 = r2_score(self.y_test, y_test_pred)
        
        self.models['Ensemble'] = model
        self.results['Ensemble'] = {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'predictions': y_test_pred,
            'estimators': [name for name, _ in estimators]
        }
        
        print(f"Ensemble contains: {[name for name, _ in estimators]}")
        print(f"Train RMSE: {train_rmse:.2f} | Test RMSE: {test_rmse:.2f}")
        print(f"Train MAE: {train_mae:.2f} | Test MAE: {test_mae:.2f}")
        print(f"Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f}")
        
        return model
    
    def train_all_models(self):
        """Train all available models"""
        print("\n" + "=" * 80)
        print("STEP 4: TRAINING MODELS")
        print("=" * 80)
        
        self.train_linear_regression()
        self.train_ridge_regression(alpha=10.0)
        self.train_random_forest(n_estimators=100, max_depth=20)
        self.train_gradient_boosting(n_estimators=100, learning_rate=0.1, max_depth=5)
        self.train_xgboost(n_estimators=100, learning_rate=0.1, max_depth=6)
        self.train_lightgbm(n_estimators=100, learning_rate=0.1, max_depth=6)
        self.train_ensemble()
        
        print("\n" + "=" * 80)
        print("All models trained successfully!")
        print("=" * 80)
    
    def compare_models(self):
        """Compare all trained models and select the best one"""
        print("\n" + "=" * 80)
        print("STEP 5: MODEL COMPARISON")
        print("=" * 80)
        
        comparison_data = []
        for name, metrics in self.results.items():
            comparison_data.append({
                'Model': name,
                'Train RMSE': metrics['train_rmse'],
                'Test RMSE': metrics['test_rmse'],
                'Train MAE': metrics['train_mae'],
                'Test MAE': metrics['test_mae'],
                'Train R²': metrics['train_r2'],
                'Test R²': metrics['test_r2']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Test RMSE')
        
        print("\nModel Performance Comparison (sorted by Test RMSE):")
        print(comparison_df.to_string(index=False))
        
        # Select best model based on Test RMSE
        best_idx = comparison_df['Test RMSE'].idxmin()
        self.best_model_name = comparison_df.loc[best_idx, 'Model']
        self.best_model = self.models[self.best_model_name]
        
        print(f"\n{'=' * 80}")
        print(f"BEST MODEL: {self.best_model_name}")
        print(f"Test RMSE: {comparison_df.loc[best_idx, 'Test RMSE']:.2f}")
        print(f"Test MAE: {comparison_df.loc[best_idx, 'Test MAE']:.2f}")
        print(f"Test R²: {comparison_df.loc[best_idx, 'Test R²']:.4f}")
        print(f"{'=' * 80}")
        
        return comparison_df
    
    def visualize_results(self, output_dir='outputs'):
        """Create comprehensive visualizations"""
        print("\n" + "=" * 80)
        print("STEP 6: CREATING VISUALIZATIONS")
        print("=" * 80)
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Model Performance Comparison
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        models = list(self.results.keys())
        test_rmse = [self.results[m]['test_rmse'] for m in models]
        test_mae = [self.results[m]['test_mae'] for m in models]
        test_r2 = [self.results[m]['test_r2'] for m in models]
        train_rmse = [self.results[m]['train_rmse'] for m in models]
        
        # RMSE Comparison
        axes[0, 0].bar(models, test_rmse, color='steelblue', alpha=0.7)
        axes[0, 0].set_xlabel('Model', fontsize=12)
        axes[0, 0].set_ylabel('Test RMSE', fontsize=12)
        axes[0, 0].set_title('Test RMSE by Model (Lower is Better)', fontsize=14, fontweight='bold')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # MAE Comparison
        axes[0, 1].bar(models, test_mae, color='coral', alpha=0.7)
        axes[0, 1].set_xlabel('Model', fontsize=12)
        axes[0, 1].set_ylabel('Test MAE', fontsize=12)
        axes[0, 1].set_title('Test MAE by Model (Lower is Better)', fontsize=14, fontweight='bold')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # R² Comparison
        axes[1, 0].bar(models, test_r2, color='seagreen', alpha=0.7)
        axes[1, 0].set_xlabel('Model', fontsize=12)
        axes[1, 0].set_ylabel('Test R²', fontsize=12)
        axes[1, 0].set_title('Test R² by Model (Higher is Better)', fontsize=14, fontweight='bold')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Train vs Test RMSE
        x = np.arange(len(models))
        width = 0.35
        axes[1, 1].bar(x - width/2, train_rmse, width, label='Train RMSE', alpha=0.7)
        axes[1, 1].bar(x + width/2, test_rmse, width, label='Test RMSE', alpha=0.7)
        axes[1, 1].set_xlabel('Model', fontsize=12)
        axes[1, 1].set_ylabel('RMSE', fontsize=12)
        axes[1, 1].set_title('Train vs Test RMSE', fontsize=14, fontweight='bold')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(models, rotation=45)
        axes[1, 1].legend()
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Saved: {output_dir}/model_comparison.png")
        plt.close()
        
        # 2. Predictions vs Actual for Best Model
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        best_predictions = self.results[self.best_model_name]['predictions']
        
        # Scatter plot
        axes[0].scatter(self.y_test, best_predictions, alpha=0.5, s=20)
        axes[0].plot([self.y_test.min(), self.y_test.max()], 
                     [self.y_test.min(), self.y_test.max()], 
                     'r--', lw=2, label='Perfect Prediction')
        axes[0].set_xlabel('Actual Energy Consumption (MW)', fontsize=12)
        axes[0].set_ylabel('Predicted Energy Consumption (MW)', fontsize=12)
        axes[0].set_title(f'{self.best_model_name}: Predictions vs Actual', 
                         fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Residuals
        residuals = self.y_test - best_predictions
        axes[1].scatter(best_predictions, residuals, alpha=0.5, s=20)
        axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Predicted Energy Consumption (MW)', fontsize=12)
        axes[1].set_ylabel('Residuals (MW)', fontsize=12)
        axes[1].set_title(f'{self.best_model_name}: Residual Plot', 
                         fontsize=14, fontweight='bold')
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/predictions_vs_actual.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_dir}/predictions_vs_actual.png")
        plt.close()
        
        # 3. Feature Importance (for tree-based models)
        if self.best_model_name in ['Random Forest', 'Gradient Boosting', 'XGBoost', 'LightGBM']:
            feature_importance = self.results[self.best_model_name]['feature_importance']
            
            fig, ax = plt.subplots(figsize=(12, 8))
            hours = [f'Hour {i+1}' for i in range(self.feature_size)]
            
            # Sort by importance
            sorted_idx = np.argsort(feature_importance)
            pos = np.arange(sorted_idx.shape[0])
            
            ax.barh(pos, feature_importance[sorted_idx], align='center', alpha=0.7)
            ax.set_yticks(pos)
            ax.set_yticklabels([hours[i] for i in sorted_idx])
            ax.set_xlabel('Feature Importance', fontsize=12)
            ax.set_ylabel('Hour', fontsize=12)
            ax.set_title(f'{self.best_model_name}: Feature Importance', 
                        fontsize=14, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {output_dir}/feature_importance.png")
            plt.close()
        
        # 4. Time Series Visualization (first 500 predictions)
        fig, ax = plt.subplots(figsize=(16, 6))
        
        n_samples = min(500, len(self.y_test))
        indices = np.arange(n_samples)
        
        ax.plot(indices, self.y_test[:n_samples], 
                label='Actual', linewidth=2, alpha=0.7)
        ax.plot(indices, best_predictions[:n_samples], 
                label='Predicted', linewidth=2, alpha=0.7)
        ax.fill_between(indices, self.y_test[:n_samples], best_predictions[:n_samples], 
                        alpha=0.2, color='gray', label='Error')
        
        ax.set_xlabel('Sample Index', fontsize=12)
        ax.set_ylabel('Energy Consumption (MW)', fontsize=12)
        ax.set_title(f'{self.best_model_name}: Predictions vs Actual (First {n_samples} Samples)', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/time_series_comparison.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_dir}/time_series_comparison.png")
        plt.close()
        
        # 5. Error Distribution
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Histogram
        axes[0].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
        axes[0].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[0].set_xlabel('Prediction Error (MW)', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title('Distribution of Prediction Errors', fontsize=14, fontweight='bold')
        axes[0].grid(alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1])
        axes[1].set_title('Q-Q Plot (Normality Check)', fontsize=14, fontweight='bold')
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/error_distribution.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_dir}/error_distribution.png")
        plt.close()
        
        print("\n✓ All visualizations created successfully!")
    
    def save_model_and_results(self, output_dir='outputs'):
        """Save the best model and results"""
        print("\n" + "=" * 80)
        print("STEP 7: SAVING MODEL AND RESULTS")
        print("=" * 80)
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save the best model
        model_path = f'{output_dir}/best_model_{self.best_model_name.replace(" ", "_").lower()}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(self.best_model, f)
        print(f"\n✓ Saved best model: {model_path}")
        
        # Save the scaler
        scaler_path = f'{output_dir}/scaler.pkl'
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"✓ Saved scaler: {scaler_path}")
        
        # Save results summary
        results_summary = {
            'best_model': self.best_model_name,
            'window_size': self.window_size,
            'feature_size': self.feature_size,
            'train_size': len(self.X_train),
            'test_size': len(self.X_test),
            'random_state': RANDOM_STATE,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_performance': {}
        }
        
        # Add performance metrics for all models
        for name, metrics in self.results.items():
            results_summary['model_performance'][name] = {
                'train_rmse': float(metrics['train_rmse']),
                'test_rmse': float(metrics['test_rmse']),
                'train_mae': float(metrics['train_mae']),
                'test_mae': float(metrics['test_mae']),
                'train_r2': float(metrics['train_r2']),
                'test_r2': float(metrics['test_r2'])
            }
            
            # Add hyperparameters if available
            if 'n_estimators' in metrics:
                results_summary['model_performance'][name]['n_estimators'] = metrics['n_estimators']
            if 'learning_rate' in metrics:
                results_summary['model_performance'][name]['learning_rate'] = metrics['learning_rate']
            if 'max_depth' in metrics:
                results_summary['model_performance'][name]['max_depth'] = metrics['max_depth']
            if 'alpha' in metrics:
                results_summary['model_performance'][name]['alpha'] = metrics['alpha']
        
        # Save as JSON
        results_path = f'{output_dir}/results_summary.json'
        with open(results_path, 'w') as f:
            json.dump(results_summary, f, indent=4)
        print(f"✓ Saved results summary: {results_path}")
        
        # Create a comprehensive report
        report_path = f'{output_dir}/model_report.txt'
        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("ENERGY CONSUMPTION PREDICTION - MODEL REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("DATA PREPARATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Dataset: {self.data_path}\n")
            f.write(f"Total hourly records: {len(self.df)}\n")
            f.write(f"Window size: {self.window_size} hours\n")
            f.write(f"Features: First {self.feature_size} hours\n")
            f.write(f"Label: Hour {self.window_size}\n")
            f.write(f"Total samples: {len(self.X)}\n")
            f.write(f"Train samples: {len(self.X_train)} (80%)\n")
            f.write(f"Test samples: {len(self.X_test)} (20%)\n")
            f.write(f"Feature scaling: StandardScaler\n\n")
            
            f.write("MODEL SELECTION RATIONALE\n")
            f.write("-" * 80 + "\n")
            f.write("Multiple model architectures were evaluated:\n")
            f.write("1. Linear Regression - Baseline model\n")
            f.write("2. Ridge Regression - Regularized linear model\n")
            f.write("3. Random Forest - Ensemble of decision trees\n")
            f.write("4. Gradient Boosting - Sequential ensemble method\n")
            if XGBOOST_AVAILABLE:
                f.write("5. XGBoost - Optimized gradient boosting\n")
            if LIGHTGBM_AVAILABLE:
                f.write("6. LightGBM - Fast gradient boosting framework\n")
            f.write("7. Ensemble - Voting regressor combining best models\n\n")
            
            f.write("MODEL PERFORMANCE COMPARISON\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'Model':<20} {'Test RMSE':<12} {'Test MAE':<12} {'Test R²':<12}\n")
            f.write("-" * 80 + "\n")
            for name in sorted(self.results.keys(), key=lambda x: self.results[x]['test_rmse']):
                metrics = self.results[name]
                f.write(f"{name:<20} {metrics['test_rmse']:>11.2f} {metrics['test_mae']:>11.2f} {metrics['test_r2']:>11.4f}\n")
            f.write("\n")
            
            f.write("BEST MODEL DETAILS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Selected Model: {self.best_model_name}\n")
            best_metrics = self.results[self.best_model_name]
            f.write(f"Test RMSE: {best_metrics['test_rmse']:.2f} MW\n")
            f.write(f"Test MAE: {best_metrics['test_mae']:.2f} MW\n")
            f.write(f"Test R²: {best_metrics['test_r2']:.4f}\n")
            f.write(f"Train RMSE: {best_metrics['train_rmse']:.2f} MW\n")
            f.write(f"Train MAE: {best_metrics['train_mae']:.2f} MW\n")
            f.write(f"Train R²: {best_metrics['train_r2']:.4f}\n\n")
            
            # Add hyperparameters
            f.write("Hyperparameters:\n")
            if 'n_estimators' in best_metrics:
                f.write(f"  - n_estimators: {best_metrics['n_estimators']}\n")
            if 'learning_rate' in best_metrics:
                f.write(f"  - learning_rate: {best_metrics['learning_rate']}\n")
            if 'max_depth' in best_metrics:
                f.write(f"  - max_depth: {best_metrics['max_depth']}\n")
            if 'alpha' in best_metrics:
                f.write(f"  - alpha: {best_metrics['alpha']}\n")
            f.write("\n")
            
            f.write("EVALUATION METRICS\n")
            f.write("-" * 80 + "\n")
            f.write("RMSE (Root Mean Squared Error):\n")
            f.write("  - Measures average magnitude of prediction errors\n")
            f.write("  - Same units as target variable (MW)\n")
            f.write("  - Lower values indicate better performance\n\n")
            f.write("MAE (Mean Absolute Error):\n")
            f.write("  - Average absolute difference between predictions and actuals\n")
            f.write("  - Less sensitive to outliers than RMSE\n")
            f.write("  - Lower values indicate better performance\n\n")
            f.write("R² (Coefficient of Determination):\n")
            f.write("  - Proportion of variance explained by the model\n")
            f.write("  - Range: 0 to 1 (higher is better)\n")
            f.write("  - 1.0 indicates perfect predictions\n\n")
            
            f.write("=" * 80 + "\n")
            f.write(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n")
        
        print(f"✓ Saved comprehensive report: {report_path}")
        print("\n✓ All outputs saved successfully!")
        
        return model_path, results_path, report_path

    def run_complete_pipeline(self):
        """Execute the complete ML pipeline"""
        print("\n" + "=" * 80)
        print("ENERGY CONSUMPTION PREDICTION PIPELINE")
        print("=" * 80)
        print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        # Execute all steps
        self.load_data()
        self.create_windows()
        self.split_and_scale_data()
        self.train_all_models()
        comparison_df = self.compare_models()
        self.visualize_results()
        model_path, results_path, report_path = self.save_model_and_results()
        
        print("\n" + "=" * 80)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"\nBest Model: {self.best_model_name}")
        print(f"Test RMSE: {self.results[self.best_model_name]['test_rmse']:.2f} MW")
        print(f"Test R²: {self.results[self.best_model_name]['test_r2']:.4f}")
        print(f"\nOutputs saved to: outputs/")
        print(f"  - Model: {model_path}")
        print(f"  - Results: {results_path}")
        print(f"  - Report: {report_path}")
        print(f"  - Visualizations: outputs/*.png")
        print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)


def main():
    """Main execution function"""
    # Initialize pipeline
    pipeline = EnergyPredictionPipeline(
        data_path='data/PJME_hourly.csv',
        window_size=16
    )
    
    # Run complete pipeline
    pipeline.run_complete_pipeline()
    
    # Additional analysis: Show sample predictions
    print("\n" + "=" * 80)
    print("SAMPLE PREDICTIONS")
    print("=" * 80)
    
    n_samples = 10
    best_predictions = pipeline.results[pipeline.best_model_name]['predictions']
    
    print(f"\n{'Sample':<10} {'Actual (MW)':<15} {'Predicted (MW)':<15} {'Error (MW)':<15} {'Error %':<10}")
    print("-" * 80)
    
    for i in range(n_samples):
        actual = pipeline.y_test[i]
        predicted = best_predictions[i]
        error = actual - predicted
        error_pct = (error / actual) * 100
        print(f"{i+1:<10} {actual:>14.2f} {predicted:>14.2f} {error:>14.2f} {error_pct:>9.2f}%")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
