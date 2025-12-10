"""
Energy Consumption Prediction - Simplified Demo
================================================

This is a simplified version that demonstrates the core concepts without
requiring all optional dependencies. It uses only scikit-learn built-in models.
"""

print("=" * 80)
print("ENERGY CONSUMPTION PREDICTION - DEMO VERSION")
print("=" * 80)
print("\nThis demo requires: numpy, pandas, matplotlib, seaborn, scikit-learn")
print("=" * 80)

try:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import warnings
    warnings.filterwarnings('ignore')
    import os
    import json
    from datetime import datetime
    
    print("\n✓ All required libraries imported successfully!")
    
except ImportError as e:
    print(f"\n✗ Error importing libraries: {e}")
    print("\nPlease install required packages:")
    print("  pip install numpy pandas matplotlib seaborn scikit-learn")
    exit(1)

# Configuration
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_style('whitegrid')

print("\n" + "=" * 80)
print("STEP 1: LOADING DATA")
print("=" * 80)

try:
    df = pd.read_csv('data/PJME_hourly.csv')
    print(f"✓ Loaded {len(df)} hourly records from PJME dataset")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"  Date range: {df['Datetime'].min()} to {df['Datetime'].max()}")
except Exception as e:
    print(f"✗ Error loading data: {e}")
    exit(1)

print("\n" + "=" * 80)
print("STEP 2: CREATING 16-HOUR WINDOWS")
print("=" * 80)

energy_values = df['PJME_MW'].values
window_size = 16
feature_size = 15  # First 15 hours

n_windows = len(energy_values) // window_size
print(f"✓ Creating {n_windows} non-overlapping windows")
print(f"  Window size: {window_size} hours")
print(f"  Features per window: {feature_size} hours")
print(f"  Label: Hour {window_size}")

# Create windows
X_list = []
y_list = []

for i in range(n_windows):
    start_idx = i * window_size
    end_idx = start_idx + window_size
    window = energy_values[start_idx:end_idx]
    
    X_list.append(window[:feature_size])
    y_list.append(window[feature_size])

X = np.array(X_list)
y = np.array(y_list)

print(f"✓ Created {len(X)} samples")
print(f"  Features shape: {X.shape}")
print(f"  Labels shape: {y.shape}")

print("\n" + "=" * 80)
print("STEP 3: SPLITTING AND SCALING DATA")
print("=" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, shuffle=True
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Train set: {len(X_train)} samples (80%)")
print(f"✓ Test set: {len(X_test)} samples (20%)")
print(f"✓ Features scaled using StandardScaler")

print("\n" + "=" * 80)
print("STEP 4: TRAINING MODELS")
print("=" * 80)

models = {}
results = {}

# Train Linear Regression
print("\n→ Training Linear Regression...")
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)
models['Linear Regression'] = lr
results['Linear Regression'] = {
    'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_lr)),
    'test_mae': mean_absolute_error(y_test, y_pred_lr),
    'test_r2': r2_score(y_test, y_pred_lr),
    'predictions': y_pred_lr
}
print(f"  Test RMSE: {results['Linear Regression']['test_rmse']:.2f} MW")

# Train Ridge Regression
print("\n→ Training Ridge Regression...")
ridge = Ridge(alpha=10.0, random_state=RANDOM_STATE)
ridge.fit(X_train_scaled, y_train)
y_pred_ridge = ridge.predict(X_test_scaled)
models['Ridge Regression'] = ridge
results['Ridge Regression'] = {
    'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_ridge)),
    'test_mae': mean_absolute_error(y_test, y_pred_ridge),
    'test_r2': r2_score(y_test, y_pred_ridge),
    'predictions': y_pred_ridge
}
print(f"  Test RMSE: {results['Ridge Regression']['test_rmse']:.2f} MW")

# Train Random Forest
print("\n→ Training Random Forest...")
rf = RandomForestRegressor(n_estimators=100, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)
models['Random Forest'] = rf
results['Random Forest'] = {
    'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_rf)),
    'test_mae': mean_absolute_error(y_test, y_pred_rf),
    'test_r2': r2_score(y_test, y_pred_rf),
    'predictions': y_pred_rf,
    'feature_importance': rf.feature_importances_
}
print(f"  Test RMSE: {results['Random Forest']['test_rmse']:.2f} MW")

# Train Gradient Boosting
print("\n→ Training Gradient Boosting...")
gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=RANDOM_STATE)
gb.fit(X_train_scaled, y_train)
y_pred_gb = gb.predict(X_test_scaled)
models['Gradient Boosting'] = gb
results['Gradient Boosting'] = {
    'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_gb)),
    'test_mae': mean_absolute_error(y_test, y_pred_gb),
    'test_r2': r2_score(y_test, y_pred_gb),
    'predictions': y_pred_gb,
    'feature_importance': gb.feature_importances_
}
print(f"  Test RMSE: {results['Gradient Boosting']['test_rmse']:.2f} MW")

print("\n✓ All models trained successfully!")

print("\n" + "=" * 80)
print("STEP 5: MODEL COMPARISON")
print("=" * 80)

# Compare models
comparison_data = []
for name, metrics in results.items():
    comparison_data.append({
        'Model': name,
        'Test RMSE': metrics['test_rmse'],
        'Test MAE': metrics['test_mae'],
        'Test R²': metrics['test_r2']
    })

comparison_df = pd.DataFrame(comparison_data)
comparison_df = comparison_df.sort_values('Test RMSE')

print("\n" + comparison_df.to_string(index=False))

# Select best model
best_idx = comparison_df['Test RMSE'].idxmin()
best_model_name = comparison_df.loc[best_idx, 'Model']
best_model = models[best_model_name]

print(f"\n{'=' * 80}")
print(f"BEST MODEL: {best_model_name}")
print(f"Test RMSE: {comparison_df.loc[best_idx, 'Test RMSE']:.2f} MW")
print(f"Test MAE: {comparison_df.loc[best_idx, 'Test MAE']:.2f} MW")
print(f"Test R²: {comparison_df.loc[best_idx, 'Test R²']:.4f}")
print(f"{'=' * 80}")

print("\n" + "=" * 80)
print("STEP 6: CREATING VISUALIZATIONS")
print("=" * 80)

os.makedirs('outputs', exist_ok=True)

# Create model comparison chart
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

models_list = list(results.keys())
test_rmse = [results[m]['test_rmse'] for m in models_list]
test_mae = [results[m]['test_mae'] for m in models_list]
test_r2 = [results[m]['test_r2'] for m in models_list]

axes[0].bar(models_list, test_rmse, color='steelblue', alpha=0.7)
axes[0].set_ylabel('Test RMSE (MW)')
axes[0].set_title('RMSE by Model (Lower is Better)')
axes[0].tick_params(axis='x', rotation=45)
axes[0].grid(axis='y', alpha=0.3)

axes[1].bar(models_list, test_mae, color='coral', alpha=0.7)
axes[1].set_ylabel('Test MAE (MW)')
axes[1].set_title('MAE by Model (Lower is Better)')
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(axis='y', alpha=0.3)

axes[2].bar(models_list, test_r2, color='seagreen', alpha=0.7)
axes[2].set_ylabel('Test R²')
axes[2].set_title('R² by Model (Higher is Better)')
axes[2].tick_params(axis='x', rotation=45)
axes[2].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: outputs/model_comparison.png")
plt.close()

# Create predictions vs actual chart
best_predictions = results[best_model_name]['predictions']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_test, best_predictions, alpha=0.5, s=20)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0].set_xlabel('Actual Energy (MW)')
axes[0].set_ylabel('Predicted Energy (MW)')
axes[0].set_title(f'{best_model_name}: Predictions vs Actual')
axes[0].grid(alpha=0.3)

residuals = y_test - best_predictions
axes[1].scatter(best_predictions, residuals, alpha=0.5, s=20)
axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[1].set_xlabel('Predicted Energy (MW)')
axes[1].set_ylabel('Residuals (MW)')
axes[1].set_title(f'{best_model_name}: Residual Plot')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/predictions_vs_actual.png', dpi=300, bbox_inches='tight')
print("✓ Saved: outputs/predictions_vs_actual.png")
plt.close()

# Create feature importance chart (if available)
if 'feature_importance' in results[best_model_name]:
    fig, ax = plt.subplots(figsize=(10, 6))
    
    feature_importance = results[best_model_name]['feature_importance']
    hours = [f'Hour {i+1}' for i in range(feature_size)]
    
    sorted_idx = np.argsort(feature_importance)
    pos = np.arange(sorted_idx.shape[0])
    
    ax.barh(pos, feature_importance[sorted_idx], align='center', alpha=0.7)
    ax.set_yticks(pos)
    ax.set_yticklabels([hours[i] for i in sorted_idx])
    ax.set_xlabel('Feature Importance')
    ax.set_title(f'{best_model_name}: Feature Importance')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/feature_importance.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: outputs/feature_importance.png")
    plt.close()

print("\n✓ All visualizations created!")

print("\n" + "=" * 80)
print("STEP 7: SAVING RESULTS")
print("=" * 80)

# Save results summary
results_summary = {
    'best_model': best_model_name,
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'model_performance': {
        name: {
            'test_rmse': float(metrics['test_rmse']),
            'test_mae': float(metrics['test_mae']),
            'test_r2': float(metrics['test_r2'])
        }
        for name, metrics in results.items()
    }
}

with open('outputs/results_summary.json', 'w') as f:
    json.dump(results_summary, f, indent=4)
print("✓ Saved: outputs/results_summary.json")

# Save model
import pickle
with open(f'outputs/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print("✓ Saved: outputs/best_model.pkl")

with open('outputs/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Saved: outputs/scaler.pkl")

print("\n" + "=" * 80)
print("DEMO COMPLETED SUCCESSFULLY!")
print("=" * 80)
print(f"\nBest Model: {best_model_name}")
print(f"Test RMSE: {results[best_model_name]['test_rmse']:.2f} MW")
print(f"Test R²: {results[best_model_name]['test_r2']:.4f}")
print(f"\nAll outputs saved to: outputs/")
print("=" * 80)
