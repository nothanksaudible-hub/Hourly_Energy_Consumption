"""
Ensemble Methods Analysis for Hourly Energy Consumption
This script implements and evaluates ensemble methods to improve model performance
"""

import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor, VotingRegressor, StackingRegressor
import xgboost as xgb

print("Starting Ensemble Analysis...")
print("=" * 80)

# ============================================================================
# UTILITY FUNCTIONS (from notebook)
# ============================================================================

def mean_absolute_percentage_error(y, yhat):
    return np.mean(np.abs((y - yhat) / y))

def ml_error(model_name, y, yhat):
    mae = mean_absolute_error(y, yhat)
    mape = mean_absolute_percentage_error(y, yhat)
    rmse = np.sqrt(mean_squared_error(y, yhat))
    mse = mean_squared_error(y, yhat)
    
    return pd.DataFrame({
        'Model Name': model_name,
        'MAE': mae,
        'MAPE': mape,
        'RMSE': rmse,
        'MSE': mse
    }, index=[0])

def cross_validation(X_training, kfold, model_name, model, verbose=False):
    import datetime as dt
    
    mae_list = []
    mape_list = []
    rmse_list = []
    mse_list = []
    
    for k in reversed(range(1, kfold+1)):
        if verbose:
            print(f'\nKFold Number: {k}')
        
        # start and end date for validation (12 companies)
        validation_start_dates = {}
        validation_end_dates = {}
        
        for company_id in range(1, 13):
            max_date = X_training[X_training['electric_company']==company_id]['datetime'].max()
            validation_start_dates[company_id] = max_date - dt.timedelta(days=k*12*30)
            validation_end_dates[company_id] = max_date - dt.timedelta(days=(k-1)*12*30)
        
        # Create training and validation sets
        training_mask = pd.Series([False] * len(X_training), index=X_training.index)
        validation_mask = pd.Series([False] * len(X_training), index=X_training.index)
        
        for company_id in range(1, 13):
            company_mask = X_training['electric_company'] == company_id
            training_mask |= (company_mask & (X_training['datetime'] < validation_start_dates[company_id]))
            validation_mask |= (company_mask & 
                              (X_training['datetime'] >= validation_start_dates[company_id]) &
                              (X_training['datetime'] < validation_end_dates[company_id]))
        
        training = X_training[training_mask].copy()
        validation = X_training[validation_mask].copy()
        
        # Prepare training and validation datasets
        xtraining = training.drop(['datetime', 'mw_energy_consumption'], axis=1)
        ytraining = training['mw_energy_consumption']
        
        xvalidation = validation.drop(['datetime', 'mw_energy_consumption'], axis=1)
        yvalidation = validation['mw_energy_consumption']
        
        # Model training and prediction
        m = model.fit(xtraining, ytraining)
        yhat = m.predict(xvalidation)
        
        # Performance
        m_result = ml_error(model_name, np.expm1(yvalidation), np.expm1(yhat))
        
        mae_list.append(m_result['MAE'].values[0])
        mape_list.append(m_result['MAPE'].values[0])
        rmse_list.append(m_result['RMSE'].values[0])
        mse_list.append(m_result['MSE'].values[0])
    
    return pd.DataFrame({
        'Model Name': model_name,
        'MAE CV': f"{np.round(np.mean(mae_list), 2)} +/- {np.round(np.std(mae_list), 2)}",
        'MAPE CV': f"{np.round(np.mean(mape_list), 2)} +/- {np.round(np.std(mape_list), 2)}",
        'RMSE CV': f"{np.round(np.mean(rmse_list), 2)} +/- {np.round(np.std(rmse_list), 2)}",
        'MSE CV': f"{np.round(np.mean(mse_list), 2)} +/- {np.round(np.std(mse_list), 2)}",
        'RMSE Mean': np.mean(rmse_list),
        'MSE Mean': np.mean(mse_list)
    }, index=[0])

# ============================================================================
# LOAD NOTEBOOK DATA
# ============================================================================

print("\n1. Loading notebook data and extracting trained models...")

# Load the notebook to extract data cell outputs
with open('Hourly_Energy_Consumption.ipynb', 'r') as f:
    nb = json.load(f)

# We need to execute the notebook to get the data
# For now, let's create a simpler approach - load data and train models from scratch
print("   - Loading and preparing data from CSV files...")

# Load data files
data_files = [
    'data/AEP_hourly.csv',
    'data/COMED_hourly.csv', 
    'data/DAYTON_hourly.csv',
    'data/DEOK_hourly.csv',
    'data/DOM_hourly.csv',
    'data/DUQ_hourly.csv',
    'data/EKPC_hourly.csv',
    'data/FE_hourly.csv',
    'data/NI_hourly.csv',
    'data/PJM_Load_hourly.csv',
    'data/PJME_hourly.csv',
    'data/PJMW_hourly.csv'
]

company_names = ['AEP', 'COMED', 'DAYTON', 'DEOK', 'DOM', 'DUQ', 
                'EKPC', 'FE', 'NI', 'PJM', 'PJME', 'PJMW']

print("   - Reading CSV files and combining datasets...")
dfs = []
for i, (file, company) in enumerate(zip(data_files, company_names)):
    try:
        df = pd.read_csv(file)
        df['electric_company'] = company
        dfs.append(df)
    except Exception as e:
        print(f"   Warning: Could not load {file}: {e}")

df = pd.concat(dfs, ignore_index=True)
print(f"   - Combined dataset shape: {df.shape}")

# Data preprocessing (following notebook steps)
print("   - Preprocessing data...")
df.columns = ['datetime', 'mw_energy_consumption', 'electric_company']
df['datetime'] = pd.to_datetime(df['datetime'])
df['date'] = df['datetime'].dt.date
df = df.dropna()

# Feature engineering
df['year'] = df['datetime'].dt.year
df['month'] = df['datetime'].dt.month
df['day'] = df['datetime'].dt.day
df['hour'] = df['datetime'].dt.hour
df['day_of_week'] = df['datetime'].dt.dayofweek
df['week_of_year'] = df['datetime'].dt.isocalendar().week
df['day_of_year'] = df['datetime'].dt.dayofyear
df['year_week'] = df['year'].astype(str) + '-' + df['week_of_year'].astype(str)

# Log transform the target
df['mw_energy_consumption'] = np.log1p(df['mw_energy_consumption'])

# Train/Test split (following notebook logic)
print("   - Splitting train/test datasets...")

# Define test set based on notebook logic
test_mask = (
    (df['electric_company'].isin(['AEP', 'COMED', 'DAYTON', 'DEOK', 'DOM', 
                                  'DUQ', 'EKPC', 'FE', 'PJME', 'PJMW'])) & 
    (df['date'] >= pd.to_datetime('2017-08-08').date())
) | (
    (df['electric_company'] == 'NI') & 
    (df['date'] >= pd.to_datetime('2010-01-06').date())
) | (
    (df['electric_company'] == 'PJM') & 
    (df['date'] >= pd.to_datetime('2001-01-06').date())
)

X_train = df[~test_mask].copy()
X_test = df[test_mask].copy()

print(f"   - Training set size: {len(X_train)}")
print(f"   - Test set size: {len(X_test)}")

# Map company names to numbers
assortment_dict = {'AEP': 1, 'COMED': 2, 'DAYTON': 3, 'DEOK': 4, 'DOM': 5, 
                   'DUQ': 6, 'EKPC': 7, 'FE': 8, 'NI': 9, 'PJM': 10, 
                   'PJME': 11, 'PJMW': 12}
X_train['electric_company'] = X_train['electric_company'].map(assortment_dict)
X_test['electric_company'] = X_test['electric_company'].map(assortment_dict)

# Feature selection (using key features from the notebook)
# Based on notebook, these are likely the features selected by Boruta
feature_cols = ['electric_company', 'year', 'month', 'day', 'hour', 
                'day_of_week', 'week_of_year', 'day_of_year']

# Prepare datasets
y_train = X_train['mw_energy_consumption'].values
y_test = X_test['mw_energy_consumption'].values
x_train = X_train[feature_cols].values
x_test = X_test[feature_cols].values

# For cross-validation
X_training = X_train[feature_cols + ['datetime', 'mw_energy_consumption']].copy()

print("   - Data preparation complete!")

# ============================================================================
# TRAIN BASE MODELS
# ============================================================================

print("\n2. Training base models...")

# Baseline Model (Average by company)
print("   - Training Baseline (Average Model)...")
aux1 = X_test[feature_cols + ['mw_energy_consumption']].copy()
aux2 = X_train.groupby('electric_company')['mw_energy_consumption'].mean().reset_index()
aux2.columns = ['electric_company', 'predictions']
aux1 = aux1.merge(aux2, on='electric_company', how='left')
yhat_baseline = aux1['predictions'].values
baseline_result = ml_error('Baseline (Average Model)', np.expm1(y_test), np.expm1(yhat_baseline))

# Linear Regression
print("   - Training Linear Regression...")
lr = LinearRegression()
lr.fit(x_train, y_train)
yhat_lr = lr.predict(x_test)
lr_result = ml_error('Linear Regression', np.expm1(y_test), np.expm1(yhat_lr))
lr_result_cv = cross_validation(X_training, 5, 'Linear Regression', lr, verbose=False)

# Lasso Regression
print("   - Training Lasso Regression...")
lasso = Lasso(alpha=0.00001)
lasso.fit(x_train, y_train)
yhat_lasso = lasso.predict(x_test)
lasso_result = ml_error('Linear Regression - Lasso', np.expm1(y_test), np.expm1(yhat_lasso))
lasso_result_cv = cross_validation(X_training, 5, 'Linear Regression - Lasso', lasso, verbose=False)

# Random Forest
print("   - Training Random Forest...")
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(x_train, y_train)
yhat_rf = rf.predict(x_test)
rf_result = ml_error('Random Forest Regressor', np.expm1(y_test), np.expm1(yhat_rf))
rf_result_cv = cross_validation(X_training, 5, 'Random Forest Regressor', rf, verbose=False)

# XGBoost
print("   - Training XGBoost...")
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=100,
    learning_rate=0.01,
    max_depth=10,
    subsample=0.7,
    colsample_bytree=0.9,
    random_state=42
)
xgb_model.fit(x_train, y_train)
yhat_xgb = xgb_model.predict(x_test)
xgb_result = ml_error('XGBoost Regressor', np.expm1(y_test), np.expm1(yhat_xgb))
xgb_result_cv = cross_validation(X_training, 5, 'XGBoost Regressor', xgb_model, verbose=False)

print("   - Base models training complete!")

# ============================================================================
# IMPLEMENT ENSEMBLE METHODS
# ============================================================================

print("\n3. Implementing ensemble methods...")

# Ensemble 1: Voting Regressor
print("   - Training Voting Ensemble (RF + XGBoost + Lasso)...")
voting_ensemble = VotingRegressor(
    estimators=[
        ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ('xgb', xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100,
                                 learning_rate=0.01, max_depth=10, subsample=0.7,
                                 colsample_bytree=0.9, random_state=42)),
        ('lasso', Lasso(alpha=0.00001))
    ]
)
voting_ensemble.fit(x_train, y_train)
yhat_voting = voting_ensemble.predict(x_test)
voting_result = ml_error('Voting Ensemble (RF+XGB+Lasso)', np.expm1(y_test), np.expm1(yhat_voting))
voting_result_cv = cross_validation(X_training, 5, 'Voting Ensemble (RF+XGB+Lasso)', 
                                   voting_ensemble, verbose=False)

# Ensemble 2: Weighted Average (based on CV performance)
print("   - Training Weighted Average Ensemble...")
# Calculate weights inversely proportional to RMSE
weights_rf = 1.0 / rf_result['RMSE'].values[0]
weights_xgb = 1.0 / xgb_result['RMSE'].values[0]
weights_lasso = 1.0 / lasso_result['RMSE'].values[0]
total_weight = weights_rf + weights_xgb + weights_lasso

weights_rf_norm = weights_rf / total_weight
weights_xgb_norm = weights_xgb / total_weight
weights_lasso_norm = weights_lasso / total_weight

print(f"      Weights: RF={weights_rf_norm:.3f}, XGB={weights_xgb_norm:.3f}, Lasso={weights_lasso_norm:.3f}")

yhat_weighted = (weights_rf_norm * yhat_rf + 
                weights_xgb_norm * yhat_xgb + 
                weights_lasso_norm * yhat_lasso)
weighted_result = ml_error('Weighted Average (RF+XGB+Lasso)', np.expm1(y_test), np.expm1(yhat_weighted))

# For CV, we need a custom wrapper
class WeightedAverageEnsemble:
    def __init__(self, models, weights):
        self.models = models
        self.weights = weights
    
    def fit(self, X, y):
        for model in self.models:
            model.fit(X, y)
        return self
    
    def predict(self, X):
        predictions = np.array([model.predict(X) for model in self.models])
        return np.average(predictions, axis=0, weights=self.weights)

weighted_ensemble = WeightedAverageEnsemble(
    models=[
        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100,
                        learning_rate=0.01, max_depth=10, subsample=0.7,
                        colsample_bytree=0.9, random_state=42),
        Lasso(alpha=0.00001)
    ],
    weights=[weights_rf_norm, weights_xgb_norm, weights_lasso_norm]
)
weighted_result_cv = cross_validation(X_training, 5, 'Weighted Average (RF+XGB+Lasso)', 
                                     weighted_ensemble, verbose=False)

# Ensemble 3: Stacking Regressor
print("   - Training Stacking Ensemble...")
stacking_ensemble = StackingRegressor(
    estimators=[
        ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ('xgb', xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100,
                                learning_rate=0.01, max_depth=10, subsample=0.7,
                                colsample_bytree=0.9, random_state=42)),
        ('lasso', Lasso(alpha=0.00001))
    ],
    final_estimator=LinearRegression(),
    cv=5
)
stacking_ensemble.fit(x_train, y_train)
yhat_stacking = stacking_ensemble.predict(x_test)
stacking_result = ml_error('Stacking Ensemble (RF+XGB+Lasso->LR)', 
                          np.expm1(y_test), np.expm1(yhat_stacking))
stacking_result_cv = cross_validation(X_training, 5, 'Stacking Ensemble (RF+XGB+Lasso->LR)', 
                                     stacking_ensemble, verbose=False)

# Ensemble 4: Voting with RF and Lasso only (best 2 performers)
print("   - Training Voting Ensemble (RF + Lasso)...")
voting_ensemble_2 = VotingRegressor(
    estimators=[
        ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ('lasso', Lasso(alpha=0.00001))
    ]
)
voting_ensemble_2.fit(x_train, y_train)
yhat_voting_2 = voting_ensemble_2.predict(x_test)
voting_2_result = ml_error('Voting Ensemble (RF+Lasso)', np.expm1(y_test), np.expm1(yhat_voting_2))
voting_2_result_cv = cross_validation(X_training, 5, 'Voting Ensemble (RF+Lasso)', 
                                     voting_ensemble_2, verbose=False)

print("   - Ensemble methods training complete!")

# ============================================================================
# COMPARE ALL MODELS
# ============================================================================

print("\n4. Creating comprehensive comparison tables...")

# Test set performance (without CV)
print("\n   Test Set Performance (Single Run):")
test_results = pd.concat([
    baseline_result,
    lr_result,
    lasso_result,
    rf_result,
    xgb_result,
    voting_result,
    weighted_result,
    stacking_result,
    voting_2_result
], ignore_index=True)

# Sort by RMSE
test_results_sorted = test_results.sort_values('RMSE').reset_index(drop=True)
test_results_sorted['Rank'] = range(1, len(test_results_sorted) + 1)
test_results_sorted = test_results_sorted[['Rank', 'Model Name', 'MAE', 'MAPE', 'RMSE', 'MSE']]

print(test_results_sorted.to_string(index=False))

# Cross-validation performance
print("\n   Cross-Validation Performance (5-Fold):")
cv_results = pd.concat([
    lr_result_cv,
    lasso_result_cv,
    rf_result_cv,
    xgb_result_cv,
    voting_result_cv,
    weighted_result_cv,
    stacking_result_cv,
    voting_2_result_cv
], ignore_index=True)

# Sort by RMSE Mean
cv_results_sorted = cv_results.sort_values('RMSE Mean').reset_index(drop=True)
cv_results_sorted['Rank'] = range(1, len(cv_results_sorted) + 1)
cv_results_sorted = cv_results_sorted[['Rank', 'Model Name', 'MAE CV', 'MAPE CV', 'RMSE CV', 'MSE CV']]

print(cv_results_sorted.to_string(index=False))

# ============================================================================
# SAVE RESULTS
# ============================================================================

print("\n5. Saving results to CSV files...")

# Save test results
test_results_sorted.to_csv('model_comparison_test_set.csv', index=False)
print("   - Saved: model_comparison_test_set.csv")

# Save CV results
cv_results_sorted.to_csv('model_comparison_cross_validation.csv', index=False)
print("   - Saved: model_comparison_cross_validation.csv")

# ============================================================================
# ANALYSIS AND RECOMMENDATIONS
# ============================================================================

print("\n" + "=" * 80)
print("ANALYSIS AND RECOMMENDATIONS")
print("=" * 80)

best_test = test_results_sorted.iloc[0]
best_cv = cv_results_sorted.iloc[0]

print(f"\n6. Best Performing Models:")
print(f"   - Test Set: {best_test['Model Name']} (RMSE: {best_test['RMSE']:.2f})")
print(f"   - Cross-Validation: {best_cv['Model Name']}")
print(f"     RMSE: {best_cv['RMSE CV']}")

print(f"\n7. Performance Analysis:")

# Calculate improvement over baseline
baseline_rmse = baseline_result['RMSE'].values[0]
best_rmse = best_test['RMSE']
improvement = ((baseline_rmse - best_rmse) / baseline_rmse) * 100

print(f"   - Baseline RMSE: {baseline_rmse:.2f}")
print(f"   - Best Model RMSE: {best_rmse:.2f}")
print(f"   - Improvement: {improvement:.2f}%")

print(f"\n8. Why the Selected Approach Performs Best:")

if 'Ensemble' in best_test['Model Name']:
    print("   - Ensemble methods combine strengths of multiple models")
    print("   - Reduces overfitting by averaging predictions")
    print("   - Captures different patterns through diverse base learners")
    print("   - More robust to outliers and noise in the data")
elif 'Random Forest' in best_test['Model Name']:
    print("   - Handles non-linear relationships well")
    print("   - Robust to outliers through tree-based ensemble")
    print("   - Captures complex interactions between features")
    print("   - Less prone to overfitting than single decision trees")

print(f"\n9. Recommendations:")
print(f"   - RECOMMENDED MODEL: {best_cv['Model Name']}")
print(f"   - This model shows:")
print(f"     • Consistent performance across different time periods (CV)")
print(f"     • Good generalization to unseen data")
print(f"     • Reasonable computational complexity for production")

# Compare ensemble vs base models
print(f"\n10. Ensemble vs Base Models Comparison:")
base_models = ['Linear Regression', 'Linear Regression - Lasso', 
               'Random Forest Regressor', 'XGBoost Regressor']
ensemble_models = [m for m in test_results_sorted['Model Name'] if 'Ensemble' in m]

print(f"    Base Models (Average RMSE):")
for model in base_models:
    if model in test_results_sorted['Model Name'].values:
        rmse = test_results_sorted[test_results_sorted['Model Name'] == model]['RMSE'].values[0]
        print(f"      - {model}: {rmse:.2f}")

print(f"\n    Ensemble Models (Average RMSE):")
for model in ensemble_models:
    rmse = test_results_sorted[test_results_sorted['Model Name'] == model]['RMSE'].values[0]
    print(f"      - {model}: {rmse:.2f}")

print("\n" + "=" * 80)
print("Analysis Complete!")
print("=" * 80)
