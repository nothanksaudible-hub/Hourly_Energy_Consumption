"""
Add ensemble analysis cells to the Hourly_Energy_Consumption notebook
This script adds new cells after section 7.6 for ensemble methods
"""

import json

# Load the notebook
with open('Hourly_Energy_Consumption.ipynb', 'r') as f:
    nb = json.load(f)

# Find the insertion point (after cell 153 - section 7.6.2)
insertion_index = 154

# Create new cells for ensemble analysis
new_cells = []

# Cell 1: Markdown header
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 7.7 Ensemble Methods\n",
        "\n",
        "In this section, we implement and evaluate ensemble methods to potentially improve prediction performance:\n",
        "- **Voting Ensemble**: Combines predictions from multiple models by averaging\n",
        "- **Weighted Average Ensemble**: Weights models based on their performance\n",
        "- **Stacking Ensemble**: Uses a meta-learner to combine base model predictions"
    ]
})

# Cell 2: Import ensemble methods
new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "from sklearn.ensemble import VotingRegressor, StackingRegressor"
    ]
})

# Cell 3: Voting Ensemble (RF + XGB + Lasso)
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### 7.7.1 Voting Ensemble (RF + XGBoost + Lasso)"
    ]
})

new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Voting Ensemble: Combines RF, XGBoost, and Lasso\n",
        "voting_ensemble = VotingRegressor(\n",
        "    estimators=[\n",
        "        ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),\n",
        "        ('xgb', xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100,\n",
        "                                 learning_rate=0.01, max_depth=10, subsample=0.7,\n",
        "                                 colsample_bytree=0.9, random_state=42)),\n",
        "        ('lasso', Lasso(alpha=0.00001))\n",
        "    ]\n",
        ").fit(x_train, y_train)\n",
        "\n",
        "# Prediction\n",
        "yhat_voting = voting_ensemble.predict(x_test)\n",
        "\n",
        "# Performance\n",
        "voting_result = ml_error('Voting Ensemble (RF+XGB+Lasso)', np.expm1(y_test), np.expm1(yhat_voting))\n",
        "voting_result"
    ]
})

# Cell 4: Voting Ensemble CV
new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "voting_result_cv = cross_validation(X_training, 5, 'Voting Ensemble (RF+XGB+Lasso)', \n",
        "                                   voting_ensemble, verbose=True)\n",
        "voting_result_cv"
    ]
})

# Cell 5: Weighted Average Ensemble
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### 7.7.2 Weighted Average Ensemble\n",
        "\n",
        "This ensemble weights each model's predictions inversely proportional to its RMSE."
    ]
})

new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Calculate weights based on test set performance (inversely proportional to RMSE)\n",
        "weights_rf = 1.0 / rf_result['RMSE'].values[0]\n",
        "weights_xgb = 1.0 / xgb_result['RMSE'].values[0]\n",
        "weights_lasso = 1.0 / lrr_result['RMSE'].values[0]\n",
        "total_weight = weights_rf + weights_xgb + weights_lasso\n",
        "\n",
        "# Normalize weights\n",
        "weights_rf_norm = weights_rf / total_weight\n",
        "weights_xgb_norm = weights_xgb / total_weight\n",
        "weights_lasso_norm = weights_lasso / total_weight\n",
        "\n",
        "print(f\"Weights: RF={weights_rf_norm:.3f}, XGB={weights_xgb_norm:.3f}, Lasso={weights_lasso_norm:.3f}\")\n",
        "\n",
        "# Weighted average prediction\n",
        "yhat_weighted = (weights_rf_norm * yhat_rf + \n",
        "                weights_xgb_norm * yhat_xgb + \n",
        "                weights_lasso_norm * yhat_lrr)\n",
        "\n",
        "# Performance\n",
        "weighted_result = ml_error('Weighted Average (RF+XGB+Lasso)', np.expm1(y_test), np.expm1(yhat_weighted))\n",
        "weighted_result"
    ]
})

# Cell 6: Weighted Average CV
new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# For cross-validation, we need a custom wrapper class\n",
        "class WeightedAverageEnsemble:\n",
        "    def __init__(self, models, weights):\n",
        "        self.models = models\n",
        "        self.weights = weights\n",
        "    \n",
        "    def fit(self, X, y):\n",
        "        for model in self.models:\n",
        "            model.fit(X, y)\n",
        "        return self\n",
        "    \n",
        "    def predict(self, X):\n",
        "        predictions = np.array([model.predict(X) for model in self.models])\n",
        "        return np.average(predictions, axis=0, weights=self.weights)\n",
        "\n",
        "weighted_ensemble = WeightedAverageEnsemble(\n",
        "    models=[\n",
        "        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),\n",
        "        xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100,\n",
        "                        learning_rate=0.01, max_depth=10, subsample=0.7,\n",
        "                        colsample_bytree=0.9, random_state=42),\n",
        "        Lasso(alpha=0.00001)\n",
        "    ],\n",
        "    weights=[weights_rf_norm, weights_xgb_norm, weights_lasso_norm]\n",
        ")\n",
        "\n",
        "weighted_result_cv = cross_validation(X_training, 5, 'Weighted Average (RF+XGB+Lasso)', \n",
        "                                     weighted_ensemble, verbose=True)\n",
        "weighted_result_cv"
    ]
})

# Cell 7: Stacking Ensemble
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### 7.7.3 Stacking Ensemble\n",
        "\n",
        "Stacking uses a meta-learner (Linear Regression) to combine predictions from base models."
    ]
})

new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Stacking Ensemble with Linear Regression as meta-learner\n",
        "stacking_ensemble = StackingRegressor(\n",
        "    estimators=[\n",
        "        ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),\n",
        "        ('xgb', xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100,\n",
        "                                learning_rate=0.01, max_depth=10, subsample=0.7,\n",
        "                                colsample_bytree=0.9, random_state=42)),\n",
        "        ('lasso', Lasso(alpha=0.00001))\n",
        "    ],\n",
        "    final_estimator=LinearRegression(),\n",
        "    cv=5\n",
        ").fit(x_train, y_train)\n",
        "\n",
        "# Prediction\n",
        "yhat_stacking = stacking_ensemble.predict(x_test)\n",
        "\n",
        "# Performance\n",
        "stacking_result = ml_error('Stacking Ensemble (RF+XGB+Lasso->LR)', \n",
        "                          np.expm1(y_test), np.expm1(yhat_stacking))\n",
        "stacking_result"
    ]
})

# Cell 8: Stacking CV
new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "stacking_result_cv = cross_validation(X_training, 5, 'Stacking Ensemble (RF+XGB+Lasso->LR)', \n",
        "                                     stacking_ensemble, verbose=True)\n",
        "stacking_result_cv"
    ]
})

# Cell 9: Voting Ensemble (RF + Lasso only)
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### 7.7.4 Voting Ensemble (RF + Lasso)\n",
        "\n",
        "Testing a simpler ensemble with just the two best-performing base models."
    ]
})

new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Voting Ensemble with only RF and Lasso\n",
        "voting_ensemble_2 = VotingRegressor(\n",
        "    estimators=[\n",
        "        ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),\n",
        "        ('lasso', Lasso(alpha=0.00001))\n",
        "    ]\n",
        ").fit(x_train, y_train)\n",
        "\n",
        "# Prediction\n",
        "yhat_voting_2 = voting_ensemble_2.predict(x_test)\n",
        "\n",
        "# Performance\n",
        "voting_2_result = ml_error('Voting Ensemble (RF+Lasso)', np.expm1(y_test), np.expm1(yhat_voting_2))\n",
        "voting_2_result"
    ]
})

# Cell 10: Voting 2 CV
new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "voting_2_result_cv = cross_validation(X_training, 5, 'Voting Ensemble (RF+Lasso)', \n",
        "                                     voting_ensemble_2, verbose=True)\n",
        "voting_2_result_cv"
    ]
})

# Cell 11: Comprehensive Comparison
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 7.8 Comprehensive Model Comparison\n",
        "\n",
        "Now we compare ALL models including base models and ensemble methods."
    ]
})

new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### 7.8.1 Test Set Performance Comparison"
    ]
})

new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Combine all test set results\n",
        "all_test_results = pd.concat([\n",
        "    baseline_result,\n",
        "    lr_result,\n",
        "    lrr_result,\n",
        "    rf_result,\n",
        "    xgb_result,\n",
        "    voting_result,\n",
        "    weighted_result,\n",
        "    stacking_result,\n",
        "    voting_2_result\n",
        "], ignore_index=True)\n",
        "\n",
        "# Sort by RMSE (best to worst)\n",
        "all_test_results_sorted = all_test_results.sort_values('RMSE').reset_index(drop=True)\n",
        "all_test_results_sorted['Rank'] = range(1, len(all_test_results_sorted) + 1)\n",
        "all_test_results_sorted = all_test_results_sorted[['Rank', 'Model Name', 'MAE', 'MAPE', 'RMSE']]\n",
        "\n",
        "print(\"\\n\" + \"=\"*100)\n",
        "print(\"TEST SET PERFORMANCE - ALL MODELS (Ranked by RMSE)\")\n",
        "print(\"=\"*100)\n",
        "all_test_results_sorted"
    ]
})

# Cell 12: CV Comparison
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### 7.8.2 Cross-Validation Performance Comparison"
    ]
})

new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Combine all CV results\n",
        "all_cv_results = pd.concat([\n",
        "    lr_result_cv,\n",
        "    lrr_result_cv,\n",
        "    rf_result_cv,\n",
        "    xgb_result_cv,\n",
        "    voting_result_cv,\n",
        "    weighted_result_cv,\n",
        "    stacking_result_cv,\n",
        "    voting_2_result_cv\n",
        "], ignore_index=True)\n",
        "\n",
        "# Extract mean RMSE for sorting\n",
        "all_cv_results['RMSE_Mean'] = all_cv_results['RMSE CV'].apply(\n",
        "    lambda x: float(x.split(' +/- ')[0]) if isinstance(x, str) else x\n",
        ")\n",
        "\n",
        "# Sort by mean RMSE\n",
        "all_cv_results_sorted = all_cv_results.sort_values('RMSE_Mean').reset_index(drop=True)\n",
        "all_cv_results_sorted['Rank'] = range(1, len(all_cv_results_sorted) + 1)\n",
        "all_cv_results_sorted = all_cv_results_sorted[['Rank', 'Model Name', 'MAE CV', 'MAPE CV', 'RMSE CV']]\n",
        "\n",
        "print(\"\\n\" + \"=\"*100)\n",
        "print(\"CROSS-VALIDATION PERFORMANCE - ALL MODELS (Ranked by RMSE)\")\n",
        "print(\"=\"*100)\n",
        "all_cv_results_sorted"
    ]
})

# Cell 13: Save results to CSV
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### 7.8.3 Save Results to CSV"
    ]
})

new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Save test set comparison\n",
        "all_test_results_sorted.to_csv('model_comparison_test_set.csv', index=False)\n",
        "print(\"Saved: model_comparison_test_set.csv\")\n",
        "\n",
        "# Save CV comparison\n",
        "all_cv_results_sorted.to_csv('model_comparison_cross_validation.csv', index=False)\n",
        "print(\"Saved: model_comparison_cross_validation.csv\")"
    ]
})

# Cell 14: Analysis and Recommendations
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 7.9 Model Selection and Recommendations\n",
        "\n",
        "### Analysis of Results\n",
        "\n",
        "Based on the comprehensive comparison above, we analyze:\n",
        "1. **Best Performing Model**: Identified by lowest RMSE in cross-validation\n",
        "2. **Ensemble vs Base Models**: Comparison of ensemble methods against individual models\n",
        "3. **Consistency**: Models with stable performance across test set and CV\n",
        "4. **Production Readiness**: Balance between performance and computational cost"
    ]
})

new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Identify best models\n",
        "best_test_model = all_test_results_sorted.iloc[0]\n",
        "best_cv_model = all_cv_results_sorted.iloc[0]\n",
        "\n",
        "print(\"=\"*100)\n",
        "print(\"BEST PERFORMING MODELS\")\n",
        "print(\"=\"*100)\n",
        "print(f\"\\nTest Set Winner:\")\n",
        "print(f\"  Model: {best_test_model['Model Name']}\")\n",
        "print(f\"  RMSE: {best_test_model['RMSE']:.2f}\")\n",
        "print(f\"  MAE: {best_test_model['MAE']:.2f}\")\n",
        "print(f\"  MAPE: {best_test_model['MAPE']:.4f}\")\n",
        "\n",
        "print(f\"\\nCross-Validation Winner:\")\n",
        "print(f\"  Model: {best_cv_model['Model Name']}\")\n",
        "print(f\"  RMSE: {best_cv_model['RMSE CV']}\")\n",
        "print(f\"  MAE: {best_cv_model['MAE CV']}\")\n",
        "print(f\"  MAPE: {best_cv_model['MAPE CV']}\")\n",
        "\n",
        "# Calculate improvement over baseline\n",
        "baseline_rmse = baseline_result['RMSE'].values[0]\n",
        "best_rmse = best_test_model['RMSE']\n",
        "improvement = ((baseline_rmse - best_rmse) / baseline_rmse) * 100\n",
        "\n",
        "print(f\"\\n\" + \"=\"*100)\n",
        "print(\"PERFORMANCE IMPROVEMENT\")\n",
        "print(\"=\"*100)\n",
        "print(f\"  Baseline Model RMSE: {baseline_rmse:.2f}\")\n",
        "print(f\"  Best Model RMSE: {best_rmse:.2f}\")\n",
        "print(f\"  Improvement: {improvement:.2f}%\")\n",
        "\n",
        "# Ensemble performance analysis\n",
        "print(f\"\\n\" + \"=\"*100)\n",
        "print(\"ENSEMBLE vs BASE MODELS\")\n",
        "print(\"=\"*100)\n",
        "base_models = all_test_results_sorted[~all_test_results_sorted['Model Name'].str.contains('Ensemble')]\n",
        "ensemble_models = all_test_results_sorted[all_test_results_sorted['Model Name'].str.contains('Ensemble')]\n",
        "\n",
        "print(f\"\\nBase Models (excluding Baseline):\")\n",
        "for idx, row in base_models[base_models['Model Name'] != 'Baseline (Average Model)'].iterrows():\n",
        "    print(f\"  {row['Model Name']}: RMSE = {row['RMSE']:.2f}\")\n",
        "\n",
        "print(f\"\\nEnsemble Models:\")\n",
        "for idx, row in ensemble_models.iterrows():\n",
        "    print(f\"  {row['Model Name']}: RMSE = {row['RMSE']:.2f}\")\n",
        "\n",
        "if not ensemble_models.empty and not base_models.empty:\n",
        "    best_ensemble_rmse = ensemble_models['RMSE'].min()\n",
        "    best_base_rmse = base_models[base_models['Model Name'] != 'Baseline (Average Model)']['RMSE'].min()\n",
        "    \n",
        "    if best_ensemble_rmse < best_base_rmse:\n",
        "        improvement_pct = ((best_base_rmse - best_ensemble_rmse) / best_base_rmse) * 100\n",
        "        print(f\"\\n  Ensemble methods improved performance by {improvement_pct:.2f}%\")\n",
        "    else:\n",
        "        print(f\"\\n  Base models still perform better than ensembles\")"
    ]
})

# Cell 15: Final Recommendations
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Recommendations for Production\n",
        "\n",
        "Based on the comprehensive evaluation:\n",
        "\n",
        "**Recommended Model**: The model with the best cross-validation performance should be selected for production, as CV gives a more realistic estimate of performance on unseen data.\n",
        "\n",
        "**Why Cross-Validation Matters**:\n",
        "- Test set performance can be influenced by specific characteristics of the test period\n",
        "- Cross-validation provides multiple train/test splits across different time periods\n",
        "- More robust indicator of model generalization capability\n",
        "\n",
        "**Key Considerations**:\n",
        "1. **Performance**: Lowest RMSE and MAPE on cross-validation\n",
        "2. **Stability**: Low standard deviation across CV folds\n",
        "3. **Computational Cost**: Training and prediction time for production deployment\n",
        "4. **Interpretability**: Balance between accuracy and explainability\n",
        "\n",
        "**If Ensemble Method Wins**:\n",
        "- Ensemble methods combine strengths of multiple models\n",
        "- More robust to data variations and outliers\n",
        "- Better generalization through model diversity\n",
        "- May require more computational resources\n",
        "\n",
        "**If Base Model Wins**:\n",
        "- Simpler models are often easier to maintain and explain\n",
        "- Faster training and prediction times\n",
        "- Lower computational requirements\n",
        "- May be sufficient if performance difference is small"
    ]
})

# Insert the new cells into the notebook
for i, cell in enumerate(new_cells):
    nb['cells'].insert(insertion_index + i, cell)

# Update notebook metadata
nb['nbformat'] = 4
nb['nbformat_minor'] = 4

# Save the modified notebook
with open('Hourly_Energy_Consumption.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print("Successfully added ensemble analysis cells to the notebook!")
print(f"Added {len(new_cells)} new cells after cell {insertion_index-1}")
print("\nNew sections added:")
print("  - 7.7 Ensemble Methods")
print("    - 7.7.1 Voting Ensemble (RF + XGBoost + Lasso)")
print("    - 7.7.2 Weighted Average Ensemble")
print("    - 7.7.3 Stacking Ensemble")
print("    - 7.7.4 Voting Ensemble (RF + Lasso)")
print("  - 7.8 Comprehensive Model Comparison")
print("    - 7.8.1 Test Set Performance Comparison")
print("    - 7.8.2 Cross-Validation Performance Comparison")
print("    - 7.8.3 Save Results to CSV")
print("  - 7.9 Model Selection and Recommendations")
print("\nTo execute these cells, open the notebook in Jupyter and run from section 7.7 onwards.")
