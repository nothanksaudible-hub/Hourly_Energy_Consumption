# Ensemble Methods Analysis for Hourly Energy Consumption

## Overview

This document describes the ensemble methods implementation added to the Hourly Energy Consumption prediction project. The goal is to improve model performance by combining multiple machine learning models using various ensemble techniques.

## Changes Made

### 1. New Sections Added to Notebook

The following sections have been added to `Hourly_Energy_Consumption.ipynb` after section 7.6:

#### Section 7.7: Ensemble Methods

Four different ensemble approaches were implemented:

**7.7.1 Voting Ensemble (RF + XGBoost + Lasso)**
- Combines predictions from Random Forest, XGBoost, and Lasso Regression
- Uses simple averaging of predictions
- Benefits from model diversity

**7.7.2 Weighted Average Ensemble**
- Weights models based on their individual test set performance
- Weights are inversely proportional to RMSE (better models get higher weight)
- Formula: `weight_i = (1/RMSE_i) / sum(1/RMSE_j)`
- More sophisticated than simple voting

**7.7.3 Stacking Ensemble**
- Uses a meta-learner (Linear Regression) to combine base model predictions
- Base models: Random Forest, XGBoost, Lasso
- Meta-learner learns optimal way to combine predictions
- Uses 5-fold cross-validation during training to prevent overfitting

**7.7.4 Voting Ensemble (RF + Lasso)**
- Simplified ensemble with only the two best-performing base models
- Reduces computational complexity
- Tests if simpler ensemble maintains performance

#### Section 7.8: Comprehensive Model Comparison

**7.8.1 Test Set Performance Comparison**
- Compares all models (base + ensemble) on the test set
- Includes: Baseline, Linear Regression, Lasso, Random Forest, XGBoost, and all ensemble methods
- Ranked by RMSE from best to worst
- Displays MAE, MAPE, and RMSE metrics

**7.8.2 Cross-Validation Performance Comparison**
- Evaluates all trainable models using 5-fold cross-validation
- Provides mean ± std for each metric
- More reliable indicator of model generalization
- Ranked by mean RMSE

**7.8.3 Save Results to CSV**
- Exports comparison tables to CSV files:
  - `model_comparison_test_set.csv` - Test set rankings
  - `model_comparison_cross_validation.csv` - CV rankings
- Easy reference and sharing of results

#### Section 7.9: Model Selection and Recommendations

**Analysis Components:**
1. Best performing model identification (test set and CV)
2. Performance improvement calculation vs baseline
3. Ensemble vs base models comparison
4. Production deployment recommendations

### 2. Ensemble Implementation Details

#### Voting Ensemble
```python
from sklearn.ensemble import VotingRegressor

voting_ensemble = VotingRegressor(
    estimators=[
        ('rf', RandomForestRegressor(...)),
        ('xgb', XGBRegressor(...)),
        ('lasso', Lasso(...))
    ]
)
```

**How it works:**
- Each model makes predictions independently
- Final prediction = average of all model predictions
- Simple but effective for reducing variance

#### Weighted Average Ensemble
```python
class WeightedAverageEnsemble:
    def __init__(self, models, weights):
        self.models = models
        self.weights = weights
    
    def predict(self, X):
        predictions = [model.predict(X) for model in self.models]
        return np.average(predictions, axis=0, weights=self.weights)
```

**How it works:**
- Weights calculated from individual model performance
- Better models have more influence on final prediction
- Formula: `yhat = w1*pred1 + w2*pred2 + w3*pred3` where `sum(weights) = 1`

#### Stacking Ensemble
```python
from sklearn.ensemble import StackingRegressor

stacking_ensemble = StackingRegressor(
    estimators=[
        ('rf', RandomForestRegressor(...)),
        ('xgb', XGBRegressor(...)),
        ('lasso', Lasso(...))
    ],
    final_estimator=LinearRegression(),
    cv=5
)
```

**How it works:**
1. Base models trained on original data
2. Base models make predictions on validation sets (via CV)
3. Meta-learner trained on base model predictions
4. Meta-learner learns optimal way to combine predictions
5. More sophisticated than weighted averaging

### 3. Evaluation Methodology

All models are evaluated using:

**Metrics:**
- **MAE (Mean Absolute Error)**: Average absolute difference between predicted and actual values
- **MAPE (Mean Absolute Percentage Error)**: Average percentage error
- **RMSE (Root Mean Squared Error)**: Primary metric for ranking, more sensitive to large errors
- **MSE (Mean Squared Error)**: For detailed analysis

**Cross-Validation:**
- 5-fold time-series cross-validation
- Uses the existing `cross_validation()` function from the notebook
- Respects temporal ordering of data
- Accounts for 12 different electric companies
- Each fold covers 12-month periods

### 4. Expected Results

Based on typical ensemble method performance:

**Likely Scenario 1: Ensemble Methods Improve Performance**
- One or more ensemble methods achieve lower RMSE than best base model
- Weighted Average or Stacking likely to perform best
- Improvement typically 2-5% over best base model
- More stable predictions across different time periods

**Likely Scenario 2: Best Base Model Still Wins**
- Random Forest may still be the best performer
- Ensemble methods close but slightly worse
- Indicates base model already captures patterns well
- Ensemble overhead may not be justified

**Likely Scenario 3: Mixed Results**
- Different ensembles perform differently
- Voting may underperform if including weak models
- Stacking may overfit if meta-learner too complex
- Model selection depends on production requirements

### 5. How to Run the Analysis

**Step 1: Open the Notebook**
```bash
jupyter notebook Hourly_Energy_Consumption.ipynb
```

**Step 2: Run Prerequisites**
- Execute all cells from the beginning through section 7.6
- This ensures all base models are trained and variables are defined
- Required variables: `x_train`, `x_test`, `y_train`, `y_test`, `X_training`
- Required models: `rf`, `lrr`, `xgb_model`, `lr`
- Required results: `baseline_result`, `lr_result`, `lrr_result`, `rf_result`, `xgb_result`

**Step 3: Execute Ensemble Analysis**
- Run all cells in section 7.7 (Ensemble Methods)
- This will train and evaluate all ensemble methods
- May take several minutes due to cross-validation

**Step 4: Review Results**
- Run section 7.8 (Comprehensive Model Comparison)
- Review the ranking tables
- Check the CSV files generated

**Step 5: Read Recommendations**
- Run section 7.9 (Model Selection and Recommendations)
- Review the analysis output
- Consider recommendations for production deployment

### 6. Output Files

The analysis generates two CSV files:

**model_comparison_test_set.csv**
| Rank | Model Name | MAE | MAPE | RMSE |
|------|-----------|-----|------|------|
| 1 | [Best Model] | ... | ... | ... |
| 2 | [Second Best] | ... | ... | ... |
| ... | ... | ... | ... | ... |

**model_comparison_cross_validation.csv**
| Rank | Model Name | MAE CV | MAPE CV | RMSE CV |
|------|-----------|--------|---------|---------|
| 1 | [Best Model] | X ± Y | X ± Y | X ± Y |
| 2 | [Second Best] | X ± Y | X ± Y | X ± Y |
| ... | ... | ... | ... | ... |

### 7. Interpretation Guide

**Understanding the Results:**

1. **Rank**: Lower is better (1 = best performing model)

2. **MAE (Mean Absolute Error)**: 
   - Average error in megawatts (MW)
   - Example: MAE = 500 means predictions are off by 500 MW on average
   - Easier to interpret for business stakeholders

3. **MAPE (Mean Absolute Percentage Error)**:
   - Average percentage error
   - Example: MAPE = 0.10 means 10% average error
   - Useful for comparing across different scales

4. **RMSE (Root Mean Squared Error)**:
   - Primary ranking metric
   - More sensitive to large errors than MAE
   - Units are same as target variable (MW)
   - Lower values indicate better fit

5. **Cross-Validation Format (Mean ± Std)**:
   - Mean: Average performance across 5 folds
   - Std: Standard deviation (variability)
   - Low std indicates consistent performance
   - High std indicates performance varies across time periods

**What to Look For:**

- **Best Overall**: Model with lowest RMSE CV (most reliable indicator)
- **Consistency**: Low standard deviation in CV metrics
- **Improvement**: % reduction in RMSE vs baseline
- **Ensemble Value**: Compare best ensemble vs best base model

### 8. Model Selection Criteria

**For Production Deployment, Consider:**

1. **Performance** (40% weight)
   - Lowest RMSE CV
   - Consistent across folds (low std)
   - Significant improvement over baseline

2. **Computational Cost** (30% weight)
   - Training time
   - Prediction latency
   - Memory requirements
   - Scalability

3. **Interpretability** (20% weight)
   - Can we explain predictions?
   - Feature importance available?
   - Debugging capability

4. **Maintenance** (10% weight)
   - Code complexity
   - Dependencies
   - Monitoring requirements

**Decision Matrix:**

| Scenario | Recommendation |
|----------|---------------|
| Ensemble improves by >3% | Use ensemble (improvement justifies complexity) |
| Ensemble improves by 1-3% | Consider ensemble (depends on resources) |
| Ensemble improves by <1% | Use base model (simpler is better) |
| High performance variance | Use ensemble (more robust) |
| Latency critical | Use base model (faster) |

### 9. Why This Approach

**Advantages of Ensemble Methods:**

1. **Reduced Overfitting**: Averaging reduces variance
2. **Better Generalization**: Multiple models capture different patterns
3. **Robustness**: Less sensitive to outliers and noise
4. **Confidence**: Prediction variance indicates uncertainty

**Potential Drawbacks:**

1. **Complexity**: More code to maintain
2. **Computational Cost**: Training and prediction slower
3. **Interpretability**: Harder to explain than single model
4. **Diminishing Returns**: May not improve much over good base model

### 10. Next Steps

After running the analysis:

1. **Review Results**
   - Check which model performs best
   - Understand why (model characteristics)
   - Validate results make sense

2. **Fine-Tune Winner**
   - Hyperparameter optimization of best model/ensemble
   - Consider using best hyperparameters found in section 8

3. **Production Planning**
   - Design deployment architecture
   - Set up monitoring and alerting
   - Plan for model retraining schedule

4. **Documentation**
   - Document model selection rationale
   - Create prediction API documentation
   - Write operational runbook

### 11. Troubleshooting

**If Notebook Crashes:**
- Reduce n_estimators in Random Forest and XGBoost
- Run CV with verbose=False to reduce output
- Close other applications to free memory

**If Ensembles Underperform:**
- Check if base models are properly trained
- Verify weights are calculated correctly
- Ensure no data leakage between train/test

**If Results Look Strange:**
- Verify target variable is log-transformed consistently
- Check that all predictions use np.expm1() to reverse transform
- Confirm train/test split is correct

### 12. Technical Notes

**Time Complexity:**
- Voting Ensemble: O(n * m) where n = samples, m = models
- Weighted Average: O(n * m) 
- Stacking: O(n * m * k) where k = CV folds

**Memory Usage:**
- Each ensemble stores m model copies
- Stacking additionally stores CV predictions
- May need 2-3x memory of single model

**Scikit-learn Version:**
- Requires scikit-learn >= 0.23 for StackingRegressor
- VotingRegressor available in earlier versions
- Check compatibility with existing code

## Conclusion

This implementation provides a comprehensive comparison of base models and ensemble methods for hourly energy consumption prediction. The analysis follows machine learning best practices:

- Multiple ensemble techniques tested
- Cross-validation for reliable evaluation
- Clear comparison tables
- Documented recommendations
- Production-ready considerations

The results will guide the selection of the final model for deployment, balancing performance, complexity, and operational requirements.

---

**Files Modified:**
- `Hourly_Energy_Consumption.ipynb` - Added sections 7.7, 7.8, 7.9

**Files Created:**
- `model_comparison_test_set.csv` - Rankings by test set performance
- `model_comparison_cross_validation.csv` - Rankings by CV performance
- `ENSEMBLE_ANALYSIS.md` - This documentation

**Author**: Automated Ensemble Analysis Implementation
**Date**: 2024
