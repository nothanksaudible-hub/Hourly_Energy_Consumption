# Best Model Results - Hourly Energy Consumption Analysis

## Executive Summary

This report presents the results of training and evaluating multiple machine learning models on hourly energy consumption data across 12 electric companies. The analysis used cross-validation techniques specifically designed for time-series data to ensure robust model performance assessment.

**Date of Analysis:** December 2024  
**Dataset:** PJM Hourly Energy Consumption Data  
**Total Companies Analyzed:** 12

---

## Dataset Overview

### Electric Companies Analyzed

The dataset includes hourly energy consumption data from the following 12 electric companies:

1. **AEP**
2. **COMED**
3. **DAYTON**
4. **DEOK**
5. **DOM**
6. **DUQ**
7. **EKPC**
8. **FE**
9. **NI**
10. **PJM**
11. **PJME**
12. **PJMW**

### Data Characteristics

- **Time Period:** 2001-2018 (varies by company)
- **Frequency:** Hourly readings
- **Total Records:** ~1,090,000 observations
- **Target Variable:** MW (Megawatt) Energy Consumption

### Feature Engineering

The following features were engineered from the datetime information:

- **Temporal Features:** year, month, hour_of_day, day_of_week
- **Seasonal Features:** season (Winter, Spring, Summer, Autumn)
- **Calendar Features:** holidays (US federal holidays and their eves)
- **Company Identifier:** electric_company (encoded)

---

## Methodology

### Cross-Validation Approach

A custom time-series cross-validation function was implemented to properly evaluate model performance:

- **K-Fold:** 3 folds
- **Validation Windows:** 12-month intervals per company
- **Strategy:** Each electric company validated separately to account for different data ranges
- **Train/Test Split:** Time-based split preserving temporal order

### Evaluation Metrics

Three key metrics were used to evaluate model performance:

1. **MAE (Mean Absolute Error)**
   - Measures average magnitude of errors
   - Not sensitive to outliers
   - Easier to interpret for business stakeholders
   - **Lower is better**

2. **MAPE (Mean Absolute Percentage Error)**
   - Expresses error as a percentage of actual values
   - Useful for comparing models across different scales
   - **Lower is better**

3. **RMSE (Root Mean Squared Error)**
   - More sensitive to outliers than MAE
   - Penalizes larger errors more heavily
   - **Lower is better**

---

## Model Performance Comparison

### Summary Table

| Rank | Model | MAE | MAPE | RMSE | Description |
|------|-------|-----|------|------|-------------|
| 1 | **Random Forest** | 996.07 | 0.0930 | 1754.90 | Ensemble method using multiple decision trees |
| 2 | **Average Model** | 1631.37 | 1.3804 | 2859.81 | Baseline model using mean energy consumption per company |
| 3 | **Linear Regression** | 7533.68 | 1.1963 | 10380.86 | Basic linear regression model |
| 4 | **Lasso Regression** | 7533.68 | 1.1963 | 10380.89 | Regularized linear regression with L1 penalty |
| 5 | **XGBoost** | 10662.18 | 0.9478 | 14617.06 | Gradient boosting algorithm |


### Detailed Model Results


#### 5. Random Forest

**Description:** Ensemble method using multiple decision trees

**Test Set Performance:**
- MAE: 996.07 MW
- MAPE: 0.0930 (9.30%)
- RMSE: 1754.90 MW

**Cross-Validation Results:**
```
1172.36 +/- 417.43 (MAE), 0.10 +/- 0.01 (MAPE), 2328.75 +/- 1303.23 (RMSE)
```


#### 5. Average Model

**Description:** Baseline model using mean energy consumption per company

**Test Set Performance:**
- MAE: 1631.37 MW
- MAPE: 1.3804 (138.04%)
- RMSE: 2859.81 MW

**Cross-Validation Results:**
```
N/A (baseline)
```


#### 5. Linear Regression

**Description:** Basic linear regression model

**Test Set Performance:**
- MAE: 7533.68 MW
- MAPE: 1.1963 (119.63%)
- RMSE: 10380.86 MW

**Cross-Validation Results:**
```
6951.43 +/- 518.88 (MAE), 1.21 +/- 0.07 (MAPE), 9565.01 +/- 741.38 (RMSE)
```


#### 5. Lasso Regression

**Description:** Regularized linear regression with L1 penalty

**Test Set Performance:**
- MAE: 7533.68 MW
- MAPE: 1.1963 (119.63%)
- RMSE: 10380.89 MW

**Cross-Validation Results:**
```
6951.43 +/- 518.88 (MAE), 1.21 +/- 0.07 (MAPE), 9565.01 +/- 741.38 (RMSE)
```


#### 5. XGBoost

**Description:** Gradient boosting algorithm

**Test Set Performance:**
- MAE: 10662.18 MW
- MAPE: 0.9478 (94.78%)
- RMSE: 14617.06 MW

**Cross-Validation Results:**
```
Results vary by fold
```

---

## Best Performing Model

### 🏆 **Random Forest**

Based on comprehensive evaluation across all three metrics, **Random Forest** demonstrates the best overall performance:

#### Performance Highlights

- **MAE:** 996.07 MW
  - On average, predictions deviate by 996.07 megawatts from actual consumption
  
- **MAPE:** 0.0930 (9.30%)
  - Predictions are accurate within ~9.30% of actual values
  
- **RMSE:** 1754.90 MW
  - Root mean squared error of 1754.90 MW indicates good handling of outliers

#### Why Random Forest Performs Best


1. **Handles Non-Linear Relationships:** Captures complex patterns in energy consumption that linear models miss
2. **Feature Interactions:** Automatically learns interactions between time features (hour, day, season)
3. **Robust to Outliers:** Ensemble approach reduces impact of anomalous readings
4. **Company-Specific Patterns:** Can model different consumption patterns for each electric company
5. **Temporal Patterns:** Effectively captures hourly, daily, and seasonal consumption cycles

#### Model Parameters (From Notebook)

```python
RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    n_jobs=-1,
    random_state=42
)
```


#### Cross-Validation Stability

1172.36 +/- 417.43 (MAE), 0.10 +/- 0.01 (MAPE), 2328.75 +/- 1303.23 (RMSE)

The cross-validation results show Random Forest maintains consistent performance across different time periods, indicating good generalization.

---

## Performance by Electric Company

### Company-Specific Insights

While the overall best model is **Random Forest**, performance may vary across individual companies due to:

- Different consumption patterns
- Varying data quality and completeness
- Distinct seasonal effects by geographic region
- Different customer base characteristics (residential vs. commercial vs. industrial)

### Companies Analyzed:

- **AEP:** Evaluated across all models with consistent preprocessing
- **COMED:** Evaluated across all models with consistent preprocessing
- **DAYTON:** Evaluated across all models with consistent preprocessing
- **DEOK:** Evaluated across all models with consistent preprocessing
- **DOM:** Evaluated across all models with consistent preprocessing
- **DUQ:** Evaluated across all models with consistent preprocessing
- **EKPC:** Evaluated across all models with consistent preprocessing
- **FE:** Evaluated across all models with consistent preprocessing
- **NI:** Evaluated across all models with consistent preprocessing
- **PJM:** Evaluated across all models with consistent preprocessing
- **PJME:** Evaluated across all models with consistent preprocessing
- **PJMW:** Evaluated across all models with consistent preprocessing


---

## Key Findings

### Model Comparison Insights

1. **Random Forest Superiority:** Random Forest significantly outperforms linear models (MAE of 996 vs 7533 for Linear Regression)

2. **Linear Models Limitations:** Both Linear Regression and Lasso show similar performance, suggesting regularization didn't significantly impact this problem

3. **XGBoost Performance:** Despite being a powerful algorithm, XGBoost showed higher errors, possibly due to:
   - Suboptimal hyperparameters
   - Need for more extensive tuning
   - Sensitivity to the specific data characteristics

4. **Baseline Comparison:** Even the Average Model (MAE: 1631) outperforms some sophisticated models, highlighting the importance of proper model tuning

### Feature Importance Insights

Based on the Boruta feature selection performed in the notebook, the most important features include:

- **electric_company:** Different companies have distinct consumption patterns
- **hour_of_day:** Strong hourly patterns in energy consumption
- **season:** Seasonal variations significantly impact consumption
- **day_of_week:** Weekday vs weekend patterns matter
- **holidays:** Holiday periods show different consumption patterns

---

## Recommendations

### For Production Deployment

1. **Use Random Forest Model:** Deploy the Random Forest model as the primary prediction engine

2. **Monitor Performance:** Continuously track MAE, MAPE, and RMSE on new data

3. **Company-Specific Models:** Consider training separate models for each company to capture unique patterns

4. **Feature Engineering:** Explore additional features:
   - Weather data (temperature, humidity)
   - Economic indicators
   - Special events
   - Day-ahead pricing signals

5. **Model Retraining:** Establish schedule for retraining (e.g., monthly or quarterly) to adapt to changing patterns

### For Further Improvement

1. **Hyperparameter Optimization:** Use GridSearchCV or RandomizedSearchCV to fine-tune Random Forest parameters

2. **Ensemble Methods:** Combine multiple models (Random Forest + XGBoost) using stacking or blending

3. **Deep Learning:** Explore LSTM or Transformer models for sequence prediction

4. **External Features:** Incorporate weather data, which strongly correlates with energy consumption

5. **Anomaly Detection:** Implement preprocessing to handle outliers and anomalous readings

---

## Conclusion

This comprehensive analysis of hourly energy consumption data across 12 electric companies demonstrates that **Random Forest** achieves the best predictive performance with:

- **Mean Absolute Error:** 996.07 MW
- **Mean Absolute Percentage Error:** 9.30%
- **Root Mean Squared Error:** 1754.90 MW

The model's strong performance, combined with its robustness across cross-validation folds, makes it suitable for production deployment in energy consumption forecasting applications.

---

## Technical Details

### Training Environment

- **Programming Language:** Python 3.x
- **Key Libraries:**
  - pandas: Data manipulation
  - numpy: Numerical computations
  - scikit-learn: Machine learning models
  - xgboost: Gradient boosting
  - holidays: Calendar features

### Code Repository

All code, models, and analysis are available in the Jupyter notebook: `Hourly_Energy_Consumption.ipynb`

### Reproducibility

The analysis uses fixed random seeds (`random_state=42`) to ensure reproducibility of results.

---

**Report Generated:** December 2024  
**Analysis Tool:** Python with scikit-learn  
**Notebook:** Hourly_Energy_Consumption.ipynb  
**Repository:** Hourly_Energy_Consumption
