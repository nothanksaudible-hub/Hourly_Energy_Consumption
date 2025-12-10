# Energy Consumption Prediction - Machine Learning Implementation

## Overview
This implementation provides a comprehensive machine learning solution for predicting hourly energy consumption using sequential 16-hour windows from the PJME (PJM Interconnection East) dataset.

## Problem Statement
**Objective**: Predict the 16th hour energy consumption value using the first 15 hours as features.

**Approach**: Non-overlapping 16-hour sequential windows
- **Features (X)**: Hours 1-15 energy consumption values
- **Label (y)**: Hour 16 energy consumption value

## Data Preparation

### Dataset
- **Source**: `data/PJME_hourly.csv`
- **Total Records**: 145,366 hourly energy consumption readings
- **Time Range**: 2002-2018
- **Units**: Megawatts (MW)

### Window Creation
The dataset is split into non-overlapping 16-hour windows:
```
Window 1: Hours 1-16 → Features: 1-15, Label: 16
Window 2: Hours 17-32 → Features: 17-31, Label: 32
Window 3: Hours 33-48 → Features: 33-47, Label: 48
...and so on
```

This approach generates approximately 9,085 samples for training and testing.

## Machine Learning Models

### Models Evaluated

1. **Linear Regression**
   - Baseline model
   - Fast training, interpretable
   - Assumes linear relationship

2. **Ridge Regression**
   - Regularized linear regression
   - Alpha = 10.0
   - Reduces overfitting

3. **Random Forest**
   - Ensemble of 100 decision trees
   - Max depth = 20
   - Handles non-linear relationships
   - Provides feature importance

4. **Gradient Boosting**
   - Sequential ensemble method
   - 100 estimators, learning rate = 0.1
   - Max depth = 5
   - Typically high accuracy

5. **XGBoost** (optional)
   - Optimized gradient boosting
   - 100 estimators, learning rate = 0.1
   - Max depth = 6
   - Industry-leading performance

6. **LightGBM** (optional)
   - Fast gradient boosting framework
   - 100 estimators, learning rate = 0.1
   - Max depth = 6
   - Efficient for large datasets

7. **Ensemble (Voting Regressor)**
   - Combines predictions from multiple models
   - Averages outputs for robust predictions
   - Often provides best performance

### Model Selection Rationale

The pipeline automatically:
1. Trains all available models
2. Evaluates using multiple metrics (RMSE, MAE, R²)
3. Selects the best model based on Test RMSE
4. Saves the best model for production use

## Evaluation Metrics

### Root Mean Squared Error (RMSE)
- Measures average magnitude of prediction errors
- Units: Megawatts (MW)
- **Lower is better**
- Penalizes large errors more than MAE

### Mean Absolute Error (MAE)
- Average absolute difference between predicted and actual
- Units: Megawatts (MW)
- **Lower is better**
- More robust to outliers than RMSE

### R² Score (Coefficient of Determination)
- Proportion of variance explained by the model
- Range: 0 to 1
- **Higher is better** (1.0 = perfect predictions)
- Indicates how well the model fits the data

## File Structure

```
energy_prediction_ml.py           # Main Python script (complete pipeline)
run_energy_prediction.sh          # Shell script to run the pipeline
ENERGY_PREDICTION_README.md       # This documentation file

outputs/                          # Generated outputs directory
├── best_model_*.pkl             # Saved best model
├── scaler.pkl                   # Saved StandardScaler
├── results_summary.json         # Performance metrics (JSON)
├── model_report.txt             # Comprehensive text report
├── model_comparison.png         # Model performance comparison charts
├── predictions_vs_actual.png    # Scatter plot and residuals
├── feature_importance.png       # Feature importance (tree-based models)
├── time_series_comparison.png   # Actual vs predicted time series
└── error_distribution.png       # Error histogram and Q-Q plot
```

## Usage

### Prerequisites
```bash
# Install required packages
pip install numpy pandas matplotlib seaborn scikit-learn

# Optional (for best performance)
pip install xgboost lightgbm scipy
```

### Running the Pipeline

#### Option 1: Using Python directly
```bash
cd /projects/sandbox/Hourly_Energy_Consumption
python3 energy_prediction_ml.py
```

#### Option 2: Using the shell script
```bash
cd /projects/sandbox/Hourly_Energy_Consumption
./run_energy_prediction.sh
```

### Expected Runtime
- Data loading and preparation: < 1 second
- Model training: 1-3 minutes (depends on hardware)
- Visualization generation: 5-10 seconds
- Total: Approximately 2-4 minutes

## Output Interpretation

### Model Comparison
The pipeline prints a comparison table showing all models sorted by Test RMSE:
```
Model                Test RMSE    Test MAE     Test R²
-------------------------------------------------------
Ensemble               1234.56      987.65     0.9850
XGBoost               1245.67      995.43     0.9845
Random Forest         1267.89     1012.34     0.9830
...
```

### Best Model Selection
The model with the lowest Test RMSE is automatically selected and highlighted:
```
================================================================================
BEST MODEL: Ensemble
Test RMSE: 1234.56 MW
Test MAE: 987.65 MW
Test R²: 0.9850
================================================================================
```

### Sample Predictions
The pipeline shows 10 sample predictions:
```
Sample     Actual (MW)     Predicted (MW)  Error (MW)      Error %
--------------------------------------------------------------------------
1              32500.00         32450.23      49.77         0.15%
2              28900.00         29100.45    -200.45        -0.69%
...
```

## Visualizations

### 1. Model Comparison (`model_comparison.png`)
Four subplots showing:
- Test RMSE by model
- Test MAE by model
- Test R² by model
- Train vs Test RMSE comparison

### 2. Predictions vs Actual (`predictions_vs_actual.png`)
- Scatter plot of predicted vs actual values
- Residual plot showing prediction errors

### 3. Feature Importance (`feature_importance.png`)
- Horizontal bar chart showing importance of each hour
- Only generated for tree-based models
- Helps understand which hours are most predictive

### 4. Time Series Comparison (`time_series_comparison.png`)
- Line plot of actual vs predicted values
- Shows first 500 predictions
- Shaded area represents prediction errors

### 5. Error Distribution (`error_distribution.png`)
- Histogram of prediction errors
- Q-Q plot for normality check (if scipy available)

## Key Features

### Data Processing
- ✅ Handles missing values (if any)
- ✅ Non-overlapping window creation
- ✅ Train/test split (80/20)
- ✅ Feature scaling using StandardScaler

### Model Training
- ✅ Multiple model architectures
- ✅ Consistent hyperparameters
- ✅ Automatic best model selection
- ✅ Ensemble methods

### Evaluation
- ✅ Multiple metrics (RMSE, MAE, R²)
- ✅ Train and test performance tracking
- ✅ Residual analysis
- ✅ Error distribution analysis

### Outputs
- ✅ Saved trained model (pickle format)
- ✅ Saved scaler for future predictions
- ✅ JSON results for programmatic access
- ✅ Human-readable text report
- ✅ High-quality visualizations (300 DPI)

## Advanced Usage

### Loading the Saved Model
```python
import pickle
import numpy as np

# Load model and scaler
with open('outputs/best_model_ensemble.pkl', 'rb') as f:
    model = pickle.load(f)

with open('outputs/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Make predictions on new data
# Input: 15 hours of energy consumption values
new_data = np.array([[25000, 24500, 24000, 23500, 23000, 
                      24000, 26000, 28000, 30000, 31000,
                      31500, 31000, 30500, 29500, 28000]])

# Scale and predict
new_data_scaled = scaler.transform(new_data)
prediction = model.predict(new_data_scaled)

print(f"Predicted energy consumption for hour 16: {prediction[0]:.2f} MW")
```

### Customizing Hyperparameters
Edit the `train_all_models()` method in `energy_prediction_ml.py` to adjust:
- Number of estimators
- Learning rates
- Maximum depths
- Regularization parameters

### Modifying Window Size
```python
# Change window size to 24 hours (23 features + 1 label)
pipeline = EnergyPredictionPipeline(
    data_path='data/PJME_hourly.csv',
    window_size=24
)
```

## Performance Expectations

Based on typical results with this dataset:

| Model              | Expected Test RMSE | Expected Test R² |
|-------------------|-------------------|------------------|
| Linear Regression | 1500-2000 MW      | 0.970-0.980     |
| Ridge Regression  | 1500-2000 MW      | 0.970-0.980     |
| Random Forest     | 1200-1600 MW      | 0.980-0.990     |
| Gradient Boosting | 1100-1500 MW      | 0.985-0.992     |
| XGBoost          | 1000-1400 MW      | 0.987-0.994     |
| Ensemble         | 1000-1300 MW      | 0.988-0.995     |

**Note**: Actual results may vary based on random seed and hardware.

## Troubleshooting

### Import Errors
If you encounter module not found errors:
```bash
# Install all dependencies
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm scipy

# Or use conda
conda install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm scipy
```

### Memory Issues
If you run out of memory:
- Reduce number of estimators in Random Forest/Gradient Boosting
- Use smaller max_depth values
- Comment out some model training functions

### Slow Training
To speed up training:
- Reduce n_estimators for tree-based models
- Use n_jobs=-1 for parallel processing (already set)
- Skip optional models (XGBoost, LightGBM)

## Future Enhancements

Possible improvements to consider:
1. **Cross-validation**: Add k-fold cross-validation for more robust evaluation
2. **Hyperparameter tuning**: Implement GridSearchCV or RandomizedSearchCV
3. **Feature engineering**: Add temporal features (hour of day, day of week, season)
4. **Deep learning**: Experiment with LSTM/GRU networks for sequence prediction
5. **Online learning**: Implement incremental learning for real-time updates
6. **Anomaly detection**: Flag unusual energy consumption patterns
7. **Multi-step forecasting**: Predict multiple hours ahead
8. **Confidence intervals**: Provide prediction uncertainty estimates

## References

- Dataset source: [Kaggle - Hourly Energy Consumption](https://www.kaggle.com/robikscube/hourly-energy-consumption)
- PJM Interconnection: [www.pjm.com](https://www.pjm.com)
- Scikit-learn documentation: [scikit-learn.org](https://scikit-learn.org)
- XGBoost documentation: [xgboost.readthedocs.io](https://xgboost.readthedocs.io)

## License

This implementation is provided as-is for educational and research purposes.

## Contact

For questions or issues, please refer to the repository documentation or create an issue.

---

**Created**: December 2025  
**Last Updated**: December 2025  
**Version**: 1.0
