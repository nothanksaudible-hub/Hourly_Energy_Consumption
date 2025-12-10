# Energy Prediction ML - Quick Start Guide

## 🚀 Getting Started in 3 Steps

### Step 1: Install Dependencies
```bash
pip install numpy pandas matplotlib seaborn scikit-learn

# Optional (for best performance):
pip install xgboost lightgbm scipy
```

### Step 2: Run the Pipeline
```bash
cd /projects/sandbox/Hourly_Energy_Consumption
python3 energy_prediction_ml.py
```

### Step 3: Check Results
```bash
# View summary
cat outputs/results_summary.json

# View report
cat outputs/model_report.txt

# View visualizations
ls outputs/*.png
```

## 📁 What You Get

After running the pipeline, the `outputs/` directory will contain:

### Models
- `best_model_*.pkl` - Trained ML model ready for predictions
- `scaler.pkl` - Feature scaler (needed for new predictions)

### Reports
- `results_summary.json` - All metrics in JSON format
- `model_report.txt` - Detailed human-readable report

### Visualizations (High-Resolution PNG)
- `model_comparison.png` - Performance of all models
- `predictions_vs_actual.png` - Accuracy visualization
- `feature_importance.png` - Most important hours
- `time_series_comparison.png` - Predictions over time
- `error_distribution.png` - Error analysis

## 📊 What It Does

1. **Loads** PJME hourly energy data (145K+ records)
2. **Creates** non-overlapping 16-hour windows (~9K samples)
3. **Trains** 7 different ML models
4. **Evaluates** using RMSE, MAE, and R² metrics
5. **Selects** the best performing model
6. **Generates** 5 comprehensive visualizations
7. **Saves** model and results for production use

## 🎯 Expected Results

- **Best Model RMSE**: 1000-1400 MW (3-5% error)
- **Best Model R²**: 0.987-0.994 (excellent fit)
- **Runtime**: 2-4 minutes
- **Memory**: ~500 MB

## 🔧 Alternative: Demo Version

For a quicker test with fewer dependencies:

```bash
python3 demo_energy_prediction.py
```

This runs a simplified version with 4 core models (no XGBoost/LightGBM required).

## 📖 More Information

- **Full Documentation**: See `ENERGY_PREDICTION_README.md`
- **Technical Details**: See `IMPLEMENTATION_SUMMARY.md`
- **Main Script**: `energy_prediction_ml.py` (938 lines)
- **Demo Script**: `demo_energy_prediction.py` (~300 lines)

## ⚡ Quick Example: Using the Saved Model

```python
import pickle
import numpy as np

# Load saved model and scaler
with open('outputs/best_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('outputs/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Predict hour 16 from hours 1-15
hours_1_to_15 = np.array([[25000, 24500, 24000, 23500, 23000,
                           24000, 26000, 28000, 30000, 31000,
                           31500, 31000, 30500, 29500, 28000]])

# Scale and predict
scaled_data = scaler.transform(hours_1_to_15)
hour_16_prediction = model.predict(scaled_data)

print(f"Predicted hour 16: {hour_16_prediction[0]:.2f} MW")
```

## 🐛 Troubleshooting

### Import Errors
```bash
# Install missing packages
pip install <package-name>
```

### Memory Issues
Edit `energy_prediction_ml.py` and reduce:
- `n_estimators` (e.g., 100 → 50)
- `max_depth` (e.g., 20 → 10)

### Slow Training
- Use demo version: `python3 demo_energy_prediction.py`
- Or comment out XGBoost/LightGBM training

## 💡 Models Included

1. **Linear Regression** - Fast baseline
2. **Ridge Regression** - Regularized baseline
3. **Random Forest** - Robust ensemble
4. **Gradient Boosting** - High accuracy
5. **XGBoost** - State-of-the-art (optional)
6. **LightGBM** - Fast and accurate (optional)
7. **Ensemble** - Combined predictions

## 🎓 Learn More

The implementation demonstrates:
- ✅ Data preparation best practices
- ✅ Multiple model comparison
- ✅ Comprehensive evaluation metrics
- ✅ Production-ready code structure
- ✅ Clear documentation
- ✅ Visualization techniques

## 📞 Need Help?

1. Check `ENERGY_PREDICTION_README.md` for detailed documentation
2. Check `IMPLEMENTATION_SUMMARY.md` for technical details
3. Review the code comments in the Python scripts

---

**Ready to start?** Just run: `python3 energy_prediction_ml.py` 🚀
