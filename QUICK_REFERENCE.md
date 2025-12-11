# Quick Reference Card - Ensemble Methods

## 🚀 Quick Start (3 Steps)

```bash
# 1. Open notebook
cd /projects/sandbox/Hourly_Energy_Consumption
jupyter notebook Hourly_Energy_Consumption.ipynb

# 2. Run in Jupyter:
#    - Cells 1-153 (loads data, trains base models)
#    - Cells 154-177 (NEW: ensemble analysis)

# 3. Check results:
#    - Section 7.8: Comparison tables
#    - Section 7.9: Recommendations
#    - Files: model_comparison_*.csv
```

## 📊 What You Get

| Output | Location | Description |
|--------|----------|-------------|
| **Test Set Rankings** | Section 7.8.1 | All 9 models ranked by RMSE |
| **CV Rankings** | Section 7.8.2 | All 8 models with CV statistics |
| **Best Model** | Section 7.9 | Automated recommendation |
| **CSV Export** | `model_comparison_*.csv` | Shareable results |

## 🎯 Models Compared (9 total)

### Base Models (5)
1. Baseline (Average Model)
2. Linear Regression
3. Linear Regression - Lasso
4. Random Forest Regressor ⭐
5. XGBoost Regressor

### Ensemble Models (4) - NEW!
6. Voting Ensemble (RF+XGB+Lasso)
7. Weighted Average (RF+XGB+Lasso)
8. Stacking Ensemble (RF+XGB+Lasso→LR)
9. Voting Ensemble (RF+Lasso)

## 📈 Key Metrics

| Metric | Meaning | Units |
|--------|---------|-------|
| **RMSE** | Primary ranking metric | MW |
| **MAE** | Average absolute error | MW |
| **MAPE** | Average percentage error | % |

Lower is better for all metrics!

## 📚 Documentation

| File | Purpose | Read When... |
|------|---------|--------------|
| **README_ENSEMBLE.md** | Quick start | You want step-by-step guide |
| **ENSEMBLE_ANALYSIS.md** | Technical | You need implementation details |
| **IMPLEMENTATION_SUMMARY.txt** | Overview | You want high-level summary |
| **CHANGES.md** | Change log | You need to track modifications |

## 🔍 New Notebook Sections

```
7.7 Ensemble Methods
  ├─ 7.7.1 Voting Ensemble (RF+XGB+Lasso)
  ├─ 7.7.2 Weighted Average Ensemble
  ├─ 7.7.3 Stacking Ensemble
  └─ 7.7.4 Voting Ensemble (RF+Lasso)

7.8 Comprehensive Model Comparison
  ├─ 7.8.1 Test Set Performance
  ├─ 7.8.2 Cross-Validation Performance
  └─ 7.8.3 Save Results to CSV

7.9 Model Selection and Recommendations
  └─ Automated analysis and recommendations
```

## 💡 Expected Results

**Most Likely Outcome**: Ensemble improves by 2-5%
- Winner: Weighted Average or Stacking
- Improvement over Random Forest: ~2-5%
- **Recommendation**: Use ensemble method

**Alternative Outcome**: Base model still best
- Winner: Random Forest
- Ensembles close but not better
- **Recommendation**: Keep Random Forest

## ⚠️ Common Issues

| Problem | Solution |
|---------|----------|
| Kernel crashes | Reduce `n_estimators` in RF/XGB |
| Missing variables | Re-run cells 1-153 first |
| CSV not created | Run section 7.8.3 cell |

## 🎓 Ensemble Types Explained

### Voting Ensemble
```
Prediction = (RF + XGB + Lasso) / 3
```
Simple average of all models.

### Weighted Average
```
Prediction = w1·RF + w2·XGB + w3·Lasso
where weights are based on performance
```
Better models get higher weight.

### Stacking Ensemble
```
Step 1: Base models make predictions
Step 2: Meta-learner combines predictions
Final = LinearRegression(RF_pred, XGB_pred, Lasso_pred)
```
Learns optimal combination.

## 📊 How to Read Results

### Test Set Table (Section 7.8.1)
```
Rank | Model Name              | RMSE
-----|-------------------------|-------
  1  | Voting Ensemble         | 1234.56  ← Best
  2  | Random Forest           | 1245.67
  3  | Weighted Average        | 1256.78
```

### CV Table (Section 7.8.2)
```
Rank | Model Name              | RMSE CV
-----|-------------------------|------------------
  1  | Stacking Ensemble       | 1250.5 ± 45.2  ← Best (with consistency)
  2  | Voting Ensemble         | 1255.3 ± 52.1
```

**Pick the model with**:
- ✅ Lowest mean RMSE
- ✅ Low standard deviation (± value)
- ✅ From CV table (more reliable)

## 🔄 Typical Workflow

```
┌─────────────────────────────────────┐
│ 1. Run Sections 1-7.6               │
│    (Train base models)              │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│ 2. Run Section 7.7                  │
│    (Train ensemble models)          │
│    Time: ~5-10 minutes              │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│ 3. Run Section 7.8                  │
│    (Compare all models)             │
│    Generates CSV files              │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│ 4. Run Section 7.9                  │
│    (Read recommendations)           │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│ 5. Select Best Model                │
│    Based on CV results              │
└─────────────────────────────────────┘
```

## 📦 Files Overview

### Modified
- `Hourly_Energy_Consumption.ipynb` (178→202 cells)

### Created
- `README_ENSEMBLE.md` - Start here!
- `ENSEMBLE_ANALYSIS.md` - Deep dive
- `IMPLEMENTATION_SUMMARY.txt` - Overview
- `CHANGES.md` - What changed
- `QUICK_REFERENCE.md` - This card

### Generated (by notebook)
- `model_comparison_test_set.csv`
- `model_comparison_cross_validation.csv`

## 🎯 Decision Matrix

| Scenario | Best Model Type | Reason |
|----------|----------------|---------|
| Ensemble improves >3% | **Use Ensemble** | Improvement justifies complexity |
| Ensemble improves 1-3% | **Consider Ensemble** | Depends on resources |
| Ensemble improves <1% | **Use Base Model** | Simpler is better |
| High CV std deviation | **Use Ensemble** | More robust |
| Need low latency | **Use Base Model** | Faster predictions |

## 💻 Key Commands

```python
# In notebook, after running section 7.8:

# View test set rankings
all_test_results_sorted

# View CV rankings
all_cv_results_sorted

# See analysis
# Run Section 7.9 cell
```

## ✅ Checklist

Before running:
- [ ] Jupyter installed
- [ ] Required packages available (pandas, sklearn, xgboost)
- [ ] Sufficient memory (~4GB recommended)

To run:
- [ ] Execute cells 1-153 (base models)
- [ ] Execute cells 154-177 (ensemble analysis)
- [ ] Check output tables
- [ ] Review recommendations

After running:
- [ ] CSV files generated
- [ ] Best model identified
- [ ] Understand why it's best
- [ ] Ready for next steps (tuning/deployment)

## 🆘 Help & Support

**Quick Issues**: Check README_ENSEMBLE.md troubleshooting

**Technical Issues**: Check ENSEMBLE_ANALYSIS.md section 11

**Understanding Results**: Check ENSEMBLE_ANALYSIS.md section 7

**Implementation Details**: Check CHANGES.md

## 🎉 Success Indicators

You're done when you see:
- ✅ Tables showing all 9 models ranked
- ✅ CSV files in directory
- ✅ Section 7.9 shows best model recommendation
- ✅ Improvement % calculated vs baseline

---

**Status**: ✅ Ready to Run
**Location**: `/projects/sandbox/Hourly_Energy_Consumption`
**Total Models**: 9 (5 base + 4 ensemble)
**Evaluation**: Test set + 5-fold CV
**Output**: 2 CSV files + analysis

**Start Here**: Open `README_ENSEMBLE.md` for detailed guide!
