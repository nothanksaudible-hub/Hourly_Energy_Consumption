# Installation Guide for PJME Production System

## System Requirements
- Python 3.8 or higher
- Required packages: pandas, numpy, scikit-learn, joblib, holidays

## Installation
```bash
pip install -r requirements.txt
```

## Verify Installation
```bash
python3 -c "import pandas, numpy, sklearn, joblib, holidays; print('Success!')"
```

## Run Training
```bash
cd scripts
python3 train_pjme_model.py
```
