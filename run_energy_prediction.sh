#!/bin/bash
# Script to run energy prediction ML pipeline

echo "======================================================================"
echo "Energy Consumption Prediction - ML Pipeline"
echo "======================================================================"
echo ""
echo "This script requires the following Python packages:"
echo "  - numpy"
echo "  - pandas"
echo "  - matplotlib"
echo "  - seaborn"
echo "  - scikit-learn"
echo "  - xgboost (optional)"
echo "  - lightgbm (optional)"
echo "  - scipy (optional)"
echo ""
echo "To install dependencies:"
echo "  pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm scipy"
echo ""
echo "Or using conda:"
echo "  conda install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm scipy"
echo ""
echo "======================================================================"
echo ""

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 not found"
    exit 1
fi

# Run the ML pipeline
echo "Running ML pipeline..."
python3 energy_prediction_ml.py

echo ""
echo "======================================================================"
echo "Pipeline execution complete!"
echo "======================================================================"
