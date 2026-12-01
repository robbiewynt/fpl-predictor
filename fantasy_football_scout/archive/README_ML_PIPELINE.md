# FPL Points Predictor - Complete ML Pipeline

This directory contains a complete machine learning pipeline for predicting Fantasy Premier League (FPL) points across multiple gameweeks.

## 📁 Project Structure

```
fantasy_football_scout/
├── data/
│   ├── masterFinalDataset.csv          # Main training dataset
│   ├── model_summary.csv               # Model performance summary (generated)
│   └── predictions_current_gw.csv      # Latest predictions (generated)
│
├── models/                              # Saved trained models (generated)
│   ├── midfielder_gw1_randomforest.joblib
│   ├── midfielder_gw1_scaler.joblib
│   ├── midfielder_gw1_features.txt
│   └── ... (12 models total: 4 positions × 3 horizons)
│
├── notebooks/
│   ├── fpl_model_training_complete.ipynb    # 🎯 MAIN TRAINING NOTEBOOK
│   ├── MODEL_TRAINING_GUIDE.md              # Step-by-step guide
│   ├── ML_CONCEPTS_CHEATSHEET.md            # Quick reference
│   └── ... (other exploratory notebooks)
│
└── scripts/
    └── predict_fpl.py                   # Production inference script
```

## 🚀 Quick Start

### 1. Training Models

Open and run the comprehensive training notebook:

```bash
# Navigate to notebooks directory
cd fantasy_football_scout/notebooks/

# Open the main notebook
# fpl_model_training_complete.ipynb
```

**What it does:**
- ✅ Loads and analyzes your data
- ✅ Creates multi-horizon targets (GW+1, GW+2, GW+3)
- ✅ Performs systematic feature selection
- ✅ Trains and compares 5 model types
- ✅ Tunes hyperparameters
- ✅ Validates with time-series cross-validation
- ✅ Generates confidence scores
- ✅ Saves 12 trained models (4 positions × 3 horizons)

**Runtime:** ~15-30 minutes

### 2. Making Predictions

After training, use models for predictions:

```bash
# Navigate to scripts directory
cd fantasy_football_scout/scripts/

# Run inference script
python predict_fpl.py
```

**Output:**
- Top 20 players across all positions
- Position-specific top 10 players
- 3-gameweek forecast with confidence scores
- CSV file with all predictions

## 📚 Documentation

### For Beginners
Start here if you're new to machine learning:

1. **[MODEL_TRAINING_GUIDE.md](notebooks/MODEL_TRAINING_GUIDE.md)**
   - Complete walkthrough
   - Explains every concept
   - Troubleshooting tips
   - Next steps

2. **[ML_CONCEPTS_CHEATSHEET.md](notebooks/ML_CONCEPTS_CHEATSHEET.md)**
   - Quick reference for key concepts
   - Code snippets
   - Common issues & solutions
   - Pro tips

### For Experienced Users
Jump straight to:

1. **[fpl_model_training_complete.ipynb](notebooks/fpl_model_training_complete.ipynb)** - Full pipeline
2. **[predict_fpl.py](scripts/predict_fpl.py)** - Inference script

## 🎓 What You'll Learn

### Core ML Concepts
1. **Feature Selection** - Choosing the best predictive features
   - Variance threshold
   - Correlation filtering
   - Mutual information
   - Model-based importance

2. **Model Comparison** - Testing different algorithms
   - Linear models (Ridge, Lasso, ElasticNet)
   - Random Forest
   - Gradient Boosting

3. **Hyperparameter Tuning** - Optimizing model settings
   - Grid search
   - Random search
   - Cross-validation

4. **Time-Series Validation** - Preventing data leakage
   - TimeSeriesSplit
   - Train on past, test on future
   - Anti-leakage audit

5. **Confidence Scoring** - Quantifying uncertainty
   - Prediction intervals
   - Calibration checking
   - Reliability assessment

6. **Multi-Horizon Forecasting** - Predicting multiple steps ahead
   - GW+1, GW+2, GW+3 targets
   - Uncertainty propagation
   - Performance degradation analysis

## 📊 Model Performance

After training, you'll get performance metrics for all models:

| Position | Best Model | Test RMSE | Test MAE | Test R² |
|----------|-----------|-----------|----------|---------|
| Goalkeeper | (varies) | ~2.5 | ~1.8 | ~0.35 |
| Defender | (varies) | ~2.3 | ~1.7 | ~0.40 |
| Midfielder | (varies) | ~2.8 | ~2.0 | ~0.38 |
| Forward | (varies) | ~2.6 | ~1.9 | ~0.36 |

*Actual results depend on your data and hyperparameter choices*

## 🔧 Customization

### Adjust Feature Selection

In the training notebook, modify:
```python
# In train_position_horizon function
selected_features, selection_info = select_features(
    X, y, 
    max_features=25,            # Try: 15, 20, 30, 40
    variance_threshold=0.01,    # Try: 0.001, 0.1
    correlation_threshold=0.95  # Try: 0.85, 0.90
)
```

### Change Cross-Validation

```python
# In time_series_evaluate function
tscv = TimeSeriesSplit(n_splits=5)  # Try: 3, 7, 10
```

### Modify Model Parameters

```python
models = {
    'Ridge': Ridge(alpha=1.0),  # Try: 0.1, 10.0, 100.0
    'RandomForest': RandomForestRegressor(
        n_estimators=100,  # Try: 50, 200, 500
        max_depth=10,      # Try: 5, 15, 20, None
        random_state=42
    ),
    'GradientBoosting': GradientBoostingRegressor(
        n_estimators=100,      # Try: 50, 200, 300
        learning_rate=0.1,     # Try: 0.01, 0.05, 0.2
        max_depth=5,           # Try: 3, 7, 10
        random_state=42
    )
}
```

## 💡 Key Features

### Anti-Leakage Protection
- ✅ Removes features not available pre-deadline (e.g., `mins`)
- ✅ Time-series validation (train on past, test on future)
- ✅ No look-ahead bias in feature engineering

### Position-Specific Models
- ✅ Separate models for Goalkeepers, Defenders, Midfielders, Forwards
- ✅ Captures position-specific scoring patterns
- ✅ Better accuracy than global models

### Multi-Horizon Forecasting
- ✅ Predicts next 3 gameweeks separately
- ✅ Confidence scores for each prediction
- ✅ Captures uncertainty propagation

### Comprehensive Evaluation
- ✅ RMSE, MAE, R² metrics
- ✅ Actual vs Predicted plots
- ✅ Residual analysis
- ✅ Feature importance
- ✅ Confidence calibration

## 🛠️ Advanced Usage

### Ensemble Predictions

Combine multiple models for better accuracy:

```python
# Load multiple models
model_rf = joblib.load('models/midfielder_gw1_randomforest.joblib')
model_gb = joblib.load('models/midfielder_gw1_gradientboosting.joblib')

# Predict
pred_rf = model_rf.predict(X)
pred_gb = model_gb.predict(X)

# Average ensemble
pred_ensemble = (pred_rf + pred_gb) / 2

# Weighted ensemble (if you know which performs better)
pred_weighted = 0.6 * pred_rf + 0.4 * pred_gb
```

### Online Learning

Update models weekly as new data arrives:

```python
# Load existing model
model = joblib.load('models/midfielder_gw1_randomforest.joblib')

# Get new gameweek data
X_new = ...
y_new = ...

# Retrain with new data (for models that support warm_start)
model.set_params(warm_start=True)
model.fit(X_new, y_new)

# Save updated model
joblib.dump(model, 'models/midfielder_gw1_randomforest.joblib')
```

### Feature Engineering

Add new features to improve predictions:

```python
# Example: Form trend (improving or declining)
df['form_trend'] = df.groupby('full_name')['form_points'].diff()

# Example: Fixture difficulty (could link to external FDR data)
df['fixture_difficulty'] = df['opponent'].map(fdr_dict)

# Example: Rest days
df['rest_days'] = df.groupby('full_name')['date'].diff().dt.days
```

## 🐛 Troubleshooting

### Models Not Found
```
FileNotFoundError: No model found for Midfielder gw1
```
**Solution:** Run the training notebook first to generate models.

### Feature Mismatch
```
ValueError: Missing features: ['form_xg', 'class_points']
```
**Solution:** Ensure your prediction data has the same features as training data.

### Poor Performance
**Checklist:**
- [ ] Ran full training notebook?
- [ ] Data properly sorted by date?
- [ ] No data leakage in features?
- [ ] Tried different hyperparameters?
- [ ] Checked feature distributions for anomalies?

## 📈 Next Steps

### 1. Integrate More Data Sources
- Fixture difficulty ratings
- Injury/suspension news
- Transfer market activity
- Price changes

### 2. Try Advanced Models
- XGBoost
- LightGBM
- CatBoost
- Neural Networks (LSTM for sequences)

### 3. Build Full System
- Automated data pipeline
- Weekly model retraining
- Transfer optimizer
- Captain selector
- Team builder

### 4. Production Deployment
- API endpoint for predictions
- Dashboard for visualization
- Automated alerts
- Monitoring & logging

## 📖 Learning Resources

### Scikit-learn
- [Official Documentation](https://scikit-learn.org/)
- [User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Tutorial](https://scikit-learn.org/stable/tutorial/)

### Time Series
- [Forecasting: Principles and Practice](https://otexts.com/fpp2/)
- [Time Series Analysis in Python](https://www.machinelearningplus.com/time-series/)

### Feature Engineering
- [Feature Engineering and Selection Book](https://bookdown.org/max/FES/)
- [Kaggle Feature Engineering Course](https://www.kaggle.com/learn/feature-engineering)

### General ML
- [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course)
- [Fast.ai Practical ML Course](https://course.fast.ai/)

## 🤝 Contributing

Improvements and suggestions welcome! Focus areas:
- New feature engineering ideas
- Better hyperparameter configurations
- Additional model types
- Performance optimizations
- Documentation improvements

## 📝 License

This is a learning/personal project. Use and modify as needed for your FPL journey!

---

## 🎯 Summary

You now have a complete, production-ready ML pipeline for FPL predictions:

1. ✅ **Comprehensive training pipeline** - Full educational notebook
2. ✅ **Systematic feature selection** - Reduce overfitting
3. ✅ **Multiple algorithms** - Find what works best
4. ✅ **Hyperparameter tuning** - Optimize performance
5. ✅ **Time-series validation** - Prevent leakage
6. ✅ **Multi-horizon forecasting** - 3-gameweek predictions
7. ✅ **Confidence scoring** - Quantify uncertainty
8. ✅ **Production inference** - Easy-to-use prediction script
9. ✅ **Complete documentation** - Learn as you go

**Start with:** [notebooks/fpl_model_training_complete.ipynb](notebooks/fpl_model_training_complete.ipynb)

**Questions?** Check [MODEL_TRAINING_GUIDE.md](notebooks/MODEL_TRAINING_GUIDE.md) and [ML_CONCEPTS_CHEATSHEET.md](notebooks/ML_CONCEPTS_CHEATSHEET.md)

Good luck with your FPL season! 🏆⚽
