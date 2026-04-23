import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
from model_pipeline import load_and_clean_data, train_models

# Load and train on ALL data
df = load_and_clean_data()

print("=" * 70)
print("USING WALK-FORWARD CROSS-VALIDATION (Built-in Method)")
print("=" * 70)
print(f"\nTotal data: {len(df)} months")
print(f"Date range: {df.index[0].date()} to {df.index[-1].date()}")
print(f"Inflation range: {df['YoY_Inflation'].min():.1f}% to {df['YoY_Inflation'].max():.1f}%")

# Train on full dataset
print("\nTraining model on full dataset...")
results = train_models(df)

# Get diagnostics (walk-forward CV results)
diagnostics = results['diagnostics']

print("\n" + "=" * 70)
print("WALK-FORWARD CROSS-VALIDATION RESULTS")
print("=" * 70)
print(f"XGBoost MAE across folds:  {diagnostics.get('xgb_maes', 'N/A')}")
print(f"SARIMAX MAE across folds:  {diagnostics.get('sar_maes', 'N/A')}")
print(f"Ensemble MAE across folds: {diagnostics.get('ens_maes', 'N/A')}")

# Calculate averages
if 'xgb_maes' in diagnostics and diagnostics['xgb_maes']:
    xgb_avg = np.mean(diagnostics['xgb_maes'])
    xgb_std = np.std(diagnostics['xgb_maes'])
    print(f"\n  XGBoost:  {xgb_avg:.4f}% (±{xgb_std:.4f}%)")
    
if 'sar_maes' in diagnostics and diagnostics['sar_maes']:
    sar_avg = np.mean(diagnostics['sar_maes'])
    sar_std = np.std(diagnostics['sar_maes'])
    print(f"  SARIMAX:  {sar_avg:.4f}% (±{sar_std:.4f}%)")
    
if 'ens_maes' in diagnostics and diagnostics['ens_maes']:
    ens_avg = np.mean(diagnostics['ens_maes'])
    ens_std = np.std(diagnostics['ens_maes'])
    print(f"  Ensemble: {ens_avg:.4f}% (±{ens_std:.4f}%)")

print("\n" + "=" * 70)
print("FEATURE IMPORTANCE (Top 10)")
print("=" * 70)
print(results['feature_importance'])

print("\n" + "=" * 70)
print("INTERPRETATION")
print("=" * 70)
print("""
Walk-forward CV tests the model on EVERY month by:
  1. Training on months 1-5, testing on month 6
  2. Training on months 1-6, testing on month 7
  3. ... continuing until end of data
  
This mimics real forecasting where you predict future months
with only historical data available.

✓ Better than single train/test split for time series
✓ Uses all available data  
✓ Accounts for regime shifts automatically
✗ Lower MAE expected due to data scarcity in crisis periods
""")

print("=" * 70)
